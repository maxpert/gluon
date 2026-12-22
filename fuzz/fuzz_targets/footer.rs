//! The footer page (design 03 §1.5, 04 §1.6, 05 §2.2, 06 §3.3 and §I.2.5): a resealed hostile
//! page through `parse_footer`, then what an open does with its fields before it reads another
//! page.
//!
//! Input: `[flags, pages (u32), page bytes 0..0xFE8..]` (missing bytes are zero). The reseal
//! always rewrites the trailer. With [`FIT`] it also rewrites what is derived from the counts:
//! the identity, the first page of every section, the object's pages, the order of the two
//! keys, `tcp_len` and the reserved bytes. Its sums wrap at 2^32, as a hostile writer's could.
//!
//! Checks: no panic and nothing AddressSanitizer reports; every rejection is `Corruption`
//! (or, slice FMT-A, `UnsupportedVersion`); an
//! open at every level agrees on the verdict; an accepted page is byte for byte the encoding of
//! the parsed fields; its sections tile the object; the open charges and reads no more than the
//! object's size allows.
#![no_main]

use std::mem::discriminant;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_fuzz::table::{FooterOnly, KERNELS, OneFile, TABLES, footer_page, raw_footer};
use gluon_fuzz::{ID, seal, tally, write_seeds};
use gluon_storage::Error;
use gluon_storage::fs::Fs;
use gluon_storage::page::{Cutoffs, PAGE_SIZE, PageBuf};
use gluon_storage::table2::{Footer, PAGE_TYPE_FOOTER, Table2, extended_bounds, parse_footer};
use libfuzzer_sys::fuzz_target;

const FIT: u8 = 1 << 0;

/// Rewrites the derived fields of `f`; the object's pages.
fn fit(f: &mut Footer) -> u32 {
    (f.object_id, f.nonce) = (ID.object_id, ID.nonce);
    (f.store_uuid, f.origin_shard) = (ID.store_uuid, ID.origin_shard);
    let rd_pages = f.rd.as_ref().map_or(0, |rd| rd.pages);
    if f.entries == 0 {
        f.index_first = rd_pages;
        return rd_pages.wrapping_add(1);
    }
    let c = &mut f.codec;
    c.dict_pages = 0;
    for d in &mut c.dicts {
        d.first = c.dict_pages;
        c.dict_pages = c.dict_pages.wrapping_add(d.len.div_ceil(PAGE_SIZE as u32));
    }
    f.large_first = f.group_pages;
    let dict_first = f.group_pages.wrapping_add(f.large_pages);
    c.dict_first = if c.dict_pages > 0 { dict_first } else { 0 };
    let planes = u32::from(f.filter_planes);
    f.filter_pages_per_plane = f.filter_blocks.div_ceil((126 * planes).max(1));
    f.filter_first = dict_first.wrapping_add(c.dict_pages);
    f.index_first = f
        .filter_first
        .wrapping_add(planes.wrapping_mul(f.filter_pages_per_plane))
        .wrapping_add(rd_pages)
        .wrapping_add(f.ilv_map_pages);
    if f.smallest > f.largest {
        std::mem::swap(&mut f.smallest, &mut f.largest);
    }
    f.tcp_len = (f.smallest.iter().zip(&f.largest))
        .take_while(|(a, b)| a == b)
        .count() as u16;
    let end = f.index_first.wrapping_add(f.index_pages);
    f.index_root = end.wrapping_sub(1);
    end.wrapping_add(1)
}

/// The input's page and the object's page count.
fn page_of(data: &[u8]) -> Option<(PageBuf, u32)> {
    let (&[flags, p0, p1, p2, p3], body) = data.split_first_chunk()?;
    let mut b = [0u8; PAGE_SIZE];
    let len = body.len().min(0xFE8);
    b[..len].copy_from_slice(&body[..len]);
    if flags & FIT != 0 {
        let mut f = raw_footer(&b);
        let pages = fit(&mut f);
        return Some((footer_page(&f, pages.wrapping_sub(1)), pages));
    }
    let pages = u32::from_le_bytes([p0, p1, p2, p3]);
    seal(&mut b, pages.wrapping_sub(1), PAGE_TYPE_FOOTER);
    Some((b, pages))
}

fn seeds() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for t in TABLES.iter() {
        let pages = t.pages.len() as u32;
        let body = &t.pages[t.pages.len() - 1][..0xFE8];
        let used = body.iter().rposition(|&x| x != 0).unwrap() + 1;
        for flags in [0, FIT] {
            let s = [&[flags][..], &pages.to_le_bytes(), &body[..used]].concat();
            let (b, n) = page_of(&s).unwrap();
            assert_eq!(parse_footer(&b, n, &ID).unwrap(), t.footer);
            out.push(s);
        }
    }
    out
}

/// Feature `plant`: the directory read before F11 bounded `dict_count`, on a page with the
/// magic and the codec bit.
fn planted_directory(b: &PageBuf) {
    if b[..8] == *b"GLUONTB2" && b[0xF1] == 2 {
        for i in 0..usize::from(b[0xF0]) {
            std::hint::black_box(&b[0x900 + 16 * i..][..16]);
        }
    }
}

/// What an open does with accepted fields, and what they promise it.
fn use_fields(page: &PageBuf, pages: u32, f: &Footer) {
    assert!(
        footer_page(f, pages - 1) == *page,
        "an accepted page is not the encoding of its fields: {f:?}"
    );
    let u = u64::from;
    // The sections, in order, tile the object.
    let rd = f.rd.as_ref();
    let c = &f.codec;
    let mut at = 0u64;
    for (name, first, n) in [
        ("groups", 0, u(f.group_pages)),
        ("large", f.large_first, u(f.large_pages)),
        ("dictionaries", c.dict_first, u(c.dict_pages)),
        (
            "filter",
            f.filter_first,
            u64::from(f.filter_planes) * u(f.filter_pages_per_plane),
        ),
        ("range deletes", 0, u(rd.map_or(0, |r| r.pages))),
        ("get map", 0, u(f.ilv_map_pages)),
        ("index", f.index_first, u(f.index_pages)),
    ] {
        assert!(first == 0 || u(first) == at, "{name}: {f:?}");
        at += n;
    }
    assert_eq!(at + 1, u(pages), "{f:?}");
    assert!(f.key_pages <= f.group_pages && u64::from(f.index_levels) <= u(f.index_pages));
    // The contexts the page parsers take, and the bounds a manifest record is checked against.
    Cutoffs::new(f.inline_max.into(), f.old_inline_max.into()).unwrap();
    let ctx = c.context();
    assert_eq!(usize::from(ctx.dict_count), c.dicts.len());
    for (i, d) in c.dicts.iter().enumerate() {
        assert_eq!(ctx.dict_ids[i], d.dict_id);
        let end = u(d.first) + u(d.len).div_ceil(PAGE_SIZE as u64);
        assert!((1..=65_535).contains(&d.len) && end <= u(c.dict_pages));
    }
    assert_eq!(
        extended_bounds(f, None),
        (f.smallest.clone(), f.largest.clone(), 0)
    );
    // The charge taken before the second read: the pages read, the columns of level 0 (at most
    // 34 bytes a key page) and of the range tombstones (at most 4 times their section).
    let file = u(pages) * PAGE_SIZE as u64;
    let implied = Table2::implied_bytes(f, pages);
    assert!(
        implied <= 5 * file + 1024,
        "{implied} for {file} bytes: {f:?}"
    );
    // `table_cache::full_estimate` charges `key_pages` keys of the mean length: at most 1,024
    // bytes each.
    assert!(
        u128::from(f.raw_key_bytes) <= u128::from(f.entries) * 1024,
        "{f:?}"
    );
}

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| {
        let Some((page, pages)) = page_of(data) else {
            return;
        };
        if cfg!(feature = "plant") {
            planted_directory(&page);
        }
        let parsed = parse_footer(&page, pages, &ID);
        tally(parsed.is_ok());
        for k in KERNELS.iter() {
            let file = Arc::new(FooterOnly {
                pages,
                footer: page,
                refused: Mutex::default(),
            });
            let fs: Arc<dyn Fs> = Arc::new(OneFile(Arc::clone(&file)));
            let r = Table2::open_with_kernels(&fs, Path::new("t"), pages, ID, k);
            let refused = file.refused.lock().unwrap();
            match (&parsed, r) {
                (Ok(f), Err(Error::Io(_))) => {
                    // One read: `[filter_first, footer)`, inside the file.
                    let first = u64::from(f.filter_first) * PAGE_SIZE as u64;
                    let len = (u64::from(pages) - 1) * PAGE_SIZE as u64 - first;
                    assert_eq!(*refused, [(first, len)], "{}: {f:?}", k.level());
                }
                (Err(p), Err(e @ (Error::Corruption(_) | Error::UnsupportedVersion { .. }))) => {
                    assert_eq!(discriminant(p), discriminant(&e), "{p:?}, {e:?}");
                    assert!(refused.is_empty(), "a read after a rejected footer");
                }
                (p, r) => panic!("{}: parse {p:?}, open {:?}", k.level(), r.err()),
            }
        }
        match parsed {
            Ok(f) => use_fields(&page, pages, &f),
            Err(Error::Corruption(_) | Error::UnsupportedVersion { .. }) => {}
            Err(e) => panic!("not Corruption: {e:?}"),
        }
    }
);
