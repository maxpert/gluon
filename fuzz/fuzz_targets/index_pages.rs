//! Index pages (design 03 §1.3 and §1.6, 04 §1.6): a resealed hostile page through
//! `parse_index_page`, the tree descent, and (for a page that is a whole one-level index) the
//! fence of an open table.
//!
//! Input: `[flags, index_levels, page_no (u16), index_first (u16), group_pages (u32),
//! page bytes 0..0xFE8..]` (missing bytes are zero). The reseal always rewrites the trailer.
//! With [`FIX_KEYS`] it also rewrites what is derived from the keys (tags, hints, `prefix16`).
//! The index region ends at the page, so the page can be the root.
//!
//! Checks: no panic and nothing AddressSanitizer reports; every rejection is `Corruption`
//! (or, slice FMT-A, `UnsupportedVersion`); the
//! children's bounds hold exactly; every level agrees on the verdict and on every answer, and
//! the lookups agree with a naive scan of the entries.
#![no_main]

use std::path::Path;
use std::sync::Arc;

use gluon_fuzz::table::{KERNELS, MemFile, OneFile, TABLES, footer_page};
use gluon_fuzz::{ID, SEED, fix_keys, seal, tally, write_seeds};
use gluon_storage::fs::Fs;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::page::index::{
    IndexContext, IndexEntry, IndexPage, PAGE_TYPE_INDEX, descend, parse_index_page,
};
use gluon_storage::page::{PAGE_SIZE, PageBuf};
use gluon_storage::table2::{Footer, PAGE_TYPE_FILTER, Table2};
use gluon_storage::{Error, Result};
use libfuzzer_sys::fuzz_target;

const FIX_KEYS: u8 = 1 << 0;
/// Bits 1-2: the level the page is expected at.
const LEVEL: u8 = 0b110;

struct Input {
    page: PageBuf,
    page_no: u32,
    level: u8,
    ctx: IndexContext,
}

fn input_of(data: &[u8]) -> Option<Input> {
    let (&[flags, index_levels, n0, n1, f0, f1, g @ ..], body) = data.split_first_chunk::<10>()?;
    let page_no = u32::from(u16::from_le_bytes([n0, n1]));
    let index_first = u32::from(u16::from_le_bytes([f0, f1])).min(page_no);
    let mut page = [0u8; PAGE_SIZE];
    let len = body.len().min(0xFE8);
    page[..len].copy_from_slice(&body[..len]);
    if flags & FIX_KEYS != 0 {
        fix_keys(&mut page);
    }
    seal(&mut page, page_no, PAGE_TYPE_INDEX);
    Some(Input {
        page,
        page_no,
        level: (flags & LEVEL) >> 1,
        ctx: IndexContext {
            object_id: ID.object_id,
            seed: *SEED,
            group_pages: u32::from_le_bytes(g),
            index_first,
            index_pages: page_no + 1 - index_first,
            index_levels,
        },
    })
}

fn seeds() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let mut top = 0;
    for t in TABLES.iter() {
        let f = &t.footer;
        for no in f.index_first..f.index_first + f.index_pages {
            // Per level, the first pages and the last.
            let page = &t.pages[no as usize];
            let level = page[0x09];
            top = top.max(level);
            let after = &t.pages[no as usize + 1];
            if no > f.index_first + 1 && no != f.index_root && after[0x09] == level {
                continue;
            }
            for flags in [level << 1, level << 1 | FIX_KEYS] {
                let s = [
                    &[flags, f.index_levels][..],
                    &(no as u16).to_le_bytes(),
                    &(f.index_first as u16).to_le_bytes(),
                    &f.group_pages.to_le_bytes(),
                    &page[..0xFE8],
                ]
                .concat();
                let i = input_of(&s).unwrap();
                parse_index_page(&i.page, i.page_no, i.level, &i.ctx)
                    .expect("a seed page the parser rejects");
                out.push(s);
            }
        }
    }
    assert!(top >= 2, "no seed table with three index levels");
    out
}

/// Pages under the group region or the index that entry `i` and those before it take.
fn sum_children(es: &[IndexEntry]) -> u64 {
    es.iter()
        .map(|e| 1 + u64::from(e.group.map_or(0, |(run, _)| run)))
        .sum()
}

/// Feature `plant`: a level 0 walk that marks each child in a table of the group region without
/// the bound on `group_pages`, the bug of a parser that leaves out `check_children`.
fn planted_children(p: &IndexPage, ctx: &IndexContext) {
    if p.level() == 0 && ctx.group_pages <= 4096 {
        let mut owner = vec![0u16; ctx.group_pages as usize];
        let mut at = p.aux() as usize;
        for (i, e) in p.entries().iter().enumerate() {
            owner[at] = i as u16;
            at += 1 + usize::from(e.group.unwrap().0);
        }
        std::hint::black_box(owner);
    }
}

/// The rules a reader relies on, on the entries of an accepted page.
fn check_entries(p: &IndexPage) {
    let es = p.entries();
    assert!((1..=256).contains(&es.len()));
    for (i, e) in es.iter().enumerate() {
        assert!(e.key.len() <= 1024 && e.seq <= MAX_SEQ, "entry {i}");
        match e.group {
            Some((run, front)) => {
                assert!(
                    p.level() == 0 && run <= 64 && (1..=64).contains(&front),
                    "entry {i}"
                );
            }
            None => assert!(p.level() > 0, "entry {i}: no group on level 0"),
        }
    }
    for (i, w) in es.windows(2).enumerate() {
        let same = w[0].key == w[1].key;
        assert!(
            w[0].key < w[1].key || same && w[0].seq > w[1].seq,
            "entries {i} and {} are out of order",
            i + 1
        );
        assert_eq!(w[1].same_key, same, "SAME_KEY of entry {}", i + 1);
    }
}

/// The first entry at or after `(key, snapshot)` in internal order.
fn scan(es: &[IndexEntry], key: &[u8], snapshot: u64) -> usize {
    es.iter()
        .position(|e| e.key[..] > *key || e.key == key && e.seq <= snapshot)
        .unwrap_or(es.len())
}

/// Lookups around at most `n` entries of the page, and the ends of the key space.
fn probes(es: &[IndexEntry], n: usize) -> Vec<(Vec<u8>, u64)> {
    let mut out = vec![(Vec::new(), MAX_SEQ), (vec![0xFF; 1100], 0)];
    for e in es.iter().step_by(es.len().div_ceil(n)).chain(es.last()) {
        out.push((e.key.clone(), e.seq));
        out.push((e.key.clone(), e.seq.saturating_sub(1)));
        out.push(([&e.key[..], &[0]].concat(), MAX_SEQ));
        if let Some((&last, rest)) = e.key.split_last() {
            out.push(([rest, &[last.wrapping_sub(1)]].concat(), MAX_SEQ));
        }
    }
    out
}

/// Where a descent from the page as the root goes.
#[derive(Debug, PartialEq)]
enum To {
    Past,
    /// Level 0: the key page, its run and front, its last key and seq.
    Group(u32, u8, u8, Vec<u8>, u64),
    /// Above: the index page it asks for next.
    Child(u32),
    Rejected,
}

fn descend_from(i: &Input, key: &[u8], snapshot: u64, k: &'static gluon_simd::Kernels) -> To {
    let ctx = IndexContext {
        index_levels: i.level + 1,
        ..i.ctx
    };
    let mut child = None;
    let mut fetch = |no: u32| -> Result<&PageBuf> {
        if no == i.page_no && child.is_none() {
            child = Some(None);
            return Ok(&i.page);
        }
        child = Some(Some(no));
        Err(Error::Busy(String::new()))
    };
    match descend(&ctx, &mut fetch, key, snapshot, k) {
        Ok(None) => To::Past,
        Ok(Some(g)) => To::Group(g.page, g.run, g.front, g.last_key, g.last_seq),
        Err(Error::Busy(_)) => To::Child(child.unwrap().unwrap()),
        Err(Error::Corruption(_) | Error::UnsupportedVersion { .. }) => To::Rejected,
        Err(e) => panic!("descend: not Corruption: {e:?}"),
    }
}

/// The open table whose whole index is the level 0 page `p`: an all-ones filter page, `p`
/// moved behind it, and a footer that fits. Its group region is not held.
fn table_of(i: &Input, p: &IndexPage) -> (Arc<dyn Fs>, u32) {
    let es = p.entries();
    let n = es.len() as u32;
    let group_pages = sum_children(es) as u32;
    let runs = u64::from(group_pages - n) * PAGE_SIZE as u64;
    let mut filter = [0u8; PAGE_SIZE];
    filter[..3].copy_from_slice(&[2, 1, 1]);
    (filter[4], filter[12]) = (1, 1);
    filter[0x20..0x40].fill(0xFF);
    seal(&mut filter, group_pages, PAGE_TYPE_FILTER);
    let mut index = i.page;
    seal(&mut index, group_pages + 1, PAGE_TYPE_INDEX);
    let largest = es[es.len() - 1].key.clone();
    let footer = Footer {
        key_pages: n,
        group_pages,
        large_first: group_pages,
        filter_first: group_pages,
        index_first: group_pages + 1,
        index_root: group_pages + 1,
        entries: u64::from(n),
        distinct_keys: 1,
        tombstones: 0,
        run_value_bytes: runs,
        raw_value_bytes: runs,
        smallest: Vec::new(),
        tcp_len: 0,
        largest,
        // A plain one-page table's: one filter page of one block, one index page.
        ..TABLES[1].footer.clone()
    };
    let tail = vec![filter, index, footer_page(&footer, group_pages + 2)];
    let file = MemFile {
        head: &[],
        tail_first: group_pages,
        tail,
    };
    (Arc::new(OneFile(Arc::new(file))), group_pages + 3)
}

/// The resident index and fence an open builds from `p`, against `p`'s entries.
fn check_fence(i: &Input, p: &IndexPage) {
    let es = p.entries();
    let (fs, pages) = table_of(i, p);
    for k in KERNELS.iter() {
        let t = Table2::open_with_kernels(&fs, Path::new("t"), pages, ID, k)
            .expect("a one-level index of an accepted page");
        let mut page = 0;
        for (o, e) in es.iter().enumerate() {
            let g = t.group(o as u32).unwrap();
            assert_eq!(
                (g.page, Some((g.run, g.front))),
                (page, e.group),
                "group {o}"
            );
            assert_eq!(t.group_last(o as u32), Some((&e.key[..], e.seq)));
            page += 1 + u32::from(g.run);
        }
        assert_eq!(t.group(es.len() as u32), None);
        for (key, snap) in probes(es, 24) {
            let ordinal = |g: Option<gluon_storage::table2::GroupLoc>| {
                g.map_or(es.len(), |g| g.ordinal as usize)
            };
            let want = scan(es, &key, snap);
            assert_eq!(
                ordinal(t.fence_get(&key, snap)),
                want,
                "fence_get {key:x?} {snap}"
            );
            let want = es.partition_point(|e| e.key < key);
            assert_eq!(ordinal(t.fence_seek(&key)), want, "fence_seek {key:x?}");
        }
    }
}

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| {
        let Some(i) = input_of(data) else {
            return;
        };
        let parse = |ctx: &IndexContext| match parse_index_page(&i.page, i.page_no, i.level, ctx) {
            Ok(p) => Some(p),
            Err(Error::Corruption(_) | Error::UnsupportedVersion { .. }) => None,
            Err(e) => panic!("not Corruption: {e:?}"),
        };
        // The page's own rules: every child is in bounds.
        let loose = IndexContext {
            group_pages: u32::MAX,
            index_first: 0,
            index_pages: u32::MAX,
            index_levels: 4,
            ..i.ctx
        };
        let page = parse(&loose);
        if cfg!(feature = "plant")
            && let Some(p) = &page
        {
            planted_children(p, &i.ctx);
        }
        // Under the input's context: exactly when the children are in bounds.
        let fits = page.as_ref().is_some_and(|p| {
            let lo = u64::from(p.aux());
            let hi = lo + sum_children(p.entries());
            if p.level() == 0 {
                hi <= u64::from(i.ctx.group_pages)
            } else {
                lo >= u64::from(i.ctx.index_first) && hi <= u64::from(i.page_no) + 1
            }
        });
        let parsed = parse(&i.ctx);
        let ok = fits && i.level < i.ctx.index_levels;
        assert_eq!(parsed.is_some(), ok, "the children's bounds: {:?}", i.ctx);
        assert!(!ok || parsed == page, "the context changed the entries");
        tally(ok);
        let first = (Vec::new(), MAX_SEQ);
        let probes = page.as_ref().map_or(vec![first], |p| probes(p.entries(), 2));
        for k in KERNELS.iter() {
            for (key, snap) in &probes {
                let want = match page.as_ref().filter(|_| fits) {
                    None => To::Rejected,
                    Some(p) => {
                        let at = scan(p.entries(), key, *snap);
                        let no = p.aux().wrapping_add(sum_children(&p.entries()[..at]) as u32);
                        match p.entries().get(at) {
                            None => To::Past,
                            Some(e) => match e.group {
                                Some((run, front)) => {
                                    To::Group(no, run, front, e.key.clone(), e.seq)
                                }
                                None => To::Child(no),
                            },
                        }
                    }
                };
                let got = descend_from(&i, key, *snap, k);
                assert_eq!(got, want, "{}: descend {key:x?} at {snap}", k.level());
            }
        }
        if let Some(p) = page {
            check_entries(&p);
            // `CONT_PREV` and `CONT_NEXT` (bits 2 and 3) name pages this table does not have.
            if p.level() == 0 && p.aux() == 0 && p.flags() & 0b1100 == 0 {
                check_fence(&i, &p);
            }
        }
    }
);
