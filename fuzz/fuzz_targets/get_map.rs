//! The get map (FORMAT.md §5.10): resealed hostile map pages through
//! `decode_ilv_map`, then the records of an accepted map, and the gets of a
//! table with that map in place of its own.
//!
//! Input: `[flags, table, key_pages (u32), first_page (u32)]`, then the pages, each `[length
//! (u16), bytes..]` from the page's start (missing bytes are zero). The reseal always rewrites
//! each trailer. With [`RECORDS`] the bytes are records and the header is written for them; with
//! [`OWN`] `key_pages` and `first_page` are the table's, not the input's.
//!
//! Checks: no panic and nothing AddressSanitizer reports; every rejection is `Corruption`; the
//! verdict and the offsets are those of a naive walk; at every level a table
//! that opens with the map still finds every probed key and value: the map
//! only sizes reads.
#![no_main]

use std::path::Path;
use std::sync::{Arc, LazyLock};

use gluon_fuzz::table::{Built, KERNELS, MemFile, OneFile, TABLES, footer_page};
use gluon_fuzz::{ID, Tally, le32, seal, tally, write_seeds};
use gluon_storage::Error;
use gluon_storage::fs::Fs;
use gluon_storage::key::key_hash;
use gluon_storage::page::index::PAGE_TYPE_INDEX;
use gluon_storage::page::{PAGE_SIZE, PageBuf};
use gluon_storage::table2::{
    Footer, ILV_MAP_USED_MAX, IlvRecord, PAGE_TYPE_ILV_MAP, PageCache, Table2, decode_ilv_map,
};
use libfuzzer_sys::fuzz_target;

const RECORDS: u8 = 1 << 0;
const OWN: u8 = 1 << 1;

/// The interleaved tables.
static ILV: LazyLock<Vec<&'static Built>> = LazyLock::new(|| {
    TABLES
        .iter()
        .filter(|t| t.footer.ilv_map_pages > 0)
        .collect()
});

fn map_first(f: &Footer) -> u32 {
    f.index_first - f.ilv_map_pages
}

struct Input {
    table: &'static Built,
    key_pages: u32,
    first: u32,
    pages: Vec<PageBuf>,
}

fn input_of(data: &[u8]) -> Option<Input> {
    let (&[flags, table, k0, k1, k2, k3, f @ ..], mut rest) = data.split_first_chunk::<10>()?;
    let table = ILV[usize::from(table) % ILV.len()];
    let (key_pages, first) = if flags & OWN != 0 {
        (table.footer.key_pages, map_first(&table.footer))
    } else {
        (u32::from_le_bytes([k0, k1, k2, k3]), u32::from_le_bytes(f))
    };
    let mut pages = Vec::new();
    while let Some((&len, body)) = rest.split_first_chunk() {
        let len = usize::from(u16::from_le_bytes(len)).min(body.len());
        let (body, next) = body.split_at(len);
        rest = next;
        let mut b = [0u8; PAGE_SIZE];
        if flags & RECORDS != 0 {
            let n = len.min(ILV_MAP_USED_MAX);
            b[..4].copy_from_slice(&(n as u32).to_le_bytes());
            b[8..8 + n].copy_from_slice(&body[..n]);
        } else {
            let n = len.min(0xFE8);
            b[..n].copy_from_slice(&body[..n]);
        }
        seal(
            &mut b,
            first.wrapping_add(pages.len() as u32),
            PAGE_TYPE_ILV_MAP,
        );
        pages.push(b);
        // A page takes at least 2 input bytes: bound the work, not the shapes.
        if pages.len() == 8 {
            break;
        }
    }
    Some(Input {
        table,
        key_pages,
        first,
        pages,
    })
}

fn seeds() -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    for (i, t) in ILV.iter().enumerate() {
        let f = &t.footer;
        assert_eq!(f.ilv_map_pages, 1, "a map that does not fit an input");
        let page = &t.pages[map_first(f) as usize];
        let records = &page[8..8 + le32(page, 0).unwrap()];
        let ends: Vec<usize> = records_of(records).unwrap().iter().map(|r| r.1).collect();
        // The map as built; as records; its records over two pages, cut in the middle.
        let cut = ends[ends.len() / 2];
        let whole = [&page[..8], records].concat();
        let mut add = |flags: u8, pages: &[&[u8]]| {
            let mut s = vec![flags, i as u8];
            s.extend_from_slice(&f.key_pages.to_le_bytes());
            s.extend_from_slice(&map_first(f).to_le_bytes());
            for p in pages {
                s.extend_from_slice(&(p.len() as u16).to_le_bytes());
                s.extend_from_slice(p);
            }
            let input = input_of(&s).unwrap();
            let n = decode_ilv_map(&input.pages, input.first, &ID, input.key_pages).unwrap();
            assert_eq!(n.len(), f.key_pages as usize);
            assert!(
                reads(&input, &s),
                "a table that does not open with its own records"
            );
            out.push(s);
        };
        add(0, &[&whole]);
        add(RECORDS | OWN, &[records]);
        if cut < records.len() {
            add(RECORDS | OWN, &[&records[..cut], &records[cut..]]);
        }
    }
    out
}

/// The `[start, end)` of each record of `b`; `None` when the last is cut short.
fn records_of(b: &[u8]) -> Option<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    let mut at = 0;
    while at < b.len() {
        let n = usize::from(b[at]);
        let end = at + if n == 0 || n == 255 { 1 } else { 2 + 2 * n };
        if end > b.len() {
            return None;
        }
        out.push((at, end));
        at = end;
    }
    Some(out)
}

/// The page and record rules by the text of FORMAT.md §5.10: the records'
/// offsets, or `None`.
fn naive(i: &Input) -> Option<Vec<u32>> {
    let mut out = Vec::new();
    for (p, b) in i.pages.iter().enumerate() {
        i.first.checked_add(p as u32)?;
        let used = le32(b, 0)?;
        if !(1..=ILV_MAP_USED_MAX).contains(&used)
            || le32(b, 4)? != 0
            || b[8 + used..0xFE8].iter().any(|&x| x != 0)
        {
            return None;
        }
        for (start, _) in records_of(&b[8..8 + used])? {
            out.push((p * PAGE_SIZE + 8 + start) as u32);
        }
    }
    (out.len() == i.key_pages as usize).then_some(out)
}

/// Feature `plant`: a walk that trusts a record's `n`, on pages whose header is good: the bug of
/// a parser that does not check that records are whole.
fn planted_walk(pages: &[PageBuf]) {
    for b in pages {
        let used = le32(b, 0).unwrap();
        if (1..=ILV_MAP_USED_MAX).contains(&used) && le32(b, 4) == Some(0) {
            let data = &b[8..8 + used];
            let mut at = 0;
            while at < used {
                let n = usize::from(data[at]);
                let len = if n == 0 || n == 255 { 1 } else { 2 + 2 * n };
                std::hint::black_box(&data[at..at + len]);
                at += len;
            }
        }
    }
}

/// The input's table with the input's map: the index moved behind it, and a footer that fits.
fn table_of(i: &Input) -> (Arc<dyn Fs>, u32) {
    let old = &i.table.footer;
    let map = i.pages.len() as u32;
    let moved = |no: u32| no - old.ilv_map_pages + map;
    let mut tail = i.pages.clone();
    for (p, b) in tail.iter_mut().enumerate() {
        seal(b, map_first(old) + p as u32, PAGE_TYPE_ILV_MAP);
    }
    for no in old.index_first..=old.index_root {
        let mut b = i.table.pages[no as usize];
        if b[0x09] > 0 {
            let aux = moved(le32(&b, 0x28).unwrap() as u32);
            b[0x28..0x2C].copy_from_slice(&aux.to_le_bytes());
        }
        seal(&mut b, moved(no), PAGE_TYPE_INDEX);
        tail.push(b);
    }
    let footer = Footer {
        ilv_map_pages: map,
        index_first: moved(old.index_first),
        index_root: moved(old.index_root),
        ..old.clone()
    };
    tail.push(footer_page(&footer, moved(old.index_root) + 1));
    let file = MemFile {
        head: &i.table.pages[..map_first(old) as usize],
        tail_first: map_first(old),
        tail,
    };
    (Arc::new(OneFile(Arc::new(file))), moved(old.index_root) + 2)
}

/// Opens the input's table with the input's map at every level; when it opens, reads some keys
/// (chosen by `data`) through empty caches, so each get sizes its read by the map.
fn reads(i: &Input, data: &[u8]) -> bool {
    let (fs, pages) = table_of(i);
    let es = &i.table.entries;
    let pick = key_hash(data) as usize;
    let mut opened = None;
    for k in KERNELS.iter() {
        let t = match Table2::open_with_kernels(&fs, Path::new("t"), pages, ID, k) {
            Ok(t) => t,
            Err(Error::Corruption(_)) => {
                assert_ne!(opened, Some(true), "{}: the verdicts differ", k.level());
                opened = Some(false);
                continue;
            }
            Err(e) => panic!("open: not Corruption: {e:?}"),
        };
        assert_ne!(opened, Some(false), "{}: the verdicts differ", k.level());
        opened = Some(true);
        let mut out = Vec::new();
        for j in 0..4 {
            let e = &es[(pick % es.len() + j * (es.len() / 4 + 1)) % es.len()];
            let mut cache = PageCache::new();
            for gap in [0, 8] {
                let found = t
                    .get_value_gap(&e.key, e.seq, &mut cache, &mut out, gap)
                    .unwrap()
                    .expect("a key the table holds");
                assert!(
                    found.seq == e.seq && out == e.value,
                    "a wrong value: {found:?}"
                );
                cache.clear();
                let hash = key_hash(&e.key);
                assert!(t.may_contain(hash));
                let mut absent = e.key.clone();
                absent.truncate(1000);
                absent.push(b'!');
                let r = t
                    .get_value_gap(&absent, e.seq, &mut cache, &mut out, gap)
                    .unwrap();
                assert!(r.is_none(), "a key the table does not hold");
                cache.clear();
            }
        }
    }
    opened.unwrap()
}

static OPENED: Tally = Tally::new("opened as a table");

fuzz_target!(
    init: write_seeds(&seeds()),
    |data: &[u8]| {
        let Some(i) = input_of(data) else {
            return;
        };
        if cfg!(feature = "plant") {
            planted_walk(&i.pages);
        }
        let got = match decode_ilv_map(&i.pages, i.first, &ID, i.key_pages) {
            Ok(o) => Some(o),
            Err(Error::Corruption(_)) => None,
            Err(e) => panic!("not Corruption: {e:?}"),
        };
        assert_eq!(got, naive(&i), "the verdict or the offsets");
        tally(got.is_some());
        let mut opened = false;
        if let Some(offsets) = got {
            for (r, &off) in offsets.iter().enumerate() {
                let (page, at) = (off as usize / PAGE_SIZE, off as usize % PAGE_SIZE);
                let rec = &i.pages[page][at..0xFE8];
                let (record, len) = IlvRecord::decode(rec).unwrap();
                let mut back = Vec::new();
                record.encode_into(&mut back).unwrap();
                assert_eq!(back, rec[..len], "record {r}");
            }
            opened = i.key_pages == i.table.footer.key_pages && reads(&i, data);
        }
        OPENED.count(opened);
    }
);
