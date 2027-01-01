//! Flipped bits and checksum-valid forgeries of a store's metadata pages
//! (index, filter, footer), written into a fork of a fixture's `SimFs`.
//!
//! A forgery puts what a page holds under the number of another page of its kind
//! and seals it anew: the checksum, the number and all rules within the page hold,
//! but its keys, or its filter blocks, are not those that belong there.

#![allow(dead_code)]

use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::table_base::pages::{PAGE_SIZE, PageBuf};

use crate::meta_util::*;

/// The level of an index page: 0 names frames.
const H_ILEVEL: usize = 0x09;
/// Where the blocks of a filter page start.
const G_SLOTS_AT: usize = 0x20;
/// The trailer of a page: its number and its checksum.
const T_PAGE_NO: usize = 0xFF0;
const T_CHECKSUM: usize = 0xFF8;

/// A table file's bytes.
pub fn read_file(fs: &dyn Fs, t: &TableInfo) -> Vec<u8> {
    let f = fs.open(&t.path).unwrap();
    let mut b = vec![0u8; f.len() as usize];
    f.read_exact_at(0, &mut b).unwrap();
    b
}

/// Replaces a table file's bytes (same length).
pub fn write_file(fs: &SimFs, t: &TableInfo, bytes: &[u8]) {
    fs.remove(&t.path).unwrap();
    let mut w = fs.create(&t.path).unwrap();
    w.append(bytes).unwrap();
    w.sync().unwrap();
}

pub fn page_of(bytes: &[u8], no: u32) -> PageBuf {
    let at = no as usize * PAGE_SIZE;
    bytes[at..at + PAGE_SIZE].try_into().unwrap()
}

pub fn put_page(bytes: &mut [u8], no: u32, p: &PageBuf) {
    let at = no as usize * PAGE_SIZE;
    bytes[at..at + PAGE_SIZE].copy_from_slice(p);
}

/// Seals `p` as page `no` of `t`.
fn reseal(t: &TableInfo, no: u32, p: &mut PageBuf) {
    p[T_PAGE_NO..T_PAGE_NO + 4].copy_from_slice(&no.to_le_bytes());
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[..T_CHECKSUM], t.identity.seed());
    p[T_CHECKSUM..].copy_from_slice(&sum.to_le_bytes());
}

/// What pages `a` and `b` hold, exchanged.
fn exchange(t: &TableInfo, bytes: &mut [u8], a: u32, b: u32) -> Vec<u32> {
    let (mut pa, mut pb) = (page_of(bytes, a), page_of(bytes, b));
    reseal(t, a, &mut pa);
    assert!(
        pa == page_of(bytes, a),
        "fixture: page {a} sealed anew differs"
    );
    reseal(t, b, &mut pa);
    reseal(t, a, &mut pb);
    put_page(bytes, a, &pb);
    put_page(bytes, b, &pa);
    vec![a, b]
}

/// A forged or flipped table: the fixture's table `table` with `patches`.
pub struct Case {
    pub name: String,
    pub store: &'static Store,
    pub table: TableInfo,
    /// The pages changed, and their new bytes.
    pub patches: Vec<(u32, PageBuf)>,
    /// A key whose get must reach a bad page (`None`: no get does).
    pub victim: Option<Vec<u8>>,
    /// A scan from this key, of at most `scan.1` entries, must reach a bad
    /// page.
    pub scan: Option<(Vec<u8>, usize)>,
    /// A bad page is sound but for its place, so the cache may keep it: every read
    /// through it fails all the same.
    pub sound: bool,
}

impl Case {
    pub fn bad(&self) -> Vec<u32> {
        self.patches.iter().map(|p| p.0).collect()
    }

    /// A fork of the fixture with the table file rewritten.
    pub fn forked(&self) -> SimFs {
        let sim = self.store.fork();
        let mut bytes = read_file(&sim, &self.table);
        for (no, p) in &self.patches {
            put_page(&mut bytes, *no, p);
        }
        write_file(&sim, &self.table, &bytes);
        sim
    }
}

/// A case: `edit` changes the file bytes of `store`'s table `t` (a copy)
/// and returns the pages it changed.
pub fn case(
    name: &str,
    store: &'static Store,
    t: &TableInfo,
    victim: Option<Vec<u8>>,
    scan: Option<(Vec<u8>, usize)>,
    edit: impl FnOnce(&mut Vec<u8>) -> Vec<u32>,
) -> Case {
    let orig = read_file(&store.sim, t);
    let mut bytes = orig.clone();
    let bad = edit(&mut bytes);
    assert!(bytes != orig, "{name}: test bug: the edit changed nothing");
    assert_eq!(bytes.len(), orig.len(), "{name}: test bug: length");
    let patches: Vec<(u32, PageBuf)> = bad.iter().map(|&no| (no, page_of(&bytes, no))).collect();
    for no in 0..t.pages {
        assert!(
            bad.contains(&no) || page_of(&bytes, no) == page_of(&orig, no),
            "{name}: test bug: page {no} changed but is not listed"
        );
    }
    Case {
        name: name.to_string(),
        store,
        table: t.clone(),
        patches,
        victim,
        scan,
        sound: false,
    }
}

/// The table the small fixture's forgeries go to, and a table for the good
/// get: the second and the first.
pub fn target(s: &'static Store) -> (&'static TableInfo, &'static TableInfo) {
    (&s.tables[1], &s.tables[0])
}

/// The pages of level `level` of the index of `t`, in key order.
fn level(t: &TableInfo, bytes: &[u8], level: u8) -> Vec<u32> {
    let pages = t.index_first..t.index_first + t.index_pages;
    pages
        .filter(|&p| page_of(bytes, p)[H_ILEVEL] == level)
        .collect()
}

/// A key of `t` whose `get` reads page `page` of it.
fn key_through(s: &'static Store, t: &TableInfo, page: u32) -> Vec<u8> {
    let (db, fs) = s.open(Share::Bytes(PAGED_LIMIT), Cache::Off);
    let (lo, hi) = s.range_of(t);
    let at = u64::from(page) * PS;
    for i in (lo..hi).filter(|&i| !s.deleted(i)) {
        let m = fs.mark();
        get_ok(s, &db, i, "find a key");
        let reads = fs.since(m);
        if reads
            .iter()
            .any(|r| r.table == t.number && r.offset == at && r.len == PS)
        {
            return s.key(i);
        }
    }
    panic!("no get reads page {page} of table {}", t.number);
}

// ---------------------------------------------------------------------------
// The cases

/// One flipped bit in each kind of metadata page.
pub fn flips() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let (lo, hi) = s.range_of(t);
    let mid = s.key((lo + hi) / 2);
    let whole = Some((t.smallest.clone(), usize::MAX));
    let flip = |b: &mut Vec<u8>, page: u32, at: usize| {
        b[page as usize * PAGE_SIZE + at] ^= 0x10;
        vec![page]
    };
    let mut v = Vec::new();
    for (name, page, at) in [
        ("flip: footer", t.pages - 1, 0x34),
        ("flip: root", t.index_root, 0x100),
    ] {
        let edit = |b: &mut Vec<u8>| flip(b, page, at);
        v.push(case(name, s, t, Some(mid.clone()), whole.clone(), edit));
    }
    let leaves = level(t, &bytes, 0);
    let p = leaves[leaves.len() / 2];
    let k = key_through(s, t, p);
    let edit = |b: &mut Vec<u8>| flip(b, p, 0x200);
    v.push(case(
        "flip: level 0 page",
        s,
        t,
        Some(k.clone()),
        Some((k, 1)),
        edit,
    ));
    let p = t.filter_first;
    let edit = |b: &mut Vec<u8>| flip(b, p, G_SLOTS_AT + 5);
    v.push(case(
        "flip: filter page 0",
        s,
        t,
        Some(filter_key(s, t, 0)),
        None,
        edit,
    ));
    let (l, t, p, _) = inner();
    let k = key_through(l, t, p);
    let edit = |b: &mut Vec<u8>| flip(b, p, 0x180);
    v.push(case(
        "flip: level 1 page",
        l,
        t,
        Some(k.clone()),
        Some((k, 1)),
        edit,
    ));
    v
}

/// A present key of `t` whose filter block is in filter page `page`.
fn filter_key(s: &Store, t: &TableInfo, page: u32) -> Vec<u8> {
    let (lo, hi) = s.range_of(t);
    let mut keys = (lo..hi).map(|i| s.key(i));
    keys.find(|k| t.filter_page_of(k) == page).unwrap()
}

/// Two neighbour pages of level 1 below the root, of long keys.
fn inner() -> (&'static Store, &'static TableInfo, u32, u32) {
    let l = long();
    let t = &l.tables[l.tables.len() / 2];
    let pages = level(t, &read_file(&l.sim, t), 1);
    assert!(
        pages.len() >= 2 && t.index_levels >= 3,
        "fixture: {pages:?}"
    );
    (l, t, pages[0], pages[1])
}

/// Neighbour pages of an index exchanged: neither ends with the key that the page
/// above names, and the first keys of one lie before its bound.
pub fn exchanged_index_pages() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let leaves = level(t, &read_file(&s.sim, t), 0);
    let j = leaves.len() / 2;
    let (l, lt, a, b) = inner();
    let below = level(lt, &read_file(&l.sim, lt), 0);
    let mut v = Vec::new();
    for (name, s, t, a, b) in [
        ("level 0 pages exchanged", s, t, leaves[j], leaves[j + 1]),
        (
            "level 0 pages of three levels exchanged",
            l,
            lt,
            below[1],
            below[2],
        ),
        ("level 1 pages exchanged", l, lt, a, b),
    ] {
        for (which, p) in [("the first", a), ("the second", b)] {
            let k = key_through(s, t, p);
            let edit = |x: &mut Vec<u8>| exchange(t, x, a, b);
            let name = format!("{name}, through {which}");
            let mut c = case(&name, s, t, Some(k.clone()), Some((k, 1)), edit);
            c.sound = true;
            v.push(c);
        }
    }
    v
}

/// Two pages of a filter exchanged.
pub fn exchanged_filter_pages() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    assert!(t.filter_ppp >= 2, "fixture: {} filter pages", t.filter_ppp);
    let first = t.filter_first;
    let edit = |b: &mut Vec<u8>| exchange(t, b, first, first + 1);
    let of = |p| Some(filter_key(s, t, p));
    vec![
        case("filter pages exchanged, page 0", s, t, of(0), None, edit),
        case("filter pages exchanged, page 1", s, t, of(1), None, edit),
    ]
}

/// A walk in reverse over a table that has the bad pages of `c` gives pairs of the
/// store, in order, until it fails. If only inner index pages are bad it may also give
/// them all: it goes from frame to frame, and need not pass an inner page.
pub fn check_reverse(c: &Case) {
    let ctx = format!("{} (in reverse)", c.name);
    let inner = c.patches.iter().all(|(_, p)| p[H_ILEVEL] > 0);
    let s = c.store;
    for cache in CACHES {
        let fs = LogFs::over(Arc::new(s.fork()));
        let db = open(fs.arc(), options(Some(PAGED_LIMIT), cache));
        for (no, p) in &c.patches {
            fs.patch(c.table.number, *no, p);
        }
        // The second walk meets what the first one cached.
        for walk in 0..2 {
            let ctx = format!("{ctx}, cache {cache:?}, walk {walk}");
            let mut it = db.iter(gluon_storage::IterOptions::default()).unwrap();
            let mut left = (0..s.n).rev().filter(|&i| !s.deleted(i));
            let mut r = it.seek_to_last();
            while r.is_ok() && it.valid() {
                let i = left.next().unwrap_or_else(|| panic!("{ctx}: too many"));
                assert_eq!(it.key(), Some(&s.key(i)[..]), "{ctx}");
                assert!(it.value() == Some(&s.value(i)[..]), "{ctx}: value of {i}");
                r = it.prev();
            }
            let next = left.next();
            assert!(
                is_corruption(&r) || (inner && r.is_ok() && next.is_none()),
                "{ctx}: ended with {r:?} before {next:?}"
            );
        }
    }
}

/// The share a case's paged checks run at: 1 byte, below one shell, so
/// every table of the fixture is a shell, and each load of a shell evicts
/// the one loaded before it (every get reloads its table's tail).
pub const PAGED_LIMIT: u64 = 1;

/// The checks of a case through a shell. The store opens on the good files;
/// then the bad pages replace the good ones on every read (`LogFs::patch`): a
/// page that went bad on disk. The victim's `get` is `Corruption` and reads
/// no region (the shell path); the bad page is not cached (a repeat `get`,
/// after a good get on another table, fails again and reads a bad page from
/// the file again); the scan, if any, is `Corruption` and reads no region
/// either. Never a panic (the caller names the case).
pub fn check_paged(c: &Case) {
    let ctx = format!("{} (paged, limit {PAGED_LIMIT} B)", c.name);
    let fs = LogFs::over(Arc::new(c.store.fork()));
    let db = open(fs.arc(), options(Some(PAGED_LIMIT), Cache::Warm));
    for (no, p) in &c.patches {
        fs.patch(c.table.number, *no, p);
    }
    let bad = c.bad();
    let s = c.store;
    let other = s
        .tables
        .iter()
        .find(|t| t.number != c.table.number)
        .unwrap();
    let (lo, hi) = s.range_of(other);
    let good = (lo + hi) / 2;
    let t = std::slice::from_ref(&c.table);
    let touches_bad = |reads: &[Read]| {
        reads.iter().any(|r| {
            r.table == c.table.number
                && bad.iter().any(|&p| {
                    let at = u64::from(p) * PS;
                    r.offset <= at && at < r.offset + r.len
                })
        })
    };
    if let Some(k) = &c.victim {
        let m = fs.mark();
        let r = db.get(k);
        let reads = fs.since(m);
        assert!(
            is_corruption(&r),
            "{ctx}: get {}: {r:?}, want Corruption",
            show(k)
        );
        let cl = classify(t, &reads);
        assert!(
            cl.regions == 0,
            "{ctx}: get {}: {} region reads ({} B): the table was not read as a shell",
            show(k),
            cl.regions,
            cl.region_bytes
        );
        get_ok(
            s,
            &db,
            good,
            &format!("{ctx}: the good get on table {}", other.number),
        );
        let m = fs.mark();
        let r = db.get(k);
        let reads = fs.since(m);
        assert!(
            is_corruption(&r),
            "{ctx}: repeat get {}: {r:?}, want Corruption",
            show(k)
        );
        assert!(
            c.sound || touches_bad(&reads),
            "{ctx}: repeat get {}: no bad page {bad:?} read again from the file: one was cached",
            show(k)
        );
    }
    if let Some((start, limit)) = &c.scan {
        let m = fs.mark();
        let r = db.scan(start, None, *limit);
        let reads = fs.since(m);
        assert!(
            is_corruption(&r),
            "{ctx}: scan from {}: {:?}, want Corruption",
            show(start),
            r.as_ref().map(Vec::len)
        );
        let cl = classify(t, &reads);
        assert!(
            cl.regions == 0,
            "{ctx}: scan from {}: {} region reads: a scan read the region",
            show(start),
            cl.regions
        );
    }
    drop(db);
}

/// The same case on a Full table (an unlimited share, the bad file on disk):
/// `Db::open` (which loads every table) or the get (or scan) is `Corruption`:
/// a Full load verifies the whole region.
pub fn check_full(c: &Case) {
    let ctx = format!("{} (Full)", c.name);
    let fs = LogFs::over(Arc::new(c.forked()));
    let db = match gluon_storage::Db::open(
        fs.arc(),
        std::path::Path::new(DIR),
        options(None, Cache::Warm),
    ) {
        Err(gluon_storage::Error::Corruption(_)) => return,
        Err(e) => panic!("{ctx}: open: {e}, want Corruption or Ok"),
        Ok(db) => db,
    };
    if let Some(k) = &c.victim {
        let r = db.get(k);
        assert!(
            is_corruption(&r),
            "{ctx}: get {}: {r:?}, want Corruption",
            show(k)
        );
    }
    if let Some((start, limit)) = &c.scan {
        let r = db.scan(start, None, *limit);
        assert!(
            is_corruption(&r),
            "{ctx}: scan: {:?}, want Corruption",
            r.as_ref().map(Vec::len)
        );
    }
}

/// Runs `f` on each case, naming the case on a panic.
pub fn judge(cases: Vec<Case>, f: fn(&Case)) {
    for c in &cases {
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(c))) {
            panic!("case {}: {}", c.name, panic_text(&*p));
        }
    }
}
