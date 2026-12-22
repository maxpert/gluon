//! Flipped bits and checksum-valid forgeries of a store's metadata pages
//! (index, filter, footer), written into a fork of a fixture's `SimFs`.
//! Included with `#[path]` by the files that also declare `mod g1_util; mod
//! g2_util; mod g3a_util;` (the reference index page encoder,
//! `g3a_util::reference::encode_index_page`).
//!
//! Every index forgery is made from the page as the engine wrote it,
//! parsed with `page::index::parse_index_page`, changed, and re-encoded by
//! the reference; a control asserts the reference re-encodes the unchanged
//! page to the same bytes. Raw forgeries change header bytes and reseal
//! the page under the table's object seed.

#![allow(dead_code)]

use std::sync::{Arc, OnceLock};

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::page::ValueKind;
use gluon_storage::page::index::{IndexContext, IndexPage, parse_index_page};
use gluon_storage::table2::{PAGE_SIZE, PageBuf};
use gluon_storage::{Db, WriteBatch};

use crate::g1_util::OEntry;
use crate::g3a_util::reference::{RefIndexPage, encode_index_page};
use crate::meta_util::*;

pub const H_FLAGS: usize = 0x02;
pub const H_ILEVEL: usize = 0x09;
pub const H_AUX: usize = 0x28;
pub const CONT_PREV: u16 = 1 << 2;
pub const CONT_NEXT: u16 = 1 << 3;

/// `GF2` header offsets.
pub const G_PLANES: usize = 0x02;
pub const G_PLANE: usize = 0x03;
pub const G_N_BLOCKS: usize = 0x04;
pub const G_FIRST_BLOCK: usize = 0x08;
pub const G_SLOTS: usize = 0x0C;
pub const G_SLOTS_AT: usize = 0x20;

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

pub fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// Reseals `p` under `t`'s object seed (XXH3-64 of bytes `[0, 0xFF8)`).
pub fn reseal(t: &TableInfo, p: &mut PageBuf) {
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[..0xFF8], t.identity.seed());
    p[0xFF8..].copy_from_slice(&sum.to_le_bytes());
}

pub fn index_ctx(t: &TableInfo) -> IndexContext {
    IndexContext {
        object_id: t.identity.object_id,
        seed: t.identity.seed(),
        group_pages: t.group_pages,
        index_first: t.index_first,
        index_pages: t.index_pages,
        index_levels: t.index_levels,
    }
}

/// A table's index pages, by level (level 0 first), each in page order.
pub fn levels(t: &TableInfo, bytes: &[u8]) -> Vec<Vec<(u32, IndexPage)>> {
    let ctx = index_ctx(t);
    let mut out: Vec<Vec<(u32, IndexPage)>> = vec![Vec::new(); t.index_levels as usize];
    for no in t.index_first..t.index_first + t.index_pages {
        let p = page_of(bytes, no);
        let level = p[H_ILEVEL];
        let ip = parse_index_page(&p, no, level, &ctx)
            .unwrap_or_else(|e| panic!("table {}: index page {no}: {e}", t.number));
        out[level as usize].push((no, ip));
    }
    out
}

/// `p` as the reference describes it.
pub fn to_ref(p: &IndexPage) -> RefIndexPage {
    let mut entries: Vec<OEntry> = p
        .entries()
        .iter()
        .map(|e| OEntry {
            key: e.key.clone(),
            seq: e.seq,
            vk: ValueKind::Inline,
            same_key: e.same_key,
            value: e.group.map_or_else(Vec::new, |(r, f)| vec![r, f]),
            large_ref: None,
        })
        .collect();
    entries[0].same_key = p.flags() & CONT_PREV != 0;
    RefIndexPage {
        page_no: p.page_no(),
        level: p.level(),
        aux: p.aux(),
        entries,
        cont_next: p.flags() & CONT_NEXT != 0,
    }
}

/// Re-encodes `r` for table `t`.
pub fn encode(t: &TableInfo, r: &RefIndexPage) -> PageBuf {
    encode_index_page(r, &t.identity)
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
    }
}

/// Edits index page `no` of `bytes` through the reference: parse, assert
/// the reference re-encodes it unchanged, apply `f`, encode.
pub fn edit_index(t: &TableInfo, bytes: &mut [u8], no: u32, f: impl FnOnce(&mut RefIndexPage)) {
    let p = page_of(bytes, no);
    let ip = parse_index_page(&p, no, p[H_ILEVEL], &index_ctx(t)).unwrap();
    let mut r = to_ref(&ip);
    assert!(
        encode(t, &r) == p,
        "table {} page {no}: test bug: the reference does not re-encode the engine's index page",
        t.number
    );
    f(&mut r);
    put_page(bytes, no, &encode(t, &r));
}

/// As [`edit_index`], for a forgery only a path check may catch (a separator,
/// a lower bound or the order across pages): the forged page must still pass
/// the page parser on its own, or the case would test the parser instead.
pub fn edit_path(t: &TableInfo, bytes: &mut [u8], no: u32, f: impl FnOnce(&mut RefIndexPage)) {
    edit_index(t, bytes, no, f);
    let p = page_of(bytes, no);
    if let Err(e) = parse_index_page(&p, no, p[H_ILEVEL], &index_ctx(t)) {
        panic!(
            "table {} page {no}: test bug: the forgery fails the page parser ({e}), so it \
             does not reach the path check",
            t.number
        );
    }
}

/// Edits page `no`'s raw bytes, then reseals it.
pub fn edit_raw(t: &TableInfo, bytes: &mut [u8], no: u32, f: impl FnOnce(&mut PageBuf)) {
    let mut p = page_of(bytes, no);
    f(&mut p);
    reseal(t, &mut p);
    put_page(bytes, no, &p);
}

/// `k` less one in its last byte (a key just before `k`).
pub fn just_before(k: &[u8]) -> Vec<u8> {
    let mut k = k.to_vec();
    let last = k.last_mut().unwrap();
    assert!(*last > 0, "test bug: key ends in 0");
    *last -= 1;
    k
}

/// The table the small fixture's forgeries go to, and a table for the good
/// get: the second and the first.
pub fn target(s: &'static Store) -> (&'static TableInfo, &'static TableInfo) {
    (&s.tables[1], &s.tables[0])
}

/// A level 0 page of `t` (not the first) whose first three entries have
/// distinct keys; its index among level 0's pages.
pub fn plain_level0(lv: &[Vec<(u32, IndexPage)>]) -> usize {
    (1..lv[0].len())
        .find(|&j| {
            let e = lv[0][j].1.entries();
            e.len() >= 4 && e[0].key != e[1].key && e[1].key != e[2].key
        })
        .expect("test bug: no plain level 0 page")
}

// ---------------------------------------------------------------------------
// The chain fixture: one key with versions across level 0 pages

/// A store whose hot key `h` has thousands of versions (snapshots held
/// through `compact_all`): its key pages form a `CONT_NEXT` chain across
/// several index level 0 pages.
pub fn chain() -> &'static Store {
    static S: OnceLock<Store> = OnceLock::new();
    S.get_or_init(|| {
        let sim = SimFs::new();
        // Old versions inline (O = C), so each version takes key page room
        // and the chain spans hundreds of key pages.
        let mut o = options(None, Cache::Warm);
        o.old_version_inline_max = o.inline_value_max;
        let db = open(Arc::new(sim.clone()), o);
        let n = 2_000;
        let mut b = WriteBatch::new();
        for j in 0..n {
            let k = key(j);
            b.put(&k, &value(&k, 1, 100));
        }
        db.write(&b, false).unwrap();
        let mut snaps = Vec::new();
        let h = hot_key();
        for v in 0..12_000u64 {
            db.put(&h, &value(&h, v, 200)).unwrap();
            snaps.push(db.snapshot());
        }
        db.compact_all().unwrap();
        drop(snaps);
        db.close().unwrap();
        let ts = tables(&sim);
        let mut m = Store::from_parts("chain", sim, n, ts);
        m.m_full = {
            let db: Db = open(Arc::new(m.fork()), options(None, Cache::Warm));
            db.check_table_cache().unwrap();
            m_of(&db, Cache::Warm, "chain")
        };
        m
    })
}

/// The chain fixture's hot key: between present keys 999 and 1000.
pub fn hot_key() -> Vec<u8> {
    absent_key(1000)
}

/// The chain table and the level 0 page `j` whose last entry continues
/// (`CONT_NEXT`) into page `j + 1`.
pub fn chain_link(s: &Store) -> (&TableInfo, Vec<Vec<(u32, IndexPage)>>, usize) {
    let h = hot_key();
    let t = s.tables.iter().find(|t| t.covers(&h)).unwrap();
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    let j = (0..lv[0].len() - 1)
        .find(|&j| {
            lv[0][j].1.flags() & CONT_NEXT != 0 && lv[0][j].1.entries().last().unwrap().key == h
        })
        .expect("chain: fixture: the hot key's chain crosses no level 0 page");
    (t, lv, j)
}

// ---------------------------------------------------------------------------
// Judging a case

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
            touches_bad(&reads),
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

/// The key of entry `i` of level 0 page `j`.
fn l0_key(lv: &[Vec<(u32, IndexPage)>], j: usize, i: usize) -> Vec<u8> {
    lv[0][j].1.entries()[i].key.clone()
}

// ---------------------------------------------------------------------------
// The cases

/// One flipped bit (no reseal) in the footer, the root, a level 0 page and
/// a filter page of the small fixture, and in a level 1 page of the long
/// fixture.
pub fn flips() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    let (lo, hi) = s.range_of(t);
    let mid = s.key((lo + hi) / 2);
    let whole = Some((t.smallest.clone(), usize::MAX));
    let mut v = Vec::new();
    let footer = t.pages - 1;
    v.push(case(
        "flip: footer",
        s,
        t,
        Some(mid.clone()),
        whole.clone(),
        |b| {
            b[footer as usize * PAGE_SIZE + 0x34] ^= 1;
            vec![footer]
        },
    ));
    let root = t.index_root;
    v.push(case(
        "flip: root",
        s,
        t,
        Some(mid.clone()),
        whole.clone(),
        |b| {
            b[root as usize * PAGE_SIZE + 0x100] ^= 0x10;
            vec![root]
        },
    ));
    let j = plain_level0(&lv);
    let p = lv[0][j].0;
    let victim = l0_key(&lv, j, 2);
    v.push(case(
        "flip: level 0 page",
        s,
        t,
        Some(victim.clone()),
        Some((victim, 1)),
        |b| {
            b[p as usize * PAGE_SIZE + 0x200] ^= 0x01;
            vec![p]
        },
    ));
    let fk = (lo..hi)
        .map(|i| s.key(i))
        .find(|k| t.filter_page_of(k) == 0)
        .unwrap();
    let fp = t.filter_first;
    v.push(case("flip: filter page 0", s, t, Some(fk), None, |b| {
        b[fp as usize * PAGE_SIZE + G_SLOTS_AT + 5] ^= 0x04;
        vec![fp]
    }));
    // A level 1 page of the long fixture (index_levels ≥ 3).
    let l = long();
    let lt = &l.tables[l.tables.len() / 2];
    let lbytes = read_file(&l.sim, lt);
    let llv = levels(lt, &lbytes);
    let (no, ip) = &llv[1][llv[1].len() / 2];
    let lvictim = ip.entries().last().unwrap().key.clone();
    let no = *no;
    v.push(case(
        "flip: level 1 page (long keys)",
        l,
        lt,
        Some(lvictim.clone()),
        Some((lvictim, 1)),
        |b| {
            b[no as usize * PAGE_SIZE + 0x180] ^= 0x02;
            vec![no]
        },
    ));
    v
}

/// A root separator that is not its child's last entry, in key (one byte
/// longer) and in seq alone. Only the separator check catches it: the key
/// page agrees with its level 0 entry.
pub fn forged_separators() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    assert!(
        lv[0].len() >= 2,
        "small: fixture: {} level 0 pages",
        lv[0].len()
    );
    let root_no = t.index_root;
    let sep = lv[1][0].1.entries()[0].clone();
    let victim = sep.key.clone();
    vec![
        case(
            "separator: key differs from the child's last",
            s,
            t,
            Some(victim.clone()),
            None,
            |b| {
                edit_path(t, b, root_no, |r| r.entries[0].key.push(0));
                vec![root_no]
            },
        ),
        case(
            "separator: seq alone differs from the child's last",
            s,
            t,
            Some(victim),
            None,
            |b| {
                edit_path(t, b, root_no, |r| {
                    let e = &mut r.entries[0];
                    e.seq = if e.seq > 0 { e.seq - 1 } else { e.seq + 1 };
                });
                vec![root_no]
            },
        ),
    ]
}

/// A level 0 page's first entry not after the root's separator before it (a
/// smaller key; the equal key and seq with `CONT_PREV`), and `CONT_PREV` set
/// where the user keys differ (on page `j` and on the leftmost page). The
/// victim lands on entry 2, so its key page agrees with its level 0 entry:
/// only the bound catches it.
pub fn forged_lower_bounds() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    let j = plain_level0(&lv);
    let p = lv[0][j].0;
    let prev = lv[1][0].1.entries()[j - 1].clone();
    let victim = l0_key(&lv, j, 2);
    let first = lv[0][0].0;
    let first_victim = l0_key(&lv, 0, 2);
    vec![
        case(
            "lower bound: first entry before the previous separator",
            s,
            t,
            Some(victim.clone()),
            None,
            |b| {
                edit_path(t, b, p, |r| r.entries[0].key = just_before(&prev.key));
                vec![p]
            },
        ),
        case(
            "lower bound: first entry equal to the previous separator, CONT_PREV set",
            s,
            t,
            Some(victim.clone()),
            None,
            |b| {
                edit_path(t, b, p, |r| {
                    r.entries[0].key = prev.key.clone();
                    r.entries[0].seq = prev.seq;
                    r.entries[0].same_key = true;
                });
                vec![p]
            },
        ),
        case(
            "CONT_PREV set where the keys differ",
            s,
            t,
            Some(victim),
            None,
            |b| {
                // Re-encoded with entry 0's `SAME_KEY`, which the parser
                // requires to agree with `CONT_PREV`: only the lower-bound
                // check sees it.
                edit_path(t, b, p, |r| r.entries[0].same_key = true);
                vec![p]
            },
        ),
        case(
            "CONT_PREV set on the leftmost level 0 page",
            s,
            t,
            Some(first_victim),
            None,
            |b| {
                // Re-encoded with entry 0's `SAME_KEY`, which the parser
                // requires to agree with `CONT_PREV`: only the lower-bound
                // check sees it.
                edit_path(t, b, first, |r| r.entries[0].same_key = true);
                vec![first]
            },
        ),
    ]
}

/// Page-level and group-position forgeries: the wrong `ilevel`; `aux`
/// past `group_pages` (level 0) and outside the index region (level 1,
/// long keys); a level 0 value of 1 byte; `run` and `front` disagreeing
/// with the key page.
pub fn forged_pages() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    let j = plain_level0(&lv);
    let p = lv[0][j].0;
    let victim2 = l0_key(&lv, j, 2);
    let victim1 = l0_key(&lv, j, 1);
    let last = lv[0].len() - 1;
    let lp = lv[0][last].0;
    let last_victim = l0_key(&lv, last, 1);
    let gp = t.group_pages;
    let mut v = vec![
        case(
            "ilevel 1 on a level 0 page",
            s,
            t,
            Some(victim2.clone()),
            None,
            |b| {
                edit_raw(t, b, p, |pg| pg[H_ILEVEL] = 1);
                vec![p]
            },
        ),
        case("aux past group_pages", s, t, Some(last_victim), None, |b| {
            edit_raw(t, b, lp, |pg| put32(pg, H_AUX, gp - 1));
            vec![lp]
        }),
        case(
            "a level 0 value of 1 byte",
            s,
            t,
            Some(victim1.clone()),
            None,
            |b| {
                edit_index(t, b, p, |r| r.entries[1].value.truncate(1));
                vec![p]
            },
        ),
        case(
            "front disagrees with the key page",
            s,
            t,
            Some(victim1.clone()),
            None,
            |b| {
                edit_index(t, b, p, |r| {
                    let f = r.entries[1].value[1];
                    r.entries[1].value[1] = f % 64 + 1;
                });
                vec![p]
            },
        ),
        case(
            "run disagrees with the key page",
            s,
            t,
            Some(victim1),
            None,
            |b| {
                edit_index(t, b, p, |r| r.entries[1].value[0] += 1);
                vec![p]
            },
        ),
    ];
    let l = long();
    let lt = &l.tables[l.tables.len() / 2];
    let lbytes = read_file(&l.sim, lt);
    let llv = levels(lt, &lbytes);
    let (no, ip) = &llv[1][llv[1].len() / 2];
    let lvictim = ip.entries().last().unwrap().key.clone();
    let no = *no;
    v.push(case(
        "aux outside the index region (level 1, long keys)",
        l,
        lt,
        Some(lvictim),
        None,
        |b| {
            edit_raw(lt, b, no, |pg| put32(pg, H_AUX, 0));
            vec![no]
        },
    ));
    v
}

/// The successor level 0 page out of order. The chain fixture's hot key
/// continues from level 0 page `j` into page `j + 1`. A scan of the hot key
/// walks the chain across the two pages.
///
/// - Page `j + 1`'s first entry gets a seq above page `j`'s last (same key:
///   seqs must fall). That entry is also its key page's level 0 separator, so
///   the check of the key page against that separator may catch it first.
/// - Page `j + 1`'s `CONT_PREV` and entry 0's `SAME_KEY` cleared
///   (re-encoded, so the page parses on its own): the first entry
///   equals page `j`'s last key, so `CONT_PREV` must be set. Only
///   `order_across` on the successor sees it: rule 4 compares a key page
///   with its level 0 entry (run, front, last entry), never the index
///   page's flags, and the walk steps to `j + 1` without a descent (rule 2).
///   This is the case the `SuccessorSkipsOrder` canary needs.
pub fn forged_successor() -> Vec<Case> {
    let s = chain();
    let (t, lv, j) = chain_link(s);
    let t: &'static TableInfo = s.tables.iter().find(|x| x.number == t.number).unwrap();
    let p = lv[0][j + 1].0;
    let last_seq = lv[0][j].1.entries().last().unwrap().seq;
    vec![
        case(
            "successor level 0 page out of order",
            s,
            t,
            None,
            Some((hot_key(), 2)),
            |b| {
                edit_path(t, b, p, |r| r.entries[0].seq = last_seq + 1);
                vec![p]
            },
        ),
        case(
            "successor level 0 page with CONT_PREV cleared",
            s,
            t,
            None,
            Some((hot_key(), 2)),
            |b| {
                // Re-encoded: entry 0's `SAME_KEY` follows `CONT_PREV`, so the
                // page stays consistent on its own (the parser checks the two
                // agree).
                edit_path(t, b, p, |r| r.entries[0].same_key = false);
                vec![p]
            },
        ),
    ]
}

/// Filter page forgeries (resealed): the wrong `planes`, `plane`,
/// `n_blocks`, `first_block` or `slots`, and a non-zero unused slot, on the
/// table's last filter page (whose slots are fewer than 126).
pub fn forged_filters() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let q = t.filter_ppp - 1;
    let fp = t.filter_first + q;
    let (lo, hi) = s.range_of(t);
    let victim = (lo..hi)
        .map(|i| s.key(i))
        .find(|k| t.filter_page_of(k) == q)
        .unwrap();
    let bytes = read_file(&s.sim, t);
    let slots = le16(&page_of(&bytes, fp), G_SLOTS);
    assert!(slots < 126, "small: fixture: the last filter page is full");
    type Edit = fn(&mut PageBuf);
    let edits: Vec<(&str, Edit)> = vec![
        ("planes 2", |p| p[G_PLANES] = 2),
        ("plane 1", |p| p[G_PLANE] = 1),
        ("n_blocks + 1", |p| {
            let v = le32(p, G_N_BLOCKS) + 1;
            put32(p, G_N_BLOCKS, v)
        }),
        ("first_block + 1", |p| {
            let v = le32(p, G_FIRST_BLOCK) + 1;
            put32(p, G_FIRST_BLOCK, v)
        }),
        ("slots - 1", |p| {
            let v = le16(p, G_SLOTS) - 1;
            put16(p, G_SLOTS, v)
        }),
        ("a non-zero unused slot", |p| {
            let at = G_SLOTS_AT + 32 * le16(p, G_SLOTS) as usize;
            p[at] = 1;
        }),
    ];
    edits
        .into_iter()
        .map(|(name, f)| {
            case(
                &format!("filter page: {name}"),
                s,
                t,
                Some(victim.clone()),
                None,
                |b| {
                    edit_raw(t, b, fp, f);
                    vec![fp]
                },
            )
        })
        .collect()
}

/// The lower-bound check with the bound carried from a page above the parent
/// (`Bound::Above` in the shell's descent). In the long fixture
/// (`index_levels` ≥ 3), a level 1 page `Q` that is not the leftmost is
/// reached through some ancestor's entry `i > 0`; its entry 0 names level 0
/// page `P`, whose lower bound is then that ancestor's separator `i − 1`,
/// which equals the last entry of the level 0 page before `P`. `P`'s first
/// entry is forged to a key just before that separator (re-encoded and
/// resealed, so `P` parses on its own; its last entry, `Q`'s separator, is
/// unchanged, so the separator check holds). The victim is `P`'s entry 1,
/// whose key page agrees with its level 0 entry: only the carried bound
/// catches it.
pub fn forged_carried_bounds() -> Vec<Case> {
    let l = long();
    let lt = &l.tables[l.tables.len() / 2];
    let bytes = read_file(&l.sim, lt);
    let lv = levels(lt, &bytes);
    assert!(
        lv[1].len() >= 2,
        "long: fixture: table {}: {} level 1 pages",
        lt.number,
        lv[1].len()
    );
    // The first level 1 page past the leftmost whose entry 0's level 0
    // page has at least 2 entries and follows a page whose last key does
    // not end in 0 (`just_before`).
    let (p, prev, victim) = (1..lv[1].len())
        .find_map(|q| {
            let child = lv[1][q].1.aux();
            let j = lv[0].iter().position(|(no, _)| *no == child)?;
            let e = lv[0][j].1.entries();
            let prev = lv[0][j.checked_sub(1)?].1.entries().last()?.clone();
            (e.len() >= 2 && *prev.key.last()? > 0 && e[0].key != e[1].key)
                .then(|| (lv[0][j].0, prev, e[1].key.clone()))
        })
        .expect("long: fixture: no level 0 page under a level 1 page's entry 0");
    vec![case(
        "carried lower bound: first entry before the grandparent's separator",
        l,
        lt,
        Some(victim.clone()),
        Some((victim, 1)),
        |b| {
            edit_path(lt, b, p, |r| {
                r.entries[0].key = just_before(&prev.key);
                r.entries[0].same_key = false;
            });
            vec![p]
        },
    )]
}

/// A forged seq in a level 0 separator. A level 0 entry in the middle of its
/// page (entry 1 of a plain level 0 page) is its key page's separator; only
/// its seq is forged (re-encoded and resealed; the keys are distinct, so the
/// page's order holds, and neither its first nor its last entry changes, so
/// the separator and lower-bound checks hold). The key page's last entry then
/// equals the separator in key but not in seq: only the key page check's seq
/// comparison catches it.
pub fn forged_level0_seq() -> Vec<Case> {
    let s = small();
    let (t, _) = target(s);
    let bytes = read_file(&s.sim, t);
    let lv = levels(t, &bytes);
    let j = plain_level0(&lv);
    let p = lv[0][j].0;
    let victim = l0_key(&lv, j, 1);
    vec![case(
        "level 0 separator: seq alone differs from its key page's last entry",
        s,
        t,
        Some(victim.clone()),
        Some((victim, 1)),
        |b| {
            edit_path(t, b, p, |r| {
                let e = &mut r.entries[1];
                e.seq = if e.seq > 0 { e.seq - 1 } else { e.seq + 1 };
            });
            vec![p]
        },
    )]
}
