//! Slice 060 (`the design notes`):
//! shared helpers for `tests/seq0_*.rs` and `tests/lean_off_identity.rs`.
//! They share no code with `compaction` or `page`: every expectation is
//! computed on plain data.
//!
//! # The rule under test (§2.1)
//!
//! With `Options::lean_pages` set (Z0), a compaction whose output has
//! nothing below it (Z1, `bottom`) writes a kept version `(k, p, kind)`
//! with seq 0 exactly when `p ≤ oldest` (Z2), it is not a tombstone (Z3)
//! and every carried fragment covering `k` is above `oldest` (Z4). At the
//! bottom, 049e's kept set (§2.1 of 049e) leaves at most one version per
//! key at or below `oldest`, a value, under no fragment at or below
//! `oldest`; so [`expected_bottom`] is: 049e's kept set, with each kept
//! version at or below `oldest` stored as 0.
//!
//! # The interface under test (this red commit's stubs)
//!
//! ```text
//! Options::lean_pages: bool                  (db.rs; default false)
//! page::BuilderConfig::lean_pages: bool      (page.rs; default false)
//! entry_cache::Point::GetSeqLoaded           (a cached get loaded S, before its probe)
//! page::canary::Canary::{Seq0AboveOldest, Seq0NotBottom, Seq0Tombstone,
//!     Seq0KeepsFloor, Seq0IgnoresOption, NoVendIgnoresHeap}
//! entry_cache::canary::Canary::Seq0FillsZero
//! gluon_simd::page::canary::Canary::NoVendKernelReadsHeader
//! ```
//!
//! Ruled (§12, 2026-12-20): R2 (i), footer and manifest `max_seq` is the
//! largest *original* seq of the table's entries and `min_seq` the
//! smallest *stored* seq; R3, repair breaks a `(key, seq)` tie by the
//! higher table number; R5, repair does not zero.
//!
//! Every store runs `Background::Inline` on the calling thread unless a
//! test says otherwise, so a canary planted on the test thread reaches the
//! compaction.

#![allow(dead_code)]

pub mod cases;
pub mod identity;
#[path = "../rdel_e2e_util/model.rs"]
pub mod model;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::manifest::{TableMeta, recover};
use gluon_storage::table2::{Footer, ObjectIdentity, PAGE_SIZE, Table2, ValueKind};
use gluon_storage::{Db, IterOptions, Options, Snapshot};

pub use model::{Model, Op, Pairs, holds, show};

pub const DIR: &str = "/db";

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

/// `NO_VEND`, key-page header flag bit 8 (§0 item 1).
pub const NO_VEND: u16 = 1 << 8;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|s| s.trim().parse().ok())
}

/// `one` replays a seed; otherwise `0..count` (default `default`).
pub fn seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Some(s) = env_u64(one) {
        return vec![s];
    }
    (0..env_u64(count).unwrap_or(default)).collect()
}

// ---------------------------------------------------------------------------
// Options

/// The options every seq0 store opens with: `C` = 0 (key-only pages, so
/// `NO_VEND` applies), a 1 MiB memtable, no trigger reached by the tests'
/// data, no block cache, `Inline` background, and `lean_pages` = `lean`.
pub fn opts(lean: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 24;
    o.level_base_bytes = 64 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Inline;
    o.inline_value_max = 0;
    o.lean_pages = lean;
    o
}

// ---------------------------------------------------------------------------
// The store and its model

/// A store on a `SimFs` with its multi-version model.
pub struct Store {
    pub sim: SimFs,
    pub fs: Arc<dyn Fs>,
    pub opts: Options,
    db: Option<Db>,
    pub m: Model,
    pub ctx: String,
}

impl Store {
    pub fn new(opts: Options, ctx: &str) -> Store {
        let sim = SimFs::new();
        Store::over(sim, opts, ctx)
    }

    /// A store over `sim` (any `Fs` that shares its state may wrap it).
    pub fn over(sim: SimFs, opts: Options, ctx: &str) -> Store {
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        Store::with_fs(sim, fs, opts, ctx)
    }

    pub fn with_fs(sim: SimFs, fs: Arc<dyn Fs>, opts: Options, ctx: &str) -> Store {
        let db = Db::open(Arc::clone(&fs), dir(), opts.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        Store {
            sim,
            fs,
            opts,
            db: Some(db),
            m: Model::default(),
            ctx: ctx.to_string(),
        }
    }

    pub fn db(&self) -> &Db {
        self.db.as_ref().expect("the store is open")
    }

    pub fn put(&mut self, k: &[u8], v: &[u8]) -> Seq {
        let s = self
            .db()
            .put(k, v)
            .unwrap_or_else(|e| panic!("{}: put {}: {e}", self.ctx, show(k)));
        self.m.apply(&Op::Put(k.to_vec(), v.to_vec()), s);
        s
    }

    pub fn del(&mut self, k: &[u8]) -> Seq {
        let s = self
            .db()
            .delete(k)
            .unwrap_or_else(|e| panic!("{}: delete {}: {e}", self.ctx, show(k)));
        self.m.apply(&Op::Del(k.to_vec()), s);
        s
    }

    pub fn range(&mut self, start: &[u8], end: Option<&[u8]>) -> Seq {
        let s = self
            .db()
            .delete_range(start, end)
            .unwrap_or_else(|e| panic!("{}: delete_range: {e}", self.ctx));
        self.m
            .apply(&Op::Range(start.to_vec(), end.map(<[u8]>::to_vec)), s);
        s
    }

    pub fn flush(&self) {
        self.db()
            .flush()
            .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx));
    }

    pub fn compact(&self) {
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx));
    }

    pub fn compact_all(&self) {
        self.db()
            .compact_all()
            .unwrap_or_else(|e| panic!("{}: compact_all: {e}", self.ctx));
    }

    /// The read seq a compaction started now would see with no snapshot:
    /// the last write's seq.
    pub fn visible(&self) -> Seq {
        self.db().snapshot().seq()
    }

    pub fn close(&mut self) {
        if let Some(db) = self.db.take() {
            db.close()
                .unwrap_or_else(|e| panic!("{}: close: {e}", self.ctx));
        }
    }

    /// Drops the open store without `close` (a process stop, the WAL
    /// unsynced tail kept by the `SimFs`).
    pub fn drop_db(&mut self) {
        self.db = None;
    }

    pub fn reopen(&mut self) {
        self.close();
        self.open_again();
    }

    pub fn open_again(&mut self) {
        let db = Db::open(Arc::clone(&self.fs), dir(), self.opts.clone())
            .unwrap_or_else(|e| panic!("{}: reopen: {e}", self.ctx));
        self.db = Some(db);
    }

    /// Every live table, read from the files (see [`StoredTable`]).
    pub fn tables(&self) -> Vec<StoredTable> {
        stored_tables(&self.fs, &self.ctx)
    }

    /// The live tables of the deepest non-empty level.
    pub fn bottom(&self) -> Vec<StoredTable> {
        let ts = self.tables();
        let d = ts.iter().map(|t| t.level).max().unwrap_or(0);
        ts.into_iter().filter(|t| t.level == d).collect()
    }

    /// Every read against the model: `get` of every key (and `extra`),
    /// forward and reverse full iteration at the latest state, and the
    /// same through each snapshot (`get_at`, `scan_at`, a snapshot
    /// iterator); then `verify()` clean.
    pub fn check_reads(&self, snaps: &[&Snapshot], extra: &[Vec<u8>], what: &str) {
        check_db(
            self.db(),
            &self.m,
            snaps,
            extra,
            &format!("{}: {what}", self.ctx),
        );
    }
}

/// See [`Store::check_reads`].
pub fn check_db(db: &Db, m: &Model, snaps: &[&Snapshot], extra: &[Vec<u8>], ctx: &str) {
    let keys: Vec<Vec<u8>> = m.keys().cloned().chain(extra.iter().cloned()).collect();
    for k in &keys {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(got, m.get(k, MAX_SEQ), "{ctx}: get {} (latest)", show(k));
    }
    let want = m.live(MAX_SEQ);
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_pairs(&got, &want, &format!("{ctx}: forward scan (latest)"));
    assert_pairs(
        &reverse(db, None, ctx),
        &want,
        &format!("{ctx}: reverse iteration (latest)"),
    );
    for snap in snaps {
        let s = snap.seq();
        for k in &keys {
            let got = db
                .get_at(snap, k)
                .unwrap_or_else(|e| panic!("{ctx}: get_at {s} {}: {e}", show(k)));
            assert_eq!(got, m.get(k, s), "{ctx}: get_at({s}) {}", show(k));
        }
        let want = m.live(s);
        let got = db
            .scan_at(snap, b"", None, usize::MAX)
            .unwrap_or_else(|e| panic!("{ctx}: scan_at {s}: {e}"));
        assert_pairs(&got, &want, &format!("{ctx}: scan_at({s})"));
        assert_pairs(
            &reverse(db, Some(snap), ctx),
            &want,
            &format!("{ctx}: reverse iteration at {s}"),
        );
    }
    let r = db.verify().unwrap_or_else(|e| panic!("{ctx}: verify: {e}"));
    assert!(
        r.is_clean(),
        "{ctx}: verify found problems: {:?}",
        r.problems
    );
}

/// Every live pair, read with a `DbIter` from the last key backwards, in
/// key order.
pub fn reverse(db: &Db, snap: Option<&Snapshot>, ctx: &str) -> Pairs {
    let mut o = IterOptions::default();
    if let Some(s) = snap {
        o = o.snapshot(s);
    }
    let mut it = db.iter(o).unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    it.seek_to_last()
        .unwrap_or_else(|e| panic!("{ctx}: seek_to_last: {e}"));
    let mut out = Vec::new();
    while it.valid() {
        out.push((
            it.key().expect("key").to_vec(),
            it.value().expect("value").to_vec(),
        ));
        it.prev().unwrap_or_else(|e| panic!("{ctx}: prev: {e}"));
    }
    out.reverse();
    out
}

#[track_caller]
pub fn assert_pairs(got: &Pairs, want: &Pairs, ctx: &str) {
    if got != want {
        let at = got
            .iter()
            .zip(want)
            .position(|(a, b)| a != b)
            .unwrap_or(got.len().min(want.len()));
        panic!(
            "{ctx}: {} pairs, want {}; first difference at {at}: got {:?}, want {:?}",
            got.len(),
            want.len(),
            got.get(at).map(|(k, v)| (show(k), v.len())),
            want.get(at).map(|(k, v)| (show(k), v.len()))
        );
    }
}

// ---------------------------------------------------------------------------
// What the files hold

/// A key page's header fields, read from its bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageHdr {
    pub page: u32,
    pub flags: u16,
    pub n: usize,
    pub seq_w: u8,
    pub seq_off: u16,
    pub vend_off: u16,
    pub vheap_len: u16,
    pub seq_base: u64,
    pub seq_max: u64,
}

impl PageHdr {
    pub fn of(page: u32, b: &[u8]) -> PageHdr {
        let le16 = |at: usize| u16::from_le_bytes([b[at], b[at + 1]]);
        let le64 = |at: usize| u64::from_le_bytes(b[at..at + 8].try_into().unwrap());
        PageHdr {
            page,
            flags: le16(0x02),
            n: usize::from(le16(0x04)),
            seq_w: b[0x08],
            seq_off: le16(0x0A),
            vend_off: le16(0x0C),
            vheap_len: le16(0x14),
            seq_base: le64(0x18),
            seq_max: le64(0x20),
        }
    }
}

/// One stored entry: `(key, stored seq, value or None for a tombstone)`.
pub type Ent = (Vec<u8>, Seq, Option<Vec<u8>>);

/// A live table as its file holds it.
#[derive(Debug, Clone)]
pub struct StoredTable {
    pub level: usize,
    pub meta: TableMeta,
    pub footer: Footer,
    /// Every entry in internal order (`Table2::iter`).
    pub entries: Vec<Ent>,
    /// Every key page's header.
    pub pages: Vec<PageHdr>,
}

pub fn table_path(number: u64) -> PathBuf {
    dir().join(format!("{number:016x}.gtb"))
}

pub fn identity(m: &TableMeta) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    }
}

/// The whole file's bytes.
pub fn file_bytes(fs: &Arc<dyn Fs>, path: &Path) -> Vec<u8> {
    let f = fs
        .open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut b = vec![0u8; f.len() as usize];
    f.read_exact_at(0, &mut b)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    b
}

/// Every live table of the store on `fs` (the manifest as recovered now),
/// L0 first, each read whole: entries through `Table2::iter`, key page
/// headers through index level 0.
pub fn stored_tables(fs: &Arc<dyn Fs>, ctx: &str) -> Vec<StoredTable> {
    let v = recover(fs, dir()).unwrap_or_else(|e| panic!("{ctx}: recover the manifest: {e}"));
    let mut out = Vec::new();
    for (level, ts) in v.levels.into_iter().enumerate() {
        for meta in ts {
            out.push(read_table(fs, level, meta, ctx));
        }
    }
    out
}

pub fn read_table(fs: &Arc<dyn Fs>, level: usize, meta: TableMeta, ctx: &str) -> StoredTable {
    let path = table_path(meta.number);
    let bytes = file_bytes(fs, &path);
    let pages = (bytes.len() / PAGE_SIZE) as u32;
    let t = Table2::open(fs, &path, pages, identity(&meta))
        .unwrap_or_else(|e| panic!("{ctx}: open table {}: {e}", meta.number));
    let mut entries = Vec::new();
    let mut it = t.iter();
    while let Some(e) = it
        .next()
        .unwrap_or_else(|e| panic!("{ctx}: read table {}: {e}", meta.number))
    {
        entries.push((
            e.key.to_vec(),
            e.seq,
            (e.kind != ValueKind::Tombstone).then(|| e.value.to_vec()),
        ));
    }
    drop(it);
    let mut hdrs = Vec::new();
    for ord in 0..t.footer().key_pages {
        let g = t.group(ord).expect("a key page");
        let at = g.page as usize * PAGE_SIZE;
        hdrs.push(PageHdr::of(g.page, &bytes[at..at + PAGE_SIZE]));
    }
    StoredTable {
        level,
        footer: t.footer().clone(),
        meta,
        entries,
        pages: hdrs,
    }
}

/// The entries of `ts`, concatenated in order.
pub fn all_entries(ts: &[StoredTable]) -> Vec<Ent> {
    ts.iter().flat_map(|t| t.entries.iter().cloned()).collect()
}

// ---------------------------------------------------------------------------
// The expected bottom

/// `gc(k)` of 049e: the newest range op at or below `oldest` holding `k`,
/// or 0.
pub fn gc_of(m: &Model, k: &[u8], oldest: Seq) -> Seq {
    m.ranges()
        .iter()
        .filter(|r| r.seq <= oldest && holds(&r.start, r.end.as_deref(), k))
        .map(|r| r.seq)
        .max()
        .unwrap_or(0)
}

/// Every point version of `k`, newest first: `(seq, value or None)`.
pub fn versions(m: &Model, k: &[u8]) -> Vec<(Seq, Option<Vec<u8>>)> {
    let mut out = Vec::new();
    let mut s = m.last;
    while let Some((q, v)) = m.point(k, s) {
        out.push((q, v.cloned()));
        if q == 0 {
            break;
        }
        s = q - 1;
    }
    out
}

/// One expected bottom entry: `(key, stored seq, original seq, value)`.
pub type Exp = (Vec<u8>, Seq, Seq, Option<Vec<u8>>);

/// What a bottom level holds after a compaction of every version and
/// range op of `m` at `oldest` (049e's kept set: every version above
/// `oldest`, and the newest at or below it when `gc(k)` is below it and it
/// is not a point tombstone), each kept version at or below `oldest`
/// stored as 0 when `zero` (`lean_pages`), else as its own seq.
pub fn expected_bottom(m: &Model, oldest: Seq, zero: bool) -> Vec<Exp> {
    let mut out = Vec::new();
    for k in m.keys() {
        let gc = gc_of(m, k, oldest);
        let mut seen_old = false;
        for (p, v) in versions(m, k) {
            if p > oldest {
                out.push((k.clone(), p, p, v));
            } else if !seen_old {
                seen_old = true;
                if gc < p && v.is_some() {
                    out.push((k.clone(), if zero { 0 } else { p }, p, v));
                }
            }
        }
    }
    out
}

/// A borrowed stored entry: `(key, stored seq, value or None)`.
type EntRef<'a> = (&'a [u8], Seq, Option<&'a [u8]>);

/// Asserts that `got` (the bottom's entries) equals `want`, stored seqs
/// included.
#[track_caller]
pub fn assert_bottom(got: &[Ent], want: &[Exp], ctx: &str) {
    let g: Vec<EntRef<'_>> = got
        .iter()
        .map(|(k, s, v)| (k.as_slice(), *s, v.as_deref()))
        .collect();
    let w: Vec<EntRef<'_>> = want
        .iter()
        .map(|(k, s, _, v)| (k.as_slice(), *s, v.as_deref()))
        .collect();
    if g != w {
        let at = g
            .iter()
            .zip(&w)
            .position(|(a, b)| a != b)
            .unwrap_or(g.len().min(w.len()));
        let show_e = |e: Option<&EntRef<'_>>| {
            e.map(|(k, s, v)| {
                format!(
                    "({}, seq {s}, {})",
                    show(k),
                    v.map_or("tombstone".into(), |v| format!("{} B", v.len()))
                )
            })
        };
        panic!(
            "{ctx}: the bottom holds {} entries, want {}; first difference at {at}: got {:?}, \
             want {:?} (original seq {:?})",
            g.len(),
            w.len(),
            show_e(g.get(at)),
            show_e(w.get(at)),
            want.get(at).map(|e| e.2)
        );
    }
}

/// Every stored entry of every table of `ts` has seq 0, and every key
/// page has `seq_w` 0, `seq_off` 0 and `seq_base` = `seq_max` = 0.
#[track_caller]
pub fn assert_all_zero(ts: &[StoredTable], ctx: &str) {
    assert!(!ts.is_empty(), "{ctx}: no table");
    for t in ts {
        for (k, s, _) in &t.entries {
            assert_eq!(
                *s,
                0,
                "{ctx}: L{} table {}: {} stored at seq {s}, not 0",
                t.level,
                t.meta.number,
                show(k)
            );
        }
        for h in &t.pages {
            assert_eq!(
                (h.seq_w, h.seq_off, h.seq_base, h.seq_max),
                (0, 0, 0, 0),
                "{ctx}: L{} table {} key page {}: (seq_w, seq_off, seq_base, seq_max)",
                t.level,
                t.meta.number,
                h.page
            );
        }
    }
}

/// No stored entry of `ts` has seq 0 (nothing was zeroed).
#[track_caller]
pub fn assert_none_zero(ts: &[StoredTable], ctx: &str) {
    for t in ts {
        for (k, s, _) in &t.entries {
            assert_ne!(
                *s,
                0,
                "{ctx}: L{} table {}: {} stored at seq 0",
                t.level,
                t.meta.number,
                show(k)
            );
        }
    }
}

/// R2 (i): each table's footer and manifest `max_seq` is the largest
/// original seq of its entries (from `want`, matched by key and stored
/// seq), and `min_seq` the smallest stored seq.
#[track_caller]
pub fn assert_seq_bounds(ts: &[StoredTable], want: &[Exp], ctx: &str) {
    let orig: BTreeMap<(&[u8], Seq), Seq> = want
        .iter()
        .map(|(k, s, p, _)| ((k.as_slice(), *s), *p))
        .collect();
    for t in ts {
        if t.entries.is_empty() {
            continue;
        }
        let min_stored = t.entries.iter().map(|e| e.1).min().unwrap();
        let max_orig = t
            .entries
            .iter()
            .map(|(k, s, _)| {
                *orig.get(&(k.as_slice(), *s)).unwrap_or_else(|| {
                    panic!(
                        "{ctx}: table {}: {} at {s} is not expected",
                        t.meta.number,
                        show(k)
                    )
                })
            })
            .max()
            .unwrap();
        let what = format!("{ctx}: L{} table {}", t.level, t.meta.number);
        assert_eq!(
            t.footer.min_seq, min_stored,
            "{what}: footer min_seq (the smallest stored)"
        );
        assert_eq!(
            t.meta.min_seq, min_stored,
            "{what}: manifest min_seq (the smallest stored)"
        );
        assert_eq!(
            t.footer.max_seq, max_orig,
            "{what}: footer max_seq (R2 (i): the largest original seq)"
        );
        assert_eq!(
            t.meta.max_seq, max_orig,
            "{what}: manifest max_seq (R2 (i): the largest original seq)"
        );
    }
}

/// Every key page with an empty value heap has `NO_VEND` and `vend_off` 0
/// (lean), or neither (not lean).
#[track_caller]
pub fn assert_no_vend(ts: &[StoredTable], lean: bool, ctx: &str) {
    let mut empty = 0;
    for t in ts {
        for h in &t.pages {
            if h.vheap_len == 0 {
                empty += 1;
                assert_eq!(
                    h.flags & NO_VEND != 0,
                    lean,
                    "{ctx}: L{} table {} key page {}: NO_VEND with lean_pages {lean}",
                    t.level,
                    t.meta.number,
                    h.page
                );
                if lean {
                    assert_eq!(h.vend_off, 0, "{ctx}: NO_VEND page {} has vend_off", h.page);
                }
            } else {
                assert_eq!(h.flags & NO_VEND, 0, "{ctx}: NO_VEND with a value heap");
            }
        }
    }
    assert!(empty > 0, "{ctx}: test bug: no key page with an empty heap");
}

// ---------------------------------------------------------------------------
// Data

/// A `len`-byte value naming `key` and `tag`.
pub fn val(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    let mut v = format!("{tag}:{}:", String::from_utf8_lossy(key)).into_bytes();
    let mut x = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.push((x >> 32) as u8);
    }
    v.truncate(len.max(1));
    v
}

pub fn key(i: u64) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

/// Random ops over `keys` keys: puts and overwrites (values 1 to 300 B),
/// deletes, and now and then a range delete over a few keys.
pub fn random_ops(s: &mut Store, rng: &mut SimRng, n: u64, keys: u64) {
    for _ in 0..n {
        let k = key(rng.below(keys));
        match rng.below(20) {
            0..=13 => {
                let len = 1 + rng.below(300) as usize;
                let tag = s.m.last + 1;
                s.put(&k, &val(&k, tag, len));
            }
            14..=17 => {
                s.del(&k);
            }
            _ => {
                let a = rng.below(keys);
                let b = a + 1 + rng.below(6);
                s.range(&key(a), Some(&key(b)));
            }
        }
    }
}
