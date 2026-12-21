//! Slices IL5-IL8 (design 06 revision 7, §I.3, §I.3.1-§I.3.3, §I.8):
//! shared support for `tests/ilv_get_reads.rs`, `tests/ilv_scan_reads.rs`,
//! `tests/ilv_scan_memo.rs`, `tests/ilv_scan_holes.rs`,
//! `tests/ilv_admission.rs` and `tests/ilv_read_canary.rs`.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::Options { .., interleave_get_pages: u8 }   default 8; 1..=64, else InvalidArgument
//! gluon_storage::table2::ilv_value_hashes() -> u64          test hook: value-page hashes on this thread
//! gluon_storage::table2::ilv_carried_reads_apart() -> u64   test hook: carried pages read apart
//! gluon_storage::page::canary::Canary::{IlvMapRangeTrusted, IlvStaleMemo,
//!     IlvMemoSkipsCompare, IlvLendFromHole}                  planted bugs (cfg gluon_canary)
//! ```
//!
//! # What is observed, and how
//!
//! - **Reads:** [`LogFs`] logs every read of a table file (offset and
//!   length). The tests look only at reads inside the table's group region
//!   (pages `0..group_pages`); metadata pages (a shell's index and filter
//!   pages, its tail) are outside it.
//! - **Admission:** the engine's page cache's diagnostics
//!   (`Db::page_cache`: `trace_start` / `trace_take`), as slice 062's tests
//!   read them: an insert's class is the cache key's low two bits (0 key
//!   page, 1 value or run page) and its priority is the `Insert` event's.
//! - **Verification:** `table2::ilv_value_hashes` (each value page hashed
//!   against a key page's `rhash[j]`, L2 a).
//! - **Cold:** before each cold get the store's cached pages of the table
//!   are erased (`BlockCache::erase_files`).
//!
//! # The fixtures
//!
//! Every store is written through `Db` under `Interleaved` (or `Runs`
//! where a test compares), with `tie_min_fill` 0 so each group of 16 keys
//! (`ilv_util::gkey`) is one key page, then read back with the reference
//! reader (`ilv_util::ref_read`), which also gives every key page's map
//! record ([`Rec`], decoded here from the table's bytes) and every value's
//! pages. Expected reads are computed from those by the spec's rules
//! ([`Fx::plan`], [`Fx::forward_reads`], [`Fx::reverse_reads`]); the
//! fixture constructors also assert the literal layouts they rely on.
//!
//! - [`fx_get`] (IL5, IL8; `max_back` 4, `C` 512): six key pages, each a
//!   record shape: K0 p0 one 5,000 B value in its own pages 1-2; K1 p3 no
//!   out-of-line value (`0x00`); K2 p4 a 600 B value wholly in carried
//!   page 2 (`d` 2; K1 lies between); K3 p5 a 3,000 B value crossing
//!   carried page 2 and own page 6; K4 p7 a 3,688 B value that ends
//!   exactly at carried page 6's end and a 40,000 B value in own pages
//!   8-17 (a range of 11 pages); K5 p18 a 1,200 B value crossing carried
//!   page 17 and own page 19, on a key page where an inline key shares its
//!   tag (a tag collision). 20 group pages.
//! - [`fx_unlisted`] (IL5): one key page of 255 out-of-line values with
//!   pairwise distinct tags: its record is `0xFF`.
//! - [`fx_uniform`] (IL6): `n` key pages, each with four 4,121 B values
//!   (16,484 B): every range after the first continues the previous key
//!   page's last own page 100 B further on, so each group is a key page
//!   and 4 own pages (the first 5) and has a carried page.
//! - [`fx_holes`] (IL7): K0 p0 a 5,000 B value (pages 1-2); K1 p3 values
//!   at e01 (5,000 B: carried page 2 and page 4), e05 (5,000 B: pages 4-5)
//!   and e09 (2,000 B: pages 5-6), optionally tombstones at e02-e04.
//!
//! Seeds: `GLUON_ILV3_SEED` replays one, else `0..GLUON_ILV3_SEEDS`
//! (`ilv_util::seeds`). Every failure names its fixture and key.

#![allow(dead_code, unused_imports)]

pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::cache::{InsertOutcome, Priority, TraceEvent, TraceKind};
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::key::{key_hash, tag};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

pub use crate::ilv_read_util::*;
use crate::verify_util::{self, TableInfo};

// ───────────────────────────── LogFs ─────────────────────────────

/// One read of a table file: the table's number, offset and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Io {
    pub table: u64,
    pub offset: u64,
    pub len: u64,
}

/// A wrapper `Fs` that logs every read (`read_exact_at`, `read_block`) of
/// every table file (`{number:016x}.gtb`) opened through it.
#[derive(Debug, Clone)]
pub struct LogFs {
    inner: Arc<dyn Fs>,
    log: Arc<Mutex<Vec<Io>>>,
}

impl LogFs {
    pub fn over(inner: Arc<dyn Fs>) -> LogFs {
        LogFs {
            inner,
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// Drops the log.
    pub fn clear(&self) {
        self.log.lock().unwrap().clear();
    }

    /// The reads logged so far, emptying the log.
    pub fn take(&self) -> Vec<Io> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[derive(Debug)]
struct LogReader {
    inner: Arc<dyn ReadableFile>,
    table: Option<u64>,
    log: Arc<Mutex<Vec<Io>>>,
}

impl LogReader {
    fn note(&self, offset: u64, len: usize) {
        if let Some(t) = self.table {
            self.log.lock().unwrap().push(Io {
                table: t,
                offset,
                len: len as u64,
            });
        }
    }
}

impl ReadableFile for LogReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(offset, len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// The table number of a table path (`{number:016x}.gtb`).
fn table_number(p: &Path) -> Option<u64> {
    if p.extension().is_none_or(|e| e != "gtb") {
        return None;
    }
    u64::from_str_radix(p.file_stem()?.to_str()?, 16).ok()
}

impl Fs for LogFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(LogReader {
            inner: self.inner.open(path)?,
            table: table_number(path),
            log: Arc::clone(&self.log),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

// ───────────────────────────── the get map, decoded here ─────────────────────────────

/// One get-map record (§I.2.4), as the table's map pages hold it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rec {
    /// `n = 0x00`: no out-of-line value.
    NoValue,
    /// `n = 0xFF`: not listed.
    Unlisted,
    /// `n` in `1..=254`: `d`, then `(tag, x)` pairs.
    Listed { d: u8, pairs: Vec<(u8, u8)> },
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

/// Every record of `t`'s map, in key-page order, with where it lies:
/// `(map page index in the section, byte offset in the page)`.
pub fn map_records(t: &TableInfo, r: &Read) -> Vec<(Rec, u32, usize)> {
    let mut out = Vec::new();
    for k in 0..r.ilv_map_pages {
        let pg = t.page(r.map_first + k);
        let used = le32(&pg, 0) as usize;
        let mut at = 8usize;
        while at < 8 + used {
            let n = pg[at];
            let (rec, len) = match n {
                0x00 => (Rec::NoValue, 1),
                0xFF => (Rec::Unlisted, 1),
                n => {
                    let n = usize::from(n);
                    let d = pg[at + 1];
                    let pairs = (0..n)
                        .map(|i| (pg[at + 2 + 2 * i], pg[at + 3 + 2 * i]))
                        .collect();
                    (Rec::Listed { d, pairs }, 2 + 2 * n)
                }
            };
            out.push((rec, k, at));
            at += len;
        }
    }
    assert_eq!(
        out.len(),
        r.keys.len(),
        "{}: fixture: one map record per key page",
        t.name
    );
    out
}

/// The encoded bytes of `rec`.
pub fn encode_rec(rec: &Rec) -> Vec<u8> {
    match rec {
        Rec::NoValue => vec![0x00],
        Rec::Unlisted => vec![0xFF],
        Rec::Listed { d, pairs } => {
            let mut v = vec![pairs.len() as u8, *d];
            for &(t, x) in pairs {
                v.push(t);
                v.push(x);
            }
            v
        }
    }
}

/// A key's tag (§I.2.4): `tag(key_hash(key))`.
pub fn tag_of(key: &[u8]) -> u8 {
    tag(key_hash(key))
}

// ───────────────────────────── the fixture ─────────────────────────────

/// The table's group region in pages, as `(first page, pages)` reads.
pub type Reads = Vec<(u32, u32)>;

/// How a cold get reads (§I.3.1 step 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Plan {
    /// One read of pages `[start, end)`.
    Range(u32, u32),
    /// The key page alone, then the value's pages (step 2).
    KeyAlone,
}

/// A closed store holding one table, and what the tests know of it.
pub struct Fx {
    pub name: String,
    pub fs: SimFs,
    pub model: Model,
    pub t: TableInfo,
    /// The reference reader's view (ILV tables only).
    pub r: Option<Read>,
    /// Each key page's map record (ILV tables only).
    pub recs: Vec<Rec>,
    /// `(page, run_pages)` of each key page, in order.
    pub level0: Vec<(u32, u32)>,
    /// Each key page's last user key.
    pub last_key: Vec<Vec<u8>>,
    pub opts: Options,
}

/// The options every fixture is written and read with: `ilv_read_util`'s
/// (`Inline`, `tie_min_fill` 0, no reserve) with room for one big table, a
/// static reader gap (`adaptive_io` off: count-exact reads) and an 8 MiB
/// block cache.
pub fn base_opts(layout: ValueLayout) -> Options {
    let mut o = opts(layout);
    o.table_bytes = 64 << 20;
    o.memtable_bytes = 32 << 20;
    o.adaptive_io = false;
    o.block_cache_bytes = 8 << 20;
    o
}

impl Fx {
    /// Writes `ins` (puts, and deletes for tombstones) through a store
    /// opened with `o`, flushes it into one table, compacts it to the
    /// bottom when `compact`, and closes it.
    pub fn build(name: &str, ins: &[In], o: Options, compact: bool) -> Fx {
        let fs = SimFs::new();
        let db = open(&fs, o.clone()).unwrap_or_else(|e| panic!("{name}: fixture: open: {e}"));
        let mut model = Model::new();
        for chunk in ins.chunks(512) {
            let mut b = WriteBatch::new();
            for e in chunk {
                if e.kind == Kind::Tombstone {
                    b.delete(&e.key);
                    model.remove(&e.key);
                } else {
                    b.put(&e.key, &e.value);
                    model.insert(e.key.clone(), e.value.clone());
                }
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{name}: fixture: write: {e}"));
        }
        db.flush()
            .unwrap_or_else(|e| panic!("{name}: fixture: flush: {e}"));
        if compact {
            db.compact_all()
                .unwrap_or_else(|e| panic!("{name}: fixture: compact_all: {e}"));
        }
        db.close()
            .unwrap_or_else(|e| panic!("{name}: fixture: close: {e}"));
        let ts = verify_util::sim_tables(&fs);
        assert_eq!(ts.len(), 1, "{name}: fixture: one table");
        let t = ts.into_iter().next().unwrap();
        let ilv = o.value_layout != ValueLayout::Runs;
        assert_eq!(is_ilv(&t), ilv, "{name}: fixture: the table's layout");
        let (r, recs, level0, last_key) = if ilv {
            let mb = match o.value_layout {
                ValueLayout::Interleaved { max_back } => u32::from(max_back),
                ValueLayout::Runs => unreachable!(),
            };
            let r = read_table(&t, Some(mb));
            let recs = map_records(&t, &r).into_iter().map(|x| x.0).collect();
            let level0: Vec<(u32, u32)> = r.keys.iter().map(|k| (k.page, k.run_pages)).collect();
            let mut last_key = vec![Vec::new(); level0.len()];
            for e in &r.entries {
                let o = level0.iter().position(|k| k.0 == e.page).unwrap();
                last_key[o] = e.key.clone();
            }
            (Some(r), recs, level0, last_key)
        } else {
            (None, Vec::new(), t.key_pages(), Vec::new())
        };
        Fx {
            name: name.to_string(),
            fs,
            model,
            t,
            r,
            recs,
            level0,
            last_key,
            opts: o,
        }
    }

    pub fn read(&self) -> &Read {
        self.r.as_ref().expect("an ILV fixture")
    }

    /// The table's number (its file name).
    pub fn number(&self) -> u64 {
        self.t.meta.number
    }

    /// The table's cache file key (its footer's `object_id`).
    pub fn cache_id(&self) -> u64 {
        self.t.footer.object_id
    }

    pub fn group_pages(&self) -> u32 {
        self.t.footer.group_pages
    }

    /// The store reopened with `o` over a [`LogFs`], its table loaded, the
    /// log empty.
    pub fn open_with(&self, o: Options) -> (Db, LogFs) {
        let log = LogFs::over(verify_util::arc(&self.fs));
        let db = Db::open(log.arc(), verify_util::dir(), o)
            .unwrap_or_else(|e| panic!("{}: open: {e}", self.name));
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{}: load the table: {e}", self.name));
        log.clear();
        (db, log)
    }

    /// [`Fx::open_with`] the fixture's options, changed by `f`.
    pub fn open(&self, f: impl FnOnce(&mut Options)) -> (Db, LogFs) {
        let mut o = self.opts.clone();
        f(&mut o);
        self.open_with(o)
    }

    /// The store opened with its table held as a shell (slice 050: a
    /// metadata share of 1 B), over a [`LogFs`].
    pub fn open_shell(&self, f: impl FnOnce(&mut Options)) -> (Db, LogFs) {
        let (db, log) = self.open(|o| {
            o.metadata_limit = Some(1);
            f(o);
        });
        let st = db.table_cache_stats();
        assert!(
            st.shells == 1 && st.full == 0,
            "{}: fixture: the table is held as a shell: {st:?}",
            self.name
        );
        (db, log)
    }

    /// The group-region reads among `ios` (of this table), as `(first
    /// page, pages)`.
    pub fn group_reads(&self, ios: &[Io]) -> Reads {
        let n = self.number();
        let gp = u64::from(self.group_pages());
        ios.iter()
            .filter(|r| r.table == n && r.offset / (PAGE as u64) < gp)
            .map(|r| {
                assert!(
                    r.offset % PAGE as u64 == 0 && r.len % PAGE as u64 == 0,
                    "{}: a read not of whole pages: {r:?}",
                    self.name
                );
                (
                    (r.offset / PAGE as u64) as u32,
                    (r.len / PAGE as u64) as u32,
                )
            })
            .collect()
    }

    /// The key-page ordinal the fence picks for `key`: the first key page
    /// whose last key is at or past it.
    pub fn ordinal_of(&self, key: &[u8]) -> Option<usize> {
        self.last_key.iter().position(|l| l.as_slice() >= key)
    }

    pub fn page_of(&self, o: usize) -> u32 {
        self.level0[o].0
    }

    pub fn run_of(&self, o: usize) -> u32 {
        self.level0[o].1
    }

    /// Whether logical page `p` is a key page.
    pub fn is_key_page(&self, p: u32) -> bool {
        self.level0.iter().any(|k| k.0 == p)
    }

    /// The value pages of the group region.
    pub fn value_pages(&self) -> BTreeSet<u32> {
        (0..self.group_pages())
            .filter(|&p| !self.is_key_page(p))
            .collect()
    }

    /// §I.2.5: the carried page of key page `o` from level 0 alone: walk
    /// back over entries with `run` = 0 (at most 16 entries); the first
    /// with `run` > 0 gives its last own page.
    pub fn walk_carried(&self, o: usize) -> Option<u32> {
        let mut i = o;
        let mut seen = 0;
        while i > 0 && seen < 16 {
            i -= 1;
            seen += 1;
            let (p, run) = self.level0[i];
            if run > 0 {
                return Some(p + run);
            }
        }
        None
    }

    /// The reference reader's entry of `key`, if the table holds it.
    pub fn entry(&self, key: &[u8]) -> Option<&Got> {
        self.read().entries.iter().find(|e| e.key == key)
    }

    /// The value pages of `key`'s out-of-line value (empty for any other
    /// kind of entry, or a miss).
    pub fn value_pages_of(&self, key: &[u8]) -> Vec<u32> {
        self.entry(key)
            .filter(|e| e.code == 4)
            .map(|e| e.value_pages.clone())
            .unwrap_or_default()
    }

    /// §I.3.1's read for a cold get of `key` at `interleave_get_pages`
    /// `get_pages`, with the map (`shell` false) or without (a shell: the
    /// fallback), and the key page's ordinal.
    pub fn plan(&self, key: &[u8], get_pages: u8, shell: bool) -> (usize, Plan) {
        let o = self
            .ordinal_of(key)
            .unwrap_or_else(|| panic!("{}: test bug: a key past the table", self.name));
        let (p, run) = self.level0[o];
        let cap = u32::from(get_pages).min(64);
        let fallback = || {
            let start = self.walk_carried(o).unwrap_or(p);
            let end = p + 1 + run;
            if (2..=cap).contains(&(end - start)) {
                Plan::Range(start, end)
            } else {
                Plan::KeyAlone
            }
        };
        if shell {
            return (o, fallback());
        }
        let plan = match &self.recs[o] {
            Rec::NoValue => Plan::KeyAlone,
            Rec::Unlisted => fallback(),
            Rec::Listed { d, pairs } => {
                let t = tag_of(key);
                let m: Vec<u8> = pairs.iter().filter(|q| q.0 == t).map(|q| q.1).collect();
                if m.is_empty() {
                    Plan::KeyAlone
                } else {
                    let carried = m.iter().any(|x| x & 0x80 != 0);
                    let last = m.iter().map(|x| u32::from(x & 0x7F)).max().unwrap();
                    let start = if carried { p - u32::from(*d) } else { p };
                    let end = p + 1 + last.min(run);
                    if (2..=cap).contains(&(end - start)) {
                        Plan::Range(start, end)
                    } else {
                        Plan::KeyAlone
                    }
                }
            }
        };
        (o, plan)
    }

    /// Erases the table's cached pages, then `get(key)` through `db`,
    /// checked against the model: the group-region reads it made.
    #[track_caller]
    pub fn cold_get(&self, db: &Db, log: &LogFs, key: &[u8], what: &str) -> Reads {
        if let Some(c) = db.page_cache() {
            c.erase_files(&[self.cache_id()]);
        }
        log.clear();
        let got = db
            .get(key)
            .unwrap_or_else(|e| panic!("{what}: get {}: {e}", show(key)));
        assert!(
            got.as_ref() == self.model.get(key),
            "{what}: get {}: got {:?} B, want {:?} B",
            show(key),
            got.as_ref().map(Vec::len),
            self.model.get(key).map(Vec::len)
        );
        self.group_reads(&log.take())
    }

    /// The reads `plan` makes for a cold get of `key` must be `reads`:
    /// `Range` is exactly that one read; `KeyAlone` is the key page alone,
    /// then (for an out-of-line value) its pages: one read when they are
    /// contiguous, else reads that cover them and nothing outside them.
    #[track_caller]
    pub fn assert_reads(&self, key: &[u8], plan: (usize, Plan), reads: &Reads, what: &str) {
        let (o, plan) = plan;
        let p = self.page_of(o);
        match plan {
            Plan::Range(s, e) => assert_eq!(
                reads,
                &vec![(s, e - s)],
                "{what}: cold get of {}: §I.3.1 reads pages [{s}, {e}) in one read",
                show(key)
            ),
            Plan::KeyAlone => {
                assert!(
                    reads.first() == Some(&(p, 1)),
                    "{what}: cold get of {}: §I.3.1 reads key page {p} alone first, got {reads:?}",
                    show(key)
                );
                let vp = self.value_pages_of(key);
                let rest = &reads[1..];
                if vp.is_empty() {
                    assert!(
                        rest.is_empty(),
                        "{what}: cold get of {}: no value page to read, got {reads:?}",
                        show(key)
                    );
                } else if vp.windows(2).all(|w| w[1] == w[0] + 1) {
                    assert_eq!(
                        rest,
                        &[(vp[0], vp.len() as u32)],
                        "{what}: cold get of {}: then the value's {} contiguous page(s) from {} in \
                         one read (step 2: clusters at the read gap); all reads {reads:?}",
                        show(key),
                        vp.len(),
                        vp[0]
                    );
                } else {
                    let (lo, hi) = (vp[0], *vp.last().unwrap());
                    for &q in &vp {
                        assert!(
                            rest.iter().any(|&(s, n)| (s..s + n).contains(&q)),
                            "{what}: cold get of {}: value page {q} not read: {reads:?}",
                            show(key)
                        );
                    }
                    assert!(
                        rest.iter().all(|&(s, n)| s >= lo && s + n <= hi + 1),
                        "{what}: cold get of {}: a read outside the value's pages \
                         [{lo}, {hi}]: {reads:?}",
                        show(key)
                    );
                }
            }
        }
    }

    // ── scan spans (§I.3.2) ──

    /// Group `o`'s length in pages: its key page and its own pages.
    pub fn len_of(&self, o: usize) -> u32 {
        1 + self.run_of(o)
    }

    /// A span read of groups `lo..=hi`: from `lo`'s carried page (level 0's
    /// walk; its key page when there is none) through `hi`'s own pages.
    pub fn span(&self, lo: usize, hi: usize) -> (u32, u32) {
        let start = self.walk_carried(lo).unwrap_or(self.page_of(lo));
        let end = self.page_of(hi) + 1 + self.run_of(hi);
        (start, end - start)
    }

    /// The reads of an uncached forward scan from group `from` to the end
    /// (slice 041's adaptive rule: the first read one group, each next
    /// one twice as many, at most 64 pages of groups, a read holding whole
    /// groups), each a span from its first group's carried page.
    pub fn forward_reads(&self, from: usize) -> Reads {
        let n = self.level0.len();
        let (mut o, mut size, mut out) = (from, 1usize, Vec::new());
        while o < n {
            let (mut count, mut pages, mut e) = (0usize, 0u32, o);
            while e < n && count < size {
                let l = self.len_of(e);
                if count > 0 && pages + l > 64 {
                    break;
                }
                count += 1;
                pages += l;
                e += 1;
            }
            out.push(self.span(o, e - 1));
            o = e;
            size *= 2;
        }
        out
    }

    /// The reads of an uncached reverse scan from group `from` down
    /// (slice 048b R4: each read one ascending block that ends at the
    /// group needed, sized as forward), each a span from its first group's
    /// carried page.
    pub fn reverse_reads(&self, from: usize) -> Reads {
        let (mut o, mut size, mut out) = (from, 1usize, Vec::new());
        loop {
            let (mut count, mut pages, mut s) = (0usize, 0u32, o + 1);
            while s > 0 && count < size {
                let l = self.len_of(s - 1);
                if count > 0 && pages + l > 64 {
                    break;
                }
                count += 1;
                pages += l;
                s -= 1;
            }
            out.push(self.span(s, o));
            if s == 0 {
                break;
            }
            o = s - 1;
            size *= 2;
        }
        out
    }

    /// The value pages inside a read.
    pub fn value_pages_in(&self, r: (u32, u32)) -> u64 {
        (r.0..r.0 + r.1).filter(|&p| !self.is_key_page(p)).count() as u64
    }
}

pub fn show(k: &[u8]) -> String {
    String::from_utf8_lossy(k).into_owned()
}

// ───────────────────────────── fixtures ─────────────────────────────

/// The IL5 fixture's collision group: the first group number at or past
/// 5 whose 16 keys hold two with one tag, and those two entries.
pub fn collision_group() -> (usize, usize, usize) {
    for g in 5..10_000 {
        let tags: Vec<u8> = (0..16).map(|i| tag_of(&gkey(g, i))).collect();
        for a in 0..16 {
            for b in a + 1..16 {
                if tags[a] == tags[b] {
                    return (g, a, b);
                }
            }
        }
    }
    unreachable!("a tag collision among 16 keys")
}

/// The IL5 entries (see the module docs).
pub fn get_ins() -> Vec<In> {
    let (gc, a, _) = collision_group();
    let spec: Vec<(usize, Vec<(usize, usize)>)> = vec![
        (0, vec![(0, 5000)]),
        (1, vec![]),
        (2, vec![(3, 600)]),
        (3, vec![(0, 3000)]),
        (4, vec![(0, 3688), (9, 40_000)]),
        (gc, vec![(a, 1200)]),
    ];
    let mut seq = 1000;
    let mut mix = Mix(0x11_5001);
    spec.iter()
        .flat_map(|(g, r)| group(*g, r, &mut seq, &mut mix))
        .collect()
}

/// The IL5 fixture under `layout`, compacted to one bottom table (so it
/// can also be held as a shell).
pub fn fx_get_with(layout: ValueLayout) -> Fx {
    Fx::build("fx_get", &get_ins(), base_opts(layout), true)
}

/// The IL5 fixture (`max_back` 4), its layout asserted.
pub fn fx_get() -> Fx {
    let fx = fx_get_with(ilv(4));
    let kp: Vec<(u32, u32)> = fx.level0.clone();
    assert_eq!(
        kp,
        vec![(0, 2), (3, 0), (4, 0), (5, 1), (7, 10), (18, 1)],
        "fx_get: fixture: (key page, own pages)"
    );
    assert_eq!(fx.group_pages(), 20, "fx_get: fixture: group pages");
    assert_eq!(fx.recs[1], Rec::NoValue, "fx_get: fixture: K1's record");
    fx
}

/// Key `i` of the IL5 fixture's group `g` (the collision group is `5`).
pub fn get_key(g: usize, i: usize) -> Vec<u8> {
    if g == 5 {
        gkey(collision_group().0, i)
    } else {
        gkey(g, i)
    }
}

/// 255 keys `h{i:05}` in order, with pairwise distinct tags.
pub fn distinct_tag_keys() -> Vec<Vec<u8>> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for i in 0..100_000 {
        let k = format!("h{i:05}").into_bytes();
        if seen.insert(tag_of(&k)) {
            out.push(k);
            if out.len() == 255 {
                return out;
            }
        }
    }
    unreachable!("255 distinct tags")
}

/// The `0xFF` fixture: one key page of 255 600 B values with distinct
/// tags (lean pages, so the value heap's empty `vend` column is dropped).
pub fn fx_unlisted() -> Fx {
    let mut mix = Mix(0x11_5002);
    let ins: Vec<In> = distinct_tag_keys()
        .into_iter()
        .enumerate()
        .map(|(i, k)| put(&k, 2000 + i as u64, mix.bytes(600)))
        .collect();
    let mut o = base_opts(ilv(4));
    o.lean_pages = true;
    let fx = Fx::build("fx_unlisted", &ins, o, false);
    assert_eq!(
        fx.recs.first(),
        Some(&Rec::Unlisted),
        "fx_unlisted: fixture: the first key page's record is 0xFF (level 0: {:?})",
        fx.level0
    );
    assert_eq!(
        fx.read().entries.iter().filter(|e| e.page == 0).count(),
        255,
        "fx_unlisted: fixture: 255 entries on key page 0"
    );
    fx
}

/// `n` groups of four 4,121 B values (`fx_uniform`'s entries).
pub fn uniform_ins(n: usize) -> Vec<In> {
    let spec: Vec<Vec<(usize, usize)>> = (0..n)
        .map(|_| vec![(0, 4121), (1, 4121), (2, 4121), (3, 4121)])
        .collect();
    groups(&spec, 0x11_6001)
}

/// The uniform scan fixture under `layout`: `n` groups, compacted to one
/// bottom table when `compact`.
pub fn fx_uniform_with(n: usize, layout: ValueLayout, compact: bool) -> Fx {
    Fx::build("fx_uniform", &uniform_ins(n), base_opts(layout), compact)
}

/// The uniform scan fixture (`max_back` 4), its first groups asserted.
pub fn fx_uniform(n: usize, compact: bool) -> Fx {
    let fx = fx_uniform_with(n, ilv(4), compact);
    assert_eq!(fx.level0.len(), n, "fx_uniform: fixture: {n} key pages");
    assert_eq!(
        &fx.level0[..3],
        &[(0, 5), (6, 4), (11, 4)],
        "fx_uniform: fixture: the first groups"
    );
    let r = fx.read();
    assert!(
        r.keys[1..]
            .iter()
            .all(|k| k.head > 0 && k.page - k.base == 1),
        "fx_uniform: fixture: every range after the first continues the page right before \
         its key page"
    );
    fx
}

/// The IL7 entries (see the module docs), with tombstones at K1's e02-e04
/// when `tombstones`.
pub fn holes_ins(tombstones: bool) -> Vec<In> {
    let mut ins = groups(
        &[vec![(0, 5000)], vec![(1, 5000), (5, 5000), (9, 2000)]],
        0x11_7001,
    );
    if tombstones {
        for e in ins.iter_mut() {
            if [2usize, 3, 4].iter().any(|&i| e.key == gkey(1, i)) {
                *e = del(&e.key, e.seq);
            }
        }
    }
    ins
}

/// The IL7 fixture: flushed (L0) with tombstones, or compacted (no
/// tombstones, so it can be held as a shell).
pub fn fx_holes(tombstones: bool) -> Fx {
    let fx = Fx::build(
        "fx_holes",
        &holes_ins(tombstones),
        base_opts(ilv(4)),
        !tombstones,
    );
    assert_eq!(
        fx.level0,
        vec![(0, 2), (3, 3)],
        "fx_holes: fixture: (key page, own pages)"
    );
    for (i, pages) in [(1usize, vec![2u32, 4]), (5, vec![4, 5]), (9, vec![5, 6])] {
        assert_eq!(
            fx.value_pages_of(&gkey(1, i)),
            pages,
            "fx_holes: fixture: e{i:02}'s value pages"
        );
    }
    if tombstones {
        for i in 2..5 {
            assert_eq!(
                fx.entry(&gkey(1, i)).map(|e| e.code),
                Some(1),
                "fx_holes: fixture: e{i:02} is a tombstone in the table"
            );
        }
    }
    fx
}

// ───────────────────────────── the cache trace ─────────────────────────────

/// Starts recording the store's page cache.
pub fn trace_start(db: &Db) {
    db.page_cache().expect("a block cache").trace_start();
}

/// The class code of a cache key word: 0 key page, 1 value (or run) page,
/// 2 index page, 3 filter page.
pub fn class_of(index: u64) -> u8 {
    (index & 3) as u8
}

/// The inserts recorded since [`trace_start`] for table `file`, as
/// `(logical page, class code, priority)`, in order.
pub fn inserts(db: &Db, file: u64) -> Vec<(u32, u8, Priority)> {
    db.page_cache()
        .expect("a block cache")
        .trace_take()
        .into_iter()
        .filter(|e| e.file == file)
        .filter_map(|e| match e.kind {
            TraceKind::Insert(p, _) => Some(((e.index >> 2) as u32, class_of(e.index), p)),
            _ => None,
        })
        .collect()
}

/// Value-page hashes on this thread so far (the IL6 check counter).
pub fn hashes() -> u64 {
    gluon_storage::table2::ilv_value_hashes()
}

// ───────────────────────────── scans ─────────────────────────────

/// A forward `DbIter` scan from `seek` (`None`: the first key) to the end.
pub fn scan_fwd(db: &Db, seek: Option<&[u8]>) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut it = db.iter(IterOptions::default())?;
    match seek {
        Some(k) => it.seek(k)?,
        None => it.seek_to_first()?,
    }
    let mut out = Vec::new();
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next()?;
    }
    Ok(out)
}

/// A reverse `DbIter` scan from `seek` (`seek_for_prev`; `None`: the last
/// key) to the start, returned in reverse order.
pub fn scan_rev(db: &Db, seek: Option<&[u8]>) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut it = db.iter(IterOptions::default())?;
    match seek {
        Some(k) => it.seek_for_prev(k)?,
        None => it.seek_to_last()?,
    }
    let mut out = Vec::new();
    while it.valid() {
        out.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.prev()?;
    }
    Ok(out)
}

/// The model's pairs from `from` on (forward).
pub fn model_from(m: &Model, from: Option<&[u8]>) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter()
        .filter(|(k, _)| from.is_none_or(|f| k.as_slice() >= f))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// The model's pairs at or before `from`, newest key first.
pub fn model_back(m: &Model, from: Option<&[u8]>) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter()
        .rev()
        .filter(|(k, _)| from.is_none_or(|f| k.as_slice() <= f))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}
