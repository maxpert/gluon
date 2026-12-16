//! Slice 049d §4.7 (charges; 049a low 2 and G2): the named test of
//! `tests/rdel_e2e_charge.rs`, shared with `tests/rdel_e2e_canary.rs`
//! (`RdEngineChargeAfterDecode`).
//!
//! Included by path in a binary that also includes 049a's counting
//! allocator (`rdel_fmt_util/alloc.rs`, which installs the global
//! allocator):
//!
//! ```ignore
//! #[path = "rdel_fmt_util/alloc.rs"]
//! mod alloc;
//! #[path = "rdel_e2e_util/charge_cases.rs"]
//! mod charge_cases;
//! ```
//!
//! **The method.** Every table load reads the table's tail (its last two
//! pages) and then its region or section; the list is decoded after that
//! second read. A wrapper file system ([`ProbeFs`]) records, at each read
//! of a table file on the test thread, the store's metadata share
//! (`memory_usage().metadata.live`) and what this thread allocated since
//! the previous read (049a's counting allocator). The store runs
//! `Background::Manual`, so every load runs on the test thread. For each
//! loaded table with a section of `rd_fragments`, `rd_seqs` and
//! `rd_key_bytes`:
//!
//! - between the tail read and the region (or section) read, the metadata
//!   share grew by at least `FragList::column_bytes` of those totals: the
//!   list's charge is held before the read whose bytes it decodes;
//! - nothing allocated in that window is as large as the list's key block,
//!   and it is less than the list's columns: no byte of the list exists
//!   yet.
//!
//! On `main` the third load (a compaction output registered `whole` that
//! does not fit) decodes first and charges after (`table_cache.rs`'s
//! `!fits && whole` path): its window shows no growth.

#![allow(dead_code)]

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, Weak};
use std::thread::{self, ThreadId};

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::range_del::FragList;
use gluon_storage::{Db, Options};

use crate::alloc;
use crate::rdel_e2e_util::check::{self, At};
use crate::rdel_e2e_util::disk;
use crate::rdel_e2e_util::model::{Model, Op};
use crate::rdel_e2e_util::{dir, small, write};

/// One read of a table file on the probed thread.
#[derive(Debug, Clone)]
pub struct Ev {
    pub number: u64,
    pub offset: u64,
    pub len: usize,
    /// `memory_usage().metadata.live` at the read.
    pub live: u64,
    /// Bytes this thread allocated since the previous probed read (or the
    /// start), and the largest single allocation.
    pub allocs: (u64, u64),
}

#[derive(Debug, Default)]
pub struct Probe {
    db: Mutex<Option<Weak<Db>>>,
    thread: Mutex<Option<ThreadId>>,
    armed: AtomicBool,
    events: Mutex<Vec<Ev>>,
}

impl Probe {
    fn on_read(&self, number: u64, offset: u64, len: usize) {
        if !self.armed.load(Ordering::Acquire)
            || *self.thread.lock().unwrap() != Some(thread::current().id())
        {
            return;
        }
        let allocs = alloc::take();
        alloc::disarm();
        let db = self.db.lock().unwrap().as_ref().and_then(Weak::upgrade);
        let live = db.map_or(0, |d| d.memory_usage().metadata.live);
        self.events.lock().unwrap().push(Ev {
            number,
            offset,
            len,
            live,
            allocs,
        });
        alloc::arm();
    }
}

/// A `SimFs` whose table files report their reads to a [`Probe`].
#[derive(Debug, Clone)]
pub struct ProbeFs {
    pub inner: SimFs,
    pub probe: Arc<Probe>,
}

#[derive(Debug)]
struct ProbeFile {
    inner: Arc<dyn ReadableFile>,
    number: Option<u64>,
    probe: Arc<Probe>,
}

impl ReadableFile for ProbeFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if let Some(n) = self.number {
            self.probe.on_read(n, offset, buf.len());
        }
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        if let Some(n) = self.number {
            self.probe.on_read(n, offset, len);
        }
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

fn table_number(path: &Path) -> Option<u64> {
    let name = path.file_name()?.to_str()?;
    let hex = name.strip_suffix(".gtb")?;
    u64::from_str_radix(hex, 16).ok()
}

impl Fs for ProbeFs {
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
        Ok(Arc::new(ProbeFile {
            inner: self.inner.open(path)?,
            number: table_number(path),
            probe: Arc::clone(&self.probe),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, d: &Path) -> io::Result<Vec<String>> {
        self.inner.list(d)
    }
    fn sync_dir(&self, d: &Path) -> io::Result<()> {
        self.inner.sync_dir(d)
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
    fn io_clock(&self) -> Option<Arc<dyn gluon_storage::fs::IoClock>> {
        self.inner.io_clock()
    }
}

/// Runs `op` with the probe armed on this thread; the table reads it made.
pub fn probed<T>(probe: &Probe, op: impl FnOnce() -> T) -> (T, Vec<Ev>) {
    probe.events.lock().unwrap().clear();
    *probe.thread.lock().unwrap() = Some(thread::current().id());
    alloc::arm();
    probe.armed.store(true, Ordering::Release);
    let r = op();
    probe.armed.store(false, Ordering::Release);
    alloc::disarm();
    let ev = std::mem::take(&mut *probe.events.lock().unwrap());
    (r, ev)
}

/// The charge-before-decode check of one load (module docs): the first
/// two reads of `number` in `ev` (its tail, then its region or section).
#[track_caller]
pub fn charged_before_decode(ev: &[Ev], number: u64, totals: (u64, u64, u64), what: &str) {
    let reads: Vec<&Ev> = ev.iter().filter(|e| e.number == number).collect();
    assert!(
        reads.len() >= 2,
        "{what}: table {number} was read {} times (want its tail, then its region or \
         section): {reads:?}",
        reads.len()
    );
    let (tail, region) = (reads[0], reads[1]);
    let (fragments, seqs, key_bytes) = totals;
    let col = FragList::column_bytes(fragments, seqs, key_bytes);
    let grew = region.live.saturating_sub(tail.live);
    assert!(
        grew >= col,
        "{what}: table {number}: the metadata share grew by {grew} B between its tail read \
         (live {}) and its region read (live {}); the list's columns are {col} B \
         (column_bytes({fragments}, {seqs}, {key_bytes})): the list is decoded before its \
         charge is held",
        tail.live,
        region.live
    );
    let (bytes, largest) = region.allocs;
    assert!(
        bytes < col && largest < key_bytes,
        "{what}: table {number}: {bytes} B allocated (largest {largest}) before the region \
         read: the list ({col} column bytes, a key block of {key_bytes}) exists before its \
         read"
    );
}

/// After a load: the metadata share's live bytes equal the sum of every
/// loaded table's charge (no iterator, builder or job is live), and each
/// table with a section is charged at least its list's columns.
#[track_caller]
pub fn metadata_is_the_tables(db: &Db, fs: &SimFs, base: u64, what: &str) {
    let charges = db.table_charges();
    let sum: u64 = charges.iter().map(|c| c.charge).sum();
    let live = db.memory_usage().metadata.live;
    assert_eq!(
        live,
        base + sum,
        "{what}: metadata.live against the empty store's {base} B plus the tables' charges \
         {charges:?}"
    );
    for (_, t) in disk::tables(fs) {
        let Some(c) = charges.iter().find(|c| c.number == t.number) else {
            continue;
        };
        if let Some(tot) = totals(fs, &t) {
            let col = FragList::column_bytes(tot.0, tot.1, tot.2);
            assert!(
                c.charge >= col,
                "{what}: table {} charged {} B, below its list's columns {col} B",
                t.number,
                c.charge
            );
        }
    }
}

/// `(rd_fragments, rd_seqs, rd_key_bytes)` of a table's footer.
pub fn totals(fs: &SimFs, t: &gluon_storage::manifest::TableMeta) -> Option<(u64, u64, u64)> {
    let f = disk::open_table(fs, t).footer().clone();
    f.rd.map(|r| (u64::from(r.fragments), u64::from(r.seqs), r.key_bytes))
}

fn opts(metadata_limit: Option<u64>) -> Options {
    let mut o = small(Background::Manual);
    o.memtable_bytes = 8 << 20;
    o.memtable_range_del_bytes = 1 << 20;
    o.wal_segment_bytes = 8 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.level_base_bytes = 1 << 40;
    o.metadata_limit = metadata_limit;
    o
}

fn open_probed(metadata_limit: Option<u64>) -> (SimFs, Arc<Probe>, Arc<Db>) {
    let fs = SimFs::new();
    let probe = Arc::new(Probe::default());
    let pfs: Arc<dyn Fs> = Arc::new(ProbeFs {
        inner: fs.clone(),
        probe: Arc::clone(&probe),
    });
    let db = Arc::new(
        Db::open(pfs, dir(), opts(metadata_limit)).unwrap_or_else(|e| panic!("open: {e}")),
    );
    *probe.db.lock().unwrap() = Some(Arc::downgrade(&db));
    (fs, probe, db)
}

/// 1,500 disjoint range deletes `[rNNNNNNa, rNNNNNNb)` beside puts of
/// `rNNNNNNc`: a list whose columns (about 80 KiB) dwarf a load's other
/// allocations.
fn fill(db: &Db, m: &mut Model, tag: u64) {
    for i in 0..1500u64 {
        let s = format!("r{:06}a", i + tag * 10_000).into_bytes();
        let e = format!("r{:06}b", i + tag * 10_000).into_bytes();
        let k = format!("r{:06}c", i + tag * 10_000).into_bytes();
        write(
            db,
            m,
            &[Op::Put(k, b"v".to_vec()), Op::Range(s, Some(e))],
            false,
            "fill",
        );
    }
}

fn newest(fs: &SimFs, level: usize) -> gluon_storage::manifest::TableMeta {
    disk::tables(fs)
        .into_iter()
        .filter(|(l, _)| *l == level)
        .map(|(_, t)| t)
        .max_by_key(|t| t.number)
        .unwrap_or_else(|| panic!("no table at L{level}"))
}

/// §4.7 `engine_charges_before_section_decode`: four loads through `Db`
/// (`Manual`, so each runs on the test thread), each checked by
/// [`charged_before_decode`] and [`metadata_is_the_tables`]:
///
/// 1. an L0 Full load (a flush registers its table);
/// 2. a deeper Full load that fits (a compaction output registered
///    `whole`, the metadata share roomy);
/// 3. a compaction output registered `whole` that does not fit (the
///    metadata share capped at 1 byte: low 2's path, which fails on
///    `main`);
/// 4. a shell load (that store's L1 table, after the table cache is
///    emptied, read by a `get`).
///
/// A snapshot is held from the open (slice 049e): with none, the
/// compaction into the bottom would drop every fragment.
pub fn engine_charges_before_section_decode() {
    for (case, limit) in [("roomy", None), ("capped", Some(1u64))] {
        let (fs, probe, db) = open_probed(limit);
        // Slice 049e (§5.10): a snapshot from the open keeps every fragment
        // above `oldest`, so the compaction's output (the bottom) still has
        // a section to load.
        let snap = db.snapshot();
        let mut m = Model::default();
        // The empty store's metadata (no table loaded).
        let base = db.memory_usage().metadata.live;
        fill(&db, &mut m, 0);
        // 1. L0 Full.
        let (r, ev) = probed(&probe, || db.flush());
        r.unwrap_or_else(|e| panic!("{case}: flush: {e}"));
        let t = newest(&fs, 0);
        let tot = totals(&fs, &t).expect("the flushed table has a section");
        charged_before_decode(
            &ev,
            t.number,
            tot,
            &format!("{case}: 1. L0 Full load (flush)"),
        );
        metadata_is_the_tables(&db, &fs, base, &format!("{case}: after the flush"));
        // 2 (roomy) or 3 (capped): a compaction output registered whole.
        let (r, ev) = probed(&probe, || db.compact());
        r.unwrap_or_else(|e| panic!("{case}: compact: {e}"));
        let t = newest(&fs, 1);
        let tot = totals(&fs, &t).expect("the output has a section");
        let what = if limit.is_none() {
            "2. a deeper Full load that fits (an output registered whole)"
        } else {
            "3. an output registered whole that does not fit (low 2)"
        };
        charged_before_decode(&ev, t.number, tot, &format!("{case}: {what}"));
        metadata_is_the_tables(&db, &fs, base, &format!("{case}: after the compaction"));
        check::full(
            &db,
            &m,
            At::latest(&db),
            &format!("{case}: after the compaction"),
        );
        if limit.is_some() {
            // 4. A shell load. The walks above may already have evicted the
            // L1 table (each open `DbIter`'s charge presses the 1-byte
            // share), so what is pinned is the state, not who unloaded it:
            // after the cache is emptied the table is not loaded, and the
            // probed `get` loads it (its load count rises).
            db.empty_table_cache();
            let resident: Vec<_> = db
                .table_charges()
                .into_iter()
                .filter(|c| c.number == t.number)
                .collect();
            assert!(
                resident.is_empty(),
                "{case}: the L1 table {} is still loaded after the cache is emptied: \
                 {resident:?}",
                t.number
            );
            let loads = |db: &Db| db.table_load_counts().get(&t.number).copied().unwrap_or(0);
            let before = loads(&db);
            let (r, ev) = probed(&probe, || db.get(b"r000700a5"));
            assert_eq!(r.unwrap(), None, "{case}: a key under a range delete");
            assert!(
                loads(&db) > before,
                "{case}: 4. the get loads the L1 table {} (loads {before} -> {})",
                t.number,
                loads(&db)
            );
            charged_before_decode(&ev, t.number, tot, &format!("{case}: 4. a shell load"));
            metadata_is_the_tables(&db, &fs, base, &format!("{case}: after the shell load"));
        }
        drop(snap);
    }
}
