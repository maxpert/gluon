//! Slice 040 (G3c), acceptance 5: the memory budget on table v2.
//!
//! - **Resident bytes are charged.** With every table loaded and nothing
//!   running (`Background::Inline`, between calls), the metadata share's
//!   live bytes are at least the sum of every live table's
//!   `Table2::resident_bytes()` (the table opened on its own, outside the
//!   engine) and at most [`TABLE_SLACK`] plus the footer's two keys more
//!   per table, for what the slice leaves open (the table and handle
//!   structs, the footer). Checked after flushes, after a compaction that
//!   removes tables, after a reopen, and with no table (0).
//! - **The large region's charge is visible and released.** A flush, and a
//!   compaction, of tables holding 70,000-byte values run on a second
//!   thread through an `Fs` that stops every append to a table file until
//!   the test thread has sampled `Db::memory_usage()`. The largest sampled
//!   `background.live` is at least the new table's large region
//!   (`large_pages × 4096`, the directory and padded segments: slice 038,
//!   ruling 11); after the call returns, `background.live` is 0.
//! - **Ledger invariants**, at every sample and every quiet point: each
//!   share's live bytes within its limit (metadata may pass only with
//!   `over` set), the block cache's live bytes equal `cache_usage()`, and
//!   the limits of the five shares (memtables, block cache, background,
//!   decoder pool, metadata) sum to the budget. The decoder pool (slice
//!   CC, C7) is a share of its own, taken from the metadata share's
//!   remainder at every open, codec or not.
//!
//! Before 040 every test fails at the v2 check (`assert_store_v2`).

mod g3c_util;

use std::io;
use std::path::Path;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use g3c_util::*;
use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::fs::control::CONTROL_CHARGE;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::table2::PAGE_SIZE;
use gluon_storage::{Db, Options};
use gluon_sys::StagingSlots;

/// Bytes per table the metadata share may count past `resident_bytes()`
/// and the footer's keys.
const TABLE_SLACK: u64 = 2048;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 2 << 20;
    o.table_bytes = 4 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.level_base_bytes = 64 << 20;
    o.block_cache_bytes = 1 << 20;
    o.background = Background::Inline;
    o
}

// ---------------------------------------------------------------------------
// Ledger checks

fn check_ledger(u: &MemoryUsage, db: &Db, quiet: bool, ctx: &str) {
    assert_eq!(
        u.memtables.limit
            + u.block_cache.limit
            + u.background.limit
            + u.decoder_pool.limit
            + u.metadata.limit,
        u.budget,
        "{ctx}: the shares' limits do not sum to the budget: {u:?}"
    );
    assert!(
        u.memtables.live <= u.memtables.limit,
        "{ctx}: memtables over: {u:?}"
    );
    assert!(
        u.block_cache.live <= u.block_cache.limit,
        "{ctx}: block cache over: {u:?}"
    );
    assert!(
        u.background.live <= u.background.limit,
        "{ctx}: background over: {u:?}"
    );
    assert!(
        u.decoder_pool.live <= u.decoder_pool.limit,
        "{ctx}: decoder pool over: {u:?}"
    );
    assert!(
        u.metadata.live <= u.metadata.limit || u.over,
        "{ctx}: metadata over its share without `over`: {u:?}"
    );
    if quiet {
        assert_eq!(
            u.block_cache.live,
            db.cache_usage(),
            "{ctx}: block cache live"
        );
        assert_eq!(
            u.background.live, 0,
            "{ctx}: background live with nothing running"
        );
    }
}

/// The I/O controller's state, charged to metadata at open while
/// `adaptive_io` is on (slice 046, ruling 9).
fn control_charge(o: &Options) -> u64 {
    if o.adaptive_io {
        CONTROL_CHARGE as u64
    } else {
        0
    }
}

/// Slice 058: the page cache's packed staging slots (`StagingSlots`,
/// `SLOTS` x `SLOT_BYTES`), charged to metadata at open while the cache
/// has a frame arena: `block_cache_bytes > 0` and `wire_frames`.
fn staging_charge(o: &Options) -> u64 {
    if o.block_cache_bytes > 0 && o.wire_frames {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    }
}

/// The metadata share's live bytes against the live tables' resident bytes
/// plus the controller's charge (`control`).
fn check_metadata(db: &Db, fs: &Arc<dyn Fs>, control: u64, ctx: &str) {
    let n = db
        .check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: load every table: {e}"));
    let ts = assert_store_v2(fs, ctx);
    assert_eq!(n as usize, ts.len(), "{ctx}: tables the version names");
    let resident: u64 = ts.iter().map(|t| t.table.resident_bytes()).sum::<u64>() + control;
    let slack: u64 = ts
        .iter()
        .map(|t| {
            let f = t.table.footer();
            TABLE_SLACK + (f.smallest.len() + f.largest.len()) as u64
        })
        .sum();
    let u = db.memory_usage();
    check_ledger(&u, db, true, ctx);
    assert!(!u.over, "{ctx}: fixture: metadata within its share");
    assert!(
        u.metadata.live >= resident,
        "{ctx}: metadata live {} below the {} tables' resident bytes plus the \
         controller's {control}: {resident}",
        u.metadata.live,
        ts.len()
    );
    assert!(
        u.metadata.live <= resident + slack,
        "{ctx}: metadata live {} above the {} tables' resident bytes plus the \
         controller's {control} ({resident}) plus {slack} of slack",
        u.metadata.live,
        ts.len()
    );
}

fn put_range(db: &Db, m: &mut Model, from: u32, to: u32, tag: u64) {
    for i in from..to {
        let k = format!("k{i:05}").into_bytes();
        let len = VALUE_LENS[(i as usize + tag as usize) % 4];
        let v = value(&k, tag, len);
        db.put(&k, &v).unwrap();
        m.insert(k, v);
    }
}

#[test]
fn every_open_tables_resident_bytes_are_charged() {
    for adaptive in [true, false] {
        charged_with(adaptive);
    }
}

/// With `adaptive_io` on, metadata also holds the controller's state
/// (`CONTROL_CHARGE`, slice 046 ruling 9); with it off, only tables.
fn charged_with(adaptive: bool) {
    let mut o = opts();
    o.adaptive_io = adaptive;
    // Slice 058: plus the page cache's staging slots.
    let control = control_charge(&o) + staging_charge(&o);
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let mut m = Model::new();
    let db = Db::open(Arc::clone(&fs), dir(), o.clone()).unwrap();
    assert_eq!(
        db.memory_usage().metadata.live,
        control,
        "adaptive_io {adaptive}: a new store holds no table, only its controller and staging slots"
    );
    for round in 0..4u64 {
        put_range(
            &db,
            &mut m,
            (round as u32) * 300,
            (round as u32) * 300 + 600,
            round,
        );
        db.flush().unwrap();
        check_metadata(
            &db,
            &fs,
            control,
            &format!("adaptive_io {adaptive}, after flush {round}"),
        );
    }
    db.compact().unwrap();
    check_metadata(
        &db,
        &fs,
        control,
        &format!("adaptive_io {adaptive}, after a compaction removed the L0 tables"),
    );
    check_all(&db, &m, &m.keys().cloned().collect::<Vec<_>>(), "reads");
    // Reads fill the block cache; the metadata charge does not move.
    check_metadata(
        &db,
        &fs,
        control,
        &format!("adaptive_io {adaptive}, after reads"),
    );
    db.close().unwrap();

    let db = Db::open(Arc::clone(&fs), dir(), o.clone()).unwrap();
    check_metadata(
        &db,
        &fs,
        control,
        &format!("adaptive_io {adaptive}, after a reopen"),
    );
    db.close().unwrap();
}

// ---------------------------------------------------------------------------
// The gate: stops appends to table files

#[derive(Debug, Default)]
struct GateState {
    armed: bool,
    posted: u64,
    released: u64,
    done: bool,
}

#[derive(Debug, Default)]
struct Gate {
    st: Mutex<GateState>,
    cv: Condvar,
}

impl Gate {
    /// On the writer's thread: waits until the test thread released this
    /// append.
    fn pass(&self) {
        let mut s = self.st.lock().unwrap();
        if !s.armed {
            return;
        }
        s.posted += 1;
        let me = s.posted;
        self.cv.notify_all();
        while s.armed && s.released < me {
            s = self.cv.wait(s).unwrap();
        }
    }

    /// On the test thread: waits for the next stopped append (`true`) or
    /// the end of the call (`false`).
    fn next(&self) -> bool {
        let mut s = self.st.lock().unwrap();
        loop {
            if s.posted > s.released {
                return true;
            }
            if s.done {
                return false;
            }
            s = self.cv.wait(s).unwrap();
        }
    }

    fn release(&self) {
        self.st.lock().unwrap().released += 1;
        self.cv.notify_all();
    }

    fn arm(&self) {
        let mut s = self.st.lock().unwrap();
        *s = GateState {
            armed: true,
            ..GateState::default()
        };
    }

    fn finish(&self) {
        let mut s = self.st.lock().unwrap();
        s.done = true;
        s.armed = false;
        self.cv.notify_all();
    }
}

/// Finishes the gate when dropped, so also when its thread unwinds: a
/// panic on either side of [`sampled`] opens the gate for the other, and
/// `thread::scope` joins and reports it instead of waiting forever.
struct FinishOnDrop<'a>(&'a Gate);

impl Drop for FinishOnDrop<'_> {
    fn drop(&mut self) {
        self.0.finish();
    }
}

#[derive(Debug, Clone)]
struct GateFs {
    sim: SimFs,
    gate: Arc<Gate>,
}

#[derive(Debug)]
struct GateWritable {
    inner: Box<dyn WritableFile>,
    gate: Option<Arc<Gate>>,
}

impl WritableFile for GateWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        if let Some(g) = &self.gate {
            g.pass();
        }
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for GateFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.sim.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.sim.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.sim.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Box::new(GateWritable {
            inner: self.sim.create(path)?,
            gate: table.then(|| Arc::clone(&self.gate)),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.sim.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.sim.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.sim.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.sim.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.sim.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.sim.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.sim.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.sim.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.sim.lock_existing(path)
    }
}

/// Runs `call` on a second thread with every table append stopped until
/// `db.memory_usage()` is sampled; returns the samples.
fn sampled(
    db: &Db,
    gate: &Gate,
    call: impl FnOnce(&Db) -> gluon_storage::Result<()> + Send,
    ctx: &str,
) -> Vec<MemoryUsage> {
    gate.arm();
    let mut samples = Vec::new();
    thread::scope(|s| {
        let h = s.spawn(|| {
            let _finish = FinishOnDrop(gate);
            call(db)
        });
        let _finish = FinishOnDrop(gate);
        while gate.next() {
            let u = db.memory_usage();
            check_ledger(&u, db, false, &format!("{ctx}, sample {}", samples.len()));
            samples.push(u);
            gate.release();
        }
        h.join()
            .unwrap_or_else(|_| panic!("{ctx}: the call panicked"))
            .unwrap_or_else(|e| panic!("{ctx}: {e}"));
    });
    samples
}

/// The large region bytes of the tables that are live now and were not in
/// `before`.
fn new_large_bytes(fs: &Arc<dyn Fs>, before: &[u64], ctx: &str) -> Vec<u64> {
    assert_store_v2(fs, ctx)
        .iter()
        .filter(|t| !before.contains(&t.meta.number))
        .map(|t| u64::from(t.table.footer().large_pages) * PAGE_SIZE as u64)
        .collect()
}

fn numbers(fs: &Arc<dyn Fs>) -> Vec<u64> {
    live_tables(fs)
        .unwrap()
        .into_iter()
        .map(|(_, m)| m.number)
        .collect()
}

fn check_large_charge(samples: &[MemoryUsage], large: &[u64], db: &Db, ctx: &str) {
    let want = large.iter().copied().max().unwrap_or(0);
    assert!(
        want > 0,
        "{ctx}: fixture: the new tables have no large region"
    );
    let peak = samples.iter().map(|u| u.background.live).max().unwrap_or(0);
    assert!(
        peak >= want,
        "{ctx}: the background share peaked at {peak} over {} table appends; the new \
         table's large region is {want} bytes and is charged there while it is buffered",
        samples.len()
    );
    let u = db.memory_usage();
    check_ledger(&u, db, true, &format!("{ctx}, after the call"));
}

#[test]
fn the_large_region_charge_is_visible_during_flush_and_compaction_and_released() {
    let sim = SimFs::new();
    let gate = Arc::new(Gate::default());
    let fs: Arc<dyn Fs> = Arc::new(GateFs {
        sim: sim.clone(),
        gate: Arc::clone(&gate),
    });
    let db = Db::open(Arc::clone(&fs), dir(), opts()).unwrap();
    let mut m = Model::new();
    for round in 0..2u64 {
        for i in 0..12u32 {
            let k = format!("big{i:03}").into_bytes();
            let v = value(&k, round, 70_000);
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        put_range(&db, &mut m, 0, 200, round);

        let ctx = format!("flush {round}");
        let before = numbers(&fs);
        let samples = sampled(&db, &gate, |d| d.flush(), &ctx);
        let large = new_large_bytes(&fs, &before, &ctx);
        check_large_charge(&samples, &large, &db, &ctx);
    }

    let ctx = "compaction of two L0 tables with large values";
    let before = numbers(&fs);
    let samples = sampled(&db, &gate, |d| d.compact(), ctx);
    let large = new_large_bytes(&fs, &before, ctx);
    check_large_charge(&samples, &large, &db, ctx);
    check_all(&db, &m, &m.keys().cloned().collect::<Vec<_>>(), ctx);
    check_metadata(
        &db,
        &fs,
        control_charge(&opts()) + staging_charge(&opts()),
        ctx,
    );
    db.close().unwrap();
}
