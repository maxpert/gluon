//! Slice 049d, the M-B conflict ruling (c) (added by the implementer): the
//! carry's borrow evicts unpinned table-cache residents nobody holds, the
//! way any metadata growth makes room, and the carry succeeds where it
//! fits only by evicting.
//!
//! `carry_borrow_evicts_idle_residents`: `Manual`, no snapshot, a 10 MiB
//! metadata share. L1 holds 3,000,000 small keys, whose tables' Full
//! metadata (about 20 MiB) is twice the share; gets load and promote them
//! until the share is full, mostly of unpinned residents nobody holds. L0
//! then holds one fragment of `Q` sequences, under a snapshot (slice 049e,
//! §5.10: a fragment is never split, so a streaming merge holds its list
//! whole; 049d had `N` disjoint deletes), in its own key range, so the L0
//! pick takes no L1 table. The merged list alone is more than the
//! background share less the compaction's term (the fallback) plus the
//! metadata share's unused bytes, so without eviction the carry is
//! refused. `compact()` must succeed with no refusal and with residents
//! demoted or evicted; every table file create, append and sync during it
//! samples the store: the metadata share within its limit, the background
//! share within its limit and the total within the budget. Every read path
//! then matches the model.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_carry_evict`.

mod rdel_e2e_util;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use gluon_storage::budget::{MemoryUsage, reserve_terms};
use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, WritableFile};
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::{Db, Options, WriteBatch};

use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::model::{Model, Op};
use rdel_e2e_util::{dir, write};

const MIB: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// A wrapper file system that samples the store at table file I/O

/// The peaks the samples saw while armed.
#[derive(Default, Clone, Debug)]
struct Peaks {
    samples: u64,
    meta: u64,
    meta_at: String,
    bg: u64,
    bg_at: String,
    total: u64,
    total_at: String,
}

#[derive(Default)]
struct Probe {
    db: Mutex<Option<Weak<Db>>>,
    armed: AtomicBool,
    peaks: Mutex<Peaks>,
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

fn total(u: &MemoryUsage) -> u64 {
    u.memtables.live + u.block_cache.live + u.background.live + u.metadata.live
}

impl Probe {
    fn sample(&self, at: &str) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        let Some(db) = self.db.lock().unwrap().as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let u = db.memory_usage();
        drop(db);
        let mut p = self.peaks.lock().unwrap();
        p.samples += 1;
        if u.metadata.live > p.meta {
            p.meta = u.metadata.live;
            p.meta_at = at.to_owned();
        }
        if u.background.live > p.bg {
            p.bg = u.background.live;
            p.bg_at = at.to_owned();
        }
        let t = total(&u);
        if t > p.total {
            p.total = t;
            p.total_at = at.to_owned();
        }
    }
}

#[derive(Debug, Clone)]
struct ProbeFs {
    inner: SimFs,
    probe: Arc<Probe>,
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

#[derive(Debug)]
struct ProbeWriter {
    inner: Box<dyn WritableFile>,
    probe: Arc<Probe>,
    name: String,
}

impl WritableFile for ProbeWriter {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.probe.sample(&format!("append to {}", self.name));
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.probe.sample(&format!("sync of {}", self.name));
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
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
        if !is_table(path) {
            return self.inner.create(path);
        }
        let name = path.display().to_string();
        self.probe.sample(&format!("create of {name}"));
        let inner = self.inner.create(path)?;
        Ok(Box::new(ProbeWriter {
            inner,
            probe: Arc::clone(&self.probe),
            name,
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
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
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

/// Runs `f` on its own thread and waits for it at most `limit` (a
/// condition wait, not a sleep).
fn watch(name: &str, limit: Duration, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = channel();
    let t0 = Instant::now();
    std::thread::Builder::new()
        .name(format!("watched: {name}"))
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            let _ = tx.send(r);
        })
        .unwrap();
    match rx.recv_timeout(limit) {
        Ok(Ok(())) => eprintln!("{name}: done in {:?}", t0.elapsed()),
        Ok(Err(e)) => panic!("{name}: {}", rdel_e2e_util::panic_text(&*e)),
        Err(RecvTimeoutError::Timeout) => panic!("{name}: blocked for {limit:?} (a hang)"),
        Err(RecvTimeoutError::Disconnected) => panic!("{name}: the thread vanished"),
    }
}

// ---------------------------------------------------------------------------
// The fixture

/// L1 keys: `b{i:010}`.
fn bkey(i: u64) -> Vec<u8> {
    format!("b{i:010}").into_bytes()
}

/// The 10-byte key `d{i:08}{c}`.
fn dkey(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("d{i:08}").into_bytes();
    k.push(c);
    k
}

const L1_KEYS: u64 = 3_000_000;
/// Every 100th of `N` keys is put beside the fragment (049d's spot keys).
const N: u64 = 40_000;
/// The fragment's sequences (about 2.7 MiB of list).
const Q: u64 = 340_000;
const META_LIMIT: u64 = 10 * MIB;

fn opts() -> Options {
    let mut o = Options::default();
    o.background = Background::Manual;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    // Everything stays in L1.
    o.level_base_bytes = 1 << 40;
    o.memtable_range_del_bytes = 256 << 10;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(META_LIMIT);
    o.reserve_bytes = Some(0);
    o
}

/// The (c) case: see the module docs.
#[test]
fn carry_borrow_evicts_idle_residents() {
    let name = "M-B (c): the carry's borrow evicts idle residents";
    watch(name, Duration::from_secs(120), move || {
        let ctx = name;
        let o = opts();
        let (_, comp_term) = reserve_terms(&o);
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let pfs: Arc<dyn Fs> = Arc::new(ProbeFs {
            inner: fs.clone(),
            probe: Arc::clone(&probe),
        });
        let db = Arc::new(
            Db::open(pfs, dir(), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}")),
        );
        *probe.db.lock().unwrap() = Some(Arc::downgrade(&db));
        let mut m = Model::default();

        // L1: many small keys, so their tables' metadata is far above the
        // share.
        for c in 0..L1_KEYS / 1_000 {
            let ops: Vec<Op> = (c * 1_000..(c + 1) * 1_000)
                .map(|i| Op::Put(bkey(i), b"v".to_vec()))
                .collect();
            write(&db, &mut m, &ops, false, ctx);
            if c % 50 == 49 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            if c % 1_000 == 999 {
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
        }
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        // Gets load and promote the L1 tables until the share is full.
        for _ in 0..2 {
            for i in (0..L1_KEYS).step_by(53) {
                assert_eq!(
                    db.get(&bkey(i)).unwrap().as_deref(),
                    Some(&b"v"[..]),
                    "{ctx}: L1 key {i}"
                );
            }
        }

        // L0: `N` disjoint deletes, with a covered key and a live one
        // beside every 100th.
        for i in (0..N).step_by(100) {
            write(
                &db,
                &mut m,
                &[Op::Put(dkey(i, b'a'), b"dead".to_vec())],
                false,
                ctx,
            );
            write(
                &db,
                &mut m,
                &[Op::Put(dkey(i, b'c'), b"live".to_vec())],
                false,
                ctx,
            );
        }
        // Slice 049e (§5.10, ruling 1): one fragment `[d0a, d0b)` of `Q`
        // sequences (identical deletes) under a snapshot: a fragment is
        // never split, so even a streaming merge holds its list whole (049d's
        // `N` disjoint deletes are carried a piece at a time, and with no
        // snapshot GC drops them). The model records the newest delete
        // alone: reads at the latest sequence see only it.
        let _snap = db.snapshot();
        let mut b = WriteBatch::new();
        for _ in 0..1_000 {
            b.delete_range(&dkey(0, b'a'), Some(&dkey(0, b'b')));
        }
        let mut last = 0;
        for j in 0..Q / 1_000 {
            last = db
                .write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: delete batch {j}: {e}"));
            // 30,000 sequences a memtable, below its 256 KiB list cap.
            if j % 30 == 29 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
        }
        m.apply(&Op::Range(dkey(0, b'a'), Some(dkey(0, b'b'))), last);
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        // Fill the room the flushes left with residents again.
        for i in (0..L1_KEYS).step_by(53) {
            db.get(&bkey(i)).unwrap();
        }

        // Preconditions.
        let merged = {
            let mut b = FragListBuilder::with_capacity(1, Q as usize, 20);
            let seqs: Vec<u64> = (0..Q).rev().map(|i| last - (Q - 1) + i).collect();
            b.push(&dkey(0, b'a'), Some(&dkey(0, b'b')), &seqs)
                .unwrap_or_else(|e| panic!("{ctx}: fixture: push: {e:?}"));
            b.finish().memory_bytes()
        };
        let shape = db.shape();
        let u = db.memory_usage();
        let charges = db.table_charges();
        let idle: u64 = charges.iter().filter(|c| !c.pinned).map(|c| c.charge).sum();
        let pinned: u64 = charges.iter().filter(|c| c.pinned).map(|c| c.charge).sum();
        let unused = u.metadata.limit.saturating_sub(u.metadata.live);
        let fallback = u.background.limit.saturating_sub(comp_term);
        let stats0 = db.table_cache_stats();
        eprintln!(
            "{ctx}: shape {:?}; merged list {merged} B; metadata {} of {} B ({unused} B \
             unused; {idle} B unpinned residents, {pinned} B pinned); background {} B, \
             fallback {fallback} B (compaction term {comp_term} B); {stats0:?}",
            shape.tables, u.metadata.live, u.metadata.limit, u.background.limit
        );
        let l0 = shape.tables.first().copied().unwrap_or(0);
        assert!(l0 >= 5, "{ctx}: fixture: {l0} L0 tables");
        assert_eq!(u.background.live, 0, "{ctx}: fixture: no background charge");
        assert!(
            merged > fallback + unused,
            "{ctx}: fixture: the merged list ({merged} B) fits the fallback ({fallback} B) \
             with the metadata share's unused bytes ({unused} B): no eviction needed"
        );
        assert!(
            idle >= merged + MIB,
            "{ctx}: fixture: the unpinned residents ({idle} B) do not leave room for the \
             carry ({merged} B) and the outputs"
        );

        // The L0 compaction, sampled.
        probe.armed.store(true, Ordering::Release);
        let r = db.compact();
        probe.armed.store(false, Ordering::Release);
        let p = probe.peaks.lock().unwrap().clone();
        let after = db.memory_usage();
        let stats1 = db.table_cache_stats();
        let carried: u64 = db
            .range_del_stats()
            .tables
            .iter()
            .map(|t| t.rd_max_seq - t.rd_min_seq + 1)
            .max()
            .unwrap_or(0);
        eprintln!(
            "{ctx}: compact: {r:?}; peaks {p:?}; after {after:?}; {stats1:?}; {carried} \
             sequences carried; shape {:?}",
            db.shape().tables
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        assert_eq!(after.carry_refusals, 0, "{ctx}: the carry was refused");
        assert!(
            carried >= Q,
            "{ctx}: the fragment's sequences span {carried}, fewer than its {Q}"
        );
        assert_eq!(
            db.shape().tables.first().copied().unwrap_or(0),
            0,
            "{ctx}: L0 compacted"
        );
        let freed = (stats1.demotions - stats0.demotions)
            + (stats1.shell_evictions - stats0.shell_evictions);
        assert!(freed > 0, "{ctx}: no resident was demoted or evicted");
        assert!(p.samples > 0, "{ctx}: no sample during the compaction");
        assert!(
            p.meta <= u.metadata.limit,
            "{ctx}: the metadata share held {} B (at {}), over its {} B limit",
            p.meta,
            p.meta_at,
            u.metadata.limit
        );
        assert!(
            p.bg <= u.background.limit,
            "{ctx}: the background share held {} B (at {}), over its {} B limit",
            p.bg,
            p.bg_at,
            u.background.limit
        );
        assert!(
            p.total <= u.budget,
            "{ctx}: {} B live (at {}), over the {} B budget",
            p.total,
            p.total_at,
            u.budget
        );
        assert!(
            !after.over,
            "{ctx}: metadata over its share after: {after:?}"
        );

        // Reads match the model.
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: after compact"));
    });
}
