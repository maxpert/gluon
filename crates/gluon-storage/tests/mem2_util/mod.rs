//! Shared support for slice MEM-2's tests (`tests/mem2_*.rs`,
//! `the design notes`): a table build holds no large
//! value (over 65,536 B) in RAM. Binaries that include this module also
//! include `bg_util`.
//!
//! | File | Part | |
//! |---|---|---|
//! | `mem2_compaction.rs` | A | a compaction's memory; a damaged large value; the input reads of `finish` |
//! | `mem2_flush.rs` | B | a flush's memory; the memtable cursor; the WAL record buffer |
//! | `mem2_overlap.rs` | A and B | a flush and a compaction at once, ledger and heap |
//! | `mem2_guards.rs` | both keep it green | table bytes, versions |
//! | `mem2_crash.rs` | both keep it green | power cuts while `finish` copies |
//!
//! # What is observed, and when
//!
//! The ledger has no public hook at each charge (its peak, `Ledger::
//! background_peak`, is crate-private), so [`Watch`] reads
//! `Db::memory_usage()` before **every file operation**, on the thread that
//! does it. A builder's charge changes between two of them only as it takes
//! entries, and it is largest at the first appends of `finish`, which are
//! file operations. The counting allocator ([`heap`]) sees every allocation.

#![allow(dead_code)]

pub mod heap;

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use gluon_storage::budget::MemoryUsage;
use gluon_storage::compress::CompressionOptions;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimRng};
use gluon_storage::{Db, Options};

use crate::bg_util::{Ev, HookFs};

pub const KIB: u64 = 1 << 10;
pub const MIB: u64 = 1 << 20;
/// A segment of a large value: 64 KiB, hashed whole.
pub const SEGMENT: usize = 65_536;
/// The segments one directory page names (`page::DIR_ENTRIES`).
pub const DIR_ENTRIES: usize = 509;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ───────────────────────────── data ─────────────────────────────

pub fn key(i: u64) -> Vec<u8> {
    format!("mem2/{i:08}").into_bytes()
}

/// `len` incompressible bytes fixed by `tag`.
pub fn noise(tag: u64, len: usize) -> Vec<u8> {
    let mut r = SimRng::new(tag ^ 0x4D45_4D32);
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        v.extend_from_slice(&r.next_u64().to_le_bytes());
    }
    v.truncate(len);
    v
}

/// The newest value of each key, as what [`noise`] makes it from, so that a
/// test holds no copy of the data.
pub type Model = BTreeMap<u64, (u64, usize)>;

#[track_caller]
pub fn check_gets(db: &Db, m: &Model, ctx: &str) {
    for (&i, &(tag, len)) in m {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert!(
            got.as_deref() == Some(&noise(tag, len)[..]),
            "{ctx}: key {i}: got {:?} B, want the {len} B of tag {tag}",
            got.as_ref().map(Vec::len)
        );
    }
}

// ───────────────────────────── stores ─────────────────────────────

/// The scaled store: 8 MiB memtables and tables, so a table's large region
/// is above the background share (about 6 MiB with no codec), as it is at
/// the defaults (64 MiB against 37.1). `Manual`, so that each job runs on a
/// thread the test chooses; no block cache; no `RESERVE`.
pub fn opts() -> Options {
    let mut o = Options::default();
    o.background = Background::Manual;
    o.compression = CompressionOptions::off();
    o.memtable_bytes = 8 << 20;
    o.table_bytes = 8 << 20;
    o.wal_segment_bytes = 16 << 20;
    o.max_imms = 2;
    o.l0_compaction_trigger = 3;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 30;
    o.block_cache_bytes = 0;
    o.reserve_bytes = Some(0);
    o
}

pub fn open(fs: &Arc<HookFs>, dir: &Path, o: &Options) -> Arc<Db> {
    let fs: Arc<dyn Fs> = fs.clone();
    Arc::new(Db::open(fs, dir, o.clone()).unwrap_or_else(|e| panic!("open: {e}")))
}

/// Closes the store: the test holds the last `Arc`.
#[track_caller]
pub fn close(db: Arc<Db>, ctx: &str) {
    Arc::try_unwrap(db)
        .unwrap_or_else(|_| panic!("{ctx}: test bug: the store is still shared"))
        .close()
        .unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

/// Writes only large values, of a length in `lens`, over `keys` keys.
pub struct Load {
    rng: SimRng,
    keys: u64,
    lens: (usize, usize),
    tag: u64,
    pub model: Model,
}

impl Load {
    pub fn new(seed: u64, keys: u64, lens: (usize, usize)) -> Load {
        assert!(lens.0 > SEGMENT, "test bug: only large values");
        Load {
            rng: SimRng::new(seed),
            keys,
            lens,
            tag: seed << 32,
            model: Model::new(),
        }
    }

    pub fn put(&mut self, db: &Db) {
        let i = self.rng.below(self.keys);
        let len = self.lens.0 + self.rng.below((self.lens.1 - self.lens.0) as u64 + 1) as usize;
        self.tag += 1;
        db.put(&key(i), &noise(self.tag, len))
            .unwrap_or_else(|e| panic!("put {i} ({len} B): {e}"));
        self.model.insert(i, (self.tag, len));
    }

    /// Writes until a memtable is sealed.
    pub fn seal(&mut self, db: &Db) {
        let was = db.shape().imms;
        while db.shape().imms == was {
            self.put(db);
        }
    }

    /// Flushes until L0 holds `tables` tables (no compaction runs).
    pub fn fill_l0(&mut self, db: &Db, tables: usize) {
        while l0(db) < tables {
            self.seal(db);
            assert!(db.run_background_once().expect("flush"), "a flush was due");
        }
    }
}

pub fn l0(db: &Db) -> usize {
    db.shape().tables.first().copied().unwrap_or(0)
}

/// Whether `p` is a table a flush or a compaction is writing.
pub fn is_build(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("build-") && n.ends_with(".gtb"))
}

/// The `build-` files in `dir`: none once a job has ended.
pub fn build_files(fs: &dyn Fs, dir: &Path) -> Vec<String> {
    fs.list(dir)
        .expect("list the store")
        .into_iter()
        .filter(|n| n.starts_with("build-"))
        .collect()
}

/// A scratch directory under `$TMPDIR`, removed on drop.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(test: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("gluon-mem2-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Scratch(p)
    }

    pub fn db(&self) -> PathBuf {
        self.0.join("db")
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

// ───────────────────────────── the watch ─────────────────────────────

/// The live bytes of the five shares together.
pub fn charged(u: &MemoryUsage) -> u64 {
    u.memtables.live
        + u.block_cache.live
        + u.background.live
        + u.decoder_pool.live
        + u.metadata.live
}

/// The largest values seen over the samples.
#[derive(Debug, Clone, Copy, Default)]
pub struct Peaks {
    pub samples: u64,
    /// `background.live`.
    pub background: u64,
    /// The five shares' live bytes together.
    pub charged: u64,
    /// The live heap above the heap at [`Watch::arm`], less what the ledger
    /// accounts for at that moment: every other share's live bytes and the
    /// background share's **limit** (the reserve covers the jobs' fixed
    /// buffers, which no builder charges).
    pub heap_uncharged: i64,
    /// `metadata.live` less its limit.
    pub metadata_over: i64,
}

/// Samples `Db::memory_usage()` (see the module docs). `memory_usage` takes
/// no engine lock, so it may be called from any file operation.
#[derive(Default)]
pub struct Watch {
    db: OnceLock<Weak<Db>>,
    base: OnceLock<i64>,
    peaks: Mutex<Peaks>,
}

impl Watch {
    /// Watches `db`; `heap_base` is `heap::live()` before the store opened.
    pub fn new(db: &Arc<Db>, heap_base: i64) -> Arc<Watch> {
        let w = Watch::default();
        w.db.set(Arc::downgrade(db)).expect("new");
        w.base.set(heap_base).expect("new");
        Arc::new(w)
    }

    pub fn db(&self) -> Option<Arc<Db>> {
        self.db.get().and_then(Weak::upgrade)
    }

    pub fn sample(&self) {
        let Some(db) = self.db() else { return };
        let u = db.memory_usage();
        let heap = heap::live() - self.base.get().copied().unwrap_or(0);
        let known = charged(&u) - u.background.live + u.background.limit;
        let mut p = lock(&self.peaks);
        let first = p.samples == 0;
        let max = |a: i64, b: i64| if first { b } else { a.max(b) };
        p.heap_uncharged = max(p.heap_uncharged, heap - known as i64);
        p.metadata_over = max(
            p.metadata_over,
            u.metadata.live as i64 - u.metadata.limit as i64,
        );
        p.background = p.background.max(u.background.live);
        p.charged = p.charged.max(charged(&u));
        p.samples += 1;
    }

    pub fn peaks(&self) -> Peaks {
        *lock(&self.peaks)
    }

    /// Samples before every operation on `fs`, then calls `then`.
    pub fn arm(
        self: &Arc<Watch>,
        fs: &HookFs,
        then: impl Fn(&Ev<'_>) -> io::Result<()> + Send + Sync + 'static,
    ) {
        let w = Arc::clone(self);
        fs.set_hook(move |ev| {
            w.sample();
            then(ev)
        });
    }
}

pub fn mib(n: u64) -> f64 {
    n as f64 / MIB as f64
}

/// Runs `job` (one flush or one compaction, alone) with the ledger sampled
/// at every file operation, and checks its working memory against `term`,
/// its own part of the background reserve (`budget::reserve_terms`), and
/// the five shares together against the budget.
#[track_caller]
pub fn check_job(
    fs: &HookFs,
    db: &Arc<Db>,
    term: u64,
    ctx: &str,
    job: impl FnOnce(&Db) -> gluon_storage::Result<()>,
) {
    let w = Watch::new(db, 0);
    w.arm(fs, |_| Ok(()));
    let r = job(db);
    fs.clear_hook();
    r.unwrap_or_else(|e| panic!("{ctx}: {e}"));
    let (p, u) = (w.peaks(), db.memory_usage());
    println!(
        "{ctx}: {} samples: background peak {:.2} MiB (the job's reserve {:.2}, limit {:.2}), \
         all charges {:.1} MiB of {:.0}",
        p.samples,
        mib(p.background),
        mib(term),
        mib(u.background.limit),
        mib(p.charged),
        mib(u.budget)
    );
    assert!(p.samples > 4, "{ctx}: fixture: the job did no I/O");
    assert_eq!(u.background.live, 0, "{ctx}: the job's charge was released");
    assert!(
        p.background <= term,
        "{ctx}: the job charged {} B at once, above its reserve of {term} B: it holds large \
         values in RAM",
        p.background
    );
    assert!(
        p.charged <= u.budget,
        "{ctx}: all charges reached {} B, above the budget of {} B",
        p.charged,
        u.budget
    );
}

/// The value lengths at the edges of the large region: the longest run
/// value, the shortest large one, one directory page full, two directory
/// pages, and the longest value (three directory pages).
pub const EDGES: [usize; 5] = [
    SEGMENT,
    SEGMENT + 1,
    DIR_ENTRIES * SEGMENT,
    DIR_ENTRIES * SEGMENT + 1,
    64 << 20,
];
