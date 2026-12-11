//! Slice 028, implementer test: the background reserve formula
//! (`budget::background_reserve`) against measurement.
//!
//! A counting global allocator measures the peak live heap of one flush
//! and of one compaction of the measured worst case, 16-byte keys and
//! 16-byte values, at the default options (`Manual` mode, so each job runs
//! on this thread when asked). A job's working memory is its peak above
//! the heap live before it, less what it leaves behind on purpose: the new
//! tables' metadata, which the metadata share counts. That must stay
//! within the job's term of the formula (`budget::reserve_terms`), so the
//! reserve, `max` of the terms in `Inline` and `Manual` modes and their
//! sum in `Threads` mode, covers what the jobs hold at once.
//!
//! The flush writes one full 64 MiB memtable (about 600,000 entries); the
//! compaction merges three such L0 tables into L1, so its first output is
//! cut at the full 64 MiB `table_bytes` (about 1.4 million keys).
//!
//! Debug builds divide `memtable_bytes` and `table_bytes` by 8 (the
//! release run is the measurement at the defaults); `GLUON_BUDGET_FULL=1`
//! runs the defaults in debug too.

use std::alloc::{GlobalAlloc, Layout, System};
use std::env;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use gluon_storage::budget::reserve_terms;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

static LIVE: AtomicI64 = AtomicI64::new(0);
static PEAK: AtomicI64 = AtomicI64::new(0);
static ARMED: AtomicBool = AtomicBool::new(false);

fn grew(n: usize) {
    let now = LIVE.fetch_add(n as i64, Ordering::Relaxed) + n as i64;
    if ARMED.load(Ordering::Relaxed) {
        PEAK.fetch_max(now, Ordering::Relaxed);
    }
}

fn shrank(n: usize) {
    LIVE.fetch_sub(n as i64, Ordering::Relaxed);
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters are atomics
// in statics, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator,
        // which is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                grew(new_size - layout.size());
            } else {
                shrank(layout.size() - new_size);
            }
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) };
        shrank(layout.size());
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The peak live heap while `f` runs, above the heap live when it starts.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, u64) {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    let r = f();
    ARMED.store(false, Ordering::Relaxed);
    let peak = (PEAK.load(Ordering::Relaxed) - base).max(0) as u64;
    (r, peak)
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let p = env::temp_dir().join(format!("gluon-028r-{}-{test}", process::id()));
        let _ = std::fs::remove_dir_all(&p);
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scale() -> usize {
    if cfg!(debug_assertions) && env::var_os("GLUON_BUDGET_FULL").is_none() {
        8
    } else {
        1
    }
}

const MIB: u64 = 1 << 20;

/// Writes 16-byte keys and values, `ids` in order, in batches of 64.
fn write_tiny(db: &Db, ids: std::ops::Range<u64>) {
    let mut b = WriteBatch::new();
    for id in ids {
        let k = format!("t{id:015}");
        let v = id.to_le_bytes().repeat(2);
        b.put(k.as_bytes(), &v);
        if b.len() == 64 {
            db.write(&b, false).expect("write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("write");
    }
}

/// Writes tiny entries from `*next` until a memtable is sealed.
fn fill_one_memtable(db: &Db, next: &mut u64) {
    let imms = db.shape().imms;
    while db.shape().imms == imms {
        write_tiny(db, *next..*next + 4096);
        *next += 4096;
    }
}

#[test]
fn a_flush_and_a_compaction_of_tiny_entries_fit_their_reserve_terms() {
    let scratch = Scratch::new("reserve");
    let s = scale();
    let mut o = Options::default();
    o.background = Background::Manual;
    o.memtable_bytes /= s;
    o.table_bytes /= s as u64;
    let (flush_term, compaction_term) = reserve_terms(&o);
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, &scratch.0.join("db"), o.clone()).expect("open");

    // Three full memtables, each flushed alone and measured.
    let mut next = 0;
    let mut flush_peaks = Vec::new();
    for _ in 0..3 {
        fill_one_memtable(&db, &mut next);
        let meta_before = db.memory_usage().metadata.live;
        let (did, peak) = peak_of(|| db.run_background_once().expect("flush"));
        assert!(did, "a sealed memtable to flush");
        let u = db.memory_usage();
        let table_meta = u.metadata.live - meta_before;
        let working = peak.saturating_sub(table_meta);
        eprintln!(
            "flush: peak {peak} B above base, table metadata {table_meta} B, working \
             {working} B; flush term {flush_term} B ({:.2} MiB)",
            flush_term as f64 / MIB as f64
        );
        assert_eq!(u.background.live, 0, "no job runs now: {u:?}");
        flush_peaks.push(working);
    }
    // The active memtable keeps the last batches; flush nothing more.
    let shape = db.shape();
    assert_eq!(shape.tables.first().copied(), Some(3), "{shape:?}");
    for &w in &flush_peaks {
        assert!(
            w <= flush_term,
            "a flush of tiny entries held {w} B beyond its table's metadata, over the \
             flush term {flush_term} B"
        );
    }

    // L0 into L1: three tables of tiny entries, about 1.8 million keys.
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    let u = db.memory_usage();
    let shape = db.shape();
    assert_eq!(shape.tables.first().copied(), Some(0), "{shape:?}");
    let outputs = shape.tables.get(1).copied().unwrap_or(0);
    assert!(
        outputs >= 2,
        "fixture: the first output must be cut at table_bytes: {shape:?}"
    );
    // What stays: the outputs' metadata (the inputs' is released).
    let outputs_meta = u.metadata.live;
    let working = peak.saturating_sub(outputs_meta);
    eprintln!(
        "compaction: peak {peak} B above base, outputs' metadata {outputs_meta} B, working \
         {working} B; compaction term {compaction_term} B ({:.2} MiB)",
        compaction_term as f64 / MIB as f64
    );
    assert_eq!(u.background.live, 0, "no job runs now: {u:?}");
    assert!(
        working <= compaction_term,
        "a compaction of tiny entries held {working} B beyond its outputs' metadata, over \
         the compaction term {compaction_term} B"
    );
    // The fixture filled the outputs: the hash term is most of the term.
    assert!(
        working >= compaction_term / 3,
        "fixture: the compaction used {working} B of a {compaction_term} B term"
    );
    db.close().expect("close");
}

/// The defaults open in every mode, and the reserve is the sum of the
/// terms in every mode (review F3: a flush and a compaction can run at
/// once in every mode).
#[test]
fn the_reserve_is_the_sum_of_the_terms() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let mut o = Options::default();
        o.background = mode;
        let (f, c) = reserve_terms(&o);
        let want = f + c;
        assert_eq!(gluon_storage::budget::background_reserve(&o), want);
        let fs = gluon_storage::fs::SimFs::new();
        let db = Db::open(Arc::new(fs), Path::new("/db"), o).expect("defaults open");
        assert_eq!(db.memory_usage().background.limit, want, "{mode:?}");
        db.close().unwrap();
    }
}
