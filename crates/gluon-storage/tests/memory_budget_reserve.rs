//! The background reserve formula (`budget::background_reserve`) against
//! measurement.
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
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicUsize, Ordering};

use gluon_storage::budget::{background_reserve, repair_encode_term, reserve_terms};
use gluon_storage::compress::WriteMode;
use gluon_storage::db::Background;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::key::Kind;
use gluon_storage::page::{BuilderConfig, ObjectIdentity};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::table2::{BuildCharge, MemSink, Table2Builder, Table2Options};
use gluon_storage::{Db, Options, WriteBatch};

static LIVE: AtomicI64 = AtomicI64::new(0);
/// Allocations of exactly `WATCH` bytes, and reallocations from or to that
/// size, while `WATCH` is non-zero.
static WATCH: AtomicUsize = AtomicUsize::new(0);
static WATCH_ALLOCS: AtomicUsize = AtomicUsize::new(0);
static WATCH_REALLOCS: AtomicUsize = AtomicUsize::new(0);
static WATCH_FREES: AtomicUsize = AtomicUsize::new(0);

/// The tests of this file measure the process-wide heap: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
}

fn watched(size: usize) -> bool {
    let w = WATCH.load(Ordering::Relaxed);
    w != 0 && w == size
}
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
            if watched(layout.size()) {
                WATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            grew(layout.size());
            if watched(layout.size()) {
                WATCH_ALLOCS.fetch_add(1, Ordering::Relaxed);
            }
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator,
        // which is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if watched(layout.size()) || watched(new_size) {
            WATCH_REALLOCS.fetch_add(1, Ordering::Relaxed);
        }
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
        if watched(layout.size()) {
            WATCH_FREES.fetch_add(1, Ordering::Relaxed);
        }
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
        let p = env::temp_dir().join(format!("gluon-budget-reserve-{}-{test}", process::id()));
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
    jobs_fit_their_terms("reserve", ValueLayout::Runs);
}

/// The same jobs under `Interleaved { max_back: 4 }`: three flushes that
/// write ILV tables, then a compaction that reads them and writes ILV
/// outputs, each within its term (which now holds `ilv_held`).
#[test]
fn ilv_jobs_of_tiny_entries_fit_their_reserve_terms() {
    jobs_fit_their_terms("reserve-ilv", ValueLayout::Interleaved { max_back: 4 });
}

fn jobs_fit_their_terms(name: &str, layout: ValueLayout) {
    let _serial = serial();
    let scratch = Scratch::new(name);
    let s = scale();
    let mut o = Options::legacy_runs();
    o.value_layout = layout;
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
    assert_layout(&scratch.0.join("db"), layout, "after the flushes");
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
    assert_layout(&scratch.0.join("db"), layout, "after the compaction");
}

/// Every table file in `dir` has `layout`'s footer flag (`ILV_TABLE`, bit
/// 1 of the `u32` at `0x0C` of the last page) exactly when it is
/// `Interleaved`: the jobs measured wrote the layout they were measured
/// under.
fn assert_layout(dir: &Path, layout: ValueLayout, when: &str) {
    let mut n = 0;
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_none_or(|x| x != "gtb") {
            continue;
        }
        let b = std::fs::read(&p).expect("read a table");
        let f = &b[b.len() - 4096..];
        let ilv = u32::from_le_bytes(f[0x0C..0x10].try_into().unwrap()) & 2 != 0;
        assert_eq!(
            ilv,
            layout != ValueLayout::Runs,
            "{when}: {} under {layout:?}",
            p.display()
        );
        n += 1;
    }
    assert!(n > 0, "{when}: no table file in {}", dir.display());
}

/// The defaults open in every mode, and the reserve is the sum of the terms
/// in every mode (a flush and a compaction can run at once in every mode).
#[test]
fn the_reserve_is_the_sum_of_the_terms() {
    let _serial = serial();
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let mut o = Options::legacy_runs();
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

// ───────────────────────────── the ilv_held term ─────────────────────────────

/// `ilv_held(o) = (130 + max_back) × 4,096 B` is added to the flush term and
/// to the compaction term with `Interleaved`; with `Runs` the terms are
/// unchanged (13.9 MiB, 14,555,312 B, at the defaults).
#[test]
fn the_reserve_gains_ilv_held_under_interleaved() {
    let runs = Options::legacy_runs();
    assert_eq!(runs.value_layout, ValueLayout::Runs, "the default layout");
    let (f, c) = reserve_terms(&runs);
    assert_eq!(f + c, 14_555_312, "the reserve at the defaults (Runs)");
    for (mb, held) in [(4u8, 548_864u64), (16, 598_016)] {
        let mut o = Options::legacy_runs();
        o.value_layout = ValueLayout::Interleaved { max_back: mb };
        assert_eq!(
            reserve_terms(&o),
            (f + held, c + held),
            "max_back {mb}: each term gains ilv_held = {held} B"
        );
        assert_eq!(
            gluon_storage::budget::background_reserve(&o),
            14_555_312 + 2 * held,
            "max_back {mb}: the reserve"
        );
    }
    let mut o = Options::legacy_runs();
    o.value_layout = ValueLayout::Interleaved { max_back: 4 };
    assert_eq!(gluon_storage::budget::background_reserve(&o), 15_653_040);
}

#[derive(Debug)]
struct Recorder(Arc<Mutex<Vec<u64>>>);

impl BuildCharge for Recorder {
    fn set(&mut self, bytes: u64) {
        self.0.lock().unwrap().push(bytes);
    }
}

/// Entries that fill the page buffer (out-of-line values): 15 one-page
/// groups, a key page with a 64-page range that ends in a partial page, `m`
/// inline-only key pages, then a 65,536-byte value that closes the last of
/// them. One group of 16 keys per key page, by `tie_min_fill` 0 (the keys'
/// common prefix drops by more than 4 bytes at each group).
fn held_list(m: u32) -> Vec<(Vec<u8>, Vec<u8>)> {
    let big = 65_536usize;
    let mut groups: Vec<Vec<(usize, usize)>> = vec![Vec::new(); 15];
    groups.push(vec![
        (0, big),
        (1, big),
        (2, big),
        (3, 63 * 4096 + 1000 - 3 * big),
    ]);
    groups.extend(vec![Vec::new(); m as usize]);
    groups.push(vec![(0, big)]);
    let mut out = Vec::new();
    for (g, runs) in groups.iter().enumerate() {
        for i in 0..16 {
            let len = runs.iter().find(|r| r.0 == i).map_or(1, |r| r.1);
            let k = format!("g{g:04}/ilv3-fixture/e{i:02}").into_bytes();
            out.push((k, vec![0xA5; len]));
        }
    }
    out
}

/// The held-pages term apart. Out-of-line values laid out by [`held_list`],
/// through a `Table2Builder` with a recording `BuildCharge`, at `max_back` 4
/// and 16. No table is read. The page buffer is one allocation of exactly
/// `(97 + max_back) × 4,096` B, never reallocated and not freed before
/// `finish`; its length reaches its capacity; the builder charges it from its
/// creation; and the peak it charges is at most `ilv_held(o)` plus the
/// builder's other buffers (an allowance of 256 KiB on this list: the filter
/// hashes, level 0, the open page's buffers, the staging page; no large
/// region).
#[test]
fn the_page_buffer_is_one_exact_allocation_within_ilv_held() {
    let _serial = serial();
    let id = ObjectIdentity {
        store_uuid: *b"gluon-il3-uuid-1",
        origin_shard: 3,
        object_id: 0x1103,
        nonce: 0x33,
    };
    for m in [4u32, 16] {
        let cap = 97 + m as usize;
        let held = (130 + u64::from(m)) * 4096;
        let o = Table2Options {
            groups: BuilderConfig {
                tie_min_fill: 0,
                value_layout: ValueLayout::Interleaved { max_back: m as u8 },
                ..BuilderConfig::default()
            },
            ..Table2Options::default()
        };
        let list = held_list(m);
        let log = Arc::new(Mutex::new(Vec::new()));
        WATCH_ALLOCS.store(0, Ordering::Relaxed);
        WATCH_REALLOCS.store(0, Ordering::Relaxed);
        WATCH_FREES.store(0, Ordering::Relaxed);
        WATCH.store(cap * 4096, Ordering::Relaxed);
        let mut b = Table2Builder::new(MemSink::default(), o, id)
            .expect("new")
            .charged(Box::new(Recorder(Arc::clone(&log))));
        let first = log.lock().unwrap()[0];
        for (seq, (k, v)) in (1..).zip(&list) {
            b.add(k, seq, Kind::Value, v).expect("add");
        }
        let pb = b.page_buffer();
        let (allocs, reallocs, frees) = (
            WATCH_ALLOCS.load(Ordering::Relaxed),
            WATCH_REALLOCS.load(Ordering::Relaxed),
            WATCH_FREES.load(Ordering::Relaxed),
        );
        let r = b.finish();
        WATCH.store(0, Ordering::Relaxed);
        r.expect("finish");
        assert_eq!(
            (allocs, reallocs, frees),
            (1, 0, 0),
            "max_back {m}: one allocation of {} B, never reallocated or freed before finish",
            cap * 4096
        );
        assert_eq!(
            (pb.capacity, pb.peak),
            (cap, cap),
            "max_back {m}: the buffer's capacity, and its length reaches it"
        );
        assert!(
            first >= cap as u64 * 4096,
            "max_back {m}: the builder charges the buffer from its creation: {first} B"
        );
        let peak = log.lock().unwrap().iter().copied().max().unwrap();
        assert!(
            peak <= held + (256 << 10),
            "max_back {m}: the peak charge {peak} B is over ilv_held {held} B + 256 KiB"
        );
    }
}

// ──────────── ILV inputs with out-of-line values ────────────

/// L0 tables the compaction below merges into L1.
const OOL_INPUTS: usize = 32;
/// The value size: above `inline_value_max` (512 B) and below 65,536 B,
/// so every value is in the stream (ILV) or a run (runs); 13 of them fill
/// a key page's 64-page range.
const OOL_VALUE: usize = 20_000;

/// Writes 16-byte keys with distinct 20,000-byte values, `ids` in order,
/// in one batch.
fn write_ool(db: &Db, ids: std::ops::Range<u64>) {
    let mut b = WriteBatch::new();
    for id in ids {
        let k = format!("v{id:015}");
        let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut v = vec![0u8; OOL_VALUE];
        for c in v.chunks_mut(8) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            c.copy_from_slice(&x.to_le_bytes()[..c.len()]);
        }
        b.put(k.as_bytes(), &v);
    }
    db.write(&b, false).expect("write");
}

/// Writes out-of-line entries from `*next` until a memtable is sealed.
fn fill_one_memtable_ool(db: &Db, next: &mut u64) {
    let imms = db.shape().imms;
    while db.shape().imms == imms {
        write_ool(db, *next..*next + 16);
        *next += 16;
    }
}

/// The largest `run_pages` (header `u16` at `0x16`) over the key pages of
/// each table file in `dir`, walking `p + 1 + run_pages` from page 0 to
/// the footer's `group_pages` (`u32` at `0x38`).
fn max_run_pages(dir: &Path) -> Vec<u32> {
    let mut out = Vec::new();
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_none_or(|x| x != "gtb") {
            continue;
        }
        let b = std::fs::read(&p).expect("read a table");
        let f = &b[b.len() - 4096..];
        let group_pages = u32::from_le_bytes(f[0x38..0x3C].try_into().unwrap());
        let (mut page, mut max) = (0u32, 0u32);
        while page < group_pages {
            let at = page as usize * 4096 + 0x16;
            let run = u32::from(u16::from_le_bytes([b[at], b[at + 1]]));
            max = max.max(run);
            page += 1 + run;
        }
        out.push(max);
    }
    out
}

/// One measured compaction of [`OOL_INPUTS`] L0 tables of out-of-line
/// values into L1.
struct OolJob {
    /// The peak live heap above the base while it ran.
    peak: u64,
    /// The outputs' metadata, which stays and is the metadata share's.
    outputs_meta: u64,
    /// `peak` less `outputs_meta`.
    working: u64,
    /// `reserve_terms(&o).1`.
    term: u64,
}

/// The options of [`ool_compaction`]: the defaults, `Manual` mode, 4 MiB
/// memtables (one L0 table each; `memtable_bytes` is not in the
/// compaction term) and an L0 stop trigger above [`OOL_INPUTS`] (the
/// term's merge heads grow with it).
fn ool_options(layout: ValueLayout) -> Options {
    let mut o = Options::legacy_runs();
    o.value_layout = layout;
    o.background = Background::Manual;
    o.memtable_bytes = 4 << 20;
    o.l0_stop_trigger = OOL_INPUTS + 8;
    o
}

fn ool_compaction(name: &str, layout: ValueLayout) -> OolJob {
    let scratch = Scratch::new(name);
    let o = ool_options(layout);
    let (_, term) = reserve_terms(&o);
    let dir = scratch.0.join("db");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, &dir, o).expect("open");
    let mut next = 0;
    for _ in 0..OOL_INPUTS {
        fill_one_memtable_ool(&db, &mut next);
        assert!(
            db.run_background_once().expect("flush"),
            "a memtable to flush"
        );
    }
    let shape = db.shape();
    assert_eq!(
        shape.tables.first().copied(),
        Some(OOL_INPUTS),
        "{layout:?}: fixture: {OOL_INPUTS} L0 tables: {shape:?}"
    );
    assert_layout(&dir, layout, "after the flushes");
    let runs = max_run_pages(&dir);
    assert!(
        runs.len() == OOL_INPUTS && runs.iter().all(|&r| r >= 63),
        "{layout:?}: fixture: each input has a key page whose range reaches 64 pages \
         (run_pages 63 or 64): {runs:?}"
    );
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    let shape = db.shape();
    assert_eq!(shape.tables.first().copied(), Some(0), "{shape:?}");
    let u = db.memory_usage();
    assert_eq!(u.background.live, 0, "no job runs now: {u:?}");
    let outputs_meta = u.metadata.live;
    db.close().expect("close");
    assert_layout(&dir, layout, "after the compaction");
    let job = OolJob {
        peak,
        outputs_meta,
        working: peak.saturating_sub(outputs_meta),
        term,
    };
    eprintln!(
        "{layout:?}: compaction of {OOL_INPUTS} inputs of {OOL_VALUE} B values: peak {} B \
         above base, outputs' metadata {} B, working {} B ({:.2} MiB); compaction term {} B \
         ({:.2} MiB)",
        job.peak,
        job.outputs_meta,
        job.working,
        job.working as f64 / MIB as f64,
        job.term,
        job.term as f64 / MIB as f64
    );
    job
}

/// A compaction whose inputs are ILV tables of out-of-line values, each with
/// key pages whose ranges reach 64 pages, fits its reserve term. Its inputs
/// hold the same span buffer as runs tables, under the same reserve. An ILV
/// job adds only the builder's `ilv_held` and, per table iterator, the memo,
/// hole mask, seek key and carried-page buffer (2 × 32 + 8 + 1,024 + 4,096
/// B). So the same job over runs tables of the same entries is measured too:
///
/// 1. (fixture) the runs job fits the runs term;
/// 2. the ILV job fits the ILV term (`compaction_reserve`, with
///    `ilv_held`);
/// 3. the ILV job holds at most what the runs job holds, plus `ilv_held`,
///    plus the per-iterator allowance for each input.
///
/// The ILV iterator's copy of a group's covered pages (`Table2Iter::ilv`,
/// up to 64 × 4,096 B per input, beside the span buffer) is in no term.
#[test]
fn an_ilv_compaction_of_out_of_line_values_fits_its_reserve_term() {
    let _serial = serial();
    let runs = ool_compaction("ool-runs", ValueLayout::Runs);
    let ilv = ool_compaction("ool-ilv", ValueLayout::Interleaved { max_back: 4 });
    let held = (130 + 4) * 4096u64;
    let per_input = 2 * 32 + 8 + 1024 + 4096u64;
    let allowance = held + OOL_INPUTS as u64 * per_input;
    eprintln!(
        "ILV working - runs working = {} B; ilv_held + {OOL_INPUTS} x {per_input} B = \
         {allowance} B",
        ilv.working as i64 - runs.working as i64
    );
    assert!(
        runs.working <= runs.term,
        "fixture: the runs compaction held {} B beyond its outputs' metadata, over its term \
         {} B",
        runs.working,
        runs.term
    );
    assert!(
        ilv.working <= ilv.term,
        "an ILV compaction of {OOL_INPUTS} inputs of out-of-line values held {} B beyond its \
         outputs' metadata, over the compaction term {} B",
        ilv.working,
        ilv.term
    );
    assert!(
        ilv.working <= runs.working + allowance,
        "the ILV inputs hold more than the runs inputs: ILV {} B, runs {} B, over ilv_held \
         {held} B + {OOL_INPUTS} x {per_input} B",
        ilv.working,
        runs.working
    );
}

// ───────────────────────────── compressed jobs ─────────────────────────────

/// Compressible JSON-ish text of `n` bytes, seeded by `id`.
fn text_value(id: u64, n: usize) -> Vec<u8> {
    const WORDS: [&str; 8] = [
        "gluon", "packed", "value", "stream", "budget", "reserve", "encode", "window",
    ];
    let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let r = next();
        let rec = format!(
            "{{\"id\":{},\"k\":\"{} {}\",\"ok\":{}}}\n",
            r % 100_000,
            WORDS[(r >> 20) as usize % 8],
            WORDS[(r >> 30) as usize % 8],
            (r >> 40) & 1 == 1
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

/// The length of the value of key `id`.
type LenOf = fn(u64) -> usize;

/// 1,500 to 2,499 B.
fn mid_values(id: u64) -> usize {
    1_500 + (id % 1_000) as usize
}

/// Writes 16-byte keys with compressible values from `*next` until a memtable is sealed: until sealed memtables plus L0 tables grow
/// (a flush turns a sealed memtable into an L0 table, and these stores
/// never compact L0 on their own), since under `Threads` the worker may
/// flush a sealed memtable before `imms` is read, or keep `imms` at
/// `max_imms` while writes stall on it. Bounded: a memtable of
/// `memtable_bytes` seals well before twice its bytes are written.
fn fill_one_memtable_text(db: &Db, next: &mut u64, memtable_bytes: usize, len_of: LenOf) {
    let sealed = |db: &Db| {
        let s = db.shape();
        s.imms + s.tables.first().copied().unwrap_or(0)
    };
    let start = sealed(db);
    let mut written = 0usize;
    while sealed(db) == start {
        assert!(
            written <= 2 * memtable_bytes,
            "no memtable sealed after {written} B written (memtable_bytes {memtable_bytes})"
        );
        let mut b = WriteBatch::new();
        for id in *next..*next + 256 {
            let k = format!("c{id:015}");
            let v = text_value(id, len_of(id));
            written += k.len() + v.len();
            b.put(k.as_bytes(), &v);
        }
        db.write(&b, false).expect("write");
        *next += 256;
    }
}

/// Every table file in `dir` is packed (`codec_mask` bit 4, the `u8` at
/// `0xF1` of the footer page), and (`all_dict`) every one, or else at
/// least one, keeps a dictionary (`dict_count`, the `u8` at `0xF0`): the
/// jobs measured did encode and train.
fn assert_packed(dir: &Path, all_dict: bool, when: &str) {
    let (mut n, mut with_dict) = (0, 0);
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_none_or(|x| x != "gtb") {
            continue;
        }
        let b = std::fs::read(&p).expect("read a table");
        let f = &b[b.len() - 4096..];
        assert!(
            f[0xF1] == 1 << 4 && (!all_dict || f[0xF0] == 1),
            "{when}: {} has codec_mask {:#b} and dict_count {}: the job did not encode \
             (with a dictionary)",
            p.display(),
            f[0xF1],
            f[0xF0]
        );
        with_dict += usize::from(f[0xF0] == 1);
        n += 1;
    }
    assert!(n > 0, "{when}: no table file in {}", dir.display());
    assert!(with_dict > 0, "{when}: no table kept a dictionary");
}

/// With compression on, three flushes of full memtables of compressible
/// values (each table trains and keeps a dictionary) and then the compaction
/// of the three into L1 each fit their reserve terms, which hold the encode
/// terms. `Manual` mode: every encode runs on the job's thread.
#[test]
fn compressed_jobs_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec", Background::Manual, 2, mid_values);
}

/// The same with values of 129 B, the shortest the default options compress:
/// the most samples a table can train on (over 24,576 values in its first
/// 4 MiB), and the most values per encoded byte.
#[test]
fn compressed_jobs_of_the_shortest_values_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec-129", Background::Manual, 2, |_| 129);
}

/// The same under `Threads` with 4 encode workers: the encode-ahead window is
/// bounded and inside the terms. The triggers are raised so no job runs
/// beside the one measured.
#[test]
fn compressed_jobs_with_encode_workers_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec-threads", Background::Threads, 4, mid_values);
}

/// The same with one encode thread, the fewest the options allow: the
/// trainer's copy of its samples still fits, in a job with one window.
#[test]
fn compressed_jobs_with_one_encode_thread_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec-1", Background::Manual, 1, mid_values);
}

/// A repair that trains a dictionary per output stays inside its encode term
/// (`budget::repair_encode_term`). The encoder's share of the peak is what the
/// repair holds beyond a repair of the same store that writes its outputs
/// uncompressed: the same cursors, decoders and table builder.
#[test]
fn a_repair_that_trains_fits_its_encode_term() {
    let _serial = serial();
    let s = scale();
    let mut on = Options::legacy_runs();
    on.background = Background::Manual;
    on.memtable_bytes /= s;
    on.table_bytes /= s as u64;
    on.compression.codec = gluon_storage::compress::Codec::Simdlz;
    let mut off = on.clone();
    off.compression.codec = gluon_storage::compress::Codec::None;
    let peak = |name: &str, repaired: &Options| {
        let scratch = Scratch::new(name);
        let dir = scratch.0.join("db");
        let fs: Arc<dyn Fs> = Arc::new(StdFs);
        let db = Db::open(Arc::clone(&fs), &dir, on.clone()).expect("open");
        let mut next = 0;
        fill_one_memtable_text(&db, &mut next, on.memtable_bytes, mid_values);
        db.flush().expect("flush");
        db.compact().expect("compact");
        db.close().expect("close");
        assert_packed(&dir, true, &format!("{name}: before the repair"));
        let (r, peak) = peak_of(|| repair(fs, &dir, &RepairOptions::new(repaired.clone())));
        let r = r.expect("repair");
        assert!(!r.lost(), "{name}: {}", r.to_json());
        if repaired.compression.is_on() {
            assert_packed(&dir, false, &format!("{name}: after the repair"));
        }
        peak
    };
    let plain = peak("repair-plain", &off);
    let trained = peak("repair-trained", &on);
    let term = repair_encode_term(&on, WriteMode::Dictionaries);
    let held = trained.saturating_sub(plain);
    eprintln!(
        "repair: peak {trained} B, uncompressed outputs {plain} B, encoder {held} B; encode \
         term {term} B"
    );
    assert!(
        held > 4 * MIB,
        "fixture: the repair buffered a prefix: {held} B"
    );
    assert!(
        held <= term,
        "a repair's encoder held {held} B, over its encode term {term} B"
    );
}

/// A repair whose cursors fit the background share beside the encoder without
/// dictionaries, but not beside the one with them, writes its tables without
/// dictionaries and stays inside the share. With a larger share the same store
/// is repaired with dictionaries.
#[test]
fn a_repair_without_room_for_dictionaries_writes_none() {
    // A table with 64 value pages or more: its cursor holds a whole group.
    const WINDOW: u64 = 65 * 4096;
    const PER_TABLE: u64 = 160;
    let _serial = serial();
    let mut tight = Options::legacy_runs();
    tight.background = Background::Manual;
    tight.table_bytes = 16 * MIB;
    tight.memory_budget = 1 << 30;
    tight.compression.codec = gluon_storage::compress::Codec::Simdlz;
    tight.compression.threads = 2;
    // The threads raise the share, not the encoder of a repair.
    let mut roomy = tight.clone();
    roomy.compression.threads = 6;

    let share = background_reserve(&tight);
    let with = repair_encode_term(&tight, WriteMode::Dictionaries);
    let without = repair_encode_term(&tight, WriteMode::NoDictionary);
    let n = (share - (with + without) / 2) / WINDOW;
    let cursors = n * WINDOW;
    assert!(
        cursors + with > share && cursors + without <= share,
        "fixture: {n} cursors, encoder {with} B or {without} B, share {share} B"
    );
    assert!(
        cursors + with <= background_reserve(&roomy),
        "fixture: the larger share"
    );

    let mut raw = tight.clone();
    raw.compression.codec = gluon_storage::compress::Codec::None;
    raw.l0_compaction_trigger = 256;
    raw.l0_stop_trigger = 512;
    let key = |id: u64| format!("c{id:015}");
    let value = |id: u64| text_value(id, 1_700 + (id % 800) as usize);

    for (name, o, dictionaries) in [("tight", &tight, false), ("roomy", &roomy, true)] {
        let scratch = Scratch::new(&format!("repair-{name}"));
        let dir = scratch.0.join("db");
        let fs: Arc<dyn Fs> = Arc::new(StdFs);
        let db = Db::open(Arc::clone(&fs), &dir, raw.clone()).expect("open");
        for t in 0..n {
            let mut b = WriteBatch::new();
            for id in (0..PER_TABLE).map(|j| j * n + t) {
                b.put(key(id).as_bytes(), &value(id));
            }
            db.write(&b, false).expect("write");
            db.flush().expect("flush");
        }
        let shape = db.shape();
        assert_eq!(shape.tables.first().copied(), Some(n as usize), "{shape:?}");
        db.close().expect("close");

        let (r, peak) = peak_of(|| repair(Arc::clone(&fs), &dir, &RepairOptions::new(o.clone())));
        let r = r.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!r.lost(), "{name}: {}", r.to_json());
        let share = background_reserve(o);
        eprintln!("{name}: {n} cursors, repair peak {peak} B, share {share} B");
        assert!(
            peak <= share,
            "{name}: a repair held {peak} B, over the background share {share} B"
        );
        if dictionaries {
            assert_packed(&dir, false, name);
        } else {
            assert_packed_without_dictionaries(&dir, name);
        }

        let db = Db::open(fs, &dir, o.clone()).expect("open the repaired store");
        for id in 0..n * PER_TABLE {
            let v = db.get(key(id).as_bytes()).expect("get");
            assert!(v == Some(value(id)), "{name}: key {id}");
        }
        db.close().expect("close");
    }
}

/// Every table file in `dir` is packed and none has a dictionary (the footer
/// bytes of [`assert_packed`]).
fn assert_packed_without_dictionaries(dir: &Path, when: &str) {
    let mut n = 0;
    for e in std::fs::read_dir(dir).expect("read_dir") {
        let p = e.expect("entry").path();
        if p.extension().is_none_or(|x| x != "gtb") {
            continue;
        }
        let b = std::fs::read(&p).expect("read a table");
        let f = &b[b.len() - 4096..];
        assert_eq!((f[0xF1], f[0xF0]), (1 << 4, 0), "{when}: {}", p.display());
        n += 1;
    }
    assert!(n > 0, "{when}: no table file in {}", dir.display());
}

/// The same with values of 700 B.
#[test]
fn compressed_jobs_of_700_byte_values_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec-700", Background::Manual, 2, |_| 700);
}

/// A flush and a compaction with 4 encode workers that do keep a dictionary,
/// each measured from its start: the workers' contexts and windows are live
/// while the prefix is buffered and the trainer runs. The budget is raised
/// with the L0 triggers, which take a merge head per table from it.
#[test]
fn dictionary_jobs_with_encode_workers_fit_their_reserve_terms() {
    let _serial = serial();
    let scratch = Scratch::new("reserve-codec-workers");
    let s = scale();
    let mut o = Options::legacy_runs();
    o.background = Background::Threads;
    o.memory_budget *= 2;
    o.memtable_bytes /= s;
    o.table_bytes /= s as u64;
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 200;
    o.compression.codec = gluon_storage::compress::Codec::Simdlz;
    o.compression.threads = 4;
    let (flush_term, compaction_term) = reserve_terms(&o);
    let dir = scratch.0.join("db");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, &dir, o.clone()).expect("open");
    let fill = |db: &Db, next: &mut u64| {
        // Short of a memtable, so that only `flush` seals it.
        let mut written = 0;
        while written < o.memtable_bytes / 2 {
            let mut b = WriteBatch::new();
            for id in *next..*next + 256 {
                let v = text_value(id, mid_values(id));
                written += 16 + v.len();
                b.put(format!("c{id:015}").as_bytes(), &v);
            }
            db.write(&b, false).expect("write");
            *next += 256;
        }
    };
    let mut next = 0;
    for i in 0..3 {
        fill(&db, &mut next);
        let meta = db.memory_usage().metadata.live;
        let (r, peak) = peak_of(|| db.flush());
        r.expect("flush");
        let u = db.memory_usage();
        let working = peak.saturating_sub(u.metadata.live.saturating_sub(meta));
        eprintln!("workers: flush {i}: working {working} B; flush term {flush_term} B");
        assert!(working <= flush_term, "flush {i}: {working} > {flush_term}");
    }
    assert_packed(&dir, true, "after the flushes");
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    let working = peak.saturating_sub(db.memory_usage().metadata.live);
    eprintln!("workers: compaction: working {working} B; compaction term {compaction_term} B");
    assert!(
        working <= compaction_term,
        "compaction: {working} > {compaction_term}"
    );
    db.close().expect("close");
    assert_packed(&dir, true, "after the compaction");
}

fn compressed_jobs(name: &str, mode: Background, threads: u8, len_of: LenOf) {
    let _serial = serial();
    let scratch = Scratch::new(name);
    let s = scale();
    let mut o = Options::legacy_runs();
    o.background = mode;
    o.memtable_bytes /= s;
    o.table_bytes /= s as u64;
    o.l0_compaction_trigger = 100;
    o.l0_stop_trigger = 200;
    o.compression.codec = gluon_storage::compress::Codec::Simdlz;
    o.compression.threads = threads;
    if mode == Background::Threads {
        // Four threads and a merge head per L0 table pass the default budget.
        o.memory_budget *= 2;
    }
    let (flush_term, compaction_term) = reserve_terms(&o);
    let mut off = o.clone();
    off.compression.codec = gluon_storage::compress::Codec::None;
    let (flush_off, compaction_off) = reserve_terms(&off);
    assert!(
        flush_term > flush_off && compaction_term > compaction_off,
        "{name}: compression on adds the encode terms: flush {flush_off} → {flush_term}, \
         compaction {compaction_off} → {compaction_term}"
    );
    let dir = scratch.0.join("db");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, &dir, o.clone()).expect("open");
    let mut next = 0;
    if mode == Background::Threads {
        // A sealed memtable is flushed by the worker at once, so only the
        // compaction is measured here.
        for _ in 0..3 {
            fill_one_memtable_text(&db, &mut next, o.memtable_bytes, len_of);
        }
        db.flush().expect("flush");
        assert_packed(&dir, false, &format!("{name}: after the flushes"));
    } else {
        for i in 0..3 {
            fill_one_memtable_text(&db, &mut next, o.memtable_bytes, len_of);
            let meta_before = db.memory_usage().metadata.live;
            let (r, peak) = peak_of(|| db.run_background_once());
            assert!(r.expect("flush"), "a sealed memtable to flush");
            let u = db.memory_usage();
            let working = peak.saturating_sub(u.metadata.live.saturating_sub(meta_before));
            eprintln!(
                "{name}: flush {i}: working {working} B ({:.2} MiB); flush term \
                 {flush_term} B ({:.2} MiB)",
                working as f64 / MIB as f64,
                flush_term as f64 / MIB as f64
            );
            assert!(
                working <= flush_term,
                "{name}: a compressed flush held {working} B beyond its table's metadata, \
                 over the flush term {flush_term} B"
            );
        }
        assert_packed(&dir, true, &format!("{name}: after the flushes"));
    }
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    let u = db.memory_usage();
    assert_eq!(u.background.live, 0, "{name}: no job runs now: {u:?}");
    let working = peak.saturating_sub(u.metadata.live);
    eprintln!(
        "{name}: compaction: working {working} B ({:.2} MiB); compaction term \
         {compaction_term} B ({:.2} MiB)",
        working as f64 / MIB as f64,
        compaction_term as f64 / MIB as f64
    );
    assert!(
        working <= compaction_term,
        "{name}: a compressed compaction held {working} B beyond its outputs' metadata, over \
         the compaction term {compaction_term} B"
    );
    db.close().expect("close");
    assert_packed(&dir, false, &format!("{name}: after the compaction"));
}
