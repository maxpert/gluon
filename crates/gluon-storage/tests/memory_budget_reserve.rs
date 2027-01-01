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
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use gluon_storage::budget::{
    MIN_METADATA_BYTES, background_reserve, reserve_terms, reserve_terms_no_dictionary,
};
use gluon_storage::compress::{ENCODER_CONTEXT_BYTES, WriteMode};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};

static LIVE: AtomicI64 = AtomicI64::new(0);
/// The tests of this file measure the process-wide heap: one at a time.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|p| p.into_inner())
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

/// Merges all of L0, and returns the store and the most the merge held of its own at once:
/// the peak of the heap, less what is there when it is done, and less the metadata of its
/// inputs, which the metadata share has and which stays until the end.
///
/// The store is closed and opened again before. A flush is reported done when its table is
/// in use; the flush worker then still deletes the old log, and only after that frees the
/// memtable, which the memtables share has until then. On a slow disk that memtable would
/// still be in the heap while the merge runs, and count as the merge's. The close waits for
/// the worker.
fn merge_held(db: Db, dir: &Path, o: &Options) -> (Db, u64) {
    let l0 = |db: &Db| db.shape().tables.first().copied();
    let flushed = l0(&db);
    db.close().expect("close before the merge");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, dir, o.clone()).expect("open for the merge");
    assert_eq!(l0(&db), flushed, "fixture: the merge has the same inputs");
    let inputs = db.memory_usage().metadata.live as i64;
    let before = LIVE.load(Ordering::Relaxed);
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    let after = LIVE.load(Ordering::Relaxed);
    let shape = db.shape();
    assert_eq!(shape.tables.first().copied(), Some(0), "{shape:?}");
    let u = db.memory_usage();
    assert_eq!(u.background.live, 0, "no job runs now: {u:?}");
    let rest = after - u.metadata.live as i64;
    let held = (before + peak as i64 - rest - inputs).max(0) as u64;
    (db, held)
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
    let _serial = serial();
    let scratch = Scratch::new("reserve");
    let s = scale();
    let mut o = Options::plain();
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

/// The defaults open in every mode, and the reserve is the sum of the terms
/// in every mode (a flush and a compaction can run at once in every mode).
#[test]
fn the_reserve_is_the_sum_of_the_terms() {
    let _serial = serial();
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let mut o = Options::plain();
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

// ───────────────────────────── inputs with long values ─────────────────────────────

/// L0 tables the compaction below merges into L1.
const OOL_INPUTS: usize = 32;
/// The value size: each is an end value cut in two pieces.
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

/// A compaction of [`OOL_INPUTS`] L0 tables of long values into L1 fits its reserve term,
/// with 4 MiB memtables (one table each; `memtable_bytes` is not in the term) and an L0
/// stop trigger above the inputs (the term's merge heads grow with it).
#[test]
fn a_compaction_of_long_values_fits_its_reserve_term() {
    let _serial = serial();
    let scratch = Scratch::new("ool");
    let mut o = Options::plain();
    o.background = Background::Manual;
    o.memtable_bytes = 4 << 20;
    o.l0_stop_trigger = OOL_INPUTS + 8;
    let (_, term) = reserve_terms(&o);
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(fs, &scratch.0.join("db"), o).expect("open");
    let mut next = 0;
    for _ in 0..OOL_INPUTS {
        fill_one_memtable_ool(&db, &mut next);
        assert!(
            db.run_background_once().expect("flush"),
            "a memtable to flush"
        );
    }
    let l0 = |db: &Db| db.shape().tables.first().copied();
    assert_eq!(l0(&db), Some(OOL_INPUTS), "fixture: {:?}", db.shape());
    let (r, peak) = peak_of(|| db.compact());
    r.expect("compact");
    assert_eq!(l0(&db), Some(0), "{:?}", db.shape());
    let u = db.memory_usage();
    assert_eq!(u.background.live, 0, "no job runs now: {u:?}");
    let working = peak.saturating_sub(u.metadata.live);
    db.close().expect("close");
    eprintln!("compaction of {OOL_INPUTS} inputs of {OOL_VALUE} B values: {working} B of {term} B");
    assert!(
        working <= term,
        "a compaction of long values held {working} B beyond its outputs' metadata, over \
         its term {term} B"
    );
}

// ───────────────────────────── compressed jobs ─────────────────────────────

/// Compressible text of `n` bytes, seeded by `id`: records with one of 100 phrases of
/// 48 letters. A block of 4 KiB holds a phrase once or twice, so a dictionary with all
/// of them pays.
fn text_value(id: u64, n: usize) -> Vec<u8> {
    let step = |x: &mut u64| {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    };
    let mut x = id.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = Vec::with_capacity(n + 96);
    while v.len() < n {
        let r = step(&mut x);
        v.extend_from_slice(format!("{{\"id\":{},\"k\":\"", r % 100_000).as_bytes());
        let mut p = ((r >> 20) % 100 + 1).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        v.extend((0..48).map(|_| b'a' + (step(&mut p) >> 24) as u8 % 26));
        v.extend_from_slice(b"\"}\n");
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

/// Every table file in `dir` is packed (`codec_mask` bit 5, the `u8` at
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
            f[0xF1] == 1 << 5 && (!all_dict || f[0xF0] == 1),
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
/// trainer's copy of its samples still fits.
#[test]
fn compressed_jobs_with_one_encode_thread_fit_their_reserve_terms() {
    compressed_jobs("reserve-codec-1", Background::Manual, 1, mid_values);
}

/// A repair that packs its outputs holds one encoder more than one that does not, as it
/// counts (`repair::frames::writer_bytes`). The encoder's share of the peak is what the
/// repair holds beyond a repair of the same store that writes its outputs
/// uncompressed: the same cursors, decoders and table builder.
#[test]
fn a_repair_that_packs_holds_one_encoder_more() {
    let _serial = serial();
    // A small table, in every build: until it is finished, a table keeps its index
    // entries, and those of the uncompressed output are more. In a table of 64 MiB they
    // outweigh the encoder.
    let s = 16;
    let mut on = Options::plain();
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
            assert_packed_without_dictionaries(&dir, &format!("{name}: after the repair"));
        }
        peak
    };
    let plain = peak("repair-plain", &off);
    let packed = peak("repair-packed", &on);
    let held = packed.saturating_sub(plain);
    eprintln!(
        "repair: peak {packed} B, uncompressed outputs {plain} B, encoder {held} B, \
         counted {ENCODER_CONTEXT_BYTES} B"
    );
    assert!(held > 0, "fixture: an encoder holds memory");
    assert!(
        held <= ENCODER_CONTEXT_BYTES,
        "a repair's encoder held {held} B, over the {ENCODER_CONTEXT_BYTES} B it counts"
    );
}

/// A repair with as many cursors as its share has room for stays inside the share, and
/// one with a little less room is refused; so does one with a larger share. Neither
/// writes a dictionary: a later merge trains one.
#[test]
fn a_repair_with_little_room_stays_in_its_share() {
    // What a repair counts for the cursor of a table that is not packed: a window of 16
    // pages, and 128 KiB for the walk and a value (`repair::frames::READER_HELD`).
    const CURSOR: u64 = (16 + 32) * 4096;
    // More than the builder and the encoder of the output (`repair::frames::writer_bytes`).
    const WRITER: u64 = 2 * MIB;
    const PER_TABLE: u64 = 160;
    let _serial = serial();
    let mut tight = Options::plain();
    tight.background = Background::Manual;
    tight.table_bytes = 16 * MIB;
    tight.memory_budget = 1 << 30;
    tight.compression.codec = gluon_storage::compress::Codec::Simdlz;
    tight.compression.threads = 3;
    // The threads change the share, not what a repair holds.
    let mut roomy = tight.clone();
    roomy.compression.threads = 6;
    let mut less = tight.clone();
    less.compression.threads = 1;

    let share = background_reserve(&tight);
    let n = (share - WRITER) / CURSOR;
    assert!(
        n * CURSOR > background_reserve(&less) && background_reserve(&roomy) > share,
        "fixture: {n} cursors, share {share} B"
    );

    let mut raw = tight.clone();
    raw.compression.codec = gluon_storage::compress::Codec::None;
    raw.l0_compaction_trigger = 256;
    raw.l0_stop_trigger = 512;
    let key = |id: u64| format!("c{id:015}");
    let value = |id: u64| text_value(id, 1_700 + (id % 800) as usize);

    for (name, o) in [("tight", &tight), ("roomy", &roomy)] {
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

        let mut dry = RepairOptions::new(less.clone());
        dry.dry_run = true;
        match repair(Arc::clone(&fs), &dir, &dry) {
            Err(Error::OverBudget(_)) => {}
            r => panic!("{name}: with less room: {r:?}"),
        }
        let (r, peak) = peak_of(|| repair(Arc::clone(&fs), &dir, &RepairOptions::new(o.clone())));
        let r = r.unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(!r.lost(), "{name}: {}", r.to_json());
        let share = background_reserve(o);
        eprintln!("{name}: {n} cursors, repair peak {peak} B, share {share} B");
        assert!(
            peak <= share,
            "{name}: a repair held {peak} B, over the background share {share} B"
        );
        assert_packed_without_dictionaries(&dir, name);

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
        assert_eq!((f[0xF1], f[0xF0]), (1 << 5, 0), "{when}: {}", p.display());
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
/// while the prefix is buffered and the trainer runs.
#[test]
fn dictionary_jobs_with_encode_workers_fit_their_reserve_terms() {
    let _serial = serial();
    let scratch = Scratch::new("reserve-codec-workers");
    let s = scale();
    let mut o = Options::plain();
    o.background = Background::Threads;
    o.memory_budget *= 2;
    o.memtable_bytes /= s;
    o.table_bytes /= s as u64;
    // No merge but the one asked for, and few inputs in its term.
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    // The term is that of a merge in one part, not in one for each core of the machine
    // (`tests/compaction_parts.rs` has those).
    o.compaction_threads = 1;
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
    let (db, working) = merge_held(db, &dir, &o);
    eprintln!("workers: compaction: working {working} B; compaction term {compaction_term} B");
    assert!(
        working <= compaction_term,
        "compaction: {working} > {compaction_term}"
    );
    db.close().expect("close");
    assert_packed(&dir, true, "after the compaction");
}

/// A merge in one part of as many inputs as writes allow, each larger than what the merge
/// reads ahead of it, fits its term: with any number of encode threads, with
/// dictionaries and without, and without compression.
#[test]
fn a_merge_of_many_inputs_fits_its_reserve_term() {
    let _serial = serial();
    const INPUTS: u64 = 19;
    const ROWS: u64 = 1_200;
    let mut over = Vec::new();
    for (threads, mode) in [
        (1, WriteMode::Dictionaries),
        (2, WriteMode::Dictionaries),
        (4, WriteMode::Dictionaries),
        (8, WriteMode::Dictionaries),
        (1, WriteMode::NoDictionary),
        (4, WriteMode::NoDictionary),
        (1, WriteMode::Off),
        (4, WriteMode::Off),
    ] {
        let what = format!("{threads} threads, {mode:?}");
        let mut o = Options::plain();
        o.background = Background::Threads;
        o.memtable_bytes = 16 << 20;
        o.block_cache_bytes = 256 * MIB;
        o.table_bytes = 8 * MIB;
        o.l0_compaction_trigger = INPUTS as usize + 1;
        o.l0_stop_trigger = INPUTS as usize + 1;
        o.compaction_threads = 1;
        if mode != WriteMode::Off {
            o.compression.codec = gluon_storage::compress::Codec::Simdlz;
        }
        o.compression.threads = threads;
        // Room for the reserve with dictionaries, or for one byte less.
        o.memory_budget = 3 * (o.memtable_bytes as u64)
            + o.block_cache_bytes
            + background_reserve(&o)
            + MIN_METADATA_BYTES;
        let (_, term) = if mode == WriteMode::NoDictionary {
            o.memory_budget -= 1;
            reserve_terms_no_dictionary(&o)
        } else {
            reserve_terms(&o)
        };
        let scratch = Scratch::new(&format!("many-{threads}-{mode:?}"));
        let dir = scratch.0.join("db");
        let fs: Arc<dyn Fs> = Arc::new(StdFs);
        let db = Db::open(fs, &dir, o.clone()).expect("open");
        assert_eq!(db.compression_mode(), mode, "fixture: {what}");
        for i in 0..INPUTS {
            let mut b = WriteBatch::new();
            for id in (0..ROWS).map(|j| j * INPUTS + i) {
                b.put(
                    format!("c{id:015}").as_bytes(),
                    &text_value(id, mid_values(id)),
                );
            }
            db.write(&b, false).expect("write");
            db.flush().expect("flush");
        }
        let shape = db.shape();
        assert_eq!(shape.tables.first().copied(), Some(INPUTS as usize));
        let (db, held) = merge_held(db, &dir, &o);
        db.close().expect("close");
        eprintln!("merge of {INPUTS}, {what}: {held} B of {term} B");
        assert!(
            held > INPUTS * 256 * 1024,
            "fixture: {what}: {held} B is less than what the inputs read ahead"
        );
        if held > term {
            over.push(format!("{what}: {held} B, over its term of {term} B"));
        }
    }
    assert!(over.is_empty(), "{}", over.join("\n"));
}

fn compressed_jobs(name: &str, mode: Background, threads: u8, len_of: LenOf) {
    let _serial = serial();
    let scratch = Scratch::new(name);
    let s = scale();
    let mut o = Options::plain();
    o.background = mode;
    o.memtable_bytes /= s;
    o.table_bytes /= s as u64;
    // No merge but the one asked for, and few inputs in its term.
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    // The term is that of a merge in one part, not in one for each core of the machine
    // (`tests/compaction_parts.rs` has those).
    o.compaction_threads = 1;
    o.compression.codec = gluon_storage::compress::Codec::Simdlz;
    o.compression.threads = threads;
    if mode == Background::Threads {
        // Four threads and the 8 MiB block cache of these options pass the default budget.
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
    let (db, working) = merge_held(db, &dir, &o);
    eprintln!(
        "{name}: compaction: working {working} B ({:.2} MiB); compaction term \
         {compaction_term} B ({:.2} MiB)",
        working as f64 / MIB as f64,
        compaction_term as f64 / MIB as f64
    );
    assert!(
        working <= compaction_term,
        "{name}: a compressed compaction held {working} B beyond the metadata, over the compaction term {compaction_term} B"
    );
    db.close().expect("close");
    assert_packed(&dir, false, &format!("{name}: after the compaction"));
}
