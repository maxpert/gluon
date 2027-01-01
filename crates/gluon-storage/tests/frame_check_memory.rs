//! The memory of the check and of the repair of tables does not grow with
//! their values. A counting `GlobalAlloc` (the only test in this binary) measures
//! the peak heap of both on two stores of two tables each, the second one about ten
//! times the size of the first:
//!
//! - **repair:** within the background share plus [`ALLOWANCE`], as
//!   `tests/repair_memory.rs` has it, and at most [`GROWTH`] more for the large
//!   store. A second run repairs the tables without their footers;
//! - **check:** the scratch of 1 MiB, the index and note of one table (which it
//!   charges, and which take at most three times their pages), and [`GROWTH`].
//!
//! The stores are `StdFs` directories under `$TMPDIR`: a `SimFs` keeps its files on
//! the heap.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gluon_storage::budget::background_reserve;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options};

struct Counting;
static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: forwards every call to `System` unchanged; only counts bytes.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        // SAFETY: the caller's contract for `alloc` is passed on as is.
        let p = unsafe { System.alloc(l) };
        if !p.is_null() {
            let now = LIVE.fetch_add(l.size(), Ordering::Relaxed) + l.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }

    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size(), Ordering::Relaxed);
        // SAFETY: `p` came from `System.alloc` with layout `l`.
        unsafe { System.dealloc(p, l) }
    }
}

#[global_allocator]
static A: Counting = Counting;

const ALLOWANCE: u64 = 4 << 20;
const GROWTH: u64 = 1 << 20;
const PAGE: u64 = 4096;

fn opts() -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 64 << 20;
    o.block_cache_bytes = 1 << 20;
    o.table_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.sync_writes = false;
    o
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// 300 bytes, every 50th 40,000: a cut value.
fn value(i: u64) -> Vec<u8> {
    let len = if i.is_multiple_of(50) { 40_000 } else { 300 };
    let words = (0..len / 8 + 1).flat_map(|w| mix(i * 10_007 + w).to_le_bytes());
    words.take(len as usize).collect()
}

/// A store of two tables with `n` keys each. Returns the bytes of its tables, and
/// of the index, note and range tombstones of the larger one.
fn build(d: &Path, n: u64) -> (u64, u64) {
    std::fs::create_dir_all(d).unwrap();
    let db = Db::open(Arc::new(StdFs), d, opts()).unwrap();
    for from in [0, 1] {
        for i in 0..n {
            let i = 2 * i + from;
            db.put(format!("key{i:012}").as_bytes(), &value(i)).unwrap();
        }
        db.flush().unwrap();
    }
    db.close().unwrap();
    let (mut all, mut meta) = (0, 0);
    for p in table_files(d) {
        let b = std::fs::read(&p).unwrap();
        let f = &b[b.len() - PAGE as usize..];
        assert!(f.starts_with(b"GLUONTB3"));
        all += b.len() as u64;
        // Filter, note and index: everything behind the frames.
        let frames = u64::from(u32::from_le_bytes(f[0x38..0x3C].try_into().unwrap()));
        meta = meta.max(b.len() as u64 - frames * PAGE);
    }
    (all, meta)
}

fn table_files(d: &Path) -> Vec<std::path::PathBuf> {
    let files = std::fs::read_dir(d).unwrap().map(|e| e.unwrap().path());
    files
        .filter(|p| p.extension().is_some_and(|x| x == "gtb"))
        .collect()
}

/// The peak heap of `f` above what was live before it.
fn peak(f: impl FnOnce()) -> u64 {
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    f();
    PEAK.load(Ordering::Relaxed).saturating_sub(base) as u64
}

fn peak_of_check(d: &Path) -> u64 {
    let db = Db::open(Arc::new(StdFs), d, opts()).unwrap();
    let p = peak(|| assert!(db.verify().unwrap().is_clean()));
    db.close().unwrap();
    p
}

fn peak_of_repair(d: &Path, lost: bool) -> u64 {
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    peak(|| {
        let r = repair(fs, d, &RepairOptions::new(opts())).unwrap();
        assert_eq!(r.lost(), lost, "{r:?}");
        assert!(r.tables.iter().map(|t| t.entries_recovered).sum::<u64>() > 1_000);
    })
}

#[test]
fn check_and_repair_stay_within_their_limits() {
    let root = std::env::temp_dir().join(format!("gluon-frame-memory-{}", std::process::id()));
    let share = background_reserve(&opts());
    let mut repairs = Vec::new();
    for (name, n) in [("small", 2_000), ("large", 24_000)] {
        let d = root.join(name);
        let (bytes, meta) = build(&d, n);
        let check = peak_of_check(&d);
        let limit = (1 << 20) + 3 * meta + GROWTH;
        eprintln!("{name}: tables {bytes} B, behind the frames {meta} B: check {check} B");
        assert!(
            check <= limit,
            "{name}: the check took {check} B, above {limit} B"
        );

        // The same store once more, without its indexes, notes and footers: the last
        // pages of each file.
        let damaged = root.join(format!("{name}-damaged"));
        copy(&d, &damaged);
        for p in table_files(&damaged) {
            let mut b = std::fs::read(&p).unwrap();
            let at = b.len() - 3 * PAGE as usize;
            b[at..].fill(0x5A);
            std::fs::write(&p, b).unwrap();
        }
        let whole = peak_of_repair(&d, false);
        // The values packed with a dictionary, if there is one, go with the footer.
        let scan = peak_of_repair(&damaged, false);
        eprintln!("{name}: share {share} B: repair {whole} B, without footers {scan} B");
        repairs.push([whole, scan]);
        std::fs::remove_dir_all(&d).unwrap();
        std::fs::remove_dir_all(&damaged).unwrap();
    }
    std::fs::remove_dir_all(&root).unwrap();
    for (small, large) in repairs[0].iter().zip(repairs[1]) {
        assert!(
            large <= share + ALLOWANCE,
            "{large} B, above {share} B and 4 MiB"
        );
        assert!(
            large <= small + GROWTH,
            "it grows: {small} B, then {large} B"
        );
    }
}

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let to = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy(&e.path(), &to);
        } else {
            std::fs::copy(e.path(), to).unwrap();
        }
    }
}
