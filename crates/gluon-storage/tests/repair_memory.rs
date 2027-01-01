//! Repair streams: its memory does not grow with the store. A counting
//! `GlobalAlloc` (forwarding to `System`; the only test in this binary, so
//! nothing else allocates meanwhile) measures the peak heap of `repair` on two
//! stores built with the same options, one about 7 MiB and one at least ten
//! times the background share repair is charged to
//! (`budget::background_reserve` of `RepairOptions::open`, about 7.8 MiB here;
//! see `repair_util`):
//!
//! - the large store's peak is within the share plus a fixed allowance
//!   ([`ALLOWANCE`]: the report, the version, the output's index and
//!   filter, allocator slack);
//! - it does not grow with the store: the large store's peak is at most
//!   [`GROWTH`] above the small one's.
//!
//! The stores are `StdFs` directories under `$TMPDIR` (the RAM disk): a
//! `SimFs` keeps every file on the heap, so the output would count.

use std::alloc::{GlobalAlloc, Layout, System};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use gluon_storage::budget::background_reserve;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options, WriteBatch};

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

/// What the large store's peak may pass the background share by.
const ALLOWANCE: u64 = 4 << 20;
/// What the large store's peak may pass the small one's by.
const GROWTH: u64 = 1 << 20;

const SMALL_KEYS: u64 = 16_000;
/// Ten times the share (8,226,400 B) at 478 B of tables a key is 172,100 keys.
const LARGE_KEYS: u64 = 180_000;

/// The stores' and the repair's options: a background share near its
/// floor, 256 KiB output tables.
fn mem_opts() -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 4 << 20;
    o.max_imms = 2;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.table_bytes = 256 << 10;
    o.level_base_bytes = 8 << 20;
    o.level_multiplier = 10;
    o.block_cache_bytes = 1 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o
}

fn key(i: u64) -> Vec<u8> {
    let h = xxhash_rust::xxh3::xxh3_64_with_seed(&i.to_le_bytes(), 59);
    format!("key{i:08}-{h:016x}{:016x}", h.rotate_left(17)).into_bytes()
}

/// Short values (100 to 400 bytes), a long one (1,000 bytes) every
/// tenth key.
fn val(i: u64, round: u64) -> Vec<u8> {
    let mut r = SimRng::new(i ^ (round << 40));
    let len = if i.is_multiple_of(10) {
        1_000
    } else {
        100 + r.below(300) as usize
    };
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        v.extend_from_slice(&r.next_u64().to_le_bytes());
    }
    v.truncate(len);
    v
}

/// A store of `keys` keys in `d` (compacted levels, some L0, a deleted
/// range, a live WAL); returns the bytes of its tables.
fn build(d: &Path, keys: u64) -> u64 {
    let _ = std::fs::remove_dir_all(d);
    std::fs::create_dir_all(d).expect("test: mkdir");
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let db = Db::open(Arc::clone(&fs), d, mem_opts()).expect("test: open");
    let mut b = WriteBatch::new();
    for i in 0..keys {
        b.put(&key(i), &val(i, 0));
        if b.len() >= 100 {
            db.write(&b, false).expect("test: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("test: write");
    }
    db.delete_range(&key(keys / 3), Some(&key(keys / 3 + 500)))
        .expect("test: delete_range");
    db.flush().expect("test: flush");
    for i in (0..keys).step_by(7) {
        db.put(&key(i), &val(i, 1)).expect("test: put");
    }
    db.flush().expect("test: flush");
    for i in (0..keys).step_by(997) {
        db.delete(&key(i)).expect("test: delete");
    }
    db.sync_wal().expect("test: sync_wal");
    db.close().expect("test: close");
    std::fs::read_dir(d)
        .expect("test: read_dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().extension().is_some_and(|x| x == "gtb"))
        .map(|e| e.metadata().map(|m| m.len()).unwrap_or(0))
        .sum()
}

/// The peak heap of a repair of `d`, above what was live before it.
fn peak_of_repair(d: &Path) -> u64 {
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    let r = repair(fs, d, &RepairOptions::new(mem_opts()));
    let peak = PEAK.load(Ordering::Relaxed).saturating_sub(base) as u64;
    let r = r.unwrap_or_else(|e| panic!("{}: repair returned Err: {e:?}", d.display()));
    drop(r);
    peak
}

#[test]
fn peak_heap_within_budget_and_flat() {
    let root: PathBuf =
        std::env::temp_dir().join(format!("gluon-repair-memory-{}", std::process::id()));
    let share = background_reserve(&mem_opts());
    let small = root.join("small");
    let large = root.join("large");
    let small_bytes = build(&small, SMALL_KEYS);
    let large_bytes = build(&large, LARGE_KEYS);
    assert!(
        large_bytes >= 10 * share,
        "test bug: the large store is {large_bytes} B, not ten times the share {share} B"
    );
    let p_small = peak_of_repair(&small);
    let p_large = peak_of_repair(&large);
    eprintln!(
        "share {share} B; small store {small_bytes} B: peak {p_small} B; large store \
         {large_bytes} B: peak {p_large} B"
    );
    let _ = std::fs::remove_dir_all(&root);
    assert!(
        p_large <= share + ALLOWANCE,
        "repair of a {large_bytes} B store peaked at {p_large} B, above the background share \
         {share} B plus {ALLOWANCE} B"
    );
    assert!(
        p_large <= p_small + GROWTH,
        "repair's peak grows with the store: {p_small} B for {small_bytes} B, {p_large} B for \
         {large_bytes} B"
    );
}
