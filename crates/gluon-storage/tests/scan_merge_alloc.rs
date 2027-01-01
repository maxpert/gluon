//! A scan returning N pairs over sources holding M >> N hidden or shadowed
//! entries allocates O(N) + O(sources) + the blocks it reads, not O(M).
//!
//! This binary installs a counting global allocator. Counts are per thread
//! and only while a measurement runs, so tests running in parallel do not
//! disturb each other. Each scan runs once untimed first, so one-time
//! per-thread setup (epoch registration, `arc_swap` debt slots) is not
//! charged to it. The blocks are not packed, so they lie in the pages that a scan
//! reads and are not cached. A source reads them through one buffer, which
//! doubles from 1 page to 64 as the scan goes on, [`READ_GROWTH`] times at most:
//! that is the "blocks read" term.
//!
//! Every measured scan returns N pairs whose keys and values have the same
//! lengths in every region, so the output costs the same; what differs
//! between regions is only how many entries the merge passes over:
//!
//! - `base`: one version per key (the baseline);
//! - `shadowed`: K versions per key, the newest visible;
//! - `newer`: one version visible at the snapshot and K - 1 newer ones;
//! - `deleted`: between consecutive live keys, K deleted keys, each a value
//!   under a tombstone.
//!
//! Tests:
//!
//! - **Tables only, exact.** All regions in one L0 table, an empty
//!   memtable. Hidden, shadowed, newer-than-snapshot and deleted entries
//!   add nothing over the baseline but the growth of the read buffer.
//! - **Mixed sources.** The memtable, three L0 tables and L1, each holding
//!   versions of the scanned keys. A region with 4x the hidden versions of
//!   another costs exactly the same allocations, at the newest snapshot
//!   (shadowed) and at an older one (newer than the snapshot). Against the
//!   baseline, which passes over no hidden entry, the allowance is 2
//!   allocations per source: the memtable cursor's buffer may grow once as
//!   its refills go from the first (smaller) one to full size, and the growth of
//!   each table's read buffer. And the whole scan stays within 2N + 16 + 8 per
//!   source, and that growth.
//!
//! The constants these tests use:
//!
//! - "O(sources)" is taken as at most 8 allocations per source for a whole
//!   scan, and at most 2 per source of difference caused by hidden
//!   entries; "O(N)" as 2 per output pair (its key and value) plus 16 for
//!   the result vector's growth and fixed costs.
//! - The memtable cursor may copy entries into a source-owned buffer, but that
//!   buffer is reused: refilling it does not allocate once it has reached its
//!   size, otherwise the allocations grow with M.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options, Snapshot};

// ---------------------------------------------------------------------------
// Counting allocator
// ---------------------------------------------------------------------------

struct Counting;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations<R>(f: impl FnOnce() -> R) -> (u64, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

// ---------------------------------------------------------------------------
// Stores
// ---------------------------------------------------------------------------

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// Pairs each measured scan returns.
const N: usize = 64;
/// Live keys per region: more than N, so `limit` ends every scan.
const KEYS: usize = 2 * N;
/// Bytes of every value a measured scan returns.
const VALUE_LEN: usize = 24;

/// Key `i` of region `r`: 12 bytes, so neighbours tie on their 8-byte
/// prefix and the merge compares past it.
fn key(r: u8, i: usize) -> Vec<u8> {
    let mut k = vec![r];
    k.extend_from_slice(format!("key{i:08}").as_bytes());
    k
}

/// A value of `VALUE_LEN` bytes naming its key and version.
fn value(r: u8, i: usize, v: usize) -> Vec<u8> {
    let s = format!("{}:{i:08}:{v:06}", r as char);
    let mut b = s.into_bytes();
    b.resize(VALUE_LEN, b'.');
    b
}

fn opts() -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 256 << 20;
        o.table_bytes = 256 << 20;
        o.l0_compaction_trigger = 1000;
        o.level_base_bytes = 1 << 30;
        o.level_multiplier = 10;
        o.sync_writes = false;
        o.block_cache_bytes = 512 << 20;
        // These shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

fn open() -> Db {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    Db::open(fs, Path::new("/db"), opts()).unwrap()
}

/// What a scan of region `r` from its first key must return: keys `0..N`
/// at version `v(i)`.
fn expected(r: u8, v: impl Fn(usize) -> usize) -> Pairs {
    (0..N).map(|i| (key(r, i), value(r, i, v(i)))).collect()
}

/// Allocations of one scan of N pairs from region `r`'s first key, at
/// `snap` or at the newest seq; the scan runs once untimed first. Checks
/// the result.
fn measure(db: &Db, snap: Option<&Snapshot>, r: u8, want: &Pairs) -> u64 {
    let start = key(r, 0);
    let run = || match snap {
        Some(s) => db.scan_at(s, &start, None, N).unwrap(),
        None => db.scan(&start, None, N).unwrap(),
    };
    let first = run();
    assert_eq!(
        &first, want,
        "region {}: the scan returned the wrong pairs",
        r as char
    );
    let (n, again) = allocations(run);
    assert_eq!(
        &again, want,
        "region {}: the second scan differs",
        r as char
    );
    n
}

/// Full scans at the newest seq and at every snapshot, so every block is
/// cached before measuring.
fn warm(db: &Db, snaps: &[&Snapshot]) {
    for _ in 0..2 {
        db.scan(b"", None, usize::MAX).unwrap();
        for s in snaps {
            db.scan_at(s, b"", None, usize::MAX).unwrap();
        }
    }
}

/// How often the read buffer of one table grows: 1, 2, 4 and so on to 64 pages.
const READ_GROWTH: u64 = 6;

/// Versions per key in the hidden-heavy regions of the tables-only store.
const K: usize = 32;

/// Tables only: every region in one L0 table and an empty memtable; one
/// snapshot `s` after the newer region's first version.
#[test]
fn tables_only_hidden_entries_add_only_the_growth_of_the_read_buffer() {
    let db = open();
    // base: one version.
    for i in 0..KEYS {
        db.put(&key(b'a', i), &value(b'a', i, 0)).unwrap();
    }
    // shadowed: K versions, the last visible.
    for v in 0..K {
        for i in 0..KEYS {
            db.put(&key(b's', i), &value(b's', i, v)).unwrap();
        }
    }
    // deleted: K deleted keys after each live key.
    for i in 0..KEYS {
        db.put(&key(b'd', i), &value(b'd', i, 0)).unwrap();
        for j in 0..K {
            let mut dead = key(b'd', i);
            dead.push(0);
            dead.extend_from_slice(format!("{j:04}").as_bytes());
            db.put(&dead, b"gone").unwrap();
            db.delete(&dead).unwrap();
        }
    }
    // newer: one version, then the snapshot, then K - 1 newer ones.
    for i in 0..KEYS {
        db.put(&key(b'n', i), &value(b'n', i, 0)).unwrap();
    }
    let s = db.snapshot();
    for v in 1..K {
        for i in 0..KEYS {
            db.put(&key(b'n', i), &value(b'n', i, v)).unwrap();
        }
    }
    db.flush().unwrap();
    warm(&db, &[&s]);

    let base = measure(&db, Some(&s), b'a', &expected(b'a', |_| 0));
    let shadowed = measure(&db, Some(&s), b's', &expected(b's', |_| K - 1));
    let deleted = measure(&db, Some(&s), b'd', &expected(b'd', |_| 0));
    let newer = measure(&db, Some(&s), b'n', &expected(b'n', |_| 0));
    let report = format!(
        "allocations per scan of {N} pairs: base {base}, shadowed {shadowed} \
         ({} hidden versions), deleted {deleted} ({} hidden entries), \
         newer than the snapshot {newer} ({} hidden versions)",
        N * (K - 1),
        N * 2 * K,
        N * (K - 1)
    );
    let most = base + READ_GROWTH;
    assert!(shadowed <= most, "shadowed versions allocate: {report}");
    assert!(deleted <= most, "deleted keys allocate: {report}");
    assert!(
        newer <= most,
        "versions newer than the snapshot allocate: {report}"
    );
    assert!(
        base <= (2 * N + 16 + 8 * 2) as u64,
        "the baseline scan is above 2N + 16 + 8 per source (2 sources): {report}"
    );
}

/// Versions per key per source in the two hidden-heavy regions of the
/// mixed store: `s` gets `LO`, `t` gets `HI`.
///
/// A scan of `N` keys passes 20,480 rows of each table in `s`. A frame holds at most
/// 4,096 / 24 = 170 of them, so that is 120 pages or more, and the read buffers of
/// both regions reach their full size (1 + 2 + 4 + .. + 32 pages come before it).
const LO: usize = 320;
const HI: usize = 1_280;
/// L0 tables in the mixed store.
const L0_TABLES: usize = 3;
/// Sources of the mixed store: the memtable, the L0 tables and L1.
const MIXED_SOURCES: u64 = 1 + L0_TABLES as u64 + 1;

/// The memtable, three L0 tables and L1. Regions `a` (base), `s` and `t`
/// each have one version in L1; then `s` gets `LO` and `t` gets `HI` more
/// versions in every L0 table and in the memtable. A snapshot `s0` taken
/// when only L1 held data sees L1's versions and none of the rest.
#[test]
fn mixed_sources_hidden_versions_do_not_scale() {
    let db = open();
    for r in *b"ast" {
        for i in 0..KEYS {
            db.put(&key(r, i), &value(r, i, 0)).unwrap();
        }
    }
    db.flush().unwrap();
    db.compact().unwrap();
    let s0 = db.snapshot();
    let mut version = 0;
    let mut add = |db: &Db, reps: [(u8, usize); 2]| {
        for (r, n) in reps {
            for _ in 0..n {
                version += 1;
                for i in 0..KEYS {
                    db.put(&key(r, i), &value(r, i, version)).unwrap();
                }
            }
        }
        version
    };
    for _ in 0..L0_TABLES {
        add(&db, [(b's', LO), (b't', HI)]);
        db.flush().unwrap();
    }
    let last = add(&db, [(b's', LO), (b't', HI)]);
    let last_s = last - HI;
    warm(&db, &[&s0]);

    let base = measure(&db, None, b'a', &expected(b'a', |_| 0));
    let lo = measure(&db, None, b's', &expected(b's', |_| last_s));
    let hi = measure(&db, None, b't', &expected(b't', |_| last));
    let lo_old = measure(&db, Some(&s0), b's', &expected(b's', |_| 0));
    let hi_old = measure(&db, Some(&s0), b't', &expected(b't', |_| 0));
    let per_key = |n: usize| (L0_TABLES + 1) * n;
    let report = format!(
        "allocations per scan of {N} pairs over {MIXED_SOURCES} sources: base {base}; \
         newest seq: {lo} ({} hidden per key), {hi} ({} hidden per key); \
         older snapshot: {lo_old}, {hi_old}",
        per_key(LO),
        per_key(HI)
    );
    assert_eq!(hi, lo, "shadowed versions allocate: {report}");
    assert_eq!(
        hi_old, lo_old,
        "versions newer than the snapshot allocate: {report}"
    );
    for (what, n) in [
        ("shadowed", lo),
        ("shadowed", hi),
        ("newer", lo_old),
        ("newer", hi_old),
    ] {
        let growth = READ_GROWTH * (MIXED_SOURCES - 1);
        assert!(
            n <= base + 2 * MIXED_SOURCES + growth,
            "{what}: {n} is more than the baseline plus 2 per source and {growth}: {report}"
        );
        assert!(
            n <= (2 * N) as u64 + 16 + 8 * MIXED_SOURCES + growth,
            "{what}: {n} is above 2N + 16 + 8 per source and {growth}: {report}"
        );
    }
}
