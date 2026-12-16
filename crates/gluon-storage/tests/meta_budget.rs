//! Slice 050, acceptance 4: **memory never exceeds the shares.**
//!
//! Through load, gets, scans, and a writer with flushes and background
//! compactions (`Threads`), at 2× and below the shells, after every 1,000
//! operations and at quiescence:
//!
//! - `metadata.live ≤ limit` with `over` clear (the fixture keeps L0 and
//!   held tables far below the share: the writer's memtables are 128 KiB);
//! - `block_cache.live ≤` its limit;
//! - per block cache shard, the `Meta` charge ≤ its `meta_page_share` cap
//!   (`Db::cache_meta_usage`);
//! - at quiescence: the tables' charges add up to `metadata.live`; a
//!   shell charges `SHELL_OVERHEAD + PAGE_CHARGE + its footer keys`
//!   (`SHELL_OVERHEAD` one constant); a Full table its unlimited-share
//!   charge; `metadata_wanted` the sum of the tables' Full charges
//!   (`named::assert_charges_exact`);
//! - the process heap stays within `memory_budget + SLACK` above what it
//!   held before the store opened (`memory_budget_bound`'s counting
//!   allocator; the fixture's `SimFs` files are heap and were there
//!   before).
//!
//! Also the knobs: `Options::metadata_limit` caps the share at
//! `min(remainder, value)` (below the 16 MiB floor too);
//! `Options::meta_page_share` defaults to 50 and is refused above 100.
//!
//! Tests take [`SERIAL`] (the heap counters are process-wide).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_budget`.

mod meta_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::{Db, Error, Options};

use meta_util::named;
use meta_util::*;

// ---------------------------------------------------------------------------
// Counting allocator (`memory_budget_bound.rs`'s method)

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
            shrank(layout.size());
            grew(new_size);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        shrank(layout.size());
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Heap the run may hold above the budget: thread stacks' bookkeeping,
/// test vectors (scan results, the model), the log.
const SLACK: i64 = 64 << 20;

// ---------------------------------------------------------------------------

/// The checks every 1,000 operations.
#[track_caller]
fn check_usage(db: &Db, ctx: &str) {
    let u: MemoryUsage = db.memory_usage();
    assert!(
        u.metadata.live <= u.metadata.limit && !u.over,
        "{ctx}: metadata {:?}, over {}",
        u.metadata,
        u.over
    );
    assert!(
        u.block_cache.live <= u.block_cache.limit,
        "{ctx}: block cache {:?}",
        u.block_cache
    );
    for (i, (meta, cap)) in db.cache_meta_usage().into_iter().enumerate() {
        assert!(
            meta <= cap,
            "{ctx}: shard {i}: Meta charge {meta} B above its cap {cap} B"
        );
    }
}

/// Acceptance 4 at `share`: loads, gets, scans and a writer with
/// background flushes and compactions, checked every 1,000 operations and
/// at quiescence.
fn shares_hold(share: Share) {
    let s = big();
    let ctx = format!("{share:?}");
    let base = LIVE.load(Ordering::Relaxed);
    PEAK.store(base, Ordering::Relaxed);
    ARMED.store(true, Ordering::Relaxed);
    let (db, _fs) = s.open_with(share, Cache::Warm, |o| {
        o.background = Background::Threads;
        o.memtable_bytes = 128 << 10;
    });
    let budget = db.memory_usage().budget;
    let db = Arc::new(db);
    let writer = {
        let db = Arc::clone(&db);
        std::thread::spawn(move || {
            // Debug: fewer flushes, so L0 (pinned, Full) stays far below the
            // share below the shells of the smaller debug fixture.
            for j in 0..if RELEASE { 30_000u64 } else { 2_000 } {
                let k = format!("w{j:015}").into_bytes();
                db.put(&k, &value(&k, 9, 100)).unwrap();
            }
        })
    };
    let mut rng = Rng::new(3);
    let mut ops = 0u64;
    while !writer.is_finished() || ops < 20_000 {
        for _ in 0..1000 {
            let i = rng.below(s.n);
            if rng.below(50) == 0 {
                let start = s.key(i);
                let got = db.scan(&start, Some(b"l"), 100).unwrap();
                assert!(!got.is_empty(), "{ctx}: scan from {}", show(&start));
            } else {
                get_ok(s, &db, i, &ctx);
            }
            ops += 1;
        }
        check_usage(&db, &format!("{ctx}, after {ops} operations"));
        if ops > 400_000 {
            break;
        }
    }
    writer.join().unwrap();
    db.flush().unwrap();
    db.compact().unwrap();
    check_usage(&db, &format!("{ctx}, quiescent"));
    named::assert_charges_exact(s, &db, Cache::Warm, &format!("{ctx}, quiescent"));
    ARMED.store(false, Ordering::Relaxed);
    let peak = PEAK.load(Ordering::Relaxed) - base;
    assert!(
        peak <= budget as i64 + SLACK,
        "{ctx}: the heap grew by {peak} B, above the budget {budget} B + {SLACK} B"
    );
    Arc::try_unwrap(db).ok().unwrap().close().unwrap();
}

#[test]
fn two_x_stays_within_the_shares() {
    let _g = serial();
    shares_hold(Share::TwoX);
}

#[test]
fn below_the_shells_stays_within_the_shares() {
    let _g = serial();
    shares_hold(Share::BelowShells);
}

/// The exact charges at 2× with every table loaded (the canary "the shell
/// charge omits the root frame" fails it).
#[test]
fn charges_are_exact() {
    let _g = serial();
    named::charges_exact_2x();
}

/// Decision 6: `metadata_limit` caps the share at `min(remainder,
/// value)`, below the 16 MiB floor too.
#[test]
fn metadata_limit_caps_the_share() {
    let _g = serial();
    let limit = |cap: Option<u64>| {
        let mut o = base_options();
        o.metadata_limit = cap;
        let db = open(Arc::new(Sim::new()), o);
        let u = db.memory_usage();
        db.close().unwrap();
        u.metadata.limit
    };
    let rest = limit(None);
    assert!(rest >= 16 * MIB, "the remainder {rest} B");
    assert_eq!(limit(Some(rest + 1)), rest);
    assert_eq!(limit(Some(rest)), rest);
    assert_eq!(limit(Some(MIB)), MIB);
    assert_eq!(limit(Some(1)), 1);
}

/// Decision 5: `meta_page_share` is 50 by default, and above 100 refused.
#[test]
fn meta_page_share_is_validated() {
    let _g = serial();
    assert_eq!(Options::default().meta_page_share, 50);
    for ok in [0u8, 50, 100] {
        let mut o = base_options();
        o.meta_page_share = ok;
        open(Arc::new(Sim::new()), o).close().unwrap();
    }
    let mut o = base_options();
    o.meta_page_share = 101;
    let r = Db::open(Arc::new(Sim::new()), std::path::Path::new(DIR), o);
    assert!(
        matches!(r, Err(Error::InvalidArgument(_))),
        "meta_page_share 101: {:?}",
        r.err()
    );
}
