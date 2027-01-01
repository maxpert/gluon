//! **Allocation** with paged table metadata.
//!
//! - Warm gets on shells (shells only, 8 MiB cache, warmed) allocate as
//!   the resident path does: 1 per hit (the result), 0 per absent key or
//!   tombstone. The same counts at 2× (Full and shell tables mixed, after
//!   warm-up), and at an unlimited share (the resident path itself).
//! - A cold get on a shell (64-page cache, full, so evicted frames come
//!   back as spares) allocates at most 1 plus the metadata pages it
//!   admits that found no spare. Read here as at most `1 + 2 × (metadata
//!   pages read)`: a page admitted with no spare takes two allocations
//!   (`CachedPage::blank`: the `Arc` and the frame).
//!
//! The fixture is `meta_util::small` (tombstones of every tenth key in the
//! files). The counting allocator is `getpath_alloc`'s: it counts on the
//! armed thread only; tests run one at a time.
//!
//! Run: `cargo test -p gluon-storage --release --test meta_alloc`.

mod meta_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::{Mutex, MutexGuard, PoisonError};

use gluon_storage::Db;

use meta_util::*;

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters are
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
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations `f` makes on this thread.
fn measure<R>(f: impl FnOnce() -> R) -> (u64, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Keys of each kind, spread over the tables: present, tombstoned, absent.
fn keys(s: &Store) -> (Vec<u64>, Vec<u64>, Vec<u64>) {
    let mut rng = Rng::new(11);
    let (mut hit, mut dead, mut absent) = (Vec::new(), Vec::new(), Vec::new());
    while hit.len() < 500 || dead.len() < 200 || absent.len() < 200 {
        let i = rng.below(s.n - 1) + 1;
        if s.deleted(i) {
            if dead.len() < 200 {
                dead.push(i);
            }
        } else if hit.len() < 500 {
            hit.push(i);
        } else if absent.len() < 200 {
            absent.push(i);
        }
    }
    (hit, dead, absent)
}

/// Warm gets at `share`: 1 allocation per hit, 0 per tombstone or absent
/// key.
fn warm(share: Share) {
    let s = small();
    let ctx = format!("{share:?}, warm");
    let (db, fs) = s.open(share, Cache::Warm);
    fs.set_logging(false);
    let (hit, dead, absent) = keys(s);
    let run = |db: &Db| {
        for &i in &hit {
            get_ok(s, db, i, &ctx);
        }
        for &i in &dead {
            get_ok(s, db, i, &ctx);
        }
        for &i in &absent {
            get_none(db, &absent_key(i), &ctx);
        }
    };
    warm_up(s, &db, 0, &ctx);
    run(&db);
    run(&db);
    for (what, ks, per) in [
        ("hit", &hit, 1u64),
        ("tombstone", &dead, 0),
        ("absent", &absent, 0),
    ] {
        let mut out = Vec::new();
        for &i in ks.iter() {
            let k = if what == "absent" {
                absent_key(i)
            } else {
                s.key(i)
            };
            let (n, r) = measure(|| db.get(&k));
            r.unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(&k)));
            if n != per {
                out.push((show(&k), n));
            }
        }
        assert!(
            out.is_empty(),
            "{ctx}: {what} gets must allocate {per} each; {} did not, first {:?}",
            out.len(),
            &out[..out.len().min(5)]
        );
    }
}

#[test]
fn warm_gets_on_shells_allocate_as_the_resident_path() {
    let _g = serial();
    warm(Share::ShellsOnly);
}

#[test]
fn warm_gets_at_two_x_allocate_as_the_resident_path() {
    let _g = serial();
    warm(Share::TwoX);
}

#[test]
fn warm_gets_resident_reference() {
    let _g = serial();
    warm(Share::Unlimited);
}

/// A cold get on a shell: at most its value, 2 for each page it read, metadata or
/// frame, and 2 for the last key of its frame, which is built to compare it with the
/// index.
#[test]
fn cold_shell_gets_allocate_at_most_three_and_two_a_page() {
    let _g = serial();
    let s = small();
    let ctx = "shells only, cold";
    let (db, fs) = s.open(Share::ShellsOnly, Cache::Cold);
    let (hit, _, _) = keys(s);
    // Fill the cache, so frames come back as spares.
    for &i in hit.iter().take(200) {
        get_ok(s, &db, i, ctx);
    }
    let mut worst = Vec::new();
    for &i in &hit {
        let k = s.key(i);
        // The log's own growth is the test's allocation, not the get's:
        // empty it and keep room for this get's reads.
        fs.clear();
        fs.reserve(1024);
        let m = fs.mark();
        let (n, r) = measure(|| db.get(&k));
        r.unwrap();
        let pages = classify(&s.tables, &fs.since(m)).reads;
        if n > 3 + 2 * pages {
            worst.push((show(&k), n, pages));
        }
    }
    assert!(
        worst.is_empty(),
        "{ctx}: {} gets allocated more than 3 + 2 x pages read: first {:?}",
        worst.len(),
        &worst[..worst.len().min(5)]
    );
}
