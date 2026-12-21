//! Slice CD fix round, review findings 1 and 2 (major): what a packed read
//! allocates and charges (design 06 §5.2, §5.5; rule 8; the rulings of
//! 2026-12-21).
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts allocations (`alloc`,
//! `alloc_zeroed`, `realloc`), logs their sizes, and sums the net heap
//! bytes (allocated less freed). Tests run on their own threads, and the
//! stores run `Inline` background, so nothing else counts.
//!
//! - **Finding 2, get (§5.2):** kind 2, and kind 5 within one page, decode
//!   straight from the frame or cached page into the result. A cached
//!   packed get of a kind 2 value, and of a single-page kind 5 one,
//!   allocates exactly what the raw twin's get of the same key (the same
//!   decoded size) allocates: one result buffer, no staging copy of the
//!   stored bytes. With and without a dictionary, runs and ILV.
//! - **Finding 2, `multi_get`:** over every packed key of the store, a
//!   cached `multi_get` allocates no more than the raw twin's over the
//!   same keys: its scratch is not thrown away per packed key.
//! - **Finding 2, the cross-page scratch (§5.5 "Scratch for a stored run
//!   value that crosses pages: reader-held, 64 KiB per reader"):** after a
//!   get of the 65,535 B stored value (it crosses pages), on a fresh
//!   reader thread, the metadata share (where reader-held bytes are
//!   charged) holds at least those 65,535 B more than after a get of a
//!   kind 2 value on the same thread, and at most 64 KiB + 4 KiB more.
//!   Reading: the ruling's scratch is "reusable" and "charged", so its
//!   charge stands while the reader keeps it, not only during the get.
//! - **Finding 1, the iterator's second buffer:** positioned on the
//!   65,536 B packed value with `value()` read, the iterator's net heap
//!   growth that is not charged to the metadata share is no more than the
//!   stored twin's iterator's at the same position (plus 4 KiB): every
//!   buffer it adds (the decoded value, and the stored bytes if it keeps
//!   them) is charged; and its charge is at most the stored twin's plus
//!   80 KiB (the ruling's "about 128 KiB per source": the decoded value
//!   and the stored bytes, where the twin holds the stored bytes alone).
//!
//! Every failure names its fixture and the logged allocation sizes.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test cd_alloc`.

mod audit_util;
mod cc_util;
mod cd_util;
mod verify_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use gluon_storage::db::ValueLayout;
use gluon_storage::{Db, IterOptions};

use cc_util::*;
use cd_util::*;

// ───────────────────────────── counting allocator ─────────────────────────────

struct Counting;

/// Sizes logged per measurement; later allocations are counted only.
const LOG: usize = 64;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static NET: Cell<isize> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

fn count(size: usize) {
    if armed() {
        let _ = ALLOCS.try_with(|c| {
            let n = c.get();
            if n < LOG {
                let _ = SIZES.try_with(|s| s[n].set(size));
            }
            c.set(n + 1);
        });
    }
}

fn net(delta: isize) {
    if armed() {
        let _ = NET.try_with(|c| c.set(c.get() + delta));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        net(layout.size() as isize);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        net(layout.size() as isize);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        net(new_size as isize - layout.size() as isize);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        net(-(layout.size() as isize));
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What one measured call did on this thread.
#[derive(Debug)]
struct Allocs {
    total: usize,
    /// Sizes of the first [`LOG`].
    sizes: Vec<usize>,
    /// Net heap bytes (allocated less freed).
    net: isize,
}

/// The allocations `f` makes on this thread.
fn measure<R>(f: impl FnOnce() -> R) -> (Allocs, R) {
    ALLOCS.with(|c| c.set(0));
    NET.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    let total = ALLOCS.with(Cell::get);
    let sizes = SIZES.with(|s| s[..total.min(LOG)].iter().map(Cell::get).collect());
    (
        Allocs {
            total,
            sizes,
            net: NET.with(Cell::get),
        },
        r,
    )
}

/// `f` twice unmeasured (the thread's registrations, the cache filled,
/// the dictionaries loaded, scratch grown), then measured.
fn steady<R>(mut f: impl FnMut() -> R) -> (Allocs, R) {
    drop(f());
    drop(f());
    measure(f)
}

/// Failures collected across a test's fixtures and clauses (each check's
/// panic text), reported together when the test ends, so one run shows
/// every fixture's result. Fixture checks still panic at once.
#[derive(Default)]
struct Fails(Vec<String>);

impl Fails {
    fn check(&mut self, f: impl FnOnce()) {
        if let Err(p) = no_panic(f) {
            self.0.push(p);
        }
    }

    #[track_caller]
    fn finish(self) {
        let n = self.0.len();
        assert!(
            n == 0,
            "{n} checks failed:\n{}",
            self.0
                .iter()
                .take(40)
                .cloned()
                .collect::<Vec<_>>()
                .join("\n")
        );
    }
}

fn specs() -> Vec<Spec> {
    let mut v = Vec::new();
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            v.push(Spec::new(Shape::L1, layout, dict));
        }
    }
    v
}

fn metadata(db: &Db) -> u64 {
    db.memory_usage().metadata.live
}

// ───────────────────────────── finding 2: get ─────────────────────────────

/// Finding 2 (§5.2: kind 2 "→ one block decode into the caller's `Vec`";
/// "a value inside one page, and every inline value, is decoded from the
/// frame"): a cached packed get of a kind 2 value, and of a kind 5 value
/// that lies in one page, allocates exactly what the raw twin's cached get
/// of the same key allocates (one buffer: the result). Today the stored
/// bytes are first copied into the result, then decoded into a second
/// buffer.
#[test]
fn a_cached_packed_get_allocates_only_its_result() {
    let mut fails = Fails::default();
    for spec in specs() {
        let (fx, raw) = with_twin(&spec, Twin::Raw);
        let what = fx.what();
        let db = fx.open_ok();
        let rdb = raw.open_ok();
        let k2 = fx.nth_packed(fx.first_kind2()).key.clone();
        let k5 = fx
            .packed()
            .into_iter()
            .find(|e| e.is_kind5() && !crosses_pages(&fx, e))
            .unwrap_or_else(|| panic!("{what}: fixture: a kind 5 value in one page"))
            .key
            .clone();
        for (label, k) in [("kind 2", &k2), ("single-page kind 5", &k5)] {
            let want = fx.model[k].clone();
            let w = format!("{what}: cached get of the {label} value {}", show(k));
            let (p, got) = steady(|| db.get(k));
            fails.check(|| {
                assert!(
                    got.as_ref().ok() == Some(&want),
                    "{w}: the value ({:?})",
                    got.map(|v| v.map(|v| v.len()))
                );
            });
            let (r, rgot) = steady(|| rdb.get(k));
            fails.check(|| {
                assert!(
                    rgot.as_ref().ok() == Some(&want),
                    "{w}: the raw twin's value"
                );
            });
            println!(
                "cd_alloc report: {w}: {} allocations {:?} (raw twin: {} {:?})",
                p.total, p.sizes, r.total, r.sizes
            );
            fails.check(|| {
            assert_eq!(
                p.total,
                r.total,
                "{w}: {} allocations of sizes {:?}; the raw twin's get of the same {} B value: {} \
                 ({:?}). Want one result buffer and no staging copy",
                p.total,
                p.sizes,
                want.as_ref().map_or(0, Vec::len),
                r.total,
                r.sizes
            );
            });
        }
        db.close().expect("close");
        rdb.close().expect("close");
    }
    fails.finish();
}

/// Finding 2 (`multi_get` "throws away its thread-local scratch after
/// every packed key"): a cached `multi_get` of every packed key (in key
/// order) allocates no more than the raw twin's of the same keys.
#[test]
fn multi_get_of_packed_keys_keeps_its_scratch() {
    let mut fails = Fails::default();
    for spec in specs() {
        let (fx, raw) = with_twin(&spec, Twin::Raw);
        let what = fx.what();
        let db = fx.open_ok();
        let rdb = raw.open_ok();
        let keys = fx.packed_keys();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let want: Vec<Option<Vec<u8>>> = keys.iter().map(|k| fx.model[k].clone()).collect();
        let w = format!("{what}: cached multi_get of {} packed keys", keys.len());
        let (p, got) = steady(|| db.multi_get(&refs));
        fails.check(|| {
            assert!(
                got.as_ref().ok() == Some(&want),
                "{w}: the values ({:?})",
                got.err()
            );
        });
        let (r, rgot) = steady(|| rdb.multi_get(&refs));
        fails.check(|| {
            assert!(rgot.as_ref().ok() == Some(&want), "{w}: the raw twin's");
        });
        println!(
            "cd_alloc report: {w}: {} allocations (raw twin: {})",
            p.total, r.total
        );
        fails.check(|| {
        assert!(
            p.total <= r.total,
            "{w}: {} allocations (first sizes {:?}); the raw twin's multi_get of the same keys: {} \
             ({:?}). Want no scratch reallocated per packed key",
            p.total,
            p.sizes,
            r.total,
            r.sizes
        );
        });
        db.close().expect("close");
        rdb.close().expect("close");
    }
    fails.finish();
}

// ───────────────────────────── finding 2: cross-page scratch ─────────────────────────────

/// Finding 2 (§5.5, rule 8): the reusable 64 KiB scratch a stored value
/// that crosses pages is gathered into is charged as reader-held bytes.
/// Each spec runs on a fresh thread (one reader): a kind 2 get first (the
/// dictionary and any map loaded), then the metadata share's live bytes,
/// then a get of the 65,535 B stored value (it crosses pages): the share
/// holds at least 65,535 B more, and at most 64 KiB + 4 KiB more.
#[test]
fn a_cross_page_packed_get_charges_its_scratch() {
    cross_page_charge("get", |db, k| {
        db.get(k).expect("get").expect("live");
    });
}

/// Slice CE (folded CD review gap 3): the same through `multi_get`, which
/// keeps its scratch across the keys it reads.
#[test]
fn a_cross_page_packed_multi_get_charges_its_scratch() {
    cross_page_charge("multi_get", |db, k| {
        let got = db.multi_get(&[k]).expect("multi_get");
        assert!(got[0].is_some(), "multi_get: live");
    });
}

fn cross_page_charge(op: &str, read: impl Fn(&Db, &[u8]) + Sync) {
    let mut fails = Fails::default();
    for layout in [ValueLayout::Runs, ilv4()] {
        for dict in [true, false] {
            let spec = edge_spec(Spec::new(Shape::L1, layout, dict));
            let fx = packed_store(&spec);
            let what = fx.what();
            let big = key(EDGE_MAX);
            let e = fx
                .ents
                .iter()
                .find(|e| e.key == big)
                .expect("fixture: the big entry")
                .clone();
            assert!(
                e.is_kind5() && crosses_pages(&fx, &e),
                "{what}: fixture: the 65,535 B stored value is kind 5 and crosses pages"
            );
            let k2 = fx.nth_packed(fx.first_kind2()).key.clone();
            let held = std::thread::scope(|s| {
                s.spawn(|| {
                    let db = fx.open_ok();
                    check_get(&db, &k2, fx.model[&k2].as_ref(), false, &what);
                    check_get(&db, &k2, fx.model[&k2].as_ref(), false, &what);
                    let base = metadata(&db);
                    read(&db, &big);
                    let held = metadata(&db) as i64 - base as i64;
                    db.close().expect("close");
                    held
                })
                .join()
                .expect("reader thread")
            });
            println!(
                "cd_alloc report: {what}: a {op} of the 65,535 B stored value: metadata share +{held} B"
            );
            fails.check(|| {
            assert!(
                (65_535..=65_536 + 4_096).contains(&held),
                "{what}: after a {op} of the 65,535 B stored value (it crosses pages) the reader-held \
                 charge grew {held} B: want its 64 KiB scratch charged (65,535..=69,632 B)"
            );
            });
        }
    }
    fails.finish();
}

// ───────────────────────────── finding 1: the iterator's buffers ─────────────────────────────

/// One iterator's figures, positioned on `big` with `value()` read.
#[derive(Debug, Clone, Copy)]
struct Held {
    /// Metadata share growth.
    charged: i64,
    /// Net heap growth on this thread.
    heap: i64,
}

impl Held {
    fn uncharged(&self) -> i64 {
        self.heap - self.charged
    }
}

/// `db.iter` + `seek(big)` + `value()`, measured: the metadata share's
/// growth and the thread's net heap growth while the iterator lives.
fn held_at(db: &Db, big: &[u8], want: &[u8], what: &str) -> Held {
    let base = metadata(db);
    let (a, it) = measure(|| {
        let mut it = db.iter(IterOptions::default()).expect("iter");
        it.seek(big).unwrap_or_else(|e| panic!("{what}: seek: {e}"));
        assert_eq!(it.key(), Some(big), "{what}: positioned");
        assert!(it.value() == Some(want), "{what}: the value");
        it
    });
    let charged = metadata(db) as i64 - base as i64;
    drop(it);
    Held {
        charged,
        heap: a.net as i64,
    }
}

/// Finding 1 (ruling: "the stored bytes may be held in a second
/// reader-held buffer, charged; about 128 KiB per source is accepted"):
/// an iterator positioned on the 65,536 B packed value (65,535 stored),
/// `value()` read, leaves no more of its heap growth uncharged than the
/// stored twin's iterator at the same key does (+ 4 KiB), and charges at
/// most the twin's + 80 KiB. Each store is warmed by the same sequence
/// first.
#[test]
fn iterator_charges_every_buffer_it_adds_for_a_packed_value() {
    iterator_charges(true);
}

/// Slice CE (folded CD review gap 3): the same with no dictionary (slot
/// 0: the iterator's slot-0 decoder and buffers).
#[test]
fn iterator_charges_every_buffer_it_adds_for_a_slot0_packed_value() {
    iterator_charges(false);
}

fn iterator_charges(dict: bool) {
    let mut fails = Fails::default();
    for layout in [ValueLayout::Runs, ilv4()] {
        let spec = edge_spec(Spec::new(Shape::L1, layout, dict));
        let (fx, tw) = with_twin(&spec, Twin::Stored);
        let what = fx.what();
        let big = key(EDGE_MAX);
        let warm = fx.nth_packed(fx.first_kind2()).key.clone();
        let figures = |f: &Fixture| -> Held {
            let db = f.open_ok();
            check_get(&db, &warm, f.model[&warm].as_ref(), false, &f.what());
            let want = f.model[&big].clone().expect("live");
            held_at(&db, &big, &want, &f.what());
            let h = held_at(&db, &big, &want, &f.what());
            db.close().expect("close");
            h
        };
        let (p, t) = (figures(&fx), figures(&tw));
        println!("cd_alloc report: {what}: packed iterator {p:?}, stored twin's {t:?}");
        fails.check(|| {
            assert!(
                p.uncharged() <= t.uncharged() + 4_096,
                "{what}: the iterator on the packed value grew the heap {} B and charged {} B \
             ({} B uncharged); the stored twin's: {} B, {} B ({} B uncharged). Every buffer the \
             packed value adds must be charged",
                p.heap,
                p.charged,
                p.uncharged(),
                t.heap,
                t.charged,
                t.uncharged()
            );
        });
        fails.check(|| {
            assert!(
                p.charged <= t.charged + 80 * 1024,
                "{what}: the iterator on the packed value charges {} B, the stored twin's {} B: \
             want at most 80 KiB more (about 128 KiB per source)",
                p.charged,
                t.charged
            );
        });
    }
    fails.finish();
}
