//! What a packed read allocates and charges to the memory budget.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts allocations (`alloc`,
//! `alloc_zeroed`, `realloc`), logs their sizes, and sums the net heap
//! bytes (allocated less freed). Tests run on their own threads, and the
//! stores run `Inline` background, so nothing else counts.
//!
//! - **Get:** kind 2, and kind 5 within one page, decode straight from the frame or cached page
//!   into the result. A cached packed get of a kind 2 value, and of a single-page kind 5 one,
//!   allocates exactly what the raw twin's get of the same key (the same decoded size) allocates:
//!   one result buffer, no staging copy of the stored bytes. With and without a dictionary, runs
//!   and ILV.
//! - **`multi_get`:** over every packed key of the store, a cached `multi_get` allocates no more
//!   than the raw twin's over the same keys: its scratch is not thrown away per packed key.
//! - **The cross-page scratch** (a stored run value that crosses pages is gathered into a buffer
//!   held by the reader, 64 KiB per reader): after a get of the 65,535 B stored value (it crosses
//!   pages), on a fresh reader thread, the metadata share (where reader-held bytes are charged)
//!   holds at least those 65,535 B more than after a get of a kind 2 value on the same thread, and
//!   at most 64 KiB + 4 KiB more. The scratch is reused, so its charge stands while the reader
//!   keeps it, not only during the get. Without a dictionary, the same holds with the crossing
//!   value read first: the slot-0 decoder is then made while the buffer holds the gathered bytes.
//! - **The iterator's second buffer:** positioned on the 65,536 B packed value with `value()` read,
//!   the iterator's net heap growth that is not charged to the metadata share is no more than the
//!   stored twin's iterator's at the same position (plus 4 KiB): every buffer it adds (the decoded
//!   value, and the stored bytes if it keeps them) is charged; and its charge is at most the stored
//!   twin's plus 80 KiB (about 128 KiB per source: the decoded value and the stored bytes, where
//!   the twin holds the stored bytes alone).
//! - **`Db::scan`** decodes a packed value into the vector it returns: no zero fill, and at most the
//!   decoder's working room of spare capacity (none for a raw or dictionary-packed one, under a page for a large one).
//!
//! Every failure names its fixture and the logged allocation sizes.
//!
//! Run: `cargo test -p gluon-storage --release --test cd_alloc`.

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
    static PAINT: Cell<Paint> = const { Cell::new(Paint::Off) };
    static STILL_PAINTED: Cell<usize> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

/// What the allocator does with this thread's blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Paint {
    Off,
    /// New blocks of `alloc` are filled with [`COLOUR`].
    Fill,
    /// Freed blocks, all made under `Fill`, are looked at: does the end of the
    /// block still hold the colour?
    Look,
}

const COLOUR: u8 = 0xA5;
/// The bytes looked at.
const END: usize = 8;

fn paint() -> Paint {
    PAINT.try_with(Cell::get).unwrap_or(Paint::Off)
}

/// `f` with the allocator in state `p`.
fn painting<R>(p: Paint, f: impl FnOnce() -> R) -> R {
    PAINT.with(|c| c.set(p));
    let r = f();
    PAINT.with(|c| c.set(Paint::Off));
    r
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
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() && paint() == Paint::Fill {
            // SAFETY: `p` is a new block of `layout.size()` bytes.
            unsafe { p.write_bytes(COLOUR, layout.size()) };
        }
        p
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
        if layout.size() >= END && paint() == Paint::Look {
            // SAFETY: the block's last `END` bytes, still allocated, and
            // written when it was made (`Paint::Look`'s rule).
            let end = unsafe {
                ptr.add(layout.size() - END)
                    .cast::<[u8; END]>()
                    .read_volatile()
            };
            if end == [COLOUR; END] {
                let _ = STILL_PAINTED.try_with(|c| c.set(c.get() + 1));
            }
        }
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

// ───────────────────────────── scan ─────────────────────────────

/// The vectors `Db::scan` returns. Raw and dictionary-packed values have no spare capacity; a
/// large one, read in whole pages, keeps the rest of its last page.
/// A value packed without a dictionary is decoded in place, so it keeps the decoder's working room
/// (`decoded_room`), under 256 B. The end of that room still holds what the allocator left there
/// in some of them: a zero fill, or a copy of the value into a vector of its own, leaves none.
#[test]
fn db_scan_returns_vectors_with_little_spare_and_no_zero_fill() {
    for spec in specs() {
        let fx = packed_store(&spec);
        let what = fx.what();
        let db = fx.open_ok();
        db.scan(b"", None, usize::MAX).expect("warm");
        let got = painting(Paint::Fill, || db.scan(b"", None, usize::MAX)).expect("scan");
        assert!(got == live(&fx.model), "{what}: the pairs");
        let packed = fx.packed_keys();
        let (mut in_place, mut most) = (Vec::new(), 0);
        for (k, v) in got {
            let spare = v.capacity() - v.len();
            if !spec.dict && packed.contains(&k) {
                let room = gluon_storage::compress::decoded_room(v.len()) - v.len();
                assert_eq!(spare, room, "{what}: {}: {} B", show(&k), v.len());
                assert!(room < 256, "{what}: {room} B of working room");
                in_place.push(v);
            } else if v.len() > 65_536 {
                assert_eq!(
                    spare,
                    v.len().next_multiple_of(4096) - v.len(),
                    "{what}: large"
                );
                continue;
            } else {
                assert_eq!(spare, 0, "{what}: {}: {} B", show(&k), v.len());
            }
            most = most.max(spare);
        }
        println!(
            "cd_alloc report: {what}: at most {most} B of spare capacity in a value up to 64 KiB"
        );
        if !spec.dict {
            let n = in_place.len();
            STILL_PAINTED.with(|c| c.set(0));
            painting(Paint::Look, || drop(in_place));
            let still = STILL_PAINTED.with(Cell::get);
            println!("cd_alloc report: {what}: {still} of {n} values with an untouched end");
            assert!(still > 0, "{what}: {n} values decoded into filled vectors");
        }
        db.close().expect("close");
    }
}

// ───────────────────────────── get ─────────────────────────────

/// A kind 2 value decodes in one step into the caller's `Vec`, and a value inside one page is
/// decoded from the frame: a cached packed get of a kind 2 value, and of a kind 5 value that lies
/// in one page, allocates exactly what the raw twin's cached get of the same key allocates (one
/// buffer: the result).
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

/// `multi_get` keeps its thread-local scratch from one packed key to the next: a cached `multi_get`
/// of every packed key (in key order) allocates no more than the raw twin's of the same keys.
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

// ───────────────────────────── cross-page scratch ─────────────────────────────

/// The reusable 64 KiB scratch a stored value that crosses pages is gathered into is charged as
/// reader-held bytes. Each spec runs on a fresh thread (one reader): a kind 2 get first (the
/// dictionary and any map loaded), then the metadata share's live bytes, then a get of the 65,535 B
/// stored value (it crosses pages): the share holds at least 65,535 B more, and at most 64 KiB + 4
/// KiB more. Without a dictionary also with the 65,535 B value read first, on a fresh store and
/// thread, against the level the same kind 2 gets alone reach: the order changes no charge.
#[test]
fn a_cross_page_packed_get_charges_its_scratch() {
    cross_page_charge("get", |db, k| {
        db.get(k).expect("get").expect("live");
    });
}

/// The same through `multi_get`, which keeps its scratch across the keys it reads.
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
            // The share's live bytes on a fresh store and reader thread: after `big` if it is
            // read first, the kind 2 gets, and `big` if it is read last: (before that last
            // read, at the end).
            let levels = |first: bool| -> (u64, u64) {
                std::thread::scope(|s| {
                    s.spawn(|| {
                        let db = fx.open_ok();
                        if first {
                            read(&db, &big);
                        }
                        check_get(&db, &k2, fx.model[&k2].as_ref(), false, &what);
                        check_get(&db, &k2, fx.model[&k2].as_ref(), false, &what);
                        let base = metadata(&db);
                        if !first {
                            read(&db, &big);
                        }
                        let end = metadata(&db);
                        db.close().expect("close");
                        (base, end)
                    })
                    .join()
                    .expect("reader thread")
                })
            };
            let (base, last) = levels(false);
            let mut orders = vec![("after a kind 2 get", last)];
            if !dict {
                orders.push(("before any other get", levels(true).1));
            }
            for (order, level) in orders {
                let held = level as i64 - base as i64;
                println!(
                    "cd_alloc report: {what}: a {op} of the 65,535 B stored value {order}: \
                     metadata share +{held} B"
                );
                fails.check(|| {
                    assert!(
                        (65_535..=65_536 + 4_096).contains(&held),
                        "{what}: with a {op} of the 65,535 B stored value (it crosses pages) \
                         {order} the reader-held charge grew {held} B: want its 64 KiB scratch \
                         charged (65,535..=69,632 B)"
                    );
                });
            }
        }
    }
    fails.finish();
}

// ───────────────────────────── the iterator's buffers ─────────────────────────────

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

/// The iterator may hold the stored bytes in a second buffer if it charges it: an iterator
/// positioned on the 65,536 B packed value (65,535 stored), `value()` read, leaves no more of its
/// heap growth uncharged than the stored twin's iterator at the same key does (+ 4 KiB), and
/// charges at most the twin's + 80 KiB. Each store is warmed by the same sequence first.
#[test]
fn iterator_charges_every_buffer_it_adds_for_a_packed_value() {
    iterator_charges(true);
}

/// The same with no dictionary (slot 0: the iterator's slot-0 decoder and buffers).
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
