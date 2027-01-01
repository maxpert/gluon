//! The arena allocates its slabs lazily, one allocation of at most 1 MiB of
//! frames plus its side table each, as frames are first handed out. The tests
//! of `wired_frames.rs` read the arena as one region; these check the same
//! properties per slab ([`WiredFrames::slab_regions`]).
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts, on the thread that armed it, the allocations and their bytes.

mod wired_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::{BTreeSet, HashSet};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use gluon_sys::{PageFrame, WiredFrame, WiredFrames};

use wired_util::{FRAME, REGION_ALIGN, Rng, SLAB, check_stamp, panic_text, seeds, stamp};

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static NET: Cell<i64> = const { Cell::new(0) };
}

fn note(n: i64, alloc: bool) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = NET.try_with(|c| c.set(c.get() + n));
        if alloc {
            let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        }
    }
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged; the counters touch only `const`-initialised thread-locals,
// which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            note(layout.size() as i64, true);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            note(layout.size() as i64, true);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            note(new_size as i64 - layout.size() as i64, true);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) };
        note(-(layout.size() as i64), false);
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// `f`'s result, the allocations it made on this thread, and their net
/// bytes.
fn counted<R>(f: impl FnOnce() -> R) -> (R, u64, i64) {
    ALLOCS.with(|c| c.set(0));
    NET.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (r, ALLOCS.with(Cell::get), NET.with(Cell::get))
}

/// Frames per slab.
const SLAB_FRAMES: usize = SLAB / FRAME;
/// The most heap a slab may hold beyond its 1 MiB of frames: its side table
/// (4 bytes per frame) and a 16 KiB VM page (the bound of the storage
/// tests, `SLAB_HEAP`).
const SLAB_EXTRA: i64 = 4 * SLAB_FRAMES as i64 + (16 << 10);

/// Every test holds this lock: one of them turns `mlock` failures on for
/// the whole process.
static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

fn arena(frames: usize, wire: bool, ctx: &str) -> WiredFrames {
    WiredFrames::new(frames, wire).unwrap_or_else(|e| panic!("{ctx}: new: {e}"))
}

/// The slab `addr`'s frame lies in, after checking that it lies wholly in
/// one and is 4 KiB-aligned.
fn slab_of(regions: &[Range<usize>], addr: usize, ctx: &str) -> usize {
    assert!(
        addr.is_multiple_of(FRAME),
        "{ctx}: frame at {addr:#x} is not 4 KiB-aligned"
    );
    let hits: Vec<usize> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| addr >= r.start && addr + FRAME <= r.end)
        .map(|(k, _)| k)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "{ctx}: frame at {addr:#x} lies in slabs {hits:?} of {regions:x?}"
    );
    hits[0]
}

/// The slab regions' shape for an arena of `n` frames with `k` slabs open.
fn check_regions(a: &WiredFrames, n: usize, ctx: &str) -> Vec<Range<usize>> {
    let regions = a.slab_regions();
    assert_eq!(regions.len(), a.slab_count(), "{ctx}: slab count");
    for (k, r) in regions.iter().enumerate() {
        assert!(
            r.start.is_multiple_of(REGION_ALIGN),
            "{ctx}: slab {k} starts at {:#x}, not 16 KiB-aligned",
            r.start
        );
        let want = (n - k * SLAB_FRAMES).min(SLAB_FRAMES) * FRAME;
        assert_eq!(r.end - r.start, want, "{ctx}: slab {k}'s length");
    }
    for (i, r) in regions.iter().enumerate() {
        for s in &regions[i + 1..] {
            assert!(
                r.end <= s.start || s.end <= r.start,
                "{ctx}: slabs {r:x?} and {s:x?} overlap"
            );
        }
    }
    regions
}

#[test]
fn slabs_open_one_at_a_time_as_frames_go_out() {
    let _serial = serial();
    for wire in [false, true] {
        for n in [1usize, 255, 256, 257, 1_000] {
            let ctx = format!("{n} frames, wire {wire}");
            let a = arena(n, wire, &ctx);
            assert_eq!(a.slab_count(), 0, "{ctx}: slabs before any take");
            assert!(
                a.slab_regions().is_empty(),
                "{ctx}: regions before any take"
            );
            assert_eq!(a.region(), 0..0, "{ctx}: region before any take");
            let mut frames: Vec<WiredFrame> = Vec::with_capacity(n);
            for k in 1..=n {
                frames.push(
                    a.take()
                        .unwrap_or_else(|| panic!("{ctx}: take {k} returned None")),
                );
                assert_eq!(
                    a.slab_count(),
                    k.div_ceil(SLAB_FRAMES),
                    "{ctx}: slabs with {k} frames out"
                );
                assert_eq!(a.frames_out(), k, "{ctx}: frames out");
            }
            assert!(a.take().is_none(), "{ctx}: a frame past the capacity");
            let regions = check_regions(&a, n, &ctx);
            assert_eq!(
                a.region(),
                regions[0].clone(),
                "{ctx}: region is the first slab"
            );
            let mut addrs = BTreeSet::new();
            for (i, f) in frames.iter_mut().enumerate() {
                slab_of(&regions, f.addr(), &ctx);
                assert_eq!(
                    f.as_ptr().addr(),
                    f.addr(),
                    "{ctx}: bytes not at the address"
                );
                assert!(addrs.insert(f.addr()), "{ctx}: frame {i} handed out twice");
                stamp(f, (i % 251) as u8 + 1);
            }
            for (i, f) in frames.iter().enumerate() {
                let want = (i % 251) as u8 + 1;
                assert_eq!(
                    check_stamp(f, want),
                    None,
                    "{ctx}: frame {i} overlaps another"
                );
            }
            // Frames given back are reused; no slab opens for them.
            drop(frames.drain(..n / 2));
            for _ in 0..n / 2 {
                frames.push(a.take().expect("a frame given back"));
            }
            assert_eq!(
                a.slab_count(),
                n.div_ceil(SLAB_FRAMES),
                "{ctx}: slabs on reuse"
            );
            drop(frames);
            assert_eq!(a.available(), n, "{ctx}: available after all came back");
            assert_eq!(a.frames_out(), 0, "{ctx}: frames out after all came back");
        }
    }
}

/// `new` allocates no slab, and the take that opens a slab makes one
/// allocation, its frames and side table, within 1 MiB + [`SLAB_EXTRA`]; the
/// others allocate nothing. Dropping the arena frees it all.
#[test]
fn a_slab_is_one_allocation_made_by_the_take_that_needs_it() {
    let _serial = serial();
    for wire in [false, true] {
        let n = 1_000;
        let ctx = format!("{n} frames, wire {wire}");
        let ((), _, before) = counted(|| ());
        assert_eq!(before, 0);
        let (a, allocs, bytes) = counted(|| arena(n, wire, &ctx));
        assert!(
            bytes < 4 << 10,
            "{ctx}: new holds {bytes} B in {allocs} allocations: no slab may be allocated"
        );
        let mut frames = Vec::with_capacity(n);
        let mut held = bytes;
        for k in 1..=n {
            let (f, allocs, bytes) = counted(|| a.take());
            frames.push(f.unwrap_or_else(|| panic!("{ctx}: take {k}")));
            held += bytes;
            if (k - 1).is_multiple_of(SLAB_FRAMES) {
                assert_eq!(allocs, 1, "{ctx}: take {k} opens a slab: one allocation");
                assert!(
                    bytes > 0 && bytes <= SLAB as i64 + SLAB_EXTRA,
                    "{ctx}: take {k}'s slab holds {bytes} B, past 1 MiB + {SLAB_EXTRA} B"
                );
            } else {
                assert_eq!((allocs, bytes), (0, 0), "{ctx}: take {k} allocated");
            }
        }
        let slabs = a.slab_count() as i64;
        assert!(
            held <= slabs * (SLAB as i64 + SLAB_EXTRA) + (4 << 10),
            "{ctx}: {held} B held for {slabs} slabs"
        );
        // The `Vec` holding the frames was allocated before counting.
        let ((), _, freed) = counted(|| {
            frames.clear();
            drop(a);
        });
        drop(frames);
        assert_eq!(held + freed, 0, "{ctx}: dropping the arena left heap held");
    }
}

#[test]
fn frames_know_their_arena() {
    let _serial = serial();
    let a = arena(600, false, "a");
    let b = arena(600, false, "b");
    let fa: Vec<PageFrame> = (0..300).map(|_| a.take().expect("a").into()).collect();
    let fb: Vec<PageFrame> = (0..300).map(|_| b.take().expect("b").into()).collect();
    for f in &fa {
        assert!(a.owns(f) && !b.owns(f), "{f:?}: owner");
    }
    for f in &fb {
        assert!(b.owns(f) && !a.owns(f), "{f:?}: owner");
    }
    let boxed = PageFrame::zeroed();
    assert!(
        !a.owns(&boxed) && !b.owns(&boxed),
        "a boxed frame has no arena"
    );
    // Frames of several slabs outlive their arena.
    let mut fa = fa;
    for (i, f) in fa.iter_mut().enumerate() {
        f.fill(i as u8);
    }
    drop(a);
    for (i, f) in fa.iter().enumerate() {
        assert!(
            f.iter().all(|&x| x == i as u8),
            "frame {i} changed when its arena went"
        );
    }
    drop(fa);
    drop(fb);
    drop(b);
}

#[cfg(target_os = "macos")]
#[test]
fn an_mlock_failure_opens_no_slab() {
    let _serial = serial();
    WiredFrames::fail_mlock(true);
    let r = std::panic::catch_unwind(|| {
        let a = arena(300, true, "mlock failing");
        assert!(a.take().is_none(), "a frame while mlock fails");
        assert_eq!(a.slab_count(), 0, "a slab left open");
        assert!(a.slab_regions().is_empty(), "a slab region");
        assert_eq!(a.wired_bytes(), 0, "wired bytes");
    });
    WiredFrames::fail_mlock(false);
    if let Err(p) = r {
        panic!("{}", panic_text(p.as_ref()));
    }
    // Every slab wired, then the hook turned on: the open slabs' frames are
    // still handed out, no slab opens after.
    let a = arena(300, true, "wired then failing");
    let mut frames: Vec<WiredFrame> = (0..SLAB_FRAMES).map(|_| a.take().expect("frame")).collect();
    WiredFrames::fail_mlock(true);
    let past = a.take();
    WiredFrames::fail_mlock(false);
    assert!(past.is_none(), "a frame of a slab that could not be wired");
    assert_eq!(a.slab_count(), 1, "slabs after the failure");
    assert!(
        !a.is_wired(),
        "the arena reports itself wired after a failure"
    );
    drop(frames.pop());
    assert!(
        a.take().is_some(),
        "a frame of the open slab after the failure"
    );
    let r = &a.slab_regions()[0];
    assert!(
        gluon_sys::vm_wired(r.start, r.end - r.start).expect("vm_wired"),
        "the open slab was unwired"
    );
}

/// The concurrency case of `wired_util` across slabs: 8 threads take and
/// give back frames of a 1,000-frame arena (4 slabs), holding up to 160
/// each, so slabs open while others take and give. A frame's address is
/// held by one holder at a time, its stamp intact; afterwards every frame
/// comes back once.
#[test]
fn concurrent_take_and_return_across_slabs_loses_and_duplicates_nothing() {
    let _serial = serial();
    for seed in seeds(4) {
        for wire in [false, true] {
            for (frames, hold) in [(1_000usize, 160usize), (300, 8)] {
                across_slabs(seed, frames, wire, 8, hold, 4_000);
            }
        }
    }
}

fn across_slabs(seed: u64, frames: usize, wire: bool, threads: usize, hold: usize, iters: usize) {
    let ctx = format!("seed {seed}, {frames} frames, wire {wire}, hold {hold}");
    let arena = Arc::new(arena(frames, wire, &ctx));
    let held: Arc<Mutex<HashSet<usize>>> = Arc::new(Mutex::new(HashSet::new()));
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let arena = Arc::clone(&arena);
            let held = Arc::clone(&held);
            let ctx = format!("{ctx}, thread {t}");
            std::thread::spawn(move || {
                let mut rng = Rng::new(seed ^ ((t as u64 + 1) << 40));
                let mut mine: Vec<(WiredFrame, u8)> = Vec::with_capacity(hold);
                for i in 0..iters {
                    let give = !mine.is_empty() && (mine.len() == hold || rng.below(3) == 0);
                    if give {
                        let j = rng.below(mine.len() as u64) as usize;
                        let (f, s) = mine.swap_remove(j);
                        if let Some((at, b)) = check_stamp(&f, s) {
                            panic!(
                                "{ctx}, step {i}: {:#x} overwritten while held (byte {at} is \
                                 {b:#04x}, want {s:#04x})",
                                f.addr()
                            );
                        }
                        held.lock().unwrap().remove(&f.addr());
                        drop(f);
                    } else if let Some(mut f) = arena.take() {
                        assert!(
                            held.lock().unwrap().insert(f.addr()),
                            "{ctx}, step {i}: {:#x} handed out while held",
                            f.addr()
                        );
                        let s = (t as u8).wrapping_mul(37).wrapping_add(i as u8) | 1;
                        stamp(&mut f, s);
                        mine.push((f, s));
                    }
                }
                for (f, s) in mine {
                    assert_eq!(check_stamp(&f, s), None, "{ctx}: overwritten at the end");
                    held.lock().unwrap().remove(&f.addr());
                }
            })
        })
        .collect();
    let mut failure = None;
    for h in handles {
        if let Err(p) = h.join() {
            failure.get_or_insert_with(|| panic_text(p.as_ref()));
        }
    }
    if let Some(f) = failure {
        panic!("{f}");
    }
    assert_eq!(arena.available(), frames, "{ctx}: frames lost");
    let mut all = Vec::with_capacity(frames);
    let mut addrs = BTreeSet::new();
    for k in 0..frames {
        let f = arena
            .take()
            .unwrap_or_else(|| panic!("{ctx}: take {k} after the run: a slot was lost"));
        assert!(
            addrs.insert(f.addr()),
            "{ctx}: {:#x} handed out twice",
            f.addr()
        );
        all.push(f);
    }
    assert!(arena.take().is_none(), "{ctx}: a slot was duplicated");
    let regions = check_regions(&arena, frames, &ctx);
    assert_eq!(regions.len(), frames.div_ceil(SLAB_FRAMES), "{ctx}: slabs");
    for f in &all {
        slab_of(&regions, f.addr(), &ctx);
    }
}

/// A long frame holds all its bytes behind one pointer and starts on a line; a
/// clone is another one. It reads as a page if it has the bytes of one.
#[test]
fn a_long_frame_holds_all_its_bytes() {
    for len in [
        0, 1, 191, 192, 193, 4_095, 4_096, 4_097, 12_345, 16_383, 16_384, 16_385, 69_632,
    ] {
        let bytes: Vec<u8> = (0..len).map(|i| (i * 7 % 251) as u8).collect();
        let mut f = PageFrame::long(&bytes);
        assert!(f.is_long() && !f.is_arena());
        assert_eq!(f.all(), &bytes[..]);
        // One of 16 KiB needs no head.
        let head: usize = if len == 16_384 { 0 } else { 64 };
        let asked = (len + head).next_multiple_of(256);
        // What the allocator gave: on macOS it has size classes, a quarter apart or
        // less, but powers of two below 4 KiB.
        if cfg!(target_os = "macos") {
            assert!(f.held() >= asked && f.held() <= asked.max(512) * 2, "{len}");
            assert!(len != 16_384 || f.held() == 16_384, "{}", f.held());
        } else {
            assert_eq!(f.held(), asked);
        }
        assert_eq!(f.all().as_ptr().addr(), f.addr());
        assert_eq!(f.addr() % 1_024, head);
        let c = f.clone();
        assert!(c.is_long() && c.all() == &bytes[..] && c.addr() != f.addr());
        assert!(format!("{f:?}").contains("long"));
        if len < 4_096 {
            let page = std::panic::AssertUnwindSafe(|| f[0]);
            assert!(std::panic::catch_unwind(page).is_err(), "{len} bytes");
            continue;
        }
        assert_eq!(f[..], bytes[..4_096]);
        f[1] = !bytes[1];
        assert_eq!(f.all()[2..], bytes[2..]);
        assert_eq!(c.all(), &bytes[..]);
    }
    let page = PageFrame::zeroed();
    assert!(!page.is_long() && page.all().len() == 4_096 && page.held() == 4_096);
    let a = WiredFrames::new(4, false).unwrap();
    let page: PageFrame = a.take().unwrap().into();
    assert!(page.is_arena() && !page.is_long() && page.all().len() == 4_096);
}
