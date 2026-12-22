//! Slice 054, acceptance 1 (the arena's unit tests) and acceptance 2 (the
//! wired state, in `gluon-sys`): [`WiredFrames`], an arena of 4 KiB frames
//! in slabs of at most 1 MiB (256 frames), each 16 KiB-aligned, allocated
//! one at a time as frames are first handed out (§10 ruling R1) and wired
//! with `mlock` slab by slab on macOS, unwired only when dropped. The tests
//! read the slabs through `slab_regions()`; a slot is (slab, index).
//!
//! - [`slots_are_distinct_aligned_and_inside_the_region`]
//! - [`frames_given_back_are_handed_out_again`]
//! - [`an_exhausted_arena_returns_none`]
//! - [`an_empty_arena_hands_out_nothing`]
//! - [`a_frame_outlives_its_arena`]
//! - [`concurrent_take_and_return_from_8_threads_loses_and_duplicates_nothing`]
//! - macOS: [`frames_handed_out_are_wired_slab_by_slab`],
//!   [`a_small_arena_is_one_slab`], [`dropping_the_arena_unwires_its_region`],
//!   [`an_unwired_arena_wires_nothing`], and the oracle's own check
//!   [`the_oracle_sees_mlock`] (it passes before the slice: it checks
//!   `vm_wired`, the test oracle, against `mlock` itself).
//! - Other targets: [`frames_are_never_wired_off_macos`] (the arena is
//!   allocated but not wired; `vm_wired` exists on macOS only, so these
//!   targets check the arena's own report).
//!
//! The wired-state oracle is `gluon_sys::vm_wired`: `mach_vm_region`'s
//! `user_wired_count`, which `mlock` raises (macOS only).

mod wired_util;

use std::collections::BTreeSet;

use gluon_sys::{WiredFrame, WiredFrames};

#[cfg(target_os = "macos")]
use wired_util::SLAB;
use wired_util::{FRAME, REGION_ALIGN, SLAB_FRAMES, check_stamp, seeds, slot_of, stamp};

/// The arena sizes the unit tests use: one frame, a few, around a 16 KiB
/// VM page (4 frames) and a 1 MiB slab (256 frames), and past it.
const SIZES: [usize; 9] = [1, 2, 3, 4, 5, 255, 256, 257, 1_000];

/// Every test of this file holds this lock: the tests that check the OS's
/// wired state must not see another test's arena reuse a dropped region's
/// addresses.
static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn serial() -> std::sync::MutexGuard<'static, ()> {
    SERIAL
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn arena(frames: usize, wire: bool, ctx: &str) -> WiredFrames {
    WiredFrames::new(frames, wire).unwrap_or_else(|e| panic!("{ctx}: new: {e}"))
}

fn take_all(a: &WiredFrames, ctx: &str) -> Vec<WiredFrame> {
    let n = a.capacity();
    (0..n)
        .map(|k| {
            a.take()
                .unwrap_or_else(|| panic!("{ctx}: take {k} of {n} returned None"))
        })
        .collect()
}

#[test]
fn slots_are_distinct_aligned_and_inside_the_region() {
    let _serial = serial();
    for wire in [false, true] {
        for n in SIZES {
            let ctx = format!("{n} frames, wire {wire}");
            let a = arena(n, wire, &ctx);
            assert_eq!(a.capacity(), n, "{ctx}: capacity");
            assert_eq!(a.available(), n, "{ctx}: available before any take");
            let mut frames = take_all(&a, &ctx);
            // The slabs, once every frame is out: 16 KiB-aligned, 256
            // frames each but the last, n frames in all, none overlapping.
            let regions = a.slab_regions();
            assert_eq!(
                regions.len(),
                n.div_ceil(SLAB_FRAMES),
                "{ctx}: slabs with every frame out: {regions:x?}"
            );
            for (k, r) in regions.iter().enumerate() {
                assert!(
                    r.start.is_multiple_of(REGION_ALIGN),
                    "{ctx}: slab {k} starts at {:#x}, not 16 KiB-aligned",
                    r.start
                );
                let want = (n - k * SLAB_FRAMES).min(SLAB_FRAMES) * FRAME;
                assert_eq!(r.end - r.start, want, "{ctx}: slab {k}'s length");
                for (j, s) in regions.iter().enumerate().skip(k + 1) {
                    assert!(
                        r.end <= s.start || s.end <= r.start,
                        "{ctx}: slabs {k} {r:x?} and {j} {s:x?} overlap"
                    );
                }
            }
            assert_eq!(
                regions.iter().map(|r| r.end - r.start).sum::<usize>(),
                n * FRAME,
                "{ctx}: the slabs' length in all"
            );
            let mut slots = BTreeSet::new();
            for f in &frames {
                // Inside exactly one slab, 4 KiB-aligned; (slab, index).
                let s = slot_of(&a, f, &ctx);
                assert!(
                    slots.insert(s),
                    "{ctx}: slot {s} (slab {}, index {}) handed out twice",
                    s / SLAB_FRAMES,
                    s % SLAB_FRAMES
                );
            }
            assert_eq!(a.available(), 0, "{ctx}: available with every frame out");
            // Every frame is 4,096 bytes of its own: a stamp per frame,
            // written to all, survives in all.
            for (i, f) in frames.iter_mut().enumerate() {
                stamp(f, (i % 251) as u8 + 1);
            }
            for (i, f) in frames.iter().enumerate() {
                let want = (i % 251) as u8 + 1;
                if let Some((at, b)) = check_stamp(f, want) {
                    panic!(
                        "{ctx}: frame {i}'s byte {at} is {b:#04x}, want {want:#04x}: frames overlap"
                    );
                }
            }
        }
    }
}

#[test]
fn frames_given_back_are_handed_out_again() {
    let _serial = serial();
    for wire in [false, true] {
        let ctx = format!("8 frames, wire {wire}");
        let a = arena(8, wire, &ctx);
        let mut frames = take_all(&a, &ctx);
        let back: BTreeSet<usize> = [1usize, 4, 6]
            .iter()
            .rev()
            .map(|&i| {
                let f = frames.remove(i);
                let s = slot_of(&a, &f, &ctx);
                drop(f);
                s
            })
            .collect();
        assert_eq!(a.available(), 3, "{ctx}: available after 3 came back");
        let again: BTreeSet<usize> = (0..3)
            .map(|k| {
                let f = a
                    .take()
                    .unwrap_or_else(|| panic!("{ctx}: retake {k} returned None"));
                let s = slot_of(&a, &f, &ctx);
                frames.push(f);
                s
            })
            .collect();
        assert_eq!(
            again, back,
            "{ctx}: the frames handed out again are not the ones given back"
        );
        assert!(a.take().is_none(), "{ctx}: a ninth frame");
        drop(frames);
        assert_eq!(a.available(), 8, "{ctx}: available after all came back");
        // One frame at a time, many times: the count never drifts.
        for k in 0..10_000 {
            let mut f = a
                .take()
                .unwrap_or_else(|| panic!("{ctx}: cycle {k}: take returned None"));
            slot_of(&a, &f, &ctx);
            stamp(&mut f, (k % 255) as u8);
            assert_eq!(a.available(), 7, "{ctx}: cycle {k}: available with one out");
            drop(f);
        }
        assert_eq!(a.available(), 8, "{ctx}: available after the cycles");
    }
}

#[test]
fn an_exhausted_arena_returns_none() {
    let _serial = serial();
    for wire in [false, true] {
        for n in [1usize, 4, 257] {
            let ctx = format!("{n} frames, wire {wire}");
            let a = arena(n, wire, &ctx);
            let mut frames = take_all(&a, &ctx);
            for k in 0..3 {
                assert!(a.take().is_none(), "{ctx}: take {k} past the capacity");
            }
            drop(frames.pop());
            let f = a.take();
            assert!(f.is_some(), "{ctx}: no frame after one came back");
            assert!(a.take().is_none(), "{ctx}: a frame past the capacity again");
        }
    }
}

/// Zero frames: either an arena that hands out nothing, or an error; never
/// a panic. (The spec does not say which; the engine never asks for 0.)
#[test]
fn an_empty_arena_hands_out_nothing() {
    let _serial = serial();
    for wire in [false, true] {
        match WiredFrames::new(0, wire) {
            Ok(a) => {
                assert_eq!(a.capacity(), 0, "wire {wire}: capacity");
                assert!(
                    a.take().is_none(),
                    "wire {wire}: a frame from an empty arena"
                );
                assert_eq!(a.wired_bytes(), 0, "wire {wire}: wired bytes");
            }
            Err(e) => assert_eq!(
                e.kind(),
                std::io::ErrorKind::InvalidInput,
                "wire {wire}: an empty arena's error: {e}"
            ),
        }
    }
}

/// A frame keeps the region's memory alive: the safe API lets it outlive
/// its arena (the engine's thread-local spare frames do).
#[test]
fn a_frame_outlives_its_arena() {
    let _serial = serial();
    for wire in [false, true] {
        let ctx = format!("wire {wire}");
        let a = arena(16, wire, &ctx);
        let mut f = a.take().expect("a frame");
        let mut g = a.take().expect("a second frame");
        stamp(&mut f, 0xA5);
        stamp(&mut g, 0x5A);
        drop(a);
        assert_eq!(
            check_stamp(&f, 0xA5),
            None,
            "{ctx}: the frame changed when its arena went"
        );
        stamp(&mut f, 0x3C);
        assert_eq!(
            check_stamp(&f, 0x3C),
            None,
            "{ctx}: the frame after its arena went"
        );
        drop(f);
        assert_eq!(check_stamp(&g, 0x5A), None, "{ctx}: the other frame");
        drop(g);
    }
}

#[test]
fn concurrent_take_and_return_from_8_threads_loses_and_duplicates_nothing() {
    let _serial = serial();
    for seed in seeds(4) {
        for wire in [false, true] {
            // 48 frames for 8 threads holding up to 8: takes meet an
            // exhausted arena under contention.
            wired_util::concurrency_case(seed, 48, wire, 8, 8, 10_000, &|_| {});
            // More frames than the threads can hold: no exhaustion. Two
            // slabs (256 + 44 frames): the check after the run takes every
            // frame, so the second slab opens and its slots are checked as
            // (slab, index) too.
            wired_util::concurrency_case(seed, 300, wire, 8, 8, 10_000, &|_| {});
        }
    }
}

// ---------------------------------------------------------------------------
// Wired state (macOS)

#[cfg(target_os = "macos")]
fn wired(addr: usize, len: usize, ctx: &str) -> bool {
    gluon_sys::vm_wired(addr, len).unwrap_or_else(|e| panic!("{ctx}: vm_wired: {e}"))
}

/// The oracle itself: `mlock` makes a range wired, `munlock` unwires it,
/// and ordinary heap memory is not wired. (Passes before the slice.)
#[cfg(target_os = "macos")]
#[test]
fn the_oracle_sees_mlock() {
    let _serial = serial();
    let len = 64 << 10;
    let buf = gluon_sys::AlignedBuf::zeroed(len, REGION_ALIGN).expect("buffer");
    let p = buf.as_ptr();
    assert!(
        !wired(p.addr(), len, "fresh heap"),
        "fresh heap memory reads as wired"
    );
    // SAFETY: `p` points at `len` bytes `buf` owns, live for both calls;
    // `mlock` and `munlock` only change the pages' wiring, not their bytes.
    let r = unsafe { libc::mlock(p.cast(), len) };
    assert_eq!(r, 0, "mlock: {}", std::io::Error::last_os_error());
    assert!(
        wired(p.addr(), len, "after mlock"),
        "mlocked memory reads as not wired"
    );
    assert!(
        wired(p.addr() + 4096, 4096, "one page after mlock"),
        "an mlocked page reads as not wired"
    );
    // SAFETY: as above.
    let r = unsafe { libc::munlock(p.cast(), len) };
    assert_eq!(r, 0, "munlock: {}", std::io::Error::last_os_error());
    assert!(
        !wired(p.addr(), len, "after munlock"),
        "munlocked memory reads as wired"
    );
    assert!(
        gluon_sys::vm_wired(p.addr(), 0).is_err(),
        "an empty range is not an error"
    );
    drop(buf);
}

#[cfg(target_os = "macos")]
#[test]
fn frames_handed_out_are_wired_slab_by_slab() {
    let _serial = serial();
    let n = 4_096; // 16 MiB: 16 slabs of 1 MiB
    let ctx = format!("{n} frames, wired");
    let a = arena(n, true, &ctx);
    assert!(
        a.is_wired(),
        "{ctx}: the arena does not report itself wired"
    );
    assert!(
        a.wired_bytes() <= SLAB,
        "{ctx}: {} B wired at new, before any frame is out (at most one slab)",
        a.wired_bytes()
    );
    let mut out = Vec::new();
    for k in 1..=n {
        let f = a
            .take()
            .unwrap_or_else(|| panic!("{ctx}: take {k} returned None"));
        assert!(
            wired(f.addr(), FRAME, &ctx),
            "{ctx}: frame {k} at {:#x} is not wired",
            f.addr()
        );
        out.push(f);
        let w = a.wired_bytes();
        // Slab by slab as frames go out: at most the slabs the frames out
        // need, plus one slab wired ahead.
        let bound = ((k * FRAME).div_ceil(SLAB) + 1) * SLAB;
        assert!(
            w > 0 && w <= bound.min(n * FRAME),
            "{ctx}: {w} B wired with {k} frames out (at most {} B)",
            bound.min(n * FRAME)
        );
        assert!(
            w.is_multiple_of(REGION_ALIGN),
            "{ctx}: {w} B wired is not whole VM pages"
        );
    }
    assert_eq!(
        a.wired_bytes(),
        n * FRAME,
        "{ctx}: wired bytes with every frame out"
    );
    // Every slab, whole, is wired: not only the first.
    let regions = a.slab_regions();
    assert_eq!(
        regions.len(),
        n / SLAB_FRAMES,
        "{ctx}: slabs with every frame out"
    );
    for (k, r) in regions.iter().enumerate() {
        assert!(
            wired(r.start, r.end - r.start, &ctx),
            "{ctx}: slab {k} at {:#x}..{:#x} is not all wired",
            r.start,
            r.end
        );
    }
    // Frames given back stay wired (no per-frame unlock).
    let f = out.pop().expect("a frame");
    let addr = f.addr();
    drop(f);
    assert!(
        wired(addr, FRAME, &ctx),
        "{ctx}: a frame given back was unwired"
    );
    assert_eq!(
        a.wired_bytes(),
        n * FRAME,
        "{ctx}: wired bytes after a frame came back"
    );
}

/// An arena smaller than a slab is one slab: the whole region.
#[cfg(target_os = "macos")]
#[test]
fn a_small_arena_is_one_slab() {
    let _serial = serial();
    for n in [1usize, 3, 4, 5, 255] {
        let ctx = format!("{n} frames, wired");
        let a = arena(n, true, &ctx);
        let f = a.take().expect("a frame");
        assert!(
            wired(f.addr(), FRAME, &ctx),
            "{ctx}: the frame is not wired"
        );
        let r = a.region();
        assert!(
            wired(r.start, r.end - r.start, &ctx),
            "{ctx}: the region is not all wired"
        );
        let w = a.wired_bytes();
        assert!(
            w >= n * FRAME && w <= (n * FRAME).next_multiple_of(REGION_ALIGN),
            "{ctx}: {w} B wired for a region of {} B",
            n * FRAME
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn dropping_the_arena_unwires_its_region() {
    let _serial = serial();
    for frames_last in [false, true] {
        // 512 frames: two slabs of 256.
        let ctx = format!("512 frames, wired, frames dropped last: {frames_last}");
        let a = arena(512, true, &ctx);
        let frames = take_all(&a, &ctx);
        let regions = a.slab_regions();
        assert_eq!(regions.len(), 2, "{ctx}: slabs with every frame out");
        for (k, r) in regions.iter().enumerate() {
            assert!(
                wired(r.start, r.end - r.start, &ctx),
                "{ctx}: slab {k} not wired with every frame out"
            );
        }
        if frames_last {
            drop(a);
            // Every slab's frames are still held: none may be unwired yet.
            for (k, r) in regions.iter().enumerate() {
                assert!(
                    wired(r.start, r.end - r.start, &ctx),
                    "{ctx}: slab {k}, whose frames are still held, was unwired when \
                     the arena handle went"
                );
            }
            drop(frames);
        } else {
            drop(frames);
            drop(a);
        }
        // Every slab is gone; no byte of any may stay wired.
        for (k, r) in regions.iter().enumerate() {
            for at in (r.start..r.end).step_by(REGION_ALIGN) {
                assert!(
                    !wired(at, REGION_ALIGN, &ctx),
                    "{ctx}: {at:#x} of the dropped slab {k} is still wired"
                );
            }
        }
    }
}

#[cfg(target_os = "macos")]
#[test]
fn an_unwired_arena_wires_nothing() {
    let _serial = serial();
    let ctx = "300 frames, not wired";
    let a = arena(300, false, ctx);
    assert!(!a.is_wired(), "{ctx}: the arena reports itself wired");
    let frames = take_all(&a, ctx);
    for f in &frames {
        assert!(
            !wired(f.addr(), FRAME, ctx),
            "{ctx}: frame at {:#x} is wired",
            f.addr()
        );
    }
    assert_eq!(a.wired_bytes(), 0, "{ctx}: wired bytes");
}

// ---------------------------------------------------------------------------
// Other targets

/// Off macOS the arena is allocated but never wired, whatever `wire` says.
#[cfg(not(target_os = "macos"))]
#[test]
fn frames_are_never_wired_off_macos() {
    let _serial = serial();
    for wire in [false, true] {
        let ctx = format!("300 frames, wire {wire}");
        let a = arena(300, wire, &ctx);
        let frames = take_all(&a, &ctx);
        assert!(!a.is_wired(), "{ctx}: the arena reports itself wired");
        assert_eq!(a.wired_bytes(), 0, "{ctx}: wired bytes");
        drop(frames);
    }
}
