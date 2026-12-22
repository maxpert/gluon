//! Slice 054, acceptance 3 (fallback), at the arena: with the test hook
//! `WiredFrames::fail_mlock(true)` every `mlock` an arena attempts fails.
//! The arena is still made (an `mlock` failure never fails the open), it
//! wires nothing and keeps no slab open (§10 ruling R1: a slab that could
//! not be wired is freed), and it hands out no frame whose slab could not be wired:
//! `take` returns `None`, and the engine then uses a plain boxed frame
//! (spec §2.3: "the frame is a plain boxed frame, as today").
//!
//! The hook is process-wide, so this file is its own test binary and its
//! tests hold one lock.
//!
//! - macOS: [`an_mlock_failure_wires_nothing_and_hands_out_nothing`],
//!   [`wiring_works_again_once_the_hook_is_off`]
//! - every target: [`an_unwired_arena_ignores_mlock_failures`]
//! - other targets: [`off_macos_no_mlock_is_attempted`]

mod wired_util;

use std::sync::{Mutex, MutexGuard, PoisonError};

use gluon_sys::WiredFrames;

#[cfg(target_os = "macos")]
use wired_util::FRAME;

static SERIAL: Mutex<()> = Mutex::new(());

/// Holds the file's lock and the hook on; turns the hook off when dropped,
/// also on a panic.
struct FailMlock {
    _serial: MutexGuard<'static, ()>,
}

impl FailMlock {
    fn on() -> FailMlock {
        let g = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
        WiredFrames::fail_mlock(true);
        FailMlock { _serial: g }
    }
}

impl Drop for FailMlock {
    fn drop(&mut self) {
        WiredFrames::fail_mlock(false);
    }
}

#[cfg(target_os = "macos")]
#[test]
fn an_mlock_failure_wires_nothing_and_hands_out_nothing() {
    let _hook = FailMlock::on();
    for n in [1usize, 64, 300] {
        let ctx = format!("{n} frames, wire, mlock failing");
        let a = WiredFrames::new(n, true)
            .unwrap_or_else(|e| panic!("{ctx}: an mlock failure failed the arena: {e}"));
        for k in 0..3 {
            let f = a.take();
            assert!(
                f.is_none(),
                "{ctx}: take {k} handed out a frame of a slab that could not be wired"
            );
        }
        assert!(!a.is_wired(), "{ctx}: the arena reports itself wired");
        assert_eq!(a.wired_bytes(), 0, "{ctx}: wired bytes");
        // Slab by slab: none wired, and none opened (a slab that could not
        // be wired is freed, §10 ruling R1).
        let regions = a.slab_regions();
        for (k, r) in regions.iter().enumerate() {
            assert!(
                !gluon_sys::vm_wired(r.start, r.end - r.start).expect("vm_wired"),
                "{ctx}: slab {k} at {:#x}..{:#x} is wired",
                r.start,
                r.end
            );
        }
        assert!(
            regions.is_empty(),
            "{ctx}: no slab opened when mlock fails, yet slabs {regions:x?} are open"
        );
        assert_eq!(
            a.slab_count(),
            0,
            "{ctx}: no slab opened when mlock fails, yet the slab count is not 0"
        );
    }
}

#[cfg(target_os = "macos")]
#[test]
fn wiring_works_again_once_the_hook_is_off() {
    {
        let _hook = FailMlock::on();
        let a = WiredFrames::new(8, true).expect("arena");
        assert!(a.take().is_none(), "a frame while mlock fails");
    }
    let _serial = SERIAL.lock().unwrap_or_else(PoisonError::into_inner);
    let a = WiredFrames::new(8, true).expect("arena");
    let f = a.take().expect("a frame once mlock works");
    assert!(
        gluon_sys::vm_wired(f.addr(), FRAME).expect("vm_wired"),
        "a frame of a new arena is not wired once the hook is off"
    );
    assert!(a.is_wired(), "a new arena does not report itself wired");
}

/// An arena that does not wire calls no `mlock`: every frame is handed out.
#[test]
fn an_unwired_arena_ignores_mlock_failures() {
    let _hook = FailMlock::on();
    let a = WiredFrames::new(8, false).expect("arena");
    let frames: Vec<_> = (0..8)
        .map(|k| {
            a.take()
                .unwrap_or_else(|| panic!("take {k}: an unwired arena refused a frame"))
        })
        .collect();
    assert!(a.take().is_none(), "a ninth frame");
    assert_eq!(a.wired_bytes(), 0, "wired bytes");
    drop(frames);
}

/// Off macOS no arena wires, so a failing `mlock` changes nothing.
#[cfg(not(target_os = "macos"))]
#[test]
fn off_macos_no_mlock_is_attempted() {
    let _hook = FailMlock::on();
    let a = WiredFrames::new(8, true).expect("arena");
    let f = a.take();
    assert!(f.is_some(), "off macOS a failing mlock refused a frame");
    assert!(!a.is_wired(), "the arena reports itself wired");
}
