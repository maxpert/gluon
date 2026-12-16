//! Slice 054, acceptance 3 (fallback): if `mlock` fails or the arena is
//! exhausted, a frame is a plain boxed frame, as before the slice; the
//! store counts the fallbacks (`Db::frame_stats().fallbacks`), and never
//! fails a read or the open.
//!
//! - [`an_mlock_failure_falls_back_and_reads_stay_correct`]. The test
//!   hook `gluon_sys::WiredFrames::fail_mlock(true)` fails every `mlock`.
//!   The counter must rise on macOS (off macOS nothing is wired, so no
//!   `mlock` is attempted and the counter is not checked).
//! - [`an_exhausted_arena_falls_back_and_reads_stay_correct`]. More
//!   iterators than the arena has frames, each positioned on a key page of
//!   its own (an iterator holds its key page, `Table2Iter::key`), while
//!   the cache holds its own pages.
//!
//! The hook is process-wide: this file is its own test binary and its
//! tests hold one lock. "Log once" (spec §2.3) is not checked: the engine
//! has no log a test can read.

mod g3c_util;
mod g3d_util;
mod g4_util;
mod wired_util;

use std::sync::{Mutex, MutexGuard, PoisonError};

use gluon_storage::IterOptions;
use gluon_sys::WiredFrames;

use g3c_util::show;
use g4_util::{Region, Store, all_inline, check_every_read, quarter_runs, read_opts};
use wired_util::{open_wired, seeds};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The hook on while it lives; off when dropped, also on a panic.
struct FailMlock;

impl FailMlock {
    fn on() -> FailMlock {
        WiredFrames::fail_mlock(true);
        FailMlock
    }
}

impl Drop for FailMlock {
    fn drop(&mut self) {
        WiredFrames::fail_mlock(false);
    }
}

#[test]
fn an_mlock_failure_falls_back_and_reads_stay_correct() {
    let _serial = serial();
    let ctx = "mlock failing";
    let s = Store::build(
        ctx,
        &[
            Region::new("a", 3_000, all_inline),
            Region::new("b", 600, quarter_runs),
        ],
    );
    let _hook = FailMlock::on();
    for seed in seeds(2) {
        let cache = 4 << 20;
        let ctx = format!("{ctx}: seed {seed}");
        // The open must succeed with every mlock failing.
        let (db, _wfs) = open_wired(&s, read_opts(cache), &ctx);
        check_every_read(&db, &s, cache, seed, &ctx);
        check_every_read(&db, &s, cache, seed + 1, &format!("{ctx}, again"));
        let st = db.frame_stats();
        assert!(
            !st.wired,
            "{ctx}: the store reports its frames wired: {st:?}"
        );
        assert_eq!(st.wired_bytes, 0, "{ctx}: bytes wired: {st:?}");
        #[cfg(target_os = "macos")]
        assert!(st.fallbacks > 0, "{ctx}: no fallback counted: {st:?}");
        db.close().unwrap();
    }
}

#[test]
fn an_exhausted_arena_falls_back_and_reads_stay_correct() {
    let _serial = serial();
    let ctx = "exhausted arena";
    // About 2,800 key pages of inline values.
    let s = Store::build(ctx, &[Region::new("a", 80_000, all_inline)]);
    let groups = s.geo.groups();
    let cache = 1 << 20;
    let (db, _wfs) = open_wired(&s, read_opts(cache), ctx);
    let st0 = db.frame_stats();
    let want = st0.arena_frames + 256;
    assert!(
        u64::from(groups) >= want,
        "{ctx}: test bug: the fixture has {groups} key pages, fewer than the arena's {} frames \
         + 256",
        st0.arena_frames
    );
    // One iterator per key page, first `want` groups, each on its group's
    // first key: each holds its key page's frame.
    let mut its = Vec::new();
    for o in 0..want as u32 {
        let k = s.keys_of(o)[0].clone();
        let mut it = db
            .iter(IterOptions::default())
            .unwrap_or_else(|e| panic!("{ctx}: iterator {o}: {e}"));
        it.seek(&k)
            .unwrap_or_else(|e| panic!("{ctx}: iterator {o}: seek {}: {e}", show(&k)));
        let got = it.key().zip(it.value());
        let w = s.model.range(k.clone()..).next();
        assert!(
            got == w.map(|(a, b)| (a.as_slice(), b.as_slice())),
            "{ctx}: iterator {o} at {}: got {:?}, want {:?}",
            show(&k),
            got.map(|(a, _)| show(a)),
            w.map(|(a, _)| show(a))
        );
        its.push((k, it));
    }
    let st = db.frame_stats();
    assert!(
        st.fallbacks > 0,
        "{ctx}: {want} iterators on key pages of their own and no fallback: {st:?}"
    );
    // Every iterator still reads right, a few steps on.
    for (o, (k, it)) in its.iter_mut().enumerate() {
        let mut w = s.model.range(k.clone()..);
        for step in 0..3 {
            let want = w.next();
            let got = it.key().zip(it.value());
            assert!(
                got == want.map(|(a, b)| (a.as_slice(), b.as_slice())),
                "{ctx}: iterator {o} from {}, step {step}: got {:?}, want {:?}",
                show(k),
                got.map(|(a, _)| show(a)),
                want.map(|(a, _)| show(a))
            );
            it.next()
                .unwrap_or_else(|e| panic!("{ctx}: iterator {o}: next: {e}"));
        }
    }
    drop(its);
    let sample: Vec<Vec<u8>> = s.keys.iter().step_by(7).cloned().collect();
    g3c_util::check_gets(&db, &s.model, &sample, &format!("{ctx}: gets after"));
    db.close().unwrap();
}
