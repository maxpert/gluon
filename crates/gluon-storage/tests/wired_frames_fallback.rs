//! If `mlock` fails, a frame is a plain boxed frame;
//! the store counts the fallbacks (`Db::frame_stats().fallbacks`), and never
//! fails a read or the open.
//!
//! - [`an_mlock_failure_falls_back_and_reads_stay_correct`]. The test
//!   hook `gluon_sys::WiredFrames::fail_mlock(true)` fails every `mlock`.
//!   The counter must rise on macOS (off macOS nothing is wired, so no
//!   `mlock` is attempted and the counter is not checked).
//!
//! The hook is process-wide: this file is its own test binary and its
//! tests hold one lock.

mod g3c_util;
mod g4_util;
mod wired_util;

use std::sync::{Mutex, MutexGuard, PoisonError};

use gluon_sys::WiredFrames;

use g4_util::{Region, Store, all_short, check_every_read, quarter_long, read_opts};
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
            Region::new("a", 3_000, all_short),
            Region::new("b", 600, quarter_long),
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
