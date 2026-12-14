//! Slice 047, acceptance 4 (**gate**, item G: the lean gate fast path).
//!
//! - **Counts** ([`counts_1_thread`], [`counts_8_threads`],
//!   [`engine_counts_and_steady`]): per-class `ops` and `bytes` equal what
//!   reached the file system underneath, at quiescence, at 1 and 8 threads,
//!   with the run in Steady (where most foreground reads are not sampled).
//! - **Sampling** ([`sampling_follows_the_mode`],
//!   [`a_background_op_in_flight_samples_every_read`]): Steady samples a
//!   thread's foreground reads exactly 1 in `FG_SAMPLE` (8) with no
//!   background op in flight, and every read while one is in flight;
//!   Startup and ProbeMin sample every read. Observed through
//!   `ClassStats::samples` (the hook this red commit adds).
//! - **Weights** ([`a_weighted_sample_stands_for_its_reads`]): a
//!   controller fed every 8th read with weight 8 runs the same rounds as
//!   one fed every read (`W`, `Xmax`, `T_bdp`, `T` and the modes within
//!   1%), and `on_complete_weighted(s, 1)` is `on_complete(s)` exactly.
//! - **Determinism** ([`same_seed_same_trace`]): the same seed gives the
//!   same `IoRound` trace and stats (`SimFs` with a jittered device,
//!   `Background::Manual`), each run on a fresh thread.
//!
//! # Readings the spec left open
//!
//! - **The weight's interface.** The slice names "a `Sample` weight";
//!   adding a field to `Sample` would break the struct literals of the
//!   frozen slice 046 tests (`aio_review1.rs`, `aio_util/gclimb.rs`,
//!   `aio_util/des.rs`), so the weight is an argument:
//!   `Controller::on_complete_weighted(&Sample, weight)`.
//! - **Which samples weigh 8.** Read as: a sample weighs the foreground
//!   reads it stands for (8 for a countdown sample in Steady; 1 when every
//!   read is sampled). Only the explicit weight is tested here; the gate's
//!   choice shows only in `W` staying in true units.
//! - **Determinism and the thread-local countdown.** The countdown is per
//!   thread, not per store, so two stores used in turn on one thread share
//!   it; each replay runs on a fresh thread.
//! - **Static mode** is "not Steady", so the literal rule samples every
//!   read there; nothing here depends on it.
//! - **`op_done` batching** (at most 64 user ops late per thread) has no
//!   observable of its own and is not tested.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test getpath_gate`.

#[path = "getpath_util/gate.rs"]
mod getpath_gate_util;

use gluon_storage::fs::control::Controller;
use gluon_storage::fs::gate::{ControlConfig, FG_SAMPLE, IoMode};

use getpath_gate_util::*;

#[test]
fn fg_sample_is_8() {
    assert_eq!(FG_SAMPLE, 8);
}

#[test]
fn sampling_follows_the_mode() {
    getpath_gate_util::sampling_follows_the_mode();
}

#[test]
fn a_background_op_in_flight_samples_every_read() {
    getpath_gate_util::a_background_op_in_flight_samples_every_read();
}

#[test]
fn counts_1_thread() {
    counts_equal_the_file_system_1_thread();
}

#[test]
fn counts_8_threads() {
    counts_equal_the_file_system_8_threads();
}

#[test]
fn engine_counts_and_steady() {
    engine_leaves_startup_with_exact_counts();
}

#[test]
fn same_seed_same_trace() {
    for seed in seeds(2) {
        let a = on_fresh_thread(|| engine_trace(seed));
        let b = on_fresh_thread(|| engine_trace(seed));
        assert!(
            !a.0.is_empty(),
            "seed {seed}: test bug: no round completed ({:?})",
            a.1
        );
        assert_eq!(
            a.0, b.0,
            "seed {seed}: the IoRound trace differs between replays"
        );
        assert_eq!(a.1, b.1, "seed {seed}: the stats differ between replays");
    }
}

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol * a.abs().max(b.abs()).max(1e-12)
}

#[test]
fn a_weighted_sample_stands_for_its_reads() {
    // One read completes every 1 µs, each 2.5 µs long (T_bdp = 2.5, away
    // from an integer, so `ceil` agrees under a 0.3% difference in W).
    const DT: u64 = 1_000;
    const LAT: u64 = 2_500;
    // A: every read, `on_complete`. C: every read, weight 1. B: every
    // 8th read, weight 8. A and C see the same samples; B sees an 8th.
    let samples = 1_024 + 3 * 4_096u64;
    let mut a = Controller::new(ControlConfig::default());
    let mut c = Controller::new(ControlConfig::default());
    let mut b = Controller::new(ControlConfig::default());
    for i in 1..=samples {
        let s = sample(i * DT, LAT);
        a.on_complete(&s);
        c.on_complete_weighted(&s, 1);
    }
    for i in 1..=samples * u64::from(FG_SAMPLE) {
        if i % u64::from(FG_SAMPLE) == 0 {
            b.on_complete_weighted(&sample(i * DT, LAT), FG_SAMPLE);
        }
    }
    let (ta, sa) = reading(&a);
    let (tc, sc) = reading(&c);
    assert_eq!(ta, tc, "weight 1 is on_complete: the trace");
    assert_eq!(sa, sc, "weight 1 is on_complete: the stats");
    let (tb, sb) = reading(&b);
    assert!(
        ta.iter().any(|r| r.mode == IoMode::Steady),
        "test bug: A never reached Steady: {ta:?}"
    );
    assert_eq!(
        ta.len(),
        tb.len(),
        "rounds count samples: A ran {} rounds, B {}",
        ta.len(),
        tb.len()
    );
    for (ra, rb) in ta.iter().zip(&tb) {
        let ctx = format!("round {}", ra.round);
        assert_eq!(ra.mode, rb.mode, "{ctx}: the mode");
        assert!(
            close(ra.work_rate, rb.work_rate, 0.01),
            "{ctx}: W {} (every read) against {} (every 8th, weight 8)",
            ra.work_rate,
            rb.work_rate
        );
        assert_eq!(ra.target, rb.target, "{ctx}: T");
        assert!(close(ra.r_fg, rb.r_fg, 0.01), "{ctx}: r_fg");
    }
    assert_eq!(sa.mode, sb.mode, "the mode at the end");
    assert!(
        close(sa.xmax_per_s, sb.xmax_per_s, 0.01),
        "Xmax {} against {}",
        sa.xmax_per_s,
        sb.xmax_per_s
    );
    assert!(
        close(sa.t_bdp, sb.t_bdp, 0.01),
        "T_bdp {} against {}",
        sa.t_bdp,
        sb.t_bdp
    );
    assert_eq!(sa.target, sb.target, "T at the end");
}
