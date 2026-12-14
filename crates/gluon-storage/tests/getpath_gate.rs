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
//! # Review 1 rulings (R1-R3)
//!
//! Observed through two hooks this commit adds: `ClassStats::weight` (the
//! sum of the samples' weights) and `IoStats::user_ops` (the user ops
//! `Controller::on_ops` has counted).
//!
//! - **R1** ([`two_gates_in_turn`]): two gates in Steady read in strict
//!   alternation on one thread each get samples and rounds, and each
//!   gate's weights sum to its own reads (the countdown is the gate's).
//! - **R2** ([`overlapping_reads_carry_their_countdown`]): reads of which 1
//!   in 4 overlaps a background op; the weights sum to the reads exactly.
//! - **R3, weights** ([`weights_sum_to_reads_1_thread`],
//!   [`weights_sum_to_reads_1_thread_with_background`],
//!   [`weights_sum_to_reads_8_threads`],
//!   [`weights_sum_to_reads_8_threads_with_background`]): Σ foreground
//!   sample weights == foreground reads completed. Each run ends with one
//!   read per thread while a background op is held in flight (always
//!   sampled), so every countdown has handed its reads to a sample.
//! - **R3, the fast-path admission guard**
//!   ([`no_overtaking_a_foreground_waiter`],
//!   [`no_overtaking_a_promoted_background_waiter`]): with a foreground
//!   waiter present, or a promoted background waiter while stalled, a new
//!   foreground read does not enter the file system ahead of it.
//! - **R3, `op_done`** ([`op_done_flushes_at_a_sample_and_at_thread_exit`]):
//!   batched user ops reach the controller at the thread's next sample and
//!   after its exit.
//!
//! # Readings the spec left open
//!
//! - **The weight's interface.** The slice names "a `Sample` weight";
//!   adding a field to `Sample` would break the struct literals of the
//!   frozen slice 046 tests (`aio_review1.rs`, `aio_util/gclimb.rs`,
//!   `aio_util/des.rs`), so the weight is an argument:
//!   `Controller::on_complete_weighted(&Sample, weight)`.
//! - **Which samples weigh 8.** Settled by review 1: a sample weighs the
//!   foreground reads since the previous sample of its countdown, plus
//!   itself; an always-sampled read carries the reads counted before it.
//! - **The countdown is the gate's** (review 1), so two stores used in turn
//!   on one thread no longer share it. Each replay still runs on a fresh
//!   thread.
//! - **Static mode** is "not Steady", so the literal rule samples every
//!   read there; nothing here depends on it.
//! - **`op_done` batching** is observed through `IoStats::user_ops`. "At
//!   thread exit" is read as: a thread's batch is not lost when it exits;
//!   it reaches the controller by the gate's next sample. The test checks
//!   it after such a sample, so a flush straight to the controller at exit
//!   passes too.
//! - **The admission guard's test** freezes a grant's clock read (the
//!   scripted clock blocks on one marked thread), holding the gate's lock
//!   with one waiter left. A read that rightly does not overtake blocks on
//!   that lock and shows nothing, so the test gives the new read a bounded
//!   number of yields (`OVERTAKE_YIELDS`) to overtake: it never fails a
//!   correct gate, and catches an overtaking one unless the new read is
//!   descheduled through all of them. It relies on a grant reading the
//!   gate's I/O clock under the gate's lock (as `wake_locked` does).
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

#[test]
fn two_gates_in_turn() {
    two_gates_in_turn_each_feed_their_controller();
}

#[test]
fn overlapping_reads_carry_their_countdown() {
    for seed in seeds(4) {
        getpath_gate_util::overlapping_reads_carry_their_countdown(seed);
    }
}

#[test]
fn weights_sum_to_reads_1_thread() {
    weights_sum_to_reads(1, false);
}

#[test]
fn weights_sum_to_reads_1_thread_with_background() {
    weights_sum_to_reads(1, true);
}

#[test]
fn weights_sum_to_reads_8_threads() {
    weights_sum_to_reads(8, false);
}

#[test]
fn weights_sum_to_reads_8_threads_with_background() {
    weights_sum_to_reads(8, true);
}

#[test]
fn no_overtaking_a_foreground_waiter() {
    a_new_read_does_not_overtake_a_foreground_waiter();
}

#[test]
fn no_overtaking_a_promoted_background_waiter() {
    a_new_read_does_not_overtake_a_promoted_background_waiter();
}

#[test]
fn op_done_flushes_at_a_sample_and_at_thread_exit() {
    op_done_reaches_the_controller_at_a_sample_and_at_thread_exit();
}
