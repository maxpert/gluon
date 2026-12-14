//! Slice 046, acceptance 8.1 (convergence): the controller (`fs::control`)
//! in the discrete-event simulation (`aio_util::des`), closed-loop 1-page
//! readers, one thread, deterministic.
//!
//! - **Curves:** the Mac fit (knee 3); K = 8 with no cap (knee 8); K = 32
//!   with no cap (knee about 32); a = 80 µs, K = 128, cap 1.2M/s (knee
//!   about 96); and a QD128-style curve (a = 100 µs, cap 300K/s, 5% slower
//!   past 60 in flight, twice its saturation depth).
//! - **The knee** of each curve comes from a static sweep in the same loop
//!   (`des::sweep`, ungated): the smallest depth within 5% of the best
//!   throughput.
//! - **Converges:** a Steady round ends with `T` in `[knee, 2 × knee]`
//!   within 68,000 completions (knees up to 32) or 133,000 (knee 96).
//! - **Holds** (`named::hold`), the next 64 rounds: `T` within ±25% of its
//!   value at convergence, throughput at least 95% of the best, mean device
//!   latency at most 1.25 × the knee's.
//! - **Follows:** the cap or K doubles or halves mid-run and `T` is back in
//!   the new curve's band within 32 rounds; `a` doubles and it is back
//!   within 128 rounds (ProbeMin).
//! - **Few clients:** fewer clients than the knee: no op waits in Steady,
//!   and `T` stays at or above the client count.
//! - **Determinism:** the same seed twice gives the same `IoRound` trace.
//!
//! Plus the formulas the stats expose: `T_bdp = Xmax × (lmin[0] + H)`,
//! `H` as the median hand-off, and the static mode's numbers.
//!
//! # Readings the spec left open (see the red-commit report)
//!
//! - **Latency** in "Holds" is the device latency the gate measures (issue
//!   to done), not the client's (which includes the gate wait, and with
//!   more clients than `T` is set by Little's law alone).
//! - **±25%** is rounded outward (`floor(0.75 T)`, `ceil(1.25 T)`), and
//!   one round in eight may leave the band: ProbeBW multiplies `T` by
//!   1.25, which at `T` = 3 is 4, already +33%. ProbeMin rounds (foreground
//!   limit 1) are left out of the band check, and out of the throughput
//!   and latency measured over the window, with at most 2 of them in it:
//!   **a spec conflict.** A ProbeMin round is 256 completions at depth 1;
//!   on the knee-96 curve (80 µs a read) that is 9% of a 64-round window's
//!   time, so "at least 95% of the best" could not hold over the whole
//!   window by §3's own design (its "under 0.1%" counts completions).
//! - **"Re-converges within N rounds"**: at least 6 of the 8 rounds ending
//!   N rounds after the change have `T` in the new band (room for one
//!   ProbeBW and one ProbeMin round).
//! - **"No op ever waits"** with few clients is checked from the first
//!   Steady round on: Startup begins at `T` = 1, so ops wait there by
//!   design, and ProbeMin's foreground limit of 1 makes them wait too.
//! - The ±25% hold and the Follows cases need ProbeBW's `1.25 × T` to round
//!   up: at `T` = 3, rounding down never probes.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_converge`.
//! `GLUON_AIO_SEEDS` sets the seed count of the seeded tests (default 2);
//! `GLUON_AIO_SEED` replays one.

mod aio_util;

use gluon_storage::fs::control::IoMode;

use aio_util::des::{Curve, Des, adaptive, fg_clients, knee, static_mode};
use aio_util::named::{
    converge, converges_and_holds, converges_and_holds_mac_with_jitter, in_band, tail,
};
use aio_util::seeds;

const BUDGET_32: u64 = 68_000;
const BUDGET_96: u64 = 133_000;

// ---------------------------------------------------------------------------
// The device model itself (green: test code only)

/// The Mac fit reproduces the evidence table (§5): about 104K/s at depth
/// 1, 235K/s at about 17 µs at depth 4, about 34 µs at depth 8, knee 3.
#[test]
fn des_mac_fit_reproduces_the_evidence_table() {
    let pts = aio_util::des::sweep(Curve::mac(), 8);
    let at = |d: usize| pts[d - 1];
    let (t1, t4, t8) = (at(1), at(4), at(8));
    assert!(
        (100_000.0..=108_000.0).contains(&t1.throughput),
        "depth 1: {t1:?}"
    );
    assert!(
        (225_000.0..=240_000.0).contains(&t4.throughput),
        "depth 4: {t4:?}"
    );
    assert!(
        (15_000.0..=19_000.0).contains(&t4.mean_latency),
        "depth 4 latency: {t4:?}"
    );
    assert!(
        (31_000.0..=36_000.0).contains(&t8.mean_latency),
        "depth 8 latency: {t8:?}"
    );
    let k = aio_util::des::knee_of(&pts);
    assert_eq!(k.knee, 3, "the Mac fit's knee: {pts:?}");
}

/// The sweep finds each curve's knee where the curve puts it.
#[test]
fn des_sweep_finds_the_knees() {
    assert_eq!(knee(Curve::k8(), 24).knee, 8);
    let k32 = knee(Curve::k32(), 72).knee;
    assert!((30..=32).contains(&k32), "K = 32: knee {k32}");
    let k96 = knee(Curve::k96(), 200).knee;
    assert!((90..=97).contains(&k96), "knee-96 curve: knee {k96}");
    let q = knee(Curve::qd128(), 90);
    assert!((28..=31).contains(&q.knee), "QD128-style: knee {}", q.knee);
    // Past twice its saturation depth the QD128-style curve loses 5%.
    let deep = aio_util::des::sweep(Curve::qd128(), 90);
    let at80 = deep[79].throughput;
    assert!(
        at80 <= 0.96 * q.best,
        "QD128-style: depth 80 gives {at80:.0}/s, best {:.0}/s",
        q.best
    );
}

// ---------------------------------------------------------------------------
// Converges and holds

#[test]
fn converges_and_holds_on_the_mac_fit() {
    converges_and_holds(Curve::mac(), 8, 16, BUDGET_32, "Mac fit");
}

/// The `LminMean` canary's target: jitter makes the mean latency differ
/// from the minimum.
#[test]
fn converges_and_holds_on_the_mac_fit_with_jitter() {
    converges_and_holds_mac_with_jitter();
}

#[test]
fn converges_and_holds_at_knee_8() {
    converges_and_holds(Curve::k8(), 20, 24, BUDGET_32, "K = 8, no cap");
}

#[test]
fn converges_and_holds_at_knee_32() {
    converges_and_holds(Curve::k32(), 70, 72, BUDGET_32, "K = 32, no cap");
}

#[test]
fn converges_and_holds_at_knee_96() {
    converges_and_holds(
        Curve::k96(),
        200,
        200,
        BUDGET_96,
        "a = 80 µs, K = 128, cap 1.2M/s",
    );
}

#[test]
fn converges_and_holds_on_a_qd128_style_curve() {
    converges_and_holds(Curve::qd128(), 70, 90, BUDGET_32, "QD128-style");
}

// ---------------------------------------------------------------------------
// Follows

/// Converges on `a`, switches the device to `b` after 8 more rounds, and
/// checks `T` is in `b`'s band `rounds` rounds later.
fn follows(a: Curve, b: Curve, clients: usize, max_depth: u32, rounds: u64, ctx: &str) {
    let ka = knee(a, max_depth);
    let kb = knee(b, max_depth);
    assert!(
        clients as u32 > 2 * ka.knee.max(kb.knee),
        "{ctx}: fixture: {clients} clients for knees {} and {}",
        ka.knee,
        kb.knee
    );
    let mut des = Des::new(a, adaptive(), fg_clients(clients));
    converge(&mut des, &ka, BUDGET_96, ctx);
    des.run_rounds(8);
    des.set_curve(b);
    des.run_rounds(rounds);
    let last: Vec<u32> = des.rounds()[des.rounds().len() - 8..]
        .iter()
        .map(|r| r.round.target)
        .collect();
    let ok = last.iter().filter(|&&t| in_band(t, &kb)).count();
    assert!(
        ok >= 6,
        "{ctx}: {rounds} rounds after the change, T of the last 8 rounds is {last:?}; at \
         least 6 must be in [{}, {}] (the new knee {} and twice it)\n{}",
        kb.knee,
        2 * kb.knee,
        kb.knee,
        tail(&des, 40)
    );
}

fn with_cap(c: Curve, cap: u64) -> Curve {
    let mut c = c;
    c.dev.iops_cap = cap;
    c
}

fn with_channels(c: Curve, k: u32) -> Curve {
    let mut c = c;
    c.dev.channels = k;
    c
}

#[test]
fn follows_the_cap_doubling() {
    let a = Curve::mac();
    follows(
        a,
        with_cap(a, 470_000),
        16,
        32,
        32,
        "Mac fit, cap 235K -> 470K/s",
    );
}

#[test]
fn follows_the_cap_halving() {
    let a = Curve::mac();
    follows(
        a,
        with_cap(a, 117_500),
        16,
        32,
        32,
        "Mac fit, cap 235K -> 117.5K/s",
    );
}

#[test]
fn follows_k_doubling() {
    let a = Curve::k8();
    follows(a, with_channels(a, 16), 40, 40, 32, "no cap, K 8 -> 16");
}

#[test]
fn follows_k_halving() {
    let a = Curve::k8();
    follows(a, with_channels(a, 4), 40, 40, 32, "no cap, K 8 -> 4");
}

/// `a` doubles: the old `lmin` is too small until ProbeMin refreshes it.
#[test]
fn follows_the_base_latency_doubling_within_128_rounds() {
    let a = Curve::mac();
    let mut b = a;
    b.dev.base_ns *= 2;
    follows(a, b, 16, 32, 128, "Mac fit, a 9.3 -> 18.6 µs");
}

// ---------------------------------------------------------------------------
// Few clients

/// Fewer clients than the knee: once Steady, no op waits (outside
/// ProbeMin), and `T` never drops below the client count.
#[test]
fn few_clients_never_wait_and_t_covers_them() {
    let clients = 8;
    let curve = Curve::k32();
    let k = knee(curve, 72);
    assert!(clients < k.knee, "fixture: knee {}", k.knee);
    let mut des = Des::new(curve, adaptive(), fg_clients(clients as usize));
    let mut guard = 0;
    while des
        .last_round()
        .is_none_or(|r| r.round.mode != IoMode::Steady)
    {
        des.run_rounds(1);
        guard += 1;
        assert!(
            guard <= 16,
            "no Steady round after 16 rounds\n{}",
            tail(&des, 16)
        );
    }
    let start = des.rounds().len();
    let waits_before = des.waits_steady;
    des.run_rounds(40);
    assert_eq!(
        des.waits_steady - waits_before,
        0,
        "ops waited in Steady with {clients} clients and knee {}\n{}",
        k.knee,
        tail(&des, 40)
    );
    let low: Vec<_> = des.rounds()[start..]
        .iter()
        .filter(|r| r.round.mode == IoMode::Steady && r.round.target < clients)
        .map(|r| (r.round.round, r.round.target))
        .collect();
    assert!(
        low.is_empty(),
        "T below the {clients} clients in Steady rounds {low:?}"
    );
}

// ---------------------------------------------------------------------------
// Determinism

#[test]
fn the_same_seed_gives_the_same_trace() {
    for seed in seeds(2) {
        let run = || {
            let curve = Curve::mac().with_jitter(10, seed);
            let mut des = Des::new(curve, adaptive(), fg_clients(8));
            des.run_rounds(40);
            let trace: Vec<_> = des.rounds().iter().map(|r| r.round).collect();
            (
                format!("{trace:?}"),
                format!("{:?}", des.policy.trace()),
                des.digest,
            )
        };
        let (a, b) = (run(), run());
        assert!(
            a == b,
            "seed {seed} (replay with GLUON_AIO_SEED={seed}): two runs differ:\n{a:?}\n{b:?}"
        );
    }
}

/// The trace ring holds the last 64 rounds, oldest first, numbered from 1.
#[test]
fn the_trace_holds_the_last_64_rounds() {
    let mut des = Des::new(Curve::mac(), adaptive(), fg_clients(8));
    des.run_rounds(70);
    let t = des.policy.trace();
    assert_eq!(t.len(), 64, "trace length");
    let nums: Vec<u64> = t.iter().map(|r| r.round).collect();
    assert_eq!(nums, (7..=70).collect::<Vec<u64>>(), "round numbers");
    assert_eq!(des.policy.rounds(), 70);
    assert_eq!(des.policy.stats().rounds, 70);
}

// ---------------------------------------------------------------------------
// Rounds, Startup, and the estimators the stats expose

/// Startup rounds are 256 completions and start at `T` = 1; Steady
/// rounds are 4,096.
#[test]
fn round_lengths_and_the_cold_start() {
    let mut des = Des::new(Curve::mac(), adaptive(), fg_clients(8));
    assert_eq!(des.policy.mode(), IoMode::Startup, "a cold start");
    assert_eq!(des.policy.target(), 1, "Startup starts at T = 1");
    des.run_rounds(1);
    assert_eq!(des.rounds()[0].completions, 256, "the first round");
    assert_eq!(des.rounds()[0].round.mode, IoMode::Startup);
    while des.last_round().unwrap().round.mode != IoMode::Steady {
        des.run_rounds(1);
        assert!(des.rounds().len() <= 16, "no Steady\n{}", tail(&des, 16));
    }
    let rs = des.rounds();
    for w in rs.windows(2) {
        let n = w[1].completions - w[0].completions;
        let want = match w[1].round.mode {
            IoMode::Steady => 4096,
            IoMode::Startup | IoMode::ProbeMin => 256,
            IoMode::Static => panic!("a Static round from an adaptive controller"),
        };
        // The round that switches to Steady was a Startup round.
        assert!(
            n == want || (w[1].round.mode == IoMode::Steady && n == 256),
            "round {} ({:?}) took {n} completions",
            w[1].round.round,
            w[1].round.mode
        );
    }
    des.run_rounds(4);
    let rs = des.rounds();
    let n = rs[rs.len() - 1].completions - rs[rs.len() - 2].completions;
    assert_eq!(n, 4096, "a Steady round");
}

/// `lmin[0]` is the 1-page service time, `H` the median hand-off, and
/// `T_bdp = Xmax × (lmin[0] + H)`.
#[test]
fn stats_expose_lmin_handoff_and_t_bdp() {
    let mut des = Des::new(Curve::mac(), adaptive(), fg_clients(8));
    des.handoff_ns = 3_000;
    des.run_rounds(24);
    let s = des.policy.stats();
    assert_eq!(
        s.lmin_ns[0], 9_590,
        "lmin[0], 1-page reads of 9.3 + 0.29 µs: {s:?}"
    );
    assert_eq!(s.handoff_ns, 3_000, "H, every hand-off 3 µs: {s:?}");
    assert!(s.xmax_per_s > 0.0, "{s:?}");
    let want = s.xmax_per_s * (s.lmin_ns[0] + s.handoff_ns) as f64 / 1e9;
    assert!(
        (s.t_bdp - want).abs() <= 0.02 * want,
        "T_bdp {} against Xmax × (lmin[0] + H) = {want}: {s:?}",
        s.t_bdp
    );
    assert_eq!(s.mode, des.policy.mode());
    assert_eq!(s.target, des.policy.target());
    assert_eq!(s.bg_cap, des.policy.bg_cap());
    assert!(s.target >= 1 && s.target <= 1024, "{s:?}");
}

/// `T` stays within `[1, min(2 × ceil(T_bdp), 1024)]` once Steady, and
/// `B` within `[1, T]`.
#[test]
fn t_and_b_stay_within_their_bounds() {
    let mut des = Des::new(Curve::k8(), adaptive(), fg_clients(20));
    des.run_rounds(48);
    for r in des.rounds() {
        let s = &r.stats;
        if s.mode != IoMode::Steady {
            continue;
        }
        let hi = (2 * s.t_bdp.ceil() as u32).min(1024);
        // ProbeBW: one round in eight at up to 1.25 × T.
        let probe_hi = (1.25 * f64::from(hi)).ceil() as u32;
        assert!(
            s.target >= 1 && s.target <= probe_hi,
            "round {}: T {} outside [1, {hi}] (T_bdp {})",
            r.round.round,
            s.target,
            s.t_bdp
        );
        assert!(
            s.bg_cap >= 1 && s.bg_cap <= s.target.max(1),
            "round {}: B {} outside [1, T = {}]",
            r.round.round,
            s.bg_cap,
            s.target
        );
    }
}

// ---------------------------------------------------------------------------
// Static mode

/// `adaptive_io = false`: Static, `T` = 32, `B` = `T`, `g` = the prior,
/// `P_c` = 64, whatever the device does.
#[test]
fn static_mode_numbers() {
    let mut des = Des::new(Curve::mac(), static_mode(), fg_clients(8));
    let check = |des: &Des<_>, when: &str| {
        let p: &gluon_storage::fs::control::Controller = &des.policy;
        assert_eq!(p.mode(), IoMode::Static, "{when}");
        assert_eq!(p.target(), 32, "{when}: T");
        assert_eq!(p.bg_cap(), 32, "{when}: B");
        assert_eq!(p.gap(), 1, "{when}: g");
        assert_eq!(p.compaction_read_pages(), 64, "{when}: P_c");
    };
    check(&des, "at start");
    des.run_completions(20_000);
    check(&des, "after 20,000 completions");
    let s = des.policy.stats();
    assert_eq!((s.gap, s.gap_prior, s.gap_changes), (1, 1, 0), "{s:?}");
}
