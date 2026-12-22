//! Faulty samples must not derail the adaptive I/O controller, and tables read with the gate's live
//! `g`.
//!
//! **A stale closing sample.** A round's closing sample can carry a stale `done_ns` (measured, then
//! held up before the gate's mutex while a whole round of other completions was fed): taken as is,
//! the round's span would collapse to about 1 ns, `W`, `Xmax` and `T_bdp` would explode, `T` would
//! reach `T_MAX`, ProbeBW's clamp would panic (`min > max`), and `2·c` would overflow in debug. So
//! ProbeBW keeps `T` at or below `T_MAX`; products saturate; a round's span is at least the largest
//! latency among its samples; `Xmax` is a windowed maximum over the last 10 Steady rounds,
//! recomputed every round whether or not one waited, so a spike expires.
//!
//! The controller is driven directly with scripted samples (open loop: a fixed completion rate and
//! latency, nothing waits):
//!
//! 1. The stale closing sample (fast device): no panic, `T ≤ T_MAX` after
//!    every round, and from the 10th Steady round after it `T` is back in
//!    the band the healthy device gives (`stale_closing_sample_*`).
//! 2. A device whose real `T_bdp` is 512 or more (1M/s and 2M/s at 600 µs:
//!    600 and 1,200): no panic at `T_MAX`, `T ≤ T_MAX`.
//! 3. The stale closing sample on a 5 ms device (high `c`): no overflow
//!    (run this file in debug too), `T ≤ T_MAX`, back in band.
//! 4. A one-round throughput spike (4× the rate, nothing waits): `Xmax` and
//!    `T` back in the healthy band from the 10th Steady round after it.
//!
//! **The tables read the live `g`.**
//!
//! 5. On a store whose value runs make `g` matter, a live `g` forced to 0 and to 63
//!    (`Db::force_io_gap`) changes the sizes of the table reads seen below the store (a logging
//!    `CountingFs`): at 63 a key page that misses is read with its group's whole run (3 pages and
//!    more), at 0 never. Fails if the tables do not read the gate's live `g`.
//!
//! "Back in the band": the healthy band is the least and greatest `T` (and
//! `Xmax`) over Steady rounds 10 to 70 of a run of the same device without
//! the fault, ProbeBW and ProbeMin rounds included, widened by 10% for
//! `Xmax`. "From the 10th Steady round after": the faulty round is the
//! first of the window's 10, so it has left the window once 10 more Steady
//! rounds have ended.
//!
//! Run: `cargo test -p gluon-storage --release --test aio_review1`, and the stale-sample tests also
//! in debug: `cargo test -p gluon-storage --test aio_review1`.

mod aio_util;

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::fs::control::{ControlConfig, Controller, IoClass, IoKind, IoMode, Sample};
use gluon_storage::fs::{SimDevice, SimRng};

use aio_util::named::bytes_val;
use aio_util::{CountingFs, DIR, a_key, drain, is_table, pick, put_manual, sim_with, small_opts};

/// The controller's safety bound on `T`.
const T_MAX: u32 = 1024;
/// Completions per Steady round.
const STEADY_ROUND: u32 = 4096;

fn sample(done_ns: u64, latency_ns: u64, in_flight: u32) -> Sample {
    Sample {
        class: IoClass::Foreground,
        kind: IoKind::Read,
        pages: 1,
        latency_ns,
        done_ns,
        in_flight_issue: in_flight,
        in_flight_done: in_flight,
        waited: false,
        handoff_ns: 0,
    }
}

/// An open-loop device: one completion every `every_ns`, each `latency_ns`
/// long, `in_flight` reported in flight.
#[derive(Debug, Clone, Copy)]
struct Dev {
    every_ns: u64,
    latency_ns: u64,
    in_flight: u32,
}

/// 800K/s at 10 µs, 8 in flight (`T_bdp` 8).
const FAST: Dev = Dev {
    every_ns: 1_250,
    latency_ns: 10_000,
    in_flight: 8,
};
/// 1,667/s at 5 ms, 8 in flight.
const SLOW: Dev = Dev {
    every_ns: 600_000,
    latency_ns: 5_000_000,
    in_flight: 8,
};

/// A controller fed by a scripted device, with what each round left.
struct Run {
    c: Controller,
    t: u64,
    /// Samples fed since the last round ended.
    since: u32,
    /// The `done_ns` of the sample that closed the last round.
    round_start: u64,
    /// After each round: the round's mode, then `T` and `Xmax`.
    after: Vec<(IoMode, u32, f64)>,
    ctx: String,
}

impl Run {
    fn new(ctx: &str) -> Run {
        Run {
            c: Controller::new(ControlConfig {
                adaptive: true,
                gap_prior: 1,
            }),
            t: 1_000_000,
            since: 0,
            round_start: 1_000_000,
            after: Vec::new(),
            ctx: ctx.to_string(),
        }
    }

    /// Feeds one sample; true if it closed a round.
    fn feed(&mut self, done_ns: u64, d: Dev) -> bool {
        let r = self.c.rounds();
        self.c
            .on_complete(&sample(done_ns, d.latency_ns, d.in_flight));
        self.since += 1;
        if self.c.rounds() == r {
            return false;
        }
        self.since = 0;
        self.round_start = done_ns.max(self.round_start);
        let ran = self
            .c
            .trace()
            .last()
            .map(|x| x.mode)
            .expect("a traced round");
        let t = self.c.target();
        let x = self.c.stats().xmax_per_s;
        assert!(
            t <= T_MAX,
            "{}: T {t} above T_MAX after round {}",
            self.ctx,
            self.c.rounds()
        );
        self.after.push((ran, t, x));
        true
    }

    /// One healthy sample.
    fn step(&mut self, d: Dev) -> bool {
        self.t += d.every_ns;
        self.feed(self.t, d)
    }

    fn steady_rounds(&self) -> usize {
        self.after.iter().filter(|a| a.0 == IoMode::Steady).count()
    }

    /// Healthy samples until `n` Steady rounds have ended in all.
    fn until_steady_rounds(&mut self, n: usize, d: Dev) {
        let mut guard = 0u64;
        while self.steady_rounds() < n {
            self.step(d);
            guard += 1;
            assert!(guard < 50_000_000, "{}: no progress", self.ctx);
        }
    }

    /// Healthy samples until the next sample would close a Steady round.
    fn run_to_the_last_sample_of_a_steady_round(&mut self, d: Dev) {
        loop {
            if self.c.mode() == IoMode::Steady && self.since == STEADY_ROUND - 1 {
                return;
            }
            self.step(d);
        }
    }

    /// The index in `after` of the round that ended `k` Steady rounds after
    /// the one at `i`.
    fn steady_after(&self, i: usize, k: usize) -> usize {
        let mut seen = 0;
        for (j, a) in self.after.iter().enumerate().skip(i + 1) {
            if a.0 == IoMode::Steady {
                seen += 1;
                if seen == k {
                    return j;
                }
            }
        }
        panic!("{}: fewer than {k} Steady rounds after round {i}", self.ctx);
    }
}

/// The healthy band of `d`: least and greatest `T` and `Xmax` over Steady
/// rounds 10 to 70 (all rounds between, of any mode).
fn band(d: Dev) -> ((u32, u32), (f64, f64)) {
    let mut r = Run::new("healthy");
    r.until_steady_rounds(70, d);
    let from = r
        .after
        .iter()
        .enumerate()
        .filter(|(_, a)| a.0 == IoMode::Steady)
        .nth(9)
        .map(|(i, _)| i)
        .unwrap();
    let rest = &r.after[from..];
    let t = (
        rest.iter().map(|a| a.1).min().unwrap(),
        rest.iter().map(|a| a.1).max().unwrap(),
    );
    let x = (
        rest.iter().map(|a| a.2).fold(f64::INFINITY, f64::min),
        rest.iter().map(|a| a.2).fold(0.0, f64::max),
    );
    (t, x)
}

/// After the round at `fault`: from the 10th Steady round after it, through
/// 30 more, `T` (and, with `check_x`, `Xmax`) stays in the healthy band.
fn back_in_band(r: &Run, fault: usize, d: Dev, check_x: bool) {
    let ((tlo, thi), (xlo, xhi)) = band(d);
    let from = r.steady_after(fault, 10);
    for (j, a) in r.after.iter().enumerate().skip(from).take(30) {
        assert!(
            (tlo..=thi).contains(&a.1),
            "{}: round {} ({} after the fault, {:?}): T {} outside the healthy [{tlo}, {thi}]; \
             T after each round from the fault: {:?}",
            r.ctx,
            j + 1,
            j - fault,
            a.0,
            a.1,
            r.after[fault..].iter().map(|a| a.1).collect::<Vec<_>>()
        );
        if check_x {
            assert!(
                a.2 >= xlo * 0.9 && a.2 <= xhi * 1.1,
                "{}: round {} ({} after the fault): Xmax {:.0}/s outside the healthy \
                 [{xlo:.0}, {xhi:.0}] ± 10%; Xmax after each round from the fault: {:?}",
                r.ctx,
                j + 1,
                j - fault,
                a.2,
                r.after[fault..]
                    .iter()
                    .map(|a| a.2 as u64)
                    .collect::<Vec<_>>()
            );
        }
    }
}

/// The stale closing sample: the round's last sample carries the round
/// start as its `done_ns`.
fn stale_closing_sample(d: Dev, ctx: &str) {
    let mut r = Run::new(ctx);
    r.until_steady_rounds(12, d);
    r.run_to_the_last_sample_of_a_steady_round(d);
    r.t += d.every_ns;
    let closed = r.feed(r.round_start, d);
    assert!(
        closed,
        "{ctx}: fixture: the stale sample did not close the round (Steady rounds are {STEADY_ROUND} completions)"
    );
    let fault = r.after.len() - 1;
    r.until_steady_rounds(r.steady_rounds() + 45, d);
    back_in_band(&r, fault, d, false);
}

#[test]
fn stale_closing_sample_fast_device() {
    stale_closing_sample(FAST, "stale closing sample, 10 µs device");
}

/// 3: the same on a 5 ms device; in debug, `2·c` must not overflow.
#[test]
fn stale_closing_sample_slow_device() {
    stale_closing_sample(SLOW, "stale closing sample, 5 ms device");
}

/// 2: a device whose `T_bdp` is 600, then 1,200 (past `T_MAX`): no panic,
/// `T ≤ T_MAX` after every round (checked in `Run::feed`); at 1,200 `T`
/// reaches `T_MAX`, so ProbeBW runs there.
#[test]
fn a_device_with_t_bdp_past_512_stays_at_or_below_t_max() {
    for (per_s, want_max) in [(1_000_000u64, false), (2_000_000, true)] {
        let lat = 600_000u64;
        let d = Dev {
            every_ns: 1_000_000_000 / per_s,
            latency_ns: lat,
            in_flight: (per_s * lat / 1_000_000_000) as u32,
        };
        let ctx = format!("{per_s}/s at 600 µs");
        let mut r = Run::new(&ctx);
        r.until_steady_rounds(40, d);
        let top = r.after.iter().map(|a| a.1).max().unwrap();
        assert!(top >= 512, "{ctx}: T only reached {top}");
        if want_max {
            assert_eq!(top, T_MAX, "{ctx}: T_bdp 1,200, T never reached T_MAX");
        }
    }
}

/// 4: one Steady round at 4× the rate (nothing waits): `Xmax` jumps, then
/// `Xmax` and `T` are back in the healthy band from the 10th Steady round
/// after.
#[test]
fn a_throughput_spike_expires_from_xmax() {
    let d = FAST;
    let ctx = "one round at 4× the rate";
    let mut r = Run::new(ctx);
    r.until_steady_rounds(12, d);
    // Start at a round boundary inside Steady.
    loop {
        if r.step(d) && r.c.mode() == IoMode::Steady {
            break;
        }
    }
    let before = r.c.stats().xmax_per_s;
    let spike = Dev {
        every_ns: d.every_ns / 4,
        ..d
    };
    while !r.step(spike) {}
    let fault = r.after.len() - 1;
    let after = r.after[fault].2;
    assert!(
        after >= 2.0 * before,
        "{ctx}: fixture: Xmax went from {before:.0} to {after:.0} only"
    );
    r.until_steady_rounds(r.steady_rounds() + 45, d);
    back_in_band(&r, fault, d, true);
}

// ---------------------------------------------------------------------------
// The tables read the live g

const N: usize = 4_000;

/// Table reads by size in pages, over `gets` random gets with the live `g`
/// forced to `g`.
fn read_sizes(g: u8) -> BTreeMap<u64, u64> {
    let fs = sim_with(SimDevice::mac());
    let cfs = CountingFs::logging(Arc::new(fs));
    let mut o = small_opts(Background::Manual);
    o.inline_value_max = 16;
    o.read_gap_pages = 1;
    let db = Db::open(cfs.arc(), Path::new(DIR), o).unwrap();
    db.force_io_gap(Some(g));
    for i in 0..N {
        put_manual(&db, &a_key(i), &bytes_val(i, 0));
    }
    db.flush().unwrap();
    drain(&db);
    cfs.counts.take_log();
    let mut rng = SimRng::new(0x6A9);
    for _ in 0..3_000 {
        let i = pick(&mut rng, N);
        assert_eq!(
            db.get(&a_key(i)).unwrap(),
            Some(bytes_val(i, 0)),
            "g {g}: get {i}"
        );
    }
    let mut h = BTreeMap::new();
    for (name, _, len) in cfs.counts.take_log() {
        if is_table(Path::new(&name)) {
            *h.entry(len.div_ceil(4096)).or_insert(0) += 1;
        }
    }
    db.close().unwrap();
    h
}

/// 5: a forced live `g` reaches the tables. With `R` = 2 (the option's
/// `g` = 1), groups of small values have runs of 1 or 2 pages: at `g` = 63
/// a key page that misses is read with its whole group (2 or 3 pages); at
/// `g` = 0 a group is read whole only when its run is 1 page, so no read is
/// 3 pages or more, and fewer reads are whole groups.
#[test]
fn a_forced_live_gap_changes_the_reads_below_the_store() {
    let at0 = read_sizes(0);
    let at63 = read_sizes(63);
    let big = |h: &BTreeMap<u64, u64>| h.range(3..).map(|(_, n)| n).sum::<u64>();
    let all = |h: &BTreeMap<u64, u64>| h.values().sum::<u64>();
    assert!(all(&at0) > 0 && all(&at63) > 0, "fixture: no table read");
    assert!(
        at0 != at63,
        "g 0 and g 63 read the same sizes: the tables do not read the live g: {at0:?}"
    );
    assert_eq!(big(&at0), 0, "g 0: reads of 3 pages or more: {at0:?}");
    assert!(
        big(&at63) * 10 >= all(&at63),
        "g 63: only {} of {} reads are whole groups of 3 pages or more: {at63:?} (g 0: {at0:?})",
        big(&at63),
        all(&at63)
    );
    assert!(
        all(&at63) < all(&at0),
        "g 63 should need fewer reads than g 0: {} against {}",
        all(&at63),
        all(&at0)
    );
}
