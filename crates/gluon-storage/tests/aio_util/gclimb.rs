//! Slice 046 §15: the `g` hill climb, driven two ways.
//!
//! # A discrete-event simulation where `g` matters ([`Sim`])
//!
//! Foreground clients, closed-loop, run point reads in the shape the
//! reader of slice 044a gives them: an op's key page leads a group whose
//! run is `L` pages, `L` drawn uniformly from [`RUNS`] by the client's
//! seeded `SimRng`. With the gap `g` in force when the op starts:
//!
//! - `L ≤ g + 1`: one read of `1 + L` pages (the key page with its whole
//!   group);
//! - else: two reads of 1 page, one after the other (the key page, then
//!   the value's page).
//!
//! [`Work::Flat`] instead reads 1 page per op whatever `g` is: a curve on
//! which `g` changes nothing.
//!
//! The device ([`Bus`]) makes long reads cost more under load: an op takes
//! a channel (`channels` of them) for its setup, `setup_ns`, then moves its
//! pages over one shared bus at `page_ns` per page, first come first
//! served, holding its channel until its last page. At depth 1 the bus is
//! idle and a read of `p` pages takes `setup + p·page` (`a + b·p`); at
//! saturation the bus is the bottleneck, so every page a long read moves
//! costs every other op time. A latency model sees the bus queue as a
//! larger intercept and asks for a larger `g` (which is what the model fit
//! did on the Mac: `g` = 61–63 at 4 and 8 readers, 7% slower); the
//! throughput-best `g` is smaller.
//!
//! A [`Climber`] decides admission and gives `g`: the library's
//! [`Controller`] (fed every I/O's [`Sample`] and every finished op's
//! [`Controller::on_op`]), or [`Fixed`] for the sweep that finds the best
//! `g` by brute force.
//!
//! # A scripted driver ([`scripted`])
//!
//! One op in flight, one 1-page read per op; each op takes `cost(g)` ns
//! of clock for the `g` in force when it starts. So a round's foreground
//! ops per ns is exactly `1 / cost(g)`, and the tests set the margins
//! exactly. One size bucket: no gap fit, so the climb starts from the
//! prior.
//!
//! # Readings (§15 leaves them open)
//!
//! - `Controller::gap()` is the `g` in force now, a probe's included (the
//!   reader must use it, or the probe measures nothing). `IoRound::gap` is
//!   the `g` in force during that round. `IoStats::gap` is the `g` the
//!   climb holds (a probe round reports the held `g`), and
//!   `IoStats::gap_changes` counts moves of the held `g`, not probes.
//! - Ruling (§15 follow-up): `g/2` rounds down (63 probes 31); the up
//!   probe is `max(1, 2g)` clamped to 63, so from `g` = 0 the climb
//!   probes 0, 0 and 1 and can leave 0.
//! - Ruling: the latency model sets `g` only in the first 8 Steady rounds;
//!   after that only the climb moves it.
//! - Probe rounds are Steady rounds; whether ProbeMin rounds count in the
//!   8-round cycle is open, so the pattern checks allow one or two probes
//!   of each kind per 8 Steady rounds.

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use gluon_storage::fs::SimRng;
use gluon_storage::fs::control::{
    ControlConfig, Controller, IoClass, IoKind, IoMode, IoRound, IoStats, Occupancy, Sample,
};

// ---------------------------------------------------------------------------
// Climbers

/// The decision maker under test.
pub trait Climber {
    fn admits(&self, o: &Occupancy) -> bool;
    /// Whether the first foreground waiter may go now.
    fn wake(&self, o: &Occupancy) -> bool;
    fn on_complete(&mut self, s: &Sample);
    fn on_op(&mut self);
    fn gap(&self) -> u8;
    fn rounds(&self) -> u64;
    fn mode(&self) -> IoMode;
    fn trace(&self) -> Vec<IoRound>;
    fn stats(&self) -> Option<IoStats>;
}

impl Climber for Controller {
    fn admits(&self, o: &Occupancy) -> bool {
        Controller::admits(self, IoClass::Foreground, o)
    }
    fn wake(&self, o: &Occupancy) -> bool {
        Controller::wake(self, o) == Some(IoClass::Foreground)
    }
    fn on_complete(&mut self, s: &Sample) {
        Controller::on_complete(self, s)
    }
    fn on_op(&mut self) {
        Controller::on_op(self, IoClass::Foreground)
    }
    fn gap(&self) -> u8 {
        Controller::gap(self)
    }
    fn rounds(&self) -> u64 {
        Controller::rounds(self)
    }
    fn mode(&self) -> IoMode {
        Controller::mode(self)
    }
    fn trace(&self) -> Vec<IoRound> {
        Controller::trace(self)
    }
    fn stats(&self) -> Option<IoStats> {
        Some(Controller::stats(self))
    }
}

/// A fixed `g`, no gate: for the sweep.
#[derive(Debug, Clone, Copy)]
pub struct Fixed(pub u8);

impl Climber for Fixed {
    fn admits(&self, _: &Occupancy) -> bool {
        true
    }
    fn wake(&self, _: &Occupancy) -> bool {
        false
    }
    fn on_complete(&mut self, _: &Sample) {}
    fn on_op(&mut self) {}
    fn gap(&self) -> u8 {
        self.0
    }
    fn rounds(&self) -> u64 {
        0
    }
    fn mode(&self) -> IoMode {
        IoMode::Static
    }
    fn trace(&self) -> Vec<IoRound> {
        Vec::new()
    }
    fn stats(&self) -> Option<IoStats> {
        None
    }
}

pub fn climber(prior: u8) -> Controller {
    Controller::new(ControlConfig {
        adaptive: true,
        gap_prior: prior,
    })
}

// ---------------------------------------------------------------------------
// The device and the work

/// Channels for setup, one shared bus for pages (module doc).
#[derive(Debug, Clone, Copy)]
pub struct Bus {
    pub channels: u32,
    pub setup_ns: u64,
    pub page_ns: u64,
    /// Setup times a factor in `[1 − j, 1 + j]` percent.
    pub jitter_pct: u32,
    pub seed: u64,
}

impl Bus {
    /// The Mac fit at depth 1: `a` = 9.3 µs, `b` = 290 ns per page, 8
    /// channels.
    pub fn mac() -> Bus {
        Bus {
            channels: 8,
            setup_ns: 9_300,
            page_ns: 290,
            jitter_pct: 5,
            seed: 46,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum Work {
    /// 1 page per op, whatever `g` is.
    Flat,
    /// Groups with runs drawn from [`RUNS`] (module doc).
    Groups,
}

/// The run lengths of [`Work::Groups`]. Spread on a log scale so that
/// every step of the climb's ×2 / ÷2 grid, from a prior of 1 (thresholds
/// `L ≤ g + 1` = 2, 3, 5, 9, 17, 33, 64) or of 63 (64, 32, 16, 8, 4, 2),
/// changes how a twelfth of the ops are read: each step is a measurable
/// win or loss, not a plateau the 2% margin hides.
pub const RUNS: [u32; 12] = [1, 2, 3, 4, 5, 8, 9, 16, 17, 32, 33, 60];

struct Client {
    rng: SimRng,
    reads: VecDeque<u32>,
    op_start: u64,
    io_start: u64,
    in_flight_issue: u32,
    waited: bool,
}

/// The simulation (module doc).
pub struct Sim<C: Climber> {
    pub c: C,
    bus: Bus,
    work: Work,
    now: u64,
    chan_free: Vec<u64>,
    bus_free: u64,
    dev_rng: SimRng,
    clients: Vec<Client>,
    heap: BinaryHeap<Reverse<(u64, u64, usize)>>,
    seq: u64,
    waiting: VecDeque<usize>,
    in_flight: u32,
    pub ops: u64,
    pub ios: u64,
    pub op_latency_sum: u128,
    /// `IoStats::gap` after each round, from the first round on.
    pub held: Vec<u8>,
    /// The rounds' trace entries, all of them, in order.
    pub rounds_seen: Vec<IoRound>,
}

impl<C: Climber> Sim<C> {
    pub fn new(c: C, bus: Bus, work: Work, clients: usize) -> Sim<C> {
        let mut s = Sim {
            c,
            bus,
            work,
            now: 0,
            chan_free: vec![0; bus.channels as usize],
            bus_free: 0,
            dev_rng: SimRng::new(bus.seed ^ 0xB05),
            clients: (0..clients)
                .map(|i| Client {
                    rng: SimRng::new(bus.seed.wrapping_mul(31) ^ ((i as u64 + 1) * 0x9E37)),
                    reads: VecDeque::new(),
                    op_start: 0,
                    io_start: 0,
                    in_flight_issue: 0,
                    waited: false,
                })
                .collect(),
            heap: BinaryHeap::new(),
            seq: 0,
            waiting: VecDeque::new(),
            in_flight: 0,
            ops: 0,
            ios: 0,
            op_latency_sum: 0,
            held: Vec::new(),
            rounds_seen: Vec::new(),
        };
        for i in 0..clients {
            s.begin_op(i);
            s.issue(i);
        }
        s
    }

    fn occupancy(&self) -> Occupancy {
        Occupancy {
            fg_in_flight: self.in_flight,
            bg_in_flight: 0,
            fg_waiting: self.waiting.len() as u32,
            bg_waiting: 0,
            stalled: false,
        }
    }

    fn begin_op(&mut self, i: usize) {
        let g = u32::from(self.c.gap());
        let cl = &mut self.clients[i];
        cl.op_start = self.now;
        cl.reads.clear();
        match self.work {
            Work::Flat => cl.reads.push_back(1),
            Work::Groups => {
                let l = RUNS[cl.rng.below(RUNS.len() as u64) as usize];
                if l <= g + 1 {
                    cl.reads.push_back(1 + l);
                } else {
                    cl.reads.push_back(1);
                    cl.reads.push_back(1);
                }
            }
        }
    }

    fn issue(&mut self, i: usize) {
        if self.c.admits(&self.occupancy()) {
            self.start_io(i, false);
        } else {
            self.waiting.push_back(i);
        }
    }

    fn start_io(&mut self, i: usize, waited: bool) {
        self.in_flight += 1;
        let pages = *self.clients[i].reads.front().expect("a read");
        let (ch, free) = self
            .chan_free
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|&(k, t)| (t, k))
            .expect("a channel");
        let start = self.now.max(free);
        let j = self.bus.jitter_pct as u64;
        let setup = if j == 0 {
            self.bus.setup_ns
        } else {
            self.bus.setup_ns * (100 - j + self.dev_rng.below(2 * j + 1)) / 100
        };
        let bus_start = (start + setup).max(self.bus_free);
        let done = bus_start + u64::from(pages) * self.bus.page_ns;
        self.bus_free = done;
        self.chan_free[ch] = done;
        let cl = &mut self.clients[i];
        cl.io_start = self.now;
        cl.in_flight_issue = self.in_flight;
        cl.waited = waited;
        self.seq += 1;
        self.heap.push(Reverse((done, self.seq, i)));
    }

    /// One completion.
    pub fn step(&mut self) {
        let Reverse((t, _, i)) = self.heap.pop().expect("an op in flight");
        self.now = t;
        let rounds = self.c.rounds();
        let cl = &mut self.clients[i];
        let pages = cl.reads.pop_front().expect("a read");
        let s = Sample {
            class: IoClass::Foreground,
            kind: IoKind::Read,
            pages,
            latency_ns: t - cl.io_start,
            done_ns: t,
            in_flight_issue: cl.in_flight_issue,
            in_flight_done: self.in_flight,
            waited: cl.waited,
            handoff_ns: 0,
        };
        let op_done = cl.reads.is_empty();
        let op_lat = t - cl.op_start;
        self.in_flight -= 1;
        self.ios += 1;
        self.c.on_complete(&s);
        if op_done {
            self.ops += 1;
            self.op_latency_sum += u128::from(op_lat);
            self.c.on_op();
        }
        if self.c.rounds() > rounds {
            if let Some(st) = self.c.stats() {
                self.held.push(st.gap);
            }
            if let Some(r) = self.c.trace().last() {
                self.rounds_seen.push(*r);
            }
        }
        while !self.waiting.is_empty() && self.c.wake(&self.occupancy()) {
            let w = self.waiting.pop_front().expect("a waiter");
            self.start_io(w, true);
        }
        if op_done {
            self.begin_op(i);
        }
        self.issue(i);
    }

    pub fn run_ios(&mut self, n: u64) {
        for _ in 0..n {
            self.step();
        }
    }

    pub fn run_rounds(&mut self, n: u64) {
        while self.c.rounds() < n {
            self.step();
        }
    }

    /// Runs `n` more Steady rounds after the first Steady round, at most
    /// `limit` rounds in all.
    pub fn run_steady_rounds(&mut self, n: u64, limit: u64, ctx: &str) {
        while self.steady_rounds() < n {
            assert!(
                self.c.rounds() < limit,
                "{ctx}: only {} Steady rounds in {limit} rounds",
                self.steady_rounds()
            );
            self.step();
        }
    }

    pub fn steady_rounds(&self) -> u64 {
        self.rounds_seen
            .iter()
            .filter(|r| r.mode == IoMode::Steady)
            .count() as u64
    }

    pub fn now(&self) -> u64 {
        self.now
    }
}

/// A fixed `g`'s ops per second and mean op latency (ns).
#[derive(Debug, Clone, Copy)]
pub struct Perf {
    pub g: u8,
    pub ops_per_s: f64,
    pub op_latency_ns: f64,
}

pub fn perf(bus: Bus, work: Work, clients: usize, g: u8) -> Perf {
    let mut s = Sim::new(Fixed(g), bus, work, clients);
    s.run_ios(20_000);
    let (t0, o0, l0) = (s.now(), s.ops, s.op_latency_sum);
    s.run_ios(200_000);
    let ops = s.ops - o0;
    Perf {
        g,
        ops_per_s: ops as f64 * 1e9 / (s.now() - t0) as f64,
        op_latency_ns: (s.op_latency_sum - l0) as f64 / ops as f64,
    }
}

/// The values of `g` the sweep measures: every value the climb can hold
/// from a prior of 1 or 63, or from a fit's `floor(a / b)` near them.
pub const SWEEP: [u8; 18] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 15, 16, 23, 24, 31, 32, 47, 63,
];

pub fn sweep(bus: Bus, work: Work, clients: usize) -> BTreeMap<u8, Perf> {
    SWEEP
        .iter()
        .map(|&g| (g, perf(bus, work, clients, g)))
        .collect()
}

/// The `g` the climb holds at the end: `IoStats::gap`, and the trace's
/// last 64 rounds checked against it (only `g/2`, `g` and `2g`).
pub fn held_at_end(s: &Sim<Controller>, ctx: &str) -> u8 {
    let st = s.c.stats();
    let g = st.gap;
    let probes = probe_set(g);
    let tail: Vec<u8> =
        s.c.trace()
            .iter()
            .filter(|r| r.mode == IoMode::Steady)
            .map(|r| r.gap)
            .collect();
    assert!(
        tail.iter().all(|x| probes.contains(x)),
        "{ctx}: held g {g}, but the last Steady rounds ran at {tail:?} (want only {probes:?})"
    );
    g
}

/// `g/2` (rounded down), `g`, and `max(1, 2g)` clamped to 63.
pub fn probe_set(g: u8) -> [u8; 3] {
    [g / 2, g, (u16::from(g) * 2).clamp(1, 63) as u8]
}

// ---------------------------------------------------------------------------
// The scripted driver

/// Drives a fresh controller (prior `prior`) with one op at a time, each
/// `cost(g)` ns for the `g` in force, until `rounds` rounds have ended.
/// Returns the controller and `IoStats::gap` after each round.
pub fn scripted(prior: u8, rounds: u64, cost: &dyn Fn(u8) -> u64) -> (Controller, Vec<u8>) {
    let mut c = climber(prior);
    let mut now = 0u64;
    let mut held = Vec::new();
    while c.rounds() < rounds {
        let r = c.rounds();
        let ns = cost(c.gap());
        now += ns;
        c.on_complete(&Sample {
            class: IoClass::Foreground,
            kind: IoKind::Read,
            pages: 1,
            latency_ns: ns,
            done_ns: now,
            in_flight_issue: 1,
            in_flight_done: 1,
            waited: false,
            handoff_ns: 0,
        });
        c.on_op(IoClass::Foreground);
        if c.rounds() > r {
            held.push(c.stats().gap);
        }
    }
    (c, held)
}

/// How many times the held `g` changed over `held`.
pub fn moves(held: &[u8]) -> usize {
    held.windows(2).filter(|w| w[0] != w[1]).count()
}

// ---------------------------------------------------------------------------
// The flat-curve test (the `GNoMargin` canary's target)

/// Flat curve: 8 clients of 1-page reads, so `g` changes nothing, and a
/// jittered device. Over 256 Steady rounds (32 climb cycles) the held `g`
/// moves at most twice.
///
/// Why 2: no `g` wins on this curve, and a round of 4,096 completions with
/// ±10% jitter measures its rate to about 0.1%, far inside the 2% margin,
/// so a correct climb makes no move; 2 allows one false move and its
/// return (a probe round that overlaps a ProbeBW or ProbeMin round). A
/// climb that moves on any win picks the luckiest of three noisy probes
/// and moves in most cycles. The prior is 16, mid-range, so such a walk
/// is not held at either clamp.
pub fn flat_curve_holds_g() {
    let mut bus = Bus::mac();
    bus.jitter_pct = 10;
    let mut s = Sim::new(climber(16), bus, Work::Flat, 8);
    s.run_steady_rounds(256, 2_000, "flat curve");
    let first = s
        .rounds_seen
        .iter()
        .position(|r| r.mode == IoMode::Steady)
        .expect("a Steady round");
    let held = &s.held[first..];
    let n = moves(held);
    assert!(
        n <= 2,
        "flat curve: the held g moved {n} times in {} rounds after Steady: {held:?}",
        held.len()
    );
}
