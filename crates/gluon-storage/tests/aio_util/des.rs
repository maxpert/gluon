//! Slice 046 (§5, §8.1 to §8.3): a discrete-event simulation of the I/O
//! gate in front of a simulated device. One thread, virtual time, no
//! clock and no randomness but seeded `SimRng`s: the same inputs give the
//! same events, bit for bit.
//!
//! # The device ([`Curve`])
//!
//! A [`SimDevice`] read as §5 states it: an op of `p` pages is served for
//! `a + b·p` ns (times a jitter factor in `[1 − j, 1 + j]`, drawn from the
//! device's seed) on the first of K channels to come free, and the device
//! starts at most `iops_cap` ops per second: each op's service starts no
//! earlier than `1e9 / iops_cap` ns after the previous op's start. Pacing
//! the **starts** (not the completions) keeps a long op from blocking the
//! completions of short ops issued after it. With the Mac fit this gives
//! the evidence table: 9.59 µs at depth 1 (104K/s), 235K/s at 17 µs at
//! depth 4, 34 µs at depth 8, and a knee of 3.
//!
//! [`Curve::degrade_over`] (the QD128-style curve, §8.1): an op issued with
//! more than that many ops in flight takes `1 / 0.95` times the start
//! interval, so throughput falls 5% past that depth.
//!
//! # The gate
//!
//! The simulation keeps two FIFO queues of waiting clients, one per class,
//! and the in-flight counts; the [`Policy`] (the controller under test)
//! decides:
//!
//! - a client that wants to issue is admitted at once if
//!   [`Policy::admits`] says so for its class and the current
//!   [`Occupancy`], else it joins its class's queue;
//! - after every completion and every change of the stall flag, the
//!   simulation asks [`Policy::wake`] which class's first waiter takes a
//!   permit, again and again until it says `None`. A woken waiter holds
//!   its permit from that moment (it counts as in flight) and issues after
//!   the hand-off delay ([`Des::handoff_ns`], 0 by default);
//! - every completion is fed to [`Policy::on_complete`] as a [`Sample`]:
//!   `n_i` and `n_d` count every op holding a permit, itself included.
//!
//! Clients are closed-loop: a client issues its next op as soon as its
//! last one completes (after the waiters the completion woke, so it does
//! not barge). A client's ops cycle through its list of page counts.

#![allow(dead_code)]

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

use gluon_storage::fs::SimDevice;
use gluon_storage::fs::SimRng;
use gluon_storage::fs::control::{
    ControlConfig, Controller, IoClass, IoKind, IoMode, IoRound, IoStats, Occupancy, Sample,
};

// ---------------------------------------------------------------------------
// Policies

/// What the simulation asks of the gate's decision maker: the library's
/// [`Controller`], or [`Ungated`] for the static sweep.
pub trait Policy {
    fn admits(&self, class: IoClass, o: &Occupancy) -> bool;
    fn wake(&self, o: &Occupancy) -> Option<IoClass>;
    fn on_complete(&mut self, s: &Sample);
    fn rounds(&self) -> u64;
    fn trace(&self) -> Vec<IoRound>;
    fn mode(&self) -> IoMode;
    fn target(&self) -> u32;
    fn bg_cap(&self) -> u32;
    fn gap(&self) -> u8;
    fn compaction_read_pages(&self) -> u32;
    fn stats(&self) -> IoStats;
}

impl Policy for Controller {
    fn admits(&self, class: IoClass, o: &Occupancy) -> bool {
        Controller::admits(self, class, o)
    }
    fn wake(&self, o: &Occupancy) -> Option<IoClass> {
        Controller::wake(self, o)
    }
    fn on_complete(&mut self, s: &Sample) {
        Controller::on_complete(self, s)
    }
    fn rounds(&self) -> u64 {
        Controller::rounds(self)
    }
    fn trace(&self) -> Vec<IoRound> {
        Controller::trace(self)
    }
    fn mode(&self) -> IoMode {
        Controller::mode(self)
    }
    fn target(&self) -> u32 {
        Controller::target(self)
    }
    fn bg_cap(&self) -> u32 {
        Controller::bg_cap(self)
    }
    fn gap(&self) -> u8 {
        Controller::gap(self)
    }
    fn compaction_read_pages(&self) -> u32 {
        Controller::compaction_read_pages(self)
    }
    fn stats(&self) -> IoStats {
        Controller::stats(self)
    }
}

/// No gate: everything is admitted at once. For the static sweep that
/// finds a curve's knee.
#[derive(Debug, Default)]
pub struct Ungated;

impl Policy for Ungated {
    fn admits(&self, _: IoClass, _: &Occupancy) -> bool {
        true
    }
    fn wake(&self, _: &Occupancy) -> Option<IoClass> {
        None
    }
    fn on_complete(&mut self, _: &Sample) {}
    fn rounds(&self) -> u64 {
        0
    }
    fn trace(&self) -> Vec<IoRound> {
        Vec::new()
    }
    fn mode(&self) -> IoMode {
        IoMode::Static
    }
    fn target(&self) -> u32 {
        u32::MAX
    }
    fn bg_cap(&self) -> u32 {
        u32::MAX
    }
    fn gap(&self) -> u8 {
        0
    }
    fn compaction_read_pages(&self) -> u32 {
        64
    }
    fn stats(&self) -> IoStats {
        IoStats::default()
    }
}

/// An adaptive controller with the default prior.
pub fn adaptive() -> Controller {
    Controller::new(ControlConfig {
        adaptive: true,
        gap_prior: 1,
    })
}

/// An adaptive controller with prior `g`.
pub fn adaptive_with_prior(g: u8) -> Controller {
    Controller::new(ControlConfig {
        adaptive: true,
        gap_prior: g,
    })
}

/// A static controller (`adaptive_io = false`).
pub fn static_mode() -> Controller {
    Controller::new(ControlConfig {
        adaptive: false,
        gap_prior: 1,
    })
}

// ---------------------------------------------------------------------------
// Curves

/// A device curve: a [`SimDevice`] and an optional depth past which it
/// slows down by 5%.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Curve {
    pub dev: SimDevice,
    /// 0: none. Else an op issued with more than this many ops in flight
    /// takes 1/0.95 of the start interval.
    pub degrade_over: u32,
}

impl Curve {
    pub fn of(dev: SimDevice) -> Curve {
        Curve {
            dev,
            degrade_over: 0,
        }
    }

    /// The Mac fit (knee 3).
    pub fn mac() -> Curve {
        Curve::of(SimDevice::mac())
    }

    /// K = 8, no cap (knee 8).
    pub fn k8() -> Curve {
        Curve::of(SimDevice {
            iops_cap: 0,
            ..SimDevice::mac()
        })
    }

    /// K = 32, no cap (knee about 32).
    pub fn k32() -> Curve {
        Curve::of(SimDevice {
            channels: 32,
            iops_cap: 0,
            ..SimDevice::mac()
        })
    }

    /// a = 80 µs, K = 128, cap 1.2M/s (knee about 96).
    pub fn k96() -> Curve {
        Curve::of(SimDevice {
            channels: 128,
            base_ns: 80_000,
            ns_per_page: 290,
            iops_cap: 1_200_000,
            jitter_pct: 0,
            seed: 0,
        })
    }

    /// QD128-style: a = 100 µs, K = 256, cap 300K/s (saturates at about
    /// 30 in flight), and 5% slower past 60 in flight (twice that).
    pub fn qd128() -> Curve {
        Curve {
            dev: SimDevice {
                channels: 256,
                base_ns: 100_000,
                ns_per_page: 290,
                iops_cap: 300_000,
                jitter_pct: 0,
                seed: 0,
            },
            degrade_over: 60,
        }
    }

    /// For calibration: K = 8, no cap, `b` = 1 µs per page and `a` given.
    pub fn ab(a_ns: u64, b_ns: u64) -> Curve {
        Curve::of(SimDevice {
            channels: 8,
            base_ns: a_ns,
            ns_per_page: b_ns,
            iops_cap: 0,
            jitter_pct: 0,
            seed: 0,
        })
    }

    pub fn with_jitter(mut self, pct: u32, seed: u64) -> Curve {
        self.dev.jitter_pct = pct;
        self.dev.seed = seed;
        self
    }
}

struct Device {
    curve: Curve,
    free_at: Vec<u64>,
    last_start: Option<u64>,
    rng: SimRng,
}

impl Device {
    fn new(curve: Curve) -> Device {
        Device {
            curve,
            free_at: vec![0; curve.dev.channels.max(1) as usize],
            last_start: None,
            rng: SimRng::new(curve.dev.seed ^ 0xD15C_0DE5),
        }
    }

    /// Changes the curve from now on; ops in service keep their times.
    fn set_curve(&mut self, curve: Curve) {
        let k = curve.dev.channels.max(1) as usize;
        if k > self.free_at.len() {
            self.free_at.resize(k, 0);
        } else {
            // The surviving channels take the latest free times, so no op
            // in service is lost.
            self.free_at.sort_unstable();
            let drop = self.free_at.len() - k;
            self.free_at.drain(..drop);
        }
        self.curve = curve;
    }

    /// Submits an op of `pages` at `now` with `in_flight` ops holding
    /// permits (itself included); returns its completion time.
    fn submit(&mut self, now: u64, pages: u32, in_flight: u32) -> u64 {
        let d = self.curve.dev;
        let (ch, free) = self
            .free_at
            .iter()
            .copied()
            .enumerate()
            .min_by_key(|&(i, t)| (t, i))
            .expect("a channel");
        let mut start = now.max(free);
        if let Some(mut iv) = 1_000_000_000u64.checked_div(d.iops_cap) {
            if self.curve.degrade_over > 0 && in_flight > self.curve.degrade_over {
                iv = iv * 100 / 95;
            }
            if let Some(last) = self.last_start {
                start = start.max(last + iv);
            }
            self.last_start = Some(start);
        }
        let mut svc = d.base_ns + d.ns_per_page * u64::from(pages);
        if d.jitter_pct > 0 {
            let j = u64::from(d.jitter_pct.min(99));
            let f = 100 - j + self.rng.below(2 * j + 1);
            svc = svc * f / 100;
        }
        let done = start + svc.max(1);
        self.free_at[ch] = done;
        done
    }
}

// ---------------------------------------------------------------------------
// Clients

/// One closed-loop client.
#[derive(Debug, Clone)]
pub struct ClientSpec {
    pub class: IoClass,
    pub kind: IoKind,
    /// Page counts its ops cycle through.
    pub pages: Vec<u32>,
}

impl ClientSpec {
    pub fn fg(pages: u32) -> ClientSpec {
        ClientSpec {
            class: IoClass::Foreground,
            kind: IoKind::Read,
            pages: vec![pages],
        }
    }
    pub fn bg(pages: u32) -> ClientSpec {
        ClientSpec {
            class: IoClass::Background,
            kind: IoKind::Read,
            pages: vec![pages],
        }
    }
    pub fn fg_mix(pages: &[u32]) -> ClientSpec {
        ClientSpec {
            class: IoClass::Foreground,
            kind: IoKind::Read,
            pages: pages.to_vec(),
        }
    }
}

/// `n` foreground clients of 1-page reads.
pub fn fg_clients(n: usize) -> Vec<ClientSpec> {
    (0..n).map(|_| ClientSpec::fg(1)).collect()
}

#[derive(Debug, Clone, Copy, Default)]
struct Op {
    pages: u32,
    /// When the client asked for a permit.
    asked_ns: u64,
    /// When it issued to the device.
    issue_ns: u64,
    in_flight_issue: u32,
    waited: bool,
    /// When the release that woke it ran.
    woken_ns: u64,
}

#[derive(Debug)]
struct Client {
    spec: ClientSpec,
    next: usize,
    op: Op,
    stopped: bool,
}

// ---------------------------------------------------------------------------
// Measurements

/// What a window of the run measured (since [`Des::reset_window`]).
#[derive(Debug, Clone, Default)]
pub struct Window {
    pub start_ns: u64,
    pub end_ns: u64,
    pub completions: u64,
    pub fg_completions: u64,
    pub bg_completions: u64,
    /// Completions per client.
    pub per_client: Vec<u64>,
    /// Device latency (issue to done) of every foreground op, ns.
    pub fg_latencies: Vec<u64>,
    /// Device latency of every op, summed, ns.
    pub latency_sum_ns: u128,
    /// Client-observed latency (asked to done) of foreground ops, summed.
    pub fg_observed_sum_ns: u128,
}

impl Window {
    pub fn span_ns(&self) -> u64 {
        self.end_ns.saturating_sub(self.start_ns).max(1)
    }
    /// All completions per second.
    pub fn throughput(&self) -> f64 {
        self.completions as f64 * 1e9 / self.span_ns() as f64
    }
    pub fn fg_throughput(&self) -> f64 {
        self.fg_completions as f64 * 1e9 / self.span_ns() as f64
    }
    pub fn bg_throughput(&self) -> f64 {
        self.bg_completions as f64 * 1e9 / self.span_ns() as f64
    }
    pub fn clients_throughput(&self, clients: impl IntoIterator<Item = usize>) -> f64 {
        let n: u64 = clients.into_iter().map(|c| self.per_client[c]).sum();
        n as f64 * 1e9 / self.span_ns() as f64
    }
    /// Mean device latency of all ops, ns.
    pub fn mean_latency(&self) -> f64 {
        self.latency_sum_ns as f64 / self.completions.max(1) as f64
    }
    /// The p99 of foreground device latency, ns (nearest rank).
    pub fn fg_p99(&self) -> u64 {
        percentile(&self.fg_latencies, 99)
    }
}

/// Nearest-rank percentile.
pub fn percentile(xs: &[u64], pct: u64) -> u64 {
    if xs.is_empty() {
        return 0;
    }
    let mut v = xs.to_vec();
    v.sort_unstable();
    let rank = (pct as usize * v.len()).div_ceil(100).max(1);
    v[rank - 1]
}

/// One round the policy ended, as the simulation saw it.
#[derive(Debug, Clone)]
pub struct RoundRec {
    pub round: IoRound,
    /// The policy's stats right after the round ended.
    pub stats: IoStats,
    /// Completions since the start of the run, at its end.
    pub completions: u64,
    /// The simulation's time at its end, ns.
    pub end_ns: u64,
    /// Device latency of its ops, summed, ns.
    pub latency_sum_ns: u128,
    /// Foreground and background completions in the round.
    pub fg: u64,
    pub bg: u64,
    /// Ops that started waiting in the round, by the mode at that moment.
    pub waits_steady: u64,
    pub waits_other: u64,
}

// ---------------------------------------------------------------------------
// The simulation

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Ev {
    /// The client's op completes.
    Complete,
    /// A woken client issues (its hand-off is over).
    Issue,
}

pub struct Des<P: Policy> {
    pub policy: P,
    device: Device,
    clients: Vec<Client>,
    now: u64,
    seq: u64,
    events: BinaryHeap<Reverse<(u64, u64, Ev, usize)>>,
    queues: [VecDeque<usize>; 2],
    in_flight: [u32; 2],
    stalled: bool,
    /// Hand-off delay of a woken waiter, ns.
    pub handoff_ns: u64,
    completions: u64,
    window: Window,
    rounds: Vec<RoundRec>,
    round_fg: u64,
    round_bg: u64,
    round_lat: u128,
    round_waits_steady: u64,
    round_waits_other: u64,
    /// Events at which background had demand and nothing in flight.
    pub bg_starved_events: u64,
    /// Ops that waited while the policy was in Steady, since the start.
    pub waits_steady: u64,
    /// Digest of every completion (time, client), for determinism checks.
    pub digest: u64,
}

fn idx(c: IoClass) -> usize {
    match c {
        IoClass::Foreground => 0,
        IoClass::Background => 1,
    }
}

impl<P: Policy> Des<P> {
    /// A simulation at time 0; every client asks for its first op at once,
    /// in order.
    pub fn new(curve: Curve, policy: P, clients: Vec<ClientSpec>) -> Des<P> {
        let n = clients.len();
        let mut d = Des {
            policy,
            device: Device::new(curve),
            clients: clients
                .into_iter()
                .map(|spec| Client {
                    spec,
                    next: 0,
                    op: Op::default(),
                    stopped: false,
                })
                .collect(),
            now: 0,
            seq: 0,
            events: BinaryHeap::new(),
            queues: [VecDeque::new(), VecDeque::new()],
            in_flight: [0, 0],
            stalled: false,
            handoff_ns: 0,
            completions: 0,
            window: Window {
                per_client: vec![0; n],
                ..Window::default()
            },
            rounds: Vec::new(),
            round_fg: 0,
            round_bg: 0,
            round_lat: 0,
            round_waits_steady: 0,
            round_waits_other: 0,
            bg_starved_events: 0,
            waits_steady: 0,
            digest: 0xCBF2_9CE4_8422_2325,
        };
        for c in 0..n {
            d.ask(c);
        }
        d
    }

    pub fn now(&self) -> u64 {
        self.now
    }

    pub fn completions(&self) -> u64 {
        self.completions
    }

    /// Every round the policy ended so far.
    pub fn rounds(&self) -> &[RoundRec] {
        &self.rounds
    }

    pub fn last_round(&self) -> Option<&RoundRec> {
        self.rounds.last()
    }

    pub fn occupancy(&self) -> Occupancy {
        Occupancy {
            fg_in_flight: self.in_flight[0],
            bg_in_flight: self.in_flight[1],
            fg_waiting: self.queues[0].len() as u32,
            bg_waiting: self.queues[1].len() as u32,
            stalled: self.stalled,
        }
    }

    /// Changes the device curve from now on.
    pub fn set_curve(&mut self, curve: Curve) {
        self.device.set_curve(curve);
    }

    /// Raises or lowers the stall flag.
    pub fn set_stalled(&mut self, on: bool) {
        self.stalled = on;
        self.wake_all();
    }

    /// Starts a new measurement window now.
    pub fn reset_window(&mut self) {
        self.window = Window {
            start_ns: self.now,
            end_ns: self.now,
            per_client: vec![0; self.clients.len()],
            ..Window::default()
        };
    }

    pub fn window(&self) -> &Window {
        &self.window
    }

    fn push(&mut self, t: u64, ev: Ev, c: usize) {
        self.seq += 1;
        self.events.push(Reverse((t, self.seq, ev, c)));
    }

    fn total_in_flight(&self) -> u32 {
        self.in_flight[0] + self.in_flight[1]
    }

    /// Client `c` asks for a permit for its next op, now.
    fn ask(&mut self, c: usize) {
        if self.clients[c].stopped {
            return;
        }
        let cl = &mut self.clients[c];
        let pages = cl.spec.pages[cl.next % cl.spec.pages.len()];
        cl.next += 1;
        cl.op = Op {
            pages,
            asked_ns: self.now,
            ..Op::default()
        };
        let class = cl.spec.class;
        let o = self.occupancy();
        if self.policy.admits(class, &o) {
            self.in_flight[idx(class)] += 1;
            self.issue(c);
        } else {
            self.clients[c].op.waited = true;
            self.queues[idx(class)].push_back(c);
            if self.policy.mode() == IoMode::Steady {
                self.waits_steady += 1;
                self.round_waits_steady += 1;
            } else {
                self.round_waits_other += 1;
            }
        }
    }

    /// Client `c`, holding a permit, issues to the device now.
    fn issue(&mut self, c: usize) {
        let n = self.total_in_flight();
        let pages = self.clients[c].op.pages;
        let done = self.device.submit(self.now, pages, n);
        let op = &mut self.clients[c].op;
        op.issue_ns = self.now;
        op.in_flight_issue = n;
        self.push(done, Ev::Complete, c);
    }

    /// Admits waiters while the policy wakes one.
    fn wake_all(&mut self) {
        while let Some(class) = self.policy.wake(&self.occupancy()) {
            let c = self.queues[idx(class)]
                .pop_front()
                .unwrap_or_else(|| panic!("wake returned {class:?}, which has no waiter"));
            self.in_flight[idx(class)] += 1;
            self.clients[c].op.woken_ns = self.now;
            if self.handoff_ns == 0 {
                self.issue(c);
            } else {
                let t = self.now + self.handoff_ns;
                self.push(t, Ev::Issue, c);
            }
        }
    }

    fn complete(&mut self, c: usize) {
        let class = self.clients[c].spec.class;
        let kind = self.clients[c].spec.kind;
        let op = self.clients[c].op;
        let n_done = self.total_in_flight();
        let s = Sample {
            class,
            kind,
            pages: op.pages,
            latency_ns: self.now - op.issue_ns,
            done_ns: self.now,
            in_flight_issue: op.in_flight_issue,
            in_flight_done: n_done,
            waited: op.waited,
            handoff_ns: if op.waited {
                op.issue_ns - op.woken_ns
            } else {
                0
            },
        };
        self.in_flight[idx(class)] -= 1;
        self.completions += 1;
        self.digest = (self.digest ^ self.now ^ ((c as u64) << 48)).wrapping_mul(0x100_0000_01B3);
        let w = &mut self.window;
        w.completions += 1;
        w.end_ns = self.now;
        w.per_client[c] += 1;
        w.latency_sum_ns += u128::from(s.latency_ns);
        self.round_lat += u128::from(s.latency_ns);
        match class {
            IoClass::Foreground => {
                w.fg_completions += 1;
                w.fg_latencies.push(s.latency_ns);
                w.fg_observed_sum_ns += u128::from(self.now - op.asked_ns);
                self.round_fg += 1;
            }
            IoClass::Background => {
                w.bg_completions += 1;
                self.round_bg += 1;
            }
        }
        let before = self.policy.rounds();
        self.policy.on_complete(&s);
        let after = self.policy.rounds();
        if after != before {
            assert_eq!(after, before + 1, "one completion ended two rounds");
            let round = *self
                .policy
                .trace()
                .last()
                .expect("a round ended but the trace is empty");
            self.rounds.push(RoundRec {
                round,
                stats: self.policy.stats(),
                completions: self.completions,
                end_ns: self.now,
                latency_sum_ns: self.round_lat,
                fg: self.round_fg,
                bg: self.round_bg,
                waits_steady: self.round_waits_steady,
                waits_other: self.round_waits_other,
            });
            self.round_fg = 0;
            self.round_bg = 0;
            self.round_lat = 0;
            self.round_waits_steady = 0;
            self.round_waits_other = 0;
        }
        self.wake_all();
        self.ask(c);
    }

    /// Processes one event. False if none is left.
    pub fn step(&mut self) -> bool {
        let Some(Reverse((t, _, ev, c))) = self.events.pop() else {
            return false;
        };
        debug_assert!(t >= self.now);
        self.now = t;
        match ev {
            Ev::Complete => self.complete(c),
            Ev::Issue => self.issue(c),
        }
        // Background with demand must always have an op in flight (§8.2).
        let bg_demand = self
            .clients
            .iter()
            .any(|cl| cl.spec.class == IoClass::Background && !cl.stopped);
        if bg_demand && self.in_flight[1] == 0 && !self.queues[1].is_empty() {
            self.bg_starved_events += 1;
        }
        true
    }

    /// Runs until `n` more ops complete.
    pub fn run_completions(&mut self, n: u64) {
        let end = self.completions + n;
        while self.completions < end {
            assert!(self.step(), "the simulation ran out of events");
        }
    }

    /// Runs until the policy ends `n` more rounds.
    pub fn run_rounds(&mut self, n: u64) {
        let end = self.rounds.len() as u64 + n;
        while (self.rounds.len() as u64) < end {
            assert!(self.step(), "the simulation ran out of events");
        }
    }
}

// ---------------------------------------------------------------------------
// The static sweep (§8.1: "the knee is found by a static sweep in the same
// loop")

/// One depth of a sweep.
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub depth: u32,
    pub throughput: f64,
    pub mean_latency: f64,
}

/// Closed-loop 1-page reads at each depth `1..=max_depth`, ungated.
pub fn sweep(curve: Curve, max_depth: u32) -> Vec<Point> {
    (1..=max_depth)
        .map(|d| {
            let mut des = Des::new(curve, Ungated, fg_clients(d as usize));
            des.run_completions(1024 + 8 * u64::from(d));
            des.reset_window();
            des.run_completions(8192.max(64 * u64::from(d)));
            let w = des.window();
            Point {
                depth: d,
                throughput: w.throughput(),
                mean_latency: w.mean_latency(),
            }
        })
        .collect()
}

/// A curve's knee: the smallest depth within 5% of the best throughput.
#[derive(Debug, Clone, Copy)]
pub struct Knee {
    pub knee: u32,
    pub best: f64,
    /// Mean device latency at the knee, ns.
    pub latency: f64,
}

pub fn knee_of(points: &[Point]) -> Knee {
    let best = points.iter().map(|p| p.throughput).fold(0.0, f64::max);
    let p = points
        .iter()
        .find(|p| p.throughput >= 0.95 * best)
        .expect("a point within 5% of the best");
    Knee {
        knee: p.depth,
        best,
        latency: p.mean_latency,
    }
}

pub fn knee(curve: Curve, max_depth: u32) -> Knee {
    knee_of(&sweep(curve, max_depth))
}
