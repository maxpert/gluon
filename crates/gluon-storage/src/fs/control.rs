//! Slice 046 (§3): the adaptive I/O controller, a pure state machine.
//!
//! It reads no clock and draws no randomness: the gate (`fs::gate`) feeds
//! it one [`Sample`] per gated op that completes, and asks it whether an op
//! may be admitted ([`Controller::admits`]) and which class a release wakes
//! ([`Controller::wake`]). The discrete-event tests (`tests/aio_util/des.rs`)
//! drive it the same way, single-threaded.
//!
//! RED-COMMIT STUB: the types are the interface the tests pin; every
//! `Controller` method is `todo!()`.

/// Which class a gated op runs in (§4): set per thread with
/// `fs::gate::with_class`; foreground unless a scope says otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IoClass {
    /// `get`, scans, and everything not in a background scope.
    #[default]
    Foreground,
    /// Flush and compaction I/O.
    Background,
}

/// What a gated op does.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IoKind {
    /// A table read (`read_exact_at`, `read_block`).
    #[default]
    Read,
    /// A table write hand-over (`flush`, `sync`, an `append` past 1 MiB).
    Write,
}

/// The controller's phase (§3, §6).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IoMode {
    /// No adaptation: `T` = 32, `B` = `T`, `g` = the option, `P_c` = 64.
    #[default]
    Static,
    /// From a cold start: `T` doubles each round while `Xmax` grows.
    Startup,
    /// Vegas/AIMD on `T`, AIMD on `B`, the gap fit, ProbeBW.
    Steady,
    /// One round with the foreground limit at 1, to refresh `lmin`.
    ProbeMin,
}

/// One completed gated op (§3, "Inputs").
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Sample {
    /// Its class at issue (a promoted background op is still `Background`).
    pub class: IoClass,
    /// Read or write.
    pub kind: IoKind,
    /// `p`: `ceil(len / 4096)`.
    pub pages: u32,
    /// `l`: done minus issue, in clock ns.
    pub latency_ns: u64,
    /// The clock at completion.
    pub done_ns: u64,
    /// `n_i`: gated ops in flight at its issue, itself included.
    pub in_flight_issue: u32,
    /// `n_d`: gated ops in flight at its completion, itself included.
    pub in_flight_done: u32,
    /// Whether it waited for its permit.
    pub waited: bool,
    /// If it waited: from the release that woke it to its issue, in ns.
    pub handoff_ns: u64,
}

/// What the gate holds when it asks [`Controller::admits`] or
/// [`Controller::wake`]. Permits handed to woken waiters that have not
/// issued yet count as in flight.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Occupancy {
    /// Foreground permits held.
    pub fg_in_flight: u32,
    /// Background permits held (promoted ones included).
    pub bg_in_flight: u32,
    /// Foreground ops waiting for a permit.
    pub fg_waiting: u32,
    /// Background ops waiting for a permit.
    pub bg_waiting: u32,
    /// A writer waits on background work: background ranks as foreground
    /// (§3, "Stall promotion").
    pub stalled: bool,
}

/// How a controller starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlConfig {
    /// `Options::adaptive_io`. False: [`IoMode::Static`] for good.
    pub adaptive: bool,
    /// `Options::read_gap_pages`: the prior `g`, and `g` in static mode.
    pub gap_prior: u8,
}

impl Default for ControlConfig {
    fn default() -> Self {
        ControlConfig {
            adaptive: true,
            gap_prior: crate::pipeline::point::DEFAULT_READ_GAP_PAGES,
        }
    }
}

/// Per-class counters of the gate (§6). The controller's own
/// [`Controller::stats`] leaves them zero.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct ClassStats {
    /// Ops completed.
    pub ops: u64,
    /// Bytes they moved.
    pub bytes: u64,
    /// Ops that waited for a permit.
    pub waits: u64,
    /// Total time spent waiting, ns.
    pub wait_ns: u64,
    /// Mean latency (issue to done), ns.
    pub latency_mean_ns: u64,
    /// p99 latency, from a log2 histogram, ns.
    pub latency_p99_ns: u64,
    /// Ops in flight now.
    pub in_flight: u64,
    /// The most ever in flight at once.
    pub in_flight_peak: u64,
    /// Time-averaged ops in flight.
    pub in_flight_avg: f64,
    /// Ops waiting for a permit now (§8.4, quiescence).
    pub waiting: u64,
}

/// `Db::io_stats` (§6).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IoStats {
    /// The controller's phase.
    pub mode: IoMode,
    /// `T`.
    pub target: u32,
    /// `B`.
    pub bg_cap: u32,
    /// `T_bdp`.
    pub t_bdp: f64,
    /// `q`.
    pub queue_allowance: u32,
    /// The live `g`.
    pub gap: u8,
    /// `Options::read_gap_pages`.
    pub gap_prior: u8,
    /// How many times `g` changed.
    pub gap_changes: u64,
    /// The occupancy fit's `a`, ns.
    pub fit_a_ns: f64,
    /// The occupancy fit's `b`, ns per page.
    pub fit_b_ns_per_page: f64,
    /// `P_c`.
    pub compaction_read_pages: u32,
    /// `lmin[k]`, ns (0: no sample).
    pub lmin_ns: [u64; 9],
    /// `Xmax`, 1-page reads per second.
    pub xmax_per_s: f64,
    /// `H`, ns.
    pub handoff_ns: u64,
    /// Rounds completed.
    pub rounds: u64,
    /// Background ops run at foreground rank.
    pub promotions: u64,
    /// Foreground ops.
    pub fg: ClassStats,
    /// Background ops.
    pub bg: ClassStats,
    /// Ungated ops (the WAL and the manifest): counted only.
    pub ungated: ClassStats,
}

/// One round of the trace (§6).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct IoRound {
    /// Its number, from 1.
    pub round: u64,
    /// The clock at its end, ns.
    pub clock_ns: u64,
    /// `T` at its end.
    pub target: u32,
    /// `B` at its end.
    pub bg_cap: u32,
    /// `g` at its end.
    pub gap: u8,
    /// `W`, 1-page reads per second.
    pub work_rate: f64,
    /// `r_fg`.
    pub r_fg: f64,
    /// The mode the round ran in.
    pub mode: IoMode,
}

/// Rounds the trace keeps (§6): the last 64.
pub const CONTROL_TRACE_ROUNDS: usize = 64;

/// The controller's fixed bytes, its trace aside: the struct with its
/// fixed-size estimators (9 `lmin` buckets, 9 fit buckets, and 8-round
/// rings for `Xmax`, `H` and the Vegas reference). A literal reading of §3
/// measured 800 B of struct plus 3 × 8 × 8 = 192 B of rings, 992 B,
/// rounded up to 1 KiB.
pub const CONTROL_FIXED_BYTES: usize = 1024;

/// Ruling 9 (rule 8): the bytes a store charges to the metadata share at
/// open for its controller when `Options::adaptive_io` is on, and not when
/// off: `CONTROL_FIXED_BYTES + CONTROL_TRACE_ROUNDS ×
/// size_of::<IoRound>()` = 1,024 + 64 × 48 = 4,096 B on 64-bit targets.
/// The per-file gate wrappers are not charged.
pub const CONTROL_CHARGE: usize =
    CONTROL_FIXED_BYTES + CONTROL_TRACE_ROUNDS * std::mem::size_of::<IoRound>();

/// The controller (§3). At most 8 KiB, fixed size; constant work per
/// sample, and a fit over at most 9 buckets per round.
#[derive(Debug)]
pub struct Controller {
    _cfg: ControlConfig,
}

impl Controller {
    /// A controller in [`IoMode::Startup`] with `T` = 1 (adaptive), or in
    /// [`IoMode::Static`]; `g` = `cfg.gap_prior`.
    pub fn new(cfg: ControlConfig) -> Controller {
        let _ = cfg;
        todo!("slice 046: Controller::new")
    }

    /// Whether a newcomer of `class` may take a permit now (§3,
    /// "Admission"). False while its class has waiters (no barging).
    pub fn admits(&self, class: IoClass, o: &Occupancy) -> bool {
        let _ = (class, o);
        todo!("slice 046: Controller::admits")
    }

    /// After a release or a change of limits: the class whose first waiter
    /// now takes a permit, foreground first if admissible; `None` if no
    /// waiter is admissible. Called again after each wake-up.
    pub fn wake(&self, o: &Occupancy) -> Option<IoClass> {
        let _ = o;
        todo!("slice 046: Controller::wake")
    }

    /// Feeds one completed op; ends a round after 256 (Startup, ProbeMin)
    /// or 4,096 (Steady) completions.
    pub fn on_complete(&mut self, s: &Sample) {
        let _ = s;
        todo!("slice 046: Controller::on_complete")
    }

    /// One user op of `class` finished (a `get`, one key of a `multi_get`,
    /// a scan step...): the signal of the `g` hill climb (§15), which
    /// measures foreground ops completed per clock ns over a round. Called
    /// after the [`Controller::on_complete`] of the op's last I/O; the
    /// round's clock span comes from the samples' `done_ns`.
    pub fn on_op(&mut self, class: IoClass) {
        let _ = class;
        todo!("slice 046 §15: Controller::on_op")
    }

    /// Overrides `T` and `B` (`Some((t, b))`) until cleared (`None`); the
    /// estimators keep running (§8.4, `force_limits`).
    pub fn force_limits(&mut self, limits: Option<(u32, u32)>) {
        let _ = limits;
        todo!("slice 046: Controller::force_limits")
    }

    /// The phase.
    pub fn mode(&self) -> IoMode {
        todo!("slice 046: Controller::mode")
    }

    /// `T`.
    pub fn target(&self) -> u32 {
        todo!("slice 046: Controller::target")
    }

    /// `B`.
    pub fn bg_cap(&self) -> u32 {
        todo!("slice 046: Controller::bg_cap")
    }

    /// The live `g`.
    pub fn gap(&self) -> u8 {
        todo!("slice 046: Controller::gap")
    }

    /// `P_c`, in pages: within [16, 64].
    pub fn compaction_read_pages(&self) -> u32 {
        todo!("slice 046: Controller::compaction_read_pages")
    }

    /// Rounds completed.
    pub fn rounds(&self) -> u64 {
        todo!("slice 046: Controller::rounds")
    }

    /// The last 64 rounds, oldest first.
    pub fn trace(&self) -> Vec<IoRound> {
        todo!("slice 046: Controller::trace")
    }

    /// The controller's fields of [`IoStats`]; the per-class ones zero.
    pub fn stats(&self) -> IoStats {
        todo!("slice 046: Controller::stats")
    }
}

/// Planted bugs for the canary tests (§8, "Canaries"), compiled only with
/// `RUSTFLAGS='--cfg gluon_canary'`. A planted bug applies to the calling
/// thread only.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug of §8's canary list.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// The gate has no priority: one FIFO queue for both classes.
        GateFifo,
        /// No background floor: a background op waits while a foreground
        /// op waits, even with no background op in flight.
        NoBackgroundFloor,
        /// A gated op that returns `Err` keeps its permit.
        LeakPermitOnErr,
        /// `lmin` is the mean of the latencies, not their minimum.
        LminMean,
        /// The writer's `R` follows the online `g`.
        RFollowsGap,
        /// The `g` hill climb moves on any win: no 2% margin (§15).
        GNoMargin,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
    }

    /// Plants `c` on this thread (`None` clears it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}
