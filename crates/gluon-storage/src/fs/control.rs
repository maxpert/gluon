//! Slice 046 (§3): the adaptive I/O controller, a pure state machine.
//!
//! It reads no clock and draws no randomness: the gate (`fs::gate`) feeds
//! it one [`Sample`] per gated op that completes, and asks it whether an op
//! may be admitted ([`Controller::admits`]) and which class a release wakes
//! ([`Controller::wake`]). The discrete-event tests (`tests/aio_util/des.rs`)
//! drive it the same way, single-threaded.
//!
//! # The algorithm, in brief (spec §3)
//!
//! - **Estimators:** `lmin[k]` per size bucket (a windowed minimum, BBR's
//!   RTprop), `Xmax` (the maximum of the work rate `W` over the last 10
//!   Startup and Steady rounds, every round entering, BBR's BtlBw; §16), `H` (the median hand-off), and the occupancy fit
//!   `occ(p) = a + b·p` for the reader gap `g` and the compaction read size
//!   `P_c`.
//! - **Depth `T`:** `ceil(Xmax × (lmin[0] + H)) + q`, within `[1, 2 ×
//!   ceil(T_bdp)]`, with Vegas's queue allowance `q`; Startup doubles `T`
//!   from 1 until `Xmax` stops growing; ProbeBW runs one Steady round in 8
//!   at 1.25 × `T`; ProbeMin one round at a foreground limit of 1 when
//!   `lmin[0]` is 64 rounds old.
//! - **Background cap `B`:** AIMD on the foreground latency ratio.
//! - **Reader gap `g` (§15):** the fit's `floor(a / b)` sets the held `g`
//!   only in the first 8 Steady rounds. After that a measured hill climb
//!   moves it: in each cycle of 8 Steady rounds, slot 2 runs at `g/2`, slot
//!   4 is the cycle's `g` round and slot 6 runs at `max(1, 2g)` (clamped to
//!   63), each measuring foreground user ops ([`Controller::on_op`]) per
//!   clock ns; after slot 6 the held `g` moves to the best probe if it beats
//!   the `g` round by 2%, never on a cycle with a round of no ops. Slots 0
//!   and 1 are ProbeBW's round and the one after it, so a probe never runs
//!   at ProbeBW's raised `T`; ProbeMin rounds are not Steady and do not
//!   advance the cycle. [`Controller::gap`] is the `g` in force, a probe's
//!   included; [`IoStats::gap`] is the held `g`.
//!
//! Decisions the spec left open are noted where they are made: the
//! no-reference fallback of `B` (1), `ceil`/`floor` ignoring float noise
//! below `1e-6`, writes ignored by the estimators, and the hand-off median
//! taken over each round's last 16 hand-offs.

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

/// What the gate's controller is doing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum IoMode {
    /// It does not adapt: [`Options::adaptive_io`](crate::Options::adaptive_io)
    /// is off, or the file system has no clock. Nothing waits at the gate.
    // `T` = 32, `B` = `T`, `g` = the option, `P_c` = 64.
    #[default]
    Static,
    /// It looks for the device's limit: the target depth doubles while the
    /// read rate grows.
    Startup,
    /// It follows the device in small steps.
    // Vegas/AIMD on `T`, AIMD on `B`, the gap fit, ProbeBW.
    Steady,
    /// One round at a low depth, to measure the device's latency again.
    // The foreground limit is 1, to refresh `lmin`.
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

/// The counters of one class of I/O.
// `Controller::stats` leaves them zero: the gate fills them.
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
    /// Ops waiting for a permit now.
    pub waiting: u64,
    /// The ops whose latency was measured, on which `latency_mean_ns` and
    /// `latency_p99_ns` are based. Every background op is measured; in
    /// [`IoMode::Steady`] with no background op in flight, one foreground
    /// read in 8 is.
    pub samples: u64,
    /// The ops that the samples stand for. For the foreground, over any
    /// run, it equals the reads completed, counting a read once a sample has
    /// carried it.
    pub weight: u64,
}

/// What [`Db::io_stats`](crate::Db::io_stats) returns: the controller's state
/// and the counters of each class.
///
/// "Depth" is the number of I/O operations in flight at once.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct IoStats {
    /// The controller's phase.
    pub mode: IoMode,
    /// The target depth of the device.
    // `T`.
    pub target: u32,
    /// The most background ops in flight.
    // `B`.
    pub bg_cap: u32,
    /// The depth at which the device just reaches its best rate, estimated
    /// from that rate and its lowest latency.
    // `T_bdp`.
    pub t_bdp: f64,
    /// What `target` allows above `t_bdp`.
    // `q`.
    pub queue_allowance: u32,
    /// The reader gap in force, in pages: how many pages a point read moves
    /// without needing them, rather than split the read.
    // The held `g`.
    pub gap: u8,
    /// The gap the store started with,
    /// [`Options::read_gap_pages`](crate::Options::read_gap_pages).
    pub gap_prior: u8,
    /// How many times `gap` changed.
    pub gap_changes: u64,
    /// The measured cost of one read, whatever its length, ns.
    // The occupancy fit's `a`.
    pub fit_a_ns: f64,
    /// The measured cost of each page of a read, ns.
    // The occupancy fit's `b`.
    pub fit_b_ns_per_page: f64,
    /// The pages a compaction reads at once.
    // `P_c`.
    pub compaction_read_pages: u32,
    /// The lowest recent latency of reads of up to 1, 2, 4, ... 128 pages,
    /// and of longer ones, ns (0: not measured).
    // `lmin[k]`.
    pub lmin_ns: [u64; 9],
    /// The best recent rate, in one-page reads per second.
    // `Xmax`.
    pub xmax_per_s: f64,
    /// The time from the end of one op to the start of the op that waited
    /// for it, ns.
    // `H`.
    pub handoff_ns: u64,
    /// Measuring rounds completed.
    pub rounds: u64,
    /// Background ops that ran at foreground rank, because a write was
    /// waiting for them.
    pub promotions: u64,
    /// Foreground operations (such as gets) reported to the controller so
    /// far; it is told in batches, and not in [`IoMode::Static`].
    pub user_ops: u64,
    /// Foreground ops: table reads of gets, scans and iterators.
    pub fg: ClassStats,
    /// Background ops: table reads and writes of flushes and compactions.
    pub bg: ClassStats,
    /// The ops of every other file (the log, the manifest): counted only.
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

/// The bytes a store charges to the metadata share at
/// open for its controller when `Options::adaptive_io` is on, and not when
/// off: `CONTROL_FIXED_BYTES + CONTROL_TRACE_ROUNDS ×
/// size_of::<IoRound>()` = 1,024 + 64 × 48 = 4,096 B on 64-bit targets.
/// The per-file gate wrappers are not charged.
pub const CONTROL_CHARGE: usize =
    CONTROL_FIXED_BYTES + CONTROL_TRACE_ROUNDS * std::mem::size_of::<IoRound>();

// ---------------------------------------------------------------------------
// Constants (§3, "Constants and their sources")

/// `T_MAX`: a safety bound on `T`, not a tuning (ruling 8).
pub(crate) const T_MAX: u32 = 1024;
/// Round length in Startup and ProbeMin: `(3 / 0.25)²` = 144, rounded up.
const SHORT_ROUND: u32 = 256;
/// Round length in Steady: `(3 / 0.05)²` = 3,600, rounded up.
const STEADY_ROUND: u32 = 4096;
/// Size buckets `k = ceil(log2 p)`, `0..=8`.
const BUCKETS: usize = 9;
/// The max, median and reference windows, in rounds.
const WINDOW: usize = 8;
/// `lmin`'s window, in rounds; then one ProbeMin round.
const LMIN_ROUNDS: u64 = 64;
/// ProbeBW: one Steady round in this many runs at `PROBE_GAIN × T`.
const PROBE_EVERY: u64 = 8;
/// ProbeBW gain (BBR; D03 §4.4's ×1.25).
const PROBE_GAIN: f64 = 1.25;
/// The knee tolerance (D03 §0.1): "within 5% of the best".
const KNEE: f64 = 0.95;
/// The queueing threshold (D03 §4.4).
const QUEUE_RATIO: f64 = 1.25;
/// Startup's growth test (BBR's full-pipe test): 25% in 3 rounds.
const GROWTH: f64 = 1.25;
const FULL_ROUNDS: u8 = 3;
/// Samples a bucket needs in a round to enter the gap fit.
const FIT_MIN_SAMPLES: u32 = 64;
/// Hand-off samples kept per round for its median (the round's last ones).
const HANDOFF_SAMPLES: usize = 16;
/// Static mode's `T` and `B` (D03 §0.1 defaults without calibration).
const STATIC_T: u32 = 32;
/// `P_c`'s bounds, in pages: one 64 KiB slab, and the per-input read term
/// of `budget::compaction_reserve` (ruling 6).
const PC_MIN: u32 = 16;
const PC_MAX: u32 = 64;
/// The largest reader gap (`pipeline::point::MAX_READ_GAP_PAGES`).
const GAP_MAX: u8 = 63;
/// §16: `Xmax` is the maximum over this many rounds.
const XMAX_ROUNDS: usize = 10;

/// §15: the model sets the held `g` only in the first 8 Steady rounds.
const MODEL_ROUNDS: u64 = 8;
/// §15: the climb moves only on a win of at least 2%.
const CLIMB_MARGIN: f64 = 1.02;
/// The slots of the climb's 8-round cycle (Steady rounds): `g/2`, the
/// cycle's `g` round, then `2g`. Slot 0 is ProbeBW's round and slot 1 the
/// one after it, so a probe never shares a round with ProbeBW's raised `T`.
const SLOT_LO: u64 = 2;
const SLOT_REF: u64 = 4;
const SLOT_HI: u64 = 6;

/// The climb's probes around `g`: `g/2` rounded down, `g`, and
/// `max(1, 2g)` clamped to 63 (§15 rulings).
fn probe_set(g: u8) -> [u8; 3] {
    [
        g / 2,
        g,
        (u16::from(g) * 2).clamp(1, u16::from(GAP_MAX)) as u8,
    ]
}

/// Slack below an integer that `ceil` and `floor` ignore, so that a value
/// a float sum leaves at `8.000000001` or `3.9999999` counts as its integer.
const EPS: f64 = 1e-6;

/// `k = ceil(log2 p)`, at most 8; a 0- or 1-page op is bucket 0.
pub(crate) fn bucket(pages: u32) -> usize {
    if pages <= 1 {
        0
    } else {
        ((u32::BITS - (pages - 1).leading_zeros()) as usize).min(BUCKETS - 1)
    }
}

/// `ceil(x)` as a depth, ignoring float noise just above an integer.
fn ceil_depth(x: f64) -> u32 {
    let c = (x - EPS).ceil();
    if c.is_finite() && c > 0.0 {
        c.min(f64::from(u32::MAX)) as u32
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Admission (§3, "Admission")

/// The limits the gate admits by: a snapshot of the controller, packed into
/// one atomic word for the gate's fast path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Limits {
    /// Foreground ops in flight at most (`T`; 1 in ProbeMin).
    pub fg: u32,
    /// `T`: the total background admission tests against.
    pub total: u32,
    /// `B`.
    pub bg: u32,
    /// Static mode: everything is admitted at once.
    pub unlimited: bool,
}

impl Limits {
    pub(crate) fn pack(self) -> u64 {
        let c = |v: u32| u64::from(v.min(0xFFFF));
        c(self.fg) | c(self.total) << 16 | c(self.bg) << 32 | u64::from(self.unlimited) << 48
    }

    pub(crate) fn unpack(w: u64) -> Limits {
        Limits {
            fg: (w & 0xFFFF) as u32,
            total: (w >> 16 & 0xFFFF) as u32,
            bg: (w >> 32 & 0xFFFF) as u32,
            unlimited: w >> 48 & 1 == 1,
        }
    }
}

#[cfg(gluon_canary)]
fn canary_is(c: canary::Canary) -> bool {
    canary::planted() == Some(c)
}

/// Whether an op of `class` may take a permit under `l` with `o` held.
/// `head`: it is its class's first waiter (a wake-up), so its own class's
/// waiters do not stop it; a newcomer (`!head`) never passes a waiter of
/// its class (no barging).
///
/// - Foreground: while `fg_in_flight < T` (1 in ProbeMin). Background ops
///   never count against it, unless promoted.
/// - Background: with none in flight (the reserved floor), or when no
///   foreground op waits, the total is below `T` and `bg_in_flight < B`.
/// - Stalled (a writer waits on background work): background ranks as
///   foreground, so both count against the foreground limit and `B` does
///   not apply.
pub(crate) fn admit(l: &Limits, class: IoClass, o: &Occupancy, head: bool) -> bool {
    if l.unlimited {
        return true;
    }
    let total = o.fg_in_flight + o.bg_in_flight;
    #[cfg(gluon_canary)]
    if canary_is(canary::Canary::GateFifo) {
        return (head || o.fg_waiting + o.bg_waiting == 0) && total < l.total;
    }
    match class {
        IoClass::Foreground => {
            if !head && (o.fg_waiting > 0 || (o.stalled && o.bg_waiting > 0)) {
                return false;
            }
            if o.stalled {
                total < l.fg
            } else {
                o.fg_in_flight < l.fg
            }
        }
        IoClass::Background => {
            if !head && o.bg_waiting > 0 {
                return false;
            }
            #[cfg(gluon_canary)]
            let floor = !canary_is(canary::Canary::NoBackgroundFloor);
            #[cfg(not(gluon_canary))]
            let floor = true;
            if floor && o.bg_in_flight == 0 {
                return true;
            }
            if o.stalled {
                total < l.fg
            } else {
                o.fg_waiting == 0 && total < l.total && o.bg_in_flight < l.bg
            }
        }
    }
}

/// The class whose first waiter takes a permit now: foreground first if
/// admissible, else background; promoted background first while stalled
/// (the writer waits on it). `None` if no waiter is admissible.
pub(crate) fn wake_class(l: &Limits, o: &Occupancy) -> Option<IoClass> {
    #[cfg(gluon_canary)]
    if canary_is(canary::Canary::GateFifo) && !l.unlimited {
        // No priority: one limit for both classes, background not held back.
        if o.fg_in_flight + o.bg_in_flight >= l.total {
            return None;
        }
        return if o.bg_waiting > 0 {
            Some(IoClass::Background)
        } else if o.fg_waiting > 0 {
            Some(IoClass::Foreground)
        } else {
            None
        };
    }
    let fg = o.fg_waiting > 0 && admit(l, IoClass::Foreground, o, true);
    let bg = o.bg_waiting > 0 && admit(l, IoClass::Background, o, true);
    match (o.stalled, fg, bg) {
        (true, _, true) => Some(IoClass::Background),
        (_, true, _) => Some(IoClass::Foreground),
        (_, false, true) => Some(IoClass::Background),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The controller

/// One size bucket's samples in the current round, for the gap fit.
#[derive(Debug, Clone, Copy, Default)]
struct FitBucket {
    n: u32,
    sum_p: f64,
    sum_occ: f64,
}

/// The current round's accumulators.
#[derive(Debug, Clone, Copy, Default)]
struct RoundAcc {
    /// Reads completed.
    reads: u32,
    /// `Σ w(p)`.
    work: f64,
    /// Some op waited for its permit: the round was gate-limited.
    waited: bool,
    /// Some background read completed in it.
    any_bg: bool,
    /// Foreground reads and their `Σ l / lmin[k]`.
    fg_n: u32,
    fg_ratio: f64,
    fit: [FitBucket; BUCKETS],
    /// The round's last hand-offs, ns, and how many it had.
    handoff: [u32; HANDOFF_SAMPLES],
    handoff_n: u32,
    /// Foreground user ops finished ([`Controller::on_op`]), for the `g`
    /// climb (§15).
    ops: u64,
    /// The longest latency among the round's samples: the least span the
    /// round may have (§16).
    max_latency_ns: u64,
}

/// A ring of one value per round over the last [`WINDOW`] rounds; a slot
/// is valid while its round is within the window.
#[derive(Debug, Clone, Copy, Default)]
struct Ring<T: Copy + Default> {
    val: [T; WINDOW],
    /// The round each slot holds, from 1; 0: empty.
    at: [u32; WINDOW],
}

impl<T: Copy + Default> Ring<T> {
    fn put(&mut self, round: u64, v: T) {
        let i = (round % WINDOW as u64) as usize;
        self.val[i] = v;
        self.at[i] = round.min(u64::from(u32::MAX)) as u32;
    }

    /// The valid values at `round`, into `out`; returns how many.
    fn valid(&self, round: u64, out: &mut [T; WINDOW]) -> usize {
        let mut n = 0;
        for i in 0..WINDOW {
            let at = u64::from(self.at[i]);
            if at > 0 && round.saturating_sub(at) < WINDOW as u64 {
                out[n] = self.val[i];
                n += 1;
            }
        }
        n
    }
}

/// The median of `v` (the lower of the two middle values), sorted in
/// place; 0 if empty.
fn median<T: Copy + Default + PartialOrd>(v: &mut [T]) -> T {
    if v.is_empty() {
        return T::default();
    }
    // Insertion sort: at most 16 values, and no allocation.
    for i in 1..v.len() {
        let mut j = i;
        while j > 0 && v[j - 1] > v[j] {
            v.swap(j - 1, j);
            j -= 1;
        }
    }
    v[(v.len() - 1) / 2]
}

/// The controller (§3). At most 8 KiB, fixed size; constant work per
/// sample, and a fit over at most 9 buckets per round.
#[derive(Debug, Clone)]
pub struct Controller {
    cfg: ControlConfig,
    mode: IoMode,
    /// `T` for the round running, ProbeBW's gain included.
    target: u32,
    /// `T` without the gain.
    base: u32,
    /// `B`.
    bg_cap: u32,
    /// `q`.
    queue: u32,
    /// `testing::force_limits`.
    forced: Option<(u32, u32)>,
    t_bdp: f64,
    lmin: [u64; BUCKETS],
    /// The round each `lmin[k]` was last refreshed in.
    lmin_round: [u64; BUCKETS],
    /// The running ProbeMin round's minimum per bucket (0: none yet).
    probe_min: [u64; BUCKETS],
    xmax: f64,
    /// `W` of the last [`XMAX_ROUNDS`] Startup and Steady rounds (a ring,
    /// `xmax_n` written so far); `Xmax` is their maximum (§16).
    xmax_win: [f64; XMAX_ROUNDS],
    xmax_n: u64,
    handoff: u64,
    handoff_ring: Ring<u64>,
    /// `r_fg` of the rounds with no background op.
    ref_ring: Ring<f64>,
    /// Startup's full-pipe test.
    full_bw: f64,
    full_count: u8,
    /// The smoothed fit (`a`, `b`), whether any, and `a / b`.
    fit_a: f64,
    fit_b: f64,
    fitted: bool,
    /// The held `g`: the model's in the first [`MODEL_ROUNDS`] Steady
    /// rounds, then the climb's (§15).
    gap: u8,
    /// The climb's probe in force this round (`g/2` or `2g`), if any.
    probe: Option<u8>,
    /// This cycle's foreground ops per clock ns at `g/2`, `g` and `2g`.
    climb: [Option<f64>; 3],
    /// The last fit's proposal: +1 up, -1 down, 0 none.
    gap_vote: i8,
    gap_changes: u64,
    /// The user ops [`Controller::on_ops`] has counted (`IoStats::user_ops`).
    user_ops: u64,
    compaction_pages: u32,
    rounds: u64,
    steady_rounds: u64,
    /// The clock at the end of the last round (the start of this one).
    round_start_ns: u64,
    started: bool,
    acc: RoundAcc,
    trace: [IoRound; CONTROL_TRACE_ROUNDS],
    /// The `LminMean` canary: per-bucket latency sums and counts.
    #[cfg(gluon_canary)]
    lmin_sum: [(u64, u64); BUCKETS],
}

impl Controller {
    /// A controller in [`IoMode::Startup`] with `T` = 1 (adaptive), or in
    /// [`IoMode::Static`]; `g` = `cfg.gap_prior`.
    pub fn new(cfg: ControlConfig) -> Controller {
        let (mode, t) = if cfg.adaptive {
            (IoMode::Startup, 1)
        } else {
            (IoMode::Static, STATIC_T)
        };
        Controller {
            cfg,
            mode,
            target: t,
            base: t,
            bg_cap: t,
            queue: 0,
            forced: None,
            t_bdp: 0.0,
            lmin: [0; BUCKETS],
            lmin_round: [0; BUCKETS],
            probe_min: [0; BUCKETS],
            xmax: 0.0,
            xmax_win: [0.0; XMAX_ROUNDS],
            xmax_n: 0,
            handoff: 0,
            handoff_ring: Ring::default(),
            ref_ring: Ring::default(),
            full_bw: 0.0,
            full_count: 0,
            fit_a: 0.0,
            fit_b: 0.0,
            fitted: false,
            gap: cfg.gap_prior.min(GAP_MAX),
            probe: None,
            climb: [None; 3],
            gap_vote: 0,
            gap_changes: 0,
            user_ops: 0,
            compaction_pages: PC_MAX,
            rounds: 0,
            steady_rounds: 0,
            round_start_ns: 0,
            started: false,
            acc: RoundAcc::default(),
            trace: [IoRound::default(); CONTROL_TRACE_ROUNDS],
            #[cfg(gluon_canary)]
            lmin_sum: [(0, 0); BUCKETS],
        }
    }

    /// The limits the gate admits by now.
    pub(crate) fn limits(&self) -> Limits {
        if let Some((t, b)) = self.forced {
            let t = t.max(1);
            return Limits {
                fg: t,
                total: t,
                bg: b.max(1),
                unlimited: false,
            };
        }
        match self.mode {
            IoMode::Static => Limits {
                fg: STATIC_T,
                total: STATIC_T,
                bg: STATIC_T,
                unlimited: true,
            },
            IoMode::ProbeMin => Limits {
                fg: 1,
                total: self.target,
                bg: self.bg_cap,
                unlimited: false,
            },
            IoMode::Startup | IoMode::Steady => Limits {
                fg: self.target,
                total: self.target,
                bg: self.bg_cap,
                unlimited: false,
            },
        }
    }

    /// Whether a newcomer of `class` may take a permit now (§3,
    /// "Admission"). False while its class has waiters (no barging).
    pub fn admits(&self, class: IoClass, o: &Occupancy) -> bool {
        admit(&self.limits(), class, o, false)
    }

    /// After a release or a change of limits: the class whose first waiter
    /// now takes a permit, foreground first if admissible; `None` if no
    /// waiter is admissible. Called again after each wake-up.
    pub fn wake(&self, o: &Occupancy) -> Option<IoClass> {
        wake_class(&self.limits(), o)
    }

    /// The round length of the mode running.
    fn round_len(&self) -> u32 {
        match self.mode {
            IoMode::Steady => STEADY_ROUND,
            _ => SHORT_ROUND,
        }
    }

    /// `lmin[0]`, or the smallest bucket's minimum before any 1-page read.
    fn lmin_base(&self) -> u64 {
        if self.lmin[0] > 0 {
            return self.lmin[0];
        }
        self.lmin
            .iter()
            .copied()
            .filter(|&l| l > 0)
            .min()
            .unwrap_or(0)
    }

    /// Feeds `l` to `lmin[k]`: a new minimum refreshes it; in ProbeMin
    /// the round's own minimum is kept too, and replaces `lmin[k]` when
    /// the round ends.
    ///
    /// Decision: a window that expires is refreshed only by ProbeMin's
    /// minimum, never by the first sample after expiry (BBR's RTprop
    /// filter): a bucket other than 0 expires in Steady, where its first
    /// sample is queued, which would inflate `w(p)` and so `W`, and a
    /// stale `Xmax` in the old units then winds `q` up for 8 rounds.
    fn update_lmin(&mut self, k: usize, l: u64) {
        #[cfg(gluon_canary)]
        if canary_is(canary::Canary::LminMean) {
            let (s, n) = &mut self.lmin_sum[k];
            *s += l;
            *n += 1;
            self.lmin[k] = (*s / *n).max(1);
            self.lmin_round[k] = self.rounds;
            return;
        }
        if self.mode == IoMode::ProbeMin && (self.probe_min[k] == 0 || l < self.probe_min[k]) {
            self.probe_min[k] = l;
        }
        if self.lmin[k] == 0 || l <= self.lmin[k] {
            self.lmin[k] = l;
            self.lmin_round[k] = self.rounds;
        }
    }

    /// Feeds one completed op; ends a round after 256 (Startup, ProbeMin)
    /// or 4,096 (Steady) completions. `on_complete_weighted(s, 1)`.
    ///
    /// Only reads drive the estimators and count toward a round; a write
    /// holds a background permit and shows in the gate's stats only.
    pub fn on_complete(&mut self, s: &Sample) {
        self.on_complete_weighted(s, 1);
    }

    fn end_round(&mut self, now: u64) {
        let ran = self.mode;
        // The `g` in force during the round that ran (a probe's included).
        let ran_gap = self.gap();
        self.rounds += 1;
        let acc = std::mem::take(&mut self.acc);
        // §16: a stale closing `done_ns` (a sample measured, then held up
        // before the gate's mutex) cannot shrink the round below its
        // longest op; the start never moves back.
        let span = now
            .saturating_sub(self.round_start_ns)
            .max(acc.max_latency_ns)
            .max(1);
        self.round_start_ns = self.round_start_ns.max(now);
        let w = acc.work * 1e9 / span as f64;
        let r_fg = if acc.fg_n > 0 {
            acc.fg_ratio / f64::from(acc.fg_n)
        } else {
            0.0
        };

        // Xmax (§16): the maximum `W` over the last 10 Startup and Steady
        // rounds, every round entering whether or not it waited, so a spike
        // expires. ProbeMin rounds (foreground at depth 1) do not enter.
        if ran != IoMode::ProbeMin {
            self.xmax_win[(self.xmax_n % XMAX_ROUNDS as u64) as usize] = w;
            self.xmax_n += 1;
            let n = (self.xmax_n as usize).min(XMAX_ROUNDS);
            self.xmax = self.xmax_win[..n].iter().copied().fold(0.0, f64::max);
        }
        // H: the median of the round's hand-offs, then the median over the
        // window's rounds that had any; 0 when nothing waited.
        if acc.handoff_n > 0 {
            let mut h = acc.handoff;
            let n = (acc.handoff_n as usize).min(HANDOFF_SAMPLES);
            self.handoff_ring
                .put(self.rounds, u64::from(median(&mut h[..n])));
        }
        let mut hv = [0u64; WINDOW];
        let n = self.handoff_ring.valid(self.rounds, &mut hv);
        self.handoff = median(&mut hv[..n]);
        self.t_bdp = self.xmax * self.lmin_base().saturating_add(self.handoff) as f64 / 1e9;

        match ran {
            IoMode::Startup => {
                if self.xmax > 0.0 && self.xmax >= self.full_bw * GROWTH {
                    self.full_bw = self.xmax;
                    self.full_count = 0;
                    self.base = self.base.saturating_mul(2).min(T_MAX);
                } else {
                    self.full_count += 1;
                    if self.full_count >= FULL_ROUNDS {
                        self.mode = IoMode::Steady;
                        self.queue = 0;
                    }
                }
                self.target = self.base;
                self.bg_cap = self.base;
            }
            IoMode::Steady => {
                self.steady_rounds += 1;
                let rate_ok = w >= KNEE * self.xmax;
                if acc.waited && !rate_ok {
                    // Too few in flight to reach the rate.
                    let step = ceil_depth(self.t_bdp / 8.0).max(1);
                    self.queue = self.queue.saturating_add(step);
                } else if acc.fg_n > 0 && r_fg > QUEUE_RATIO && rate_ok {
                    // Queueing has bought no throughput.
                    self.queue /= 2;
                }
                self.update_bg_cap(&acc, r_fg);
                self.fit(&acc);
            }
            IoMode::ProbeMin => {
                self.mode = IoMode::Steady;
                // Every bucket read at depth 1 takes the round's minimum.
                for k in 0..BUCKETS {
                    if self.probe_min[k] > 0 {
                        self.lmin[k] = self.probe_min[k];
                        self.lmin_round[k] = self.rounds;
                    }
                }
                self.probe_min = [0; BUCKETS];
                // A ProbeMin round with no 1-page read leaves `lmin[0]` as
                // it was; the next ProbeMin is 64 rounds on all the same.
                if self.rounds.saturating_sub(self.lmin_round[0]) >= LMIN_ROUNDS {
                    self.lmin_round[0] = self.rounds;
                }
            }
            IoMode::Static => {}
        }
        if self.mode == IoMode::Steady {
            let c = ceil_depth(self.t_bdp);
            let hi = c.saturating_mul(2).clamp(1, T_MAX);
            let base = c.saturating_add(self.queue).clamp(1, hi);
            self.queue = base.saturating_sub(c);
            self.base = base;
            self.bg_cap = self.bg_cap.clamp(1, base);
            self.target = base;
            if self.lmin[0] > 0 && self.rounds.saturating_sub(self.lmin_round[0]) >= LMIN_ROUNDS {
                self.mode = IoMode::ProbeMin;
            } else if ran == IoMode::Steady && self.steady_rounds.is_multiple_of(PROBE_EVERY) {
                // ProbeBW: the next round runs at 1.25 × T.
                let p = (f64::from(base) * PROBE_GAIN).ceil() as u32;
                // §16: never above `T_MAX` (at `T_MAX` it probes nothing).
                self.target = p.max(base.saturating_add(1)).min(T_MAX).max(base);
            }
        }
        // The `g` climb (§15): a Steady round past the model's measures its
        // slot of the cycle; then the next round's probe.
        if ran == IoMode::Steady && self.steady_rounds > MODEL_ROUNDS {
            let rate = (acc.ops > 0).then(|| acc.ops as f64 / span as f64);
            self.climb_round(rate);
        }
        self.probe = self.next_probe();
        let i = ((self.rounds - 1) % CONTROL_TRACE_ROUNDS as u64) as usize;
        self.trace[i] = IoRound {
            round: self.rounds,
            clock_ns: now,
            target: self.target,
            bg_cap: self.bg_cap,
            gap: ran_gap,
            work_rate: w,
            r_fg,
            mode: ran,
        };
    }

    /// `B`, once per Steady round: halved when foreground latency is 25%
    /// above its reference (the least `r_fg` of the window's rounds with no
    /// background op; 1, latency at `lmin`, when there is none), else one
    /// more, up to `T`. A round with no foreground op sets `B = T`.
    fn update_bg_cap(&mut self, acc: &RoundAcc, r_fg: f64) {
        if acc.fg_n == 0 {
            self.bg_cap = self.base;
            return;
        }
        if !acc.any_bg {
            self.ref_ring.put(self.rounds, r_fg);
        }
        let mut v = [0.0; WINDOW];
        let n = self.ref_ring.valid(self.rounds, &mut v);
        let r_ref = if n == 0 {
            1.0
        } else {
            v[..n].iter().copied().fold(f64::INFINITY, f64::min)
        };
        if r_fg > QUEUE_RATIO * r_ref {
            self.bg_cap = (self.bg_cap / 2).max(1);
        } else {
            self.bg_cap = (self.bg_cap + 1).min(self.base.max(1));
        }
    }

    /// The gap fit (§3, "Reader gap"), once per Steady round: least
    /// squares of `occ(p) = a + b·p` over the buckets with at least 64
    /// samples, smoothed (EWMA 1/8); `g` follows `floor(a / b)` once two
    /// rounds in a row ask to move it the same way, by at most ×2 or ÷2.
    fn fit(&mut self, acc: &RoundAcc) {
        let mut xs = [0.0f64; BUCKETS];
        let mut ys = [0.0f64; BUCKETS];
        let mut n = 0;
        for b in &acc.fit {
            if b.n >= FIT_MIN_SAMPLES {
                xs[n] = b.sum_p / f64::from(b.n);
                ys[n] = b.sum_occ / f64::from(b.n);
                n += 1;
            }
        }
        if n < 2 {
            return;
        }
        let (xs, ys) = (&xs[..n], &ys[..n]);
        let mx = xs.iter().sum::<f64>() / n as f64;
        let my = ys.iter().sum::<f64>() / n as f64;
        let (mut sxx, mut sxy) = (0.0, 0.0);
        for (x, y) in xs.iter().zip(ys) {
            sxx += (x - mx) * (x - mx);
            sxy += (x - mx) * (y - my);
        }
        if sxx <= 0.0 {
            return;
        }
        let b = sxy / sxx;
        let a = my - b * mx;
        if !(b > 0.0 && b.is_finite() && a.is_finite()) {
            return;
        }
        if self.fitted {
            self.fit_a += (a - self.fit_a) / 8.0;
            self.fit_b += (b - self.fit_b) / 8.0;
        } else {
            (self.fit_a, self.fit_b, self.fitted) = (a, b, true);
        }
        let g_raw = (self.fit_a / self.fit_b).max(0.0);
        // P_c: the smallest power of two p with b·p / (a + b·p) ≥ 0.95,
        // that is p ≥ 19 × g_raw, within [16, 64].
        let mut p = PC_MIN;
        while p < PC_MAX && f64::from(p) < 19.0 * g_raw - EPS {
            p *= 2;
        }
        self.compaction_pages = p;
        // §15: the model gives only the starting `g`.
        if self.steady_rounds > MODEL_ROUNDS {
            return;
        }
        let want = (g_raw + EPS).floor().min(f64::from(GAP_MAX)) as u8;
        let vote: i8 = match want.cmp(&self.gap) {
            std::cmp::Ordering::Greater => 1,
            std::cmp::Ordering::Less => -1,
            std::cmp::Ordering::Equal => 0,
        };
        if vote != 0 && vote == self.gap_vote {
            self.gap = if vote > 0 {
                want.min(self.gap.saturating_mul(2).max(1))
            } else {
                want.max(self.gap / 2)
            };
            self.gap_changes += 1;
            self.gap_vote = 0;
        } else {
            self.gap_vote = vote;
        }
    }

    /// [`Controller::on_complete`] for a sample that stands
    /// for `weight` ops of its class (a foreground read sampled 1 in
    /// `FG_SAMPLE` stands for that many reads): it counts `weight` times in
    /// the round's work and in the fit's sums, so `W`, `Xmax` and `T_bdp`
    /// stay in true units, and once toward the round's length (rounds count
    /// samples). `on_complete(s)` is `on_complete_weighted(s, 1)`.
    ///
    /// Decision: the foreground latency ratio's count and sum, and each fit
    /// bucket's count, are weighted too, so their means are those of the
    /// reads the samples stand for and a bucket enters the fit at 64 reads
    /// (`FIT_MIN_SAMPLES`), as before sampling. A weight of 0 counts as 1.
    pub fn on_complete_weighted(&mut self, s: &Sample, weight: u32) {
        if self.mode == IoMode::Static || s.kind == IoKind::Write {
            return;
        }
        let wn = weight.max(1);
        let w = f64::from(wn);
        if !self.started {
            self.started = true;
            self.round_start_ns = s.done_ns.saturating_sub(s.latency_ns);
        }
        let k = bucket(s.pages);
        let l = s.latency_ns.max(1);
        self.update_lmin(k, l);
        let base = self.lmin_base().max(1);
        let lk = self.lmin[k].max(1);
        let a = &mut self.acc;
        a.reads += 1;
        a.max_latency_ns = a.max_latency_ns.max(l);
        a.work += w * (lk as f64 / base as f64);
        if s.waited {
            a.waited = true;
            let i = a.handoff_n as usize % HANDOFF_SAMPLES;
            a.handoff[i] = s.handoff_ns.min(u64::from(u32::MAX)) as u32;
            a.handoff_n = a.handoff_n.saturating_add(1);
        }
        match s.class {
            IoClass::Background => a.any_bg = true,
            IoClass::Foreground => {
                a.fg_n = a.fg_n.saturating_add(wn);
                a.fg_ratio += w * (l as f64 / lk as f64);
            }
        }
        // `occ`: the op's share of device time.
        let depth = f64::from(s.in_flight_issue.max(1) + s.in_flight_done.max(1)) / 2.0;
        let f = &mut a.fit[k];
        f.n = f.n.saturating_add(wn);
        f.sum_p += w * f64::from(s.pages.max(1));
        f.sum_occ += w * (l as f64 / depth);
        if a.reads >= self.round_len() {
            self.end_round(s.done_ns);
        }
    }

    /// One user op of `class` finished (a `get`, one key of a `multi_get`,
    /// a scan step...): the signal of the `g` hill climb (§15), which
    /// measures foreground ops completed per clock ns over a round. Called
    /// after the [`Controller::on_complete`] of the op's last I/O; the
    /// round's clock span comes from the samples' `done_ns`.
    pub fn on_op(&mut self, class: IoClass) {
        self.on_ops(class, 1);
    }

    /// [`Controller::on_op`] for `n` ops at once (the gate drains its
    /// count under its mutex).
    pub(crate) fn on_ops(&mut self, class: IoClass, n: u64) {
        if self.mode != IoMode::Static && class == IoClass::Foreground {
            self.acc.ops = self.acc.ops.saturating_add(n);
            self.user_ops = self.user_ops.saturating_add(n);
        }
    }

    /// The climb's probe for the next round: `g/2` in slot
    /// [`SLOT_LO`] of the 8-round cycle and `2g` in [`SLOT_HI`], once
    /// the model's rounds are over and only in Steady.
    fn next_probe(&self) -> Option<u8> {
        if self.mode != IoMode::Steady {
            return None;
        }
        let s = self.steady_rounds + 1;
        if s <= MODEL_ROUNDS {
            return None;
        }
        let [lo, _, hi] = probe_set(self.gap);
        match (s - 1) % PROBE_EVERY {
            SLOT_LO => Some(lo),
            SLOT_HI => Some(hi),
            _ => None,
        }
    }

    /// Records a climbing Steady round's rate in its slot; after the last
    /// slot, moves the held `g` to the best of `g/2`, `g` and `2g` if it
    /// beats the cycle's `g` round by [`CLIMB_MARGIN`], and only when all
    /// three rounds measured ops.
    fn climb_round(&mut self, rate: Option<f64>) {
        match (self.steady_rounds - 1) % PROBE_EVERY {
            SLOT_LO => self.climb[0] = rate,
            SLOT_REF => self.climb[1] = rate,
            SLOT_HI => {
                self.climb[2] = rate;
                let cycle = std::mem::take(&mut self.climb);
                let [Some(r_lo), Some(r_g), Some(r_hi)] = cycle else {
                    return;
                };
                let [lo, g, hi] = probe_set(self.gap);
                let mut best = (g, r_g);
                for (p, r) in [(lo, r_lo), (hi, r_hi)] {
                    if p != g && r > best.1 {
                        best = (p, r);
                    }
                }
                #[cfg(gluon_canary)]
                let margin = if canary_is(canary::Canary::GNoMargin) {
                    1.0
                } else {
                    CLIMB_MARGIN
                };
                #[cfg(not(gluon_canary))]
                let margin = CLIMB_MARGIN;
                if best.0 != g && best.1 >= r_g * margin {
                    self.gap = best.0;
                    self.gap_changes += 1;
                }
            }
            _ => {}
        }
    }

    /// Overrides `T` and `B` (`Some((t, b))`) until cleared (`None`); the
    /// estimators keep running (§8.4, `force_limits`).
    pub fn force_limits(&mut self, limits: Option<(u32, u32)>) {
        self.forced = limits;
    }

    /// Whether `T` and `B` are forced ([`Controller::force_limits`]).
    pub(crate) fn is_forced(&self) -> bool {
        self.forced.is_some()
    }

    /// The phase.
    pub fn mode(&self) -> IoMode {
        self.mode
    }

    /// `T` (the forced one while limits are forced).
    pub fn target(&self) -> u32 {
        self.forced.map_or(self.target, |(t, _)| t.max(1))
    }

    /// `B` (the forced one while limits are forced).
    pub fn bg_cap(&self) -> u32 {
        self.forced.map_or(self.bg_cap, |(_, b)| b.max(1))
    }

    /// The `g` in force: the held `g`, or the climb's probe during a
    /// probe round (§15). [`IoStats::gap`] is the held `g`.
    pub fn gap(&self) -> u8 {
        if self.mode == IoMode::Static {
            return self.gap;
        }
        self.probe.unwrap_or(self.gap)
    }

    /// `P_c`, in pages: within [16, 64].
    pub fn compaction_read_pages(&self) -> u32 {
        if self.mode == IoMode::Static {
            PC_MAX
        } else {
            self.compaction_pages
        }
    }

    /// Rounds completed.
    pub fn rounds(&self) -> u64 {
        self.rounds
    }

    /// The last 64 rounds, oldest first.
    pub fn trace(&self) -> Vec<IoRound> {
        let n = self.rounds.min(CONTROL_TRACE_ROUNDS as u64);
        (self.rounds - n..self.rounds)
            .map(|r| self.trace[(r % CONTROL_TRACE_ROUNDS as u64) as usize])
            .collect()
    }

    /// The controller's fields of [`IoStats`]; the per-class ones zero.
    pub fn stats(&self) -> IoStats {
        IoStats {
            mode: self.mode,
            target: self.target(),
            bg_cap: self.bg_cap(),
            t_bdp: self.t_bdp,
            queue_allowance: self.queue,
            gap: self.gap,
            gap_prior: self.cfg.gap_prior,
            gap_changes: self.gap_changes,
            fit_a_ns: self.fit_a,
            fit_b_ns_per_page: self.fit_b,
            compaction_read_pages: self.compaction_read_pages(),
            lmin_ns: self.lmin,
            xmax_per_s: self.xmax,
            handoff_ns: self.handoff,
            rounds: self.rounds,
            user_ops: self.user_ops,
            ..IoStats::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(not(gluon_canary))]
    fn the_controller_fits_its_charge() {
        assert!(
            std::mem::size_of::<Controller>() <= CONTROL_CHARGE,
            "Controller is {} B, above the {CONTROL_CHARGE} B charged for it",
            std::mem::size_of::<Controller>()
        );
    }

    #[test]
    fn buckets_are_ceil_log2() {
        let want = [
            (0, 0),
            (1, 0),
            (2, 1),
            (3, 2),
            (4, 2),
            (5, 3),
            (8, 3),
            (9, 4),
        ];
        for (p, k) in want {
            assert_eq!(bucket(p), k, "{p} pages");
        }
        assert_eq!(bucket(64), 6);
        assert_eq!(bucket(256), 8);
        assert_eq!(bucket(10_000), 8);
    }

    #[test]
    fn limits_pack_round_trips() {
        for l in [
            Limits {
                fg: 1,
                total: 3,
                bg: 2,
                unlimited: false,
            },
            Limits {
                fg: 1280,
                total: 1024,
                bg: 1024,
                unlimited: true,
            },
        ] {
            assert_eq!(Limits::unpack(l.pack()), l);
        }
    }

    #[test]
    fn ceil_depth_ignores_float_noise() {
        assert_eq!(ceil_depth(8.000_000_001), 8);
        assert_eq!(ceil_depth(7.999_999_9), 8);
        assert_eq!(ceil_depth(2.25), 3);
        assert_eq!(ceil_depth(0.0), 0);
        assert_eq!(ceil_depth(f64::NAN), 0);
    }

    #[test]
    fn median_of_few() {
        assert_eq!(median::<u64>(&mut []), 0);
        assert_eq!(median(&mut [5u64]), 5);
        assert_eq!(median(&mut [9u64, 1, 5]), 5);
        assert_eq!(median(&mut [4u64, 1, 3, 2]), 2);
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
        /// The gate never takes a sample, so the controller
        /// is never fed (the engine never leaves Startup).
        GNeverSamples,
        /// The gate counts an op in `ops` and `bytes` only
        /// when it samples it.
        GCountsSampledOnly,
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
