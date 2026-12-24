//! The store's I/O statistics ([`IoStats`]).
//!
//! Every table read and table write of a store passes a gate that counts it and
//! measures its latency. Reads of `get`, scans and iterators are the foreground;
//! flushes and compactions are the background. With
//! [`Options::adaptive_io`](crate::Options::adaptive_io) on, the gate limits the
//! background operations in flight, so that they do not slow the foreground
//! down. The log and the manifest are only counted.
//!
//! [`Db::io_stats`](crate::Db::io_stats) returns the numbers.

// Implementation notes: `GatedFs`, a two-class semaphore in front of table
// reads and writes, driven by the controller (`fs::control`).
//
// - **Gated:** a table file's (`.gtb`) `read_exact_at` and `read_block`,
//   one permit of the thread's class each ([`with_class`]); and its write
//   hand-overs, one background permit each whatever the thread's class:
//   `flush`, `sync`, and an `append` that takes the bytes since the last
//   hand-over past 1 MiB (`StdFs`'s write buffer). Every other file (the
//   WAL, the manifest, `CURRENT`) is only counted, as "ungated".
// - **Fast path:** one atomic word packs the in-flight and waiting counts
//   of both classes; a second holds the controller's limits. Under its
//   limit with no waiter of its class, an op takes its permit with one
//   compare-and-swap and gives it back with one `fetch_sub`, no lock.
// - **Slow path:** a waiter registers on the word under the mutex, in the
//   same compare-and-swap that finds it may not go, then waits on its
//   class's condvar. A release that sees waiters takes the mutex and
//   grants permits (the word's counts move at the grant, so a granted
//   waiter holds its permit before it runs); no wake-up is lost.
// - **The controller** is fed one sample per sampled read under the
//   mutex in adaptive mode (the round accumulators are a plain struct, so the
//   pure state machine of the discrete-event tests is the one the gate runs).
//   Static mode never takes the mutex but to wake a waiter, and never makes
//   one (it admits everything).
// - **Sampling (G).** Only a sampled op reads the clock, records its latency
//   and feeds the controller. An op is sampled when it is a background op,
//   waited for its permit, acquired a word that shows a background op in
//   flight, runs while the mode is not Steady, or is the [`FG_SAMPLE`]-th
//   foreground read its countdown counted since its last sample. The countdown
//   is the gate's, one per stripe (an atomic count, swapped to 0 at each
//   foreground sample): a foreground sample weighs the reads that swap takes,
//   itself and those counted before it, so over any run the foreground sample
//   weights sum to the foreground reads (a read a concurrent sample carried is
//   not sampled again). Background samples weigh 1. `ops` and `bytes` count
//   every op, exactly, in cache-line-padded stripes (one per thread slot)
//   summed by [`GatedFs::stats`]; the latency mean and p99 are over the
//   samples, and the time-averaged occupancy over the samples' weighted
//   latencies.
// - **The foreground fast path (G).** While the foreground is counted, not
//   limited (adaptive with no forced limits, or static), a foreground op takes
//   its permit with one `fetch_add` on the word, and gives it back with one
//   `fetch_sub`; the peak is written only when the new count passes a relaxed
//   load of it. A word that shows a foreground waiter (or a promoted
//   background waiter while stalled) makes it give the permit back and take
//   the slow path, as admission did before.
// - **Foreground is counted, not limited** (limiting it to `T` cost 6 to 25%
//   at 4 and 8 readers on the RAM disk). In adaptive mode a foreground op
//   always takes its permit at once and is measured; `T` and `B` bound
//   background only (background still yields to the foreground in flight, and
//   keeps its floor of one). Forced limits ([`GatedFs::force_limits`]) still
//   limit the foreground, as the gate tests need. A promoted (stalled)
//   background op then goes at once too.
// - **Permits are RAII guards,** released on `Err` and on unwind. A permit
//   is held only across one call into the inner file, which takes no
//   engine lock, and a thread waits only while holding none: the wait
//   graph cannot cycle.

use std::cell::{Cell, RefCell};
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU16, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};

pub use super::control::{ClassStats, IoMode, IoStats};
#[doc(hidden)]
pub use super::control::{ControlConfig, IoClass, IoKind, IoRound, Occupancy, Sample};
use super::control::{Controller, Limits, wake_class};
use super::{BlockBuf, FileLock, Fs, IoClock, ReadableFile, WritableFile, is_table_path};

thread_local! {
    static CLASS: Cell<IoClass> = const { Cell::new(IoClass::Foreground) };
}

/// Runs `f` with this thread's I/O class set to `class`, and restores the
/// previous class after it, on unwind too.
#[doc(hidden)]
pub fn with_class<R>(class: IoClass, f: impl FnOnce() -> R) -> R {
    struct Restore(IoClass);
    impl Drop for Restore {
        fn drop(&mut self) {
            CLASS.with(|c| c.set(self.0));
        }
    }
    let _restore = Restore(CLASS.with(|c| c.replace(class)));
    f()
}

/// This thread's I/O class.
#[doc(hidden)]
pub fn current_class() -> IoClass {
    CLASS.with(Cell::get)
}

/// The write buffer a hand-over drains: `StdFs`'s, 1 MiB.
const HANDOVER_BYTES: u64 = 1 << 20;
const PAGE: u64 = 4096;
/// The foreground limit the gate publishes in adaptive mode: above any
/// in-flight count the 16-bit word can hold, so never reached.
const FG_COUNTED: u32 = 0xFFFF;

/// The limits the gate admits by: the controller's, but in adaptive mode
/// with no forced limits the foreground is counted, not limited.
fn gate_limits(adaptive: bool, ctrl: &Controller) -> Limits {
    let mut l = ctrl.limits();
    if adaptive && !ctrl.is_forced() {
        l.fg = FG_COUNTED;
    }
    l
}

/// No forced gap.
const NO_GAP: u16 = u16::MAX;

/// In Steady, with no background op in flight, a thread
/// samples every `FG_SAMPLE`-th foreground read (a thread-local countdown
/// since its last sample), and the controller weighs that sample by
/// `FG_SAMPLE`.
#[doc(hidden)]
pub const FG_SAMPLE: u32 = 8;

/// User ops a thread batches before handing them to the controller
/// ([`GatedFs::op_done`]); a sample of the thread's flushes them sooner.
const OPS_BATCH: u64 = 64;

/// Stripes of `ops` and `bytes` per gate: one per thread slot, modulo.
const STRIPES: usize = 16;

/// One stripe of `ops` and `bytes`, per class, on cache lines of its own
/// (128 bytes: Apple's line, two of x86-64's).
#[derive(Default)]
#[repr(align(128))]
struct Stripe {
    ops: [AtomicU64; 2],
    bytes: [AtomicU64; 2],
    /// Foreground reads of this stripe not yet carried by a sample (the
    /// gate's sampling countdown).
    since: AtomicU32,
}

/// The next thread slot to hand out.
static NEXT_SLOT: AtomicU32 = AtomicU32::new(0);

/// The user ops of [`GatedFs::op_done`] this thread has not yet handed to
/// its gate: flushed at `OPS_BATCH`, at the thread's next sample of that
/// gate, when the thread turns to another gate, and at thread exit.
struct OpBatch {
    gate: Weak<Shared>,
    n: u64,
}

impl OpBatch {
    /// Hands the batch to its gate, if it is still there.
    fn flush(&mut self) {
        let n = std::mem::take(&mut self.n);
        if n > 0
            && let Some(g) = self.gate.upgrade()
        {
            g.ops_pending.fetch_add(n, Ordering::Relaxed);
        }
    }
}

impl Drop for OpBatch {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    /// This thread's stripe slot (`u32::MAX`: none yet).
    static SLOT: Cell<u32> = const { Cell::new(u32::MAX) };
    static OPS: RefCell<OpBatch> = const {
        RefCell::new(OpBatch {
            gate: Weak::new(),
            n: 0,
        })
    };
}

/// This thread's stripe.
#[inline]
fn stripe_index() -> usize {
    let s = SLOT.with(|s| {
        let v = s.get();
        if v != u32::MAX {
            return v;
        }
        let n = NEXT_SLOT.fetch_add(1, Ordering::Relaxed) & (u32::MAX >> 1);
        s.set(n);
        n
    });
    s as usize % STRIPES
}

#[cfg(gluon_canary)]
fn canary_is(c: super::control::canary::Canary) -> bool {
    super::control::canary::planted() == Some(c)
}

// ---------------------------------------------------------------------------
// The word: in flight and waiting, per class, 16 bits each.

const FG_IN: u64 = 1;
const BG_IN: u64 = 1 << 16;
const FG_WAIT: u64 = 1 << 32;
const BG_WAIT: u64 = 1 << 48;

fn field(w: u64, shift: u32) -> u32 {
    (w >> shift & 0xFFFF) as u32
}

fn in_inc(c: IoClass) -> u64 {
    match c {
        IoClass::Foreground => FG_IN,
        IoClass::Background => BG_IN,
    }
}

fn wait_inc(c: IoClass) -> u64 {
    match c {
        IoClass::Foreground => FG_WAIT,
        IoClass::Background => BG_WAIT,
    }
}

fn idx(c: IoClass) -> usize {
    match c {
        IoClass::Foreground => 0,
        IoClass::Background => 1,
    }
}

fn occupancy(w: u64, stalled: bool) -> Occupancy {
    Occupancy {
        fg_in_flight: field(w, 0),
        bg_in_flight: field(w, 16),
        fg_waiting: field(w, 32),
        bg_waiting: field(w, 48),
        stalled,
    }
}

fn in_flight(w: u64) -> u32 {
    field(w, 0) + field(w, 16)
}

fn waiting(w: u64) -> u32 {
    field(w, 32) + field(w, 48)
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// ---------------------------------------------------------------------------
// Counters

/// One class's counters.
struct Counters {
    ops: AtomicU64,
    bytes: AtomicU64,
    waits: AtomicU64,
    wait_ns: AtomicU64,
    /// Σ latency (issue to done) of the samples, ns: their mean.
    latency_ns: AtomicU64,
    /// Σ latency × weight of the samples, ns: with the clock's span the
    /// time-averaged ops in flight (Little's law), in true units.
    latency_w_ns: AtomicU64,
    /// Σ weight of the samples: the ops they stand for.
    weight: AtomicU64,
    peak: AtomicU64,
    /// Latencies by `64 - leading_zeros(ns)`: bucket `k` holds
    /// `[2^(k-1), 2^k)`.
    hist: [AtomicU64; 65],
}

impl Default for Counters {
    fn default() -> Self {
        Counters {
            ops: AtomicU64::new(0),
            bytes: AtomicU64::new(0),
            waits: AtomicU64::new(0),
            wait_ns: AtomicU64::new(0),
            latency_ns: AtomicU64::new(0),
            latency_w_ns: AtomicU64::new(0),
            weight: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            hist: std::array::from_fn(|_| AtomicU64::new(0)),
        }
    }
}

impl Counters {
    fn op(&self, bytes: u64) {
        self.ops.fetch_add(1, Ordering::Relaxed);
        self.bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// One sample of `ns`, standing for `weight` ops.
    fn latency(&self, ns: u64, weight: u32) {
        self.latency_ns.fetch_add(ns, Ordering::Relaxed);
        self.latency_w_ns
            .fetch_add(ns.saturating_mul(u64::from(weight)), Ordering::Relaxed);
        self.weight.fetch_add(u64::from(weight), Ordering::Relaxed);
        let k = (u64::BITS - ns.leading_zeros()) as usize;
        self.hist[k].fetch_add(1, Ordering::Relaxed);
    }

    fn stats(&self, in_flight: u32, waiting: u32, span_ns: u64) -> ClassStats {
        let ops = self.ops.load(Ordering::Relaxed);
        let lat = self.latency_ns.load(Ordering::Relaxed);
        let lat_w = self.latency_w_ns.load(Ordering::Relaxed);
        let total: u64 = self.hist.iter().map(|h| h.load(Ordering::Relaxed)).sum();
        let mut p99 = 0;
        if total > 0 {
            let rank = (total * 99).div_ceil(100);
            let mut seen = 0;
            for (k, h) in self.hist.iter().enumerate() {
                seen += h.load(Ordering::Relaxed);
                if seen >= rank {
                    // The bucket's upper bound.
                    p99 = match k {
                        0 => 0,
                        64.. => u64::MAX,
                        _ => (1u64 << k) - 1,
                    };
                    break;
                }
            }
        }
        ClassStats {
            ops,
            bytes: self.bytes.load(Ordering::Relaxed),
            waits: self.waits.load(Ordering::Relaxed),
            wait_ns: self.wait_ns.load(Ordering::Relaxed),
            latency_mean_ns: lat.checked_div(total).unwrap_or(0),
            latency_p99_ns: p99,
            in_flight: u64::from(in_flight),
            in_flight_peak: self.peak.load(Ordering::Relaxed),
            in_flight_avg: if span_ns > 0 {
                lat_w as f64 / span_ns as f64
            } else {
                0.0
            },
            waiting: u64::from(waiting),
            // Every op with a latency recorded was sampled.
            samples: total,
            weight: self.weight.load(Ordering::Relaxed),
        }
    }
}

// ---------------------------------------------------------------------------
// The gate

/// What the mutex guards.
#[derive(Debug)]
struct Inner {
    ctrl: Controller,
    /// Permits granted to waiters of each class and not yet taken.
    grants: [u32; 2],
    /// The clock at the last grant of each class (for `H`).
    grant_ns: [u64; 2],
    /// The table cache's live gap, once the store attaches it.
    gap_sink: Option<Arc<AtomicU8>>,
    /// `Db::force_io_gap`.
    forced_gap: Option<u8>,
}

struct Shared {
    clock: Option<Arc<dyn IoClock>>,
    /// The controller adapts (`adaptive_io` and a clock).
    adaptive: bool,
    word: AtomicU64,
    limits: AtomicU64,
    /// Writers waiting on background work now (the stall flag, counted).
    stall: AtomicU32,
    closed: AtomicBool,
    inner: Mutex<Inner>,
    cv: [Condvar; 2],
    class: [Counters; 2],
    /// `ops` and `bytes` of the two classes, striped by thread slot.
    stripes: [Stripe; STRIPES],
    /// The controller's mode, published with its limits (the sampling
    /// rule reads it).
    mode: AtomicU8,
    ungated: Counters,
    promotions: AtomicU64,
    /// Foreground user ops finished since the controller last took them
    /// ([`GatedFs::op_done`]; the climb's signal), adaptive mode only.
    ops_pending: AtomicU64,
    /// `P_c` and the live `g` (or the forced one), for lock-free reads.
    compaction_pages: AtomicU32,
    gap: AtomicU8,
    forced_gap: AtomicU16,
    born_ns: u64,
}

impl fmt::Debug for Shared {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Gate")
            .field("adaptive", &self.adaptive)
            .field(
                "word",
                &format_args!("{:#018x}", self.word.load(Ordering::Relaxed)),
            )
            .field("closed", &self.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

/// A permit, held across one call into the inner file. Dropping it (on
/// unwind) releases it.
struct Permit<'a> {
    g: &'a Shared,
    class: IoClass,
    armed: bool,
}

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.g.release(self.class, None, 1);
        }
    }
}

/// How an op got its permit.
struct Admission {
    /// Ops holding permits right after it took its own, itself included.
    n_issue: u32,
    waited: bool,
    /// The clock when the permit was granted to it (if it waited).
    granted_ns: u64,
    /// The word right after it took its permit.
    word: u64,
}

fn mode_code(m: IoMode) -> u8 {
    match m {
        IoMode::Static => 0,
        IoMode::Startup => 1,
        IoMode::Steady => 2,
        IoMode::ProbeMin => 3,
    }
}

const STEADY: u8 = 2;

impl Shared {
    fn now(&self) -> u64 {
        self.clock.as_ref().map_or(0, |c| c.now_ns())
    }

    fn stalled(&self) -> bool {
        self.stall.load(Ordering::Acquire) > 0
    }

    fn admissible(&self, class: IoClass, w: u64) -> bool {
        if self.closed.load(Ordering::Acquire) {
            return true;
        }
        let l = Limits::unpack(self.limits.load(Ordering::Acquire));
        super::control::admit(&l, class, &occupancy(w, self.stalled()), false)
    }

    fn note_peak(&self, class: IoClass, w: u64) {
        let n = u64::from(match class {
            IoClass::Foreground => field(w, 0),
            IoClass::Background => field(w, 16),
        });
        let peak = &self.class[idx(class)].peak;
        // A shared line is written only on a new peak.
        if n > peak.load(Ordering::Relaxed) {
            peak.fetch_max(n, Ordering::Relaxed);
        }
    }

    /// A foreground permit by one `fetch_add`, while the
    /// limits count the foreground rather than limit it (adaptive with no
    /// forced limits, or static). `None` when they limit it, or when the
    /// word shows what admission would wait for (a foreground waiter, a
    /// promoted background waiter while stalled, a count near the field's
    /// top): the permit is then given back and the caller takes the usual
    /// path.
    #[inline]
    fn acquire_fg_fast(&self) -> Option<Admission> {
        let l = Limits::unpack(self.limits.load(Ordering::Acquire));
        if !(l.unlimited || l.fg >= FG_COUNTED) {
            return None;
        }
        let prev = self.word.fetch_add(FG_IN, Ordering::AcqRel);
        let next = prev + FG_IN;
        let room = field(prev, 0) < 0xFFFE && in_flight(prev) < 0xFFFE;
        let clear = l.unlimited
            || self.closed.load(Ordering::Relaxed)
            || (field(prev, 32) == 0 && (field(prev, 48) == 0 || !self.stalled()));
        if room && clear {
            self.note_peak(IoClass::Foreground, next);
            return Some(Admission {
                n_issue: in_flight(next),
                waited: false,
                granted_ns: 0,
                word: next,
            });
        }
        // Give it back (waking any waiter the count held up).
        self.release(IoClass::Foreground, None, 1);
        None
    }

    /// Takes a permit of `class`, waiting if the limits say so.
    fn acquire(&self, class: IoClass) -> Admission {
        if class == IoClass::Foreground {
            if let Some(a) = self.acquire_fg_fast() {
                return a;
            }
        } else if self.stalled() {
            self.promotions.fetch_add(1, Ordering::Relaxed);
        }
        let mut w = self.word.load(Ordering::Acquire);
        while self.admissible(class, w) {
            let next = w + in_inc(class);
            match self
                .word
                .compare_exchange_weak(w, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => {
                    self.note_peak(class, next);
                    return Admission {
                        n_issue: in_flight(next),
                        waited: false,
                        granted_ns: 0,
                        word: next,
                    };
                }
                Err(x) => w = x,
            }
        }
        self.acquire_slow(class)
    }

    fn acquire_slow(&self, class: IoClass) -> Admission {
        let asked = self.now();
        let c = idx(class);
        let mut inner = lock(&self.inner);
        // Admitted, or registered as a waiter, in one compare-and-swap: a
        // release that comes later sees the waiter and wakes it.
        let mut w = self.word.load(Ordering::Acquire);
        loop {
            let go = self.admissible(class, w);
            let next = if go {
                w + in_inc(class)
            } else {
                w + wait_inc(class)
            };
            match self
                .word
                .compare_exchange(w, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) if go => {
                    drop(inner);
                    self.note_peak(class, next);
                    return Admission {
                        n_issue: in_flight(next),
                        waited: false,
                        granted_ns: 0,
                        word: next,
                    };
                }
                Ok(_) => break,
                Err(x) => w = x,
            }
        }
        let granted_ns = loop {
            if inner.grants[c] > 0 {
                inner.grants[c] -= 1;
                break inner.grant_ns[c];
            }
            if self.closed.load(Ordering::Acquire) {
                // Shutdown admits everything: take the permit unasked.
                self.word.fetch_add(
                    in_inc(class).wrapping_sub(wait_inc(class)),
                    Ordering::AcqRel,
                );
                break self.now();
            }
            inner = self.cv[c]
                .wait(inner)
                .unwrap_or_else(PoisonError::into_inner);
        };
        drop(inner);
        let w = self.word.load(Ordering::Acquire);
        self.note_peak(class, w);
        let counters = &self.class[c];
        counters.waits.fetch_add(1, Ordering::Relaxed);
        counters
            .wait_ns
            .fetch_add(self.now().saturating_sub(asked), Ordering::Relaxed);
        Admission {
            n_issue: in_flight(w).max(1),
            waited: true,
            granted_ns,
            word: w,
        }
    }

    /// Grants permits to waiters while the controller admits one. Mutex
    /// held.
    fn wake_locked(&self, inner: &mut Inner) {
        loop {
            let w = self.word.load(Ordering::Acquire);
            if waiting(w) == 0 {
                return;
            }
            let o = occupancy(w, self.stalled());
            let class = if self.closed.load(Ordering::Acquire) {
                if o.fg_waiting > 0 {
                    IoClass::Foreground
                } else {
                    IoClass::Background
                }
            } else {
                match wake_class(&gate_limits(self.adaptive, &inner.ctrl), &o) {
                    Some(c) => c,
                    None => return,
                }
            };
            let next = w.wrapping_add(in_inc(class).wrapping_sub(wait_inc(class)));
            if self
                .word
                .compare_exchange(w, next, Ordering::AcqRel, Ordering::Acquire)
                .is_err()
            {
                continue;
            }
            let c = idx(class);
            inner.grants[c] += 1;
            inner.grant_ns[c] = self.now();
            self.cv[c].notify_one();
        }
    }

    /// After the controller may have changed: publishes its limits, `P_c`
    /// and `g`. Mutex held.
    fn publish(&self, inner: &Inner) {
        self.limits.store(
            gate_limits(self.adaptive, &inner.ctrl).pack(),
            Ordering::Release,
        );
        self.mode
            .store(mode_code(inner.ctrl.mode()), Ordering::Relaxed);
        self.compaction_pages
            .store(inner.ctrl.compaction_read_pages(), Ordering::Relaxed);
        let g = inner.forced_gap.unwrap_or(inner.ctrl.gap());
        if self.gap.swap(g, Ordering::Relaxed) != g
            && let Some(sink) = &inner.gap_sink
        {
            sink.store(g, Ordering::Relaxed);
        }
    }

    /// Gives a permit back; feeds `sample` (its `n_d` filled in here),
    /// standing for `weight` ops, to an adaptive controller, with the user
    /// ops finished since the last sample; wakes waiters.
    fn release(&self, class: IoClass, sample: Option<Sample>, weight: u32) {
        let w = self.word.fetch_sub(in_inc(class), Ordering::AcqRel);
        let feed = self.adaptive && sample.is_some();
        if !feed && waiting(w) == 0 {
            return;
        }
        let mut inner = lock(&self.inner);
        if let Some(mut s) = sample.filter(|_| self.adaptive) {
            s.in_flight_done = in_flight(w).max(1);
            let rounds = inner.ctrl.rounds();
            // The user ops finished since the last sample, before this
            // read's completion (`Controller::on_op` follows the
            // `on_complete` of an op's last read): this thread's batch
            // first.
            self.flush_ops_here();
            let ops = self.ops_pending.swap(0, Ordering::Relaxed);
            if ops > 0 {
                inner.ctrl.on_ops(IoClass::Foreground, ops);
            }
            inner.ctrl.on_complete_weighted(&s, weight);
            if inner.ctrl.rounds() != rounds {
                self.publish(&inner);
            }
        }
        self.wake_locked(&mut inner);
    }

    /// Hands this thread's batch of user ops to this gate, if it is this
    /// gate's.
    fn flush_ops_here(&self) {
        let _ = OPS.try_with(|b| {
            if let Ok(mut b) = b.try_borrow_mut()
                && std::ptr::eq(b.gate.as_ptr(), self)
            {
                let n = std::mem::take(&mut b.n);
                if n > 0 {
                    self.ops_pending.fetch_add(n, Ordering::Relaxed);
                }
            }
        });
    }

    /// Whether this op is sampled (notes at the top, "Sampling"), and the weight
    /// its sample carries: 1 for a background op; for a foreground read,
    /// the reads its stripe's countdown held when the sample swapped it to
    /// 0 (this read included). A read whose count a concurrent sample took
    /// first is carried by that sample, and is not sampled.
    #[inline]
    fn sampling(&self, class: IoClass, adm: &Admission) -> (bool, u32) {
        #[cfg(gluon_canary)]
        if canary_is(super::control::canary::Canary::GNeverSamples) {
            return (false, 1);
        }
        if class == IoClass::Background {
            return (true, 1);
        }
        let always =
            adm.waited || field(adm.word, 16) > 0 || self.mode.load(Ordering::Relaxed) != STEADY;
        let since = &self.stripes[stripe_index()].since;
        let n = since.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
        if !always && n < FG_SAMPLE {
            return (false, 1);
        }
        match since.swap(0, Ordering::Relaxed) {
            0 => (false, 1),
            w => (true, w),
        }
    }

    /// Runs one gated op of `kind` moving `bytes` bytes.
    fn op<R>(&self, kind: IoKind, bytes: u64, f: impl FnOnce() -> io::Result<R>) -> io::Result<R> {
        // Table writes take background permits, whatever the thread.
        let class = match kind {
            IoKind::Read => current_class(),
            IoKind::Write => IoClass::Background,
        };
        let adm = self.acquire(class);
        let mut permit = Permit {
            g: self,
            class,
            armed: true,
        };
        let (sampled, weight) = self.sampling(class, &adm);
        let issue = if sampled { self.now() } else { 0 };
        let r = f();
        let c = idx(class);
        #[cfg(gluon_canary)]
        let count = sampled || !canary_is(super::control::canary::Canary::GCountsSampledOnly);
        #[cfg(not(gluon_canary))]
        let count = true;
        if count {
            let st = &self.stripes[stripe_index()];
            st.ops[c].fetch_add(1, Ordering::Relaxed);
            st.bytes[c].fetch_add(bytes, Ordering::Relaxed);
        }
        let mut done = 0;
        if sampled {
            done = self.now();
            self.class[c].latency(done.saturating_sub(issue), weight);
        }
        #[cfg(gluon_canary)]
        if r.is_err()
            && super::control::canary::planted()
                == Some(super::control::canary::Canary::LeakPermitOnErr)
        {
            permit.armed = false;
            return r;
        }
        permit.armed = false;
        let sample = (sampled && r.is_ok()).then(|| Sample {
            class,
            kind,
            pages: u32::try_from(bytes.div_ceil(PAGE)).unwrap_or(u32::MAX),
            latency_ns: done.saturating_sub(issue),
            done_ns: done,
            in_flight_issue: adm.n_issue,
            in_flight_done: 0,
            waited: adm.waited,
            handoff_ns: if adm.waited {
                issue.saturating_sub(adm.granted_ns)
            } else {
                0
            },
        });
        self.release(class, sample, weight);
        r
    }
}

/// An `Fs` that gates every table read and table write hand-over of
/// `inner` and forwards every method.
#[doc(hidden)]
#[derive(Debug)]
pub struct GatedFs {
    inner: Arc<dyn Fs>,
    g: Arc<Shared>,
}

impl GatedFs {
    /// Wraps `inner`. Adaptive if `cfg.adaptive` and `inner.io_clock()` is
    /// `Some`; static otherwise.
    pub fn new(inner: Arc<dyn Fs>, cfg: ControlConfig) -> GatedFs {
        let clock = inner.io_clock();
        let adaptive = cfg.adaptive && clock.is_some();
        let ctrl = Controller::new(ControlConfig { adaptive, ..cfg });
        let mode = mode_code(ctrl.mode());
        let born_ns = clock.as_ref().map_or(0, |c| c.now_ns());
        let g = Shared {
            clock,
            adaptive,
            word: AtomicU64::new(0),
            limits: AtomicU64::new(gate_limits(adaptive, &ctrl).pack()),
            stall: AtomicU32::new(0),
            closed: AtomicBool::new(false),
            compaction_pages: AtomicU32::new(ctrl.compaction_read_pages()),
            gap: AtomicU8::new(ctrl.gap()),
            forced_gap: AtomicU16::new(NO_GAP),
            inner: Mutex::new(Inner {
                ctrl,
                grants: [0; 2],
                grant_ns: [0; 2],
                gap_sink: None,
                forced_gap: None,
            }),
            cv: [Condvar::new(), Condvar::new()],
            class: [Counters::default(), Counters::default()],
            stripes: std::array::from_fn(|_| Stripe::default()),
            mode: AtomicU8::new(mode),
            ungated: Counters::default(),
            promotions: AtomicU64::new(0),
            ops_pending: AtomicU64::new(0),
            born_ns,
        };
        GatedFs {
            inner,
            g: Arc::new(g),
        }
    }

    /// The stats: the controller's and the per-class counters.
    pub fn stats(&self) -> IoStats {
        let (mut s, forced) = {
            let inner = lock(&self.g.inner);
            (inner.ctrl.stats(), inner.forced_gap)
        };
        if let Some(gap) = forced {
            s.gap = gap;
        }
        s.promotions = self.g.promotions.load(Ordering::Relaxed);
        let w = self.g.word.load(Ordering::Acquire);
        let span = self.g.now().saturating_sub(self.g.born_ns);
        s.fg = self.g.class[0].stats(field(w, 0), field(w, 32), span);
        s.bg = self.g.class[1].stats(field(w, 16), field(w, 48), span);
        // `ops` and `bytes` from the stripes.
        for (c, cs) in [&mut s.fg, &mut s.bg].into_iter().enumerate() {
            cs.ops = 0;
            cs.bytes = 0;
            for st in &self.g.stripes {
                cs.ops += st.ops[c].load(Ordering::Relaxed);
                cs.bytes += st.bytes[c].load(Ordering::Relaxed);
            }
        }
        s.ungated = self.g.ungated.stats(0, 0, 0);
        s
    }

    /// `n` user ops finished on this thread (the `g` climb counts foreground
    /// ops per clock ns). Counted only in adaptive mode and in the foreground
    /// class. G: batched per thread, so the controller sees them at most
    /// `OPS_BATCH` ops late per thread: at the thread's next sample, at
    /// `OPS_BATCH` ops, when the thread turns to another gate, or at its exit.
    pub fn op_done(&self, n: u64) {
        if !(self.g.adaptive && current_class() == IoClass::Foreground) {
            return;
        }
        let batched = OPS.try_with(|b| {
            let Ok(mut b) = b.try_borrow_mut() else {
                return false;
            };
            if !std::ptr::eq(b.gate.as_ptr(), Arc::as_ptr(&self.g)) {
                b.flush();
                b.gate = Arc::downgrade(&self.g);
            }
            b.n = b.n.saturating_add(n);
            if b.n >= OPS_BATCH {
                let k = std::mem::take(&mut b.n);
                self.g.ops_pending.fetch_add(k, Ordering::Relaxed);
            }
            true
        });
        if batched != Ok(true) {
            self.g.ops_pending.fetch_add(n, Ordering::Relaxed);
        }
    }

    /// The last 64 rounds, oldest first.
    pub fn trace(&self) -> Vec<IoRound> {
        lock(&self.g.inner).ctrl.trace()
    }

    /// Wakes every waiter and admits everything from now on ("Shutdown").
    pub fn close(&self) {
        self.g.closed.store(true, Ordering::Release);
        let mut inner = lock(&self.g.inner);
        self.g.wake_locked(&mut inner);
        drop(inner);
        for cv in &self.g.cv {
            cv.notify_all();
        }
    }

    /// Overrides `T` and `B` (`testing::force_limits`); `None` clears the
    /// override.
    pub fn force_limits(&self, limits: Option<(u32, u32)>) {
        let mut inner = lock(&self.g.inner);
        inner.ctrl.force_limits(limits);
        self.g.publish(&inner);
        self.g.wake_locked(&mut inner);
    }

    /// Raises (`true`) or lowers the stall flag: while raised, background
    /// ops rank as foreground ("Stall promotion"). Calls nest: the flag is up
    /// while more raises than lowers have been made (several writers may wait
    /// at once).
    pub fn set_stalled(&self, stalled: bool) {
        if stalled {
            self.g.stall.fetch_add(1, Ordering::AcqRel);
        } else {
            let mut n = self.g.stall.load(Ordering::Acquire);
            while n > 0 {
                match self.g.stall.compare_exchange_weak(
                    n,
                    n - 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(x) => n = x,
                }
            }
        }
        if waiting(self.g.word.load(Ordering::Acquire)) > 0 {
            let mut inner = lock(&self.g.inner);
            self.g.wake_locked(&mut inner);
        }
    }

    /// `P_c`: the compaction read size in pages, within [16, 64].
    pub(crate) fn compaction_read_pages(&self) -> u32 {
        self.g.compaction_pages.load(Ordering::Relaxed)
    }

    /// The live `g` (the forced one while forced).
    pub(crate) fn gap(&self) -> u8 {
        let f = self.g.forced_gap.load(Ordering::Relaxed);
        if f == NO_GAP {
            self.g.gap.load(Ordering::Relaxed)
        } else {
            f as u8
        }
    }

    /// Makes `cell` (the table cache's gap, which every table reads per
    /// operation) follow the live `g` from now on.
    pub(crate) fn attach_gap(&self, cell: Arc<AtomicU8>) {
        let mut inner = lock(&self.g.inner);
        cell.store(self.gap(), Ordering::Relaxed);
        inner.gap_sink = Some(cell);
    }

    /// Forces the live gap to `gap` (test hook), or lets the controller
    /// set it again (`None`).
    pub(crate) fn force_gap(&self, gap: Option<u8>) {
        let mut inner = lock(&self.g.inner);
        inner.forced_gap = gap;
        self.g
            .forced_gap
            .store(gap.map_or(NO_GAP, u16::from), Ordering::Relaxed);
        let g = gap.unwrap_or(inner.ctrl.gap());
        self.g.gap.store(g, Ordering::Relaxed);
        if let Some(sink) = &inner.gap_sink {
            sink.store(g, Ordering::Relaxed);
        }
    }

    fn file_name_is_table(path: &Path) -> bool {
        is_table_path(path)
    }
}

// ---------------------------------------------------------------------------
// Files

/// A table file's reads, gated.
#[derive(Debug)]
struct GatedRead {
    inner: Arc<dyn ReadableFile>,
    g: Arc<Shared>,
}

impl ReadableFile for GatedRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let n = buf.len() as u64;
        self.g
            .op(IoKind::Read, n, || self.inner.read_exact_at(offset, buf))
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.g.op(IoKind::Read, len as u64, || {
            self.inner.read_block(offset, len, spare)
        })
    }
    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        let n = head.len().saturating_add(len) as u64;
        self.g.op(IoKind::Read, n, || {
            self.inner.read_split(offset, head, out, len)
        })
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// Any other file's reads, counted.
#[derive(Debug)]
struct CountedRead {
    inner: Arc<dyn ReadableFile>,
    g: Arc<Shared>,
}

impl ReadableFile for CountedRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.g.ungated.op(buf.len() as u64);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.g.ungated.op(len as u64);
        self.inner.read_block(offset, len, spare)
    }
    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        self.g.ungated.op(head.len().saturating_add(len) as u64);
        self.inner.read_split(offset, head, out, len)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// A table file's writes: its hand-overs gated.
#[derive(Debug)]
struct GatedWrite {
    inner: Box<dyn WritableFile>,
    g: Arc<Shared>,
    /// Bytes appended since the last hand-over, by `StdFs`'s buffer rule.
    since: u64,
    /// Bytes appended since the last gated op (what it hands over).
    pending: u64,
}

impl WritableFile for GatedWrite {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let n = data.len() as u64;
        self.pending += n;
        if self.since + n > HANDOVER_BYTES {
            self.since = if n >= HANDOVER_BYTES { 0 } else { n };
            let bytes = std::mem::take(&mut self.pending);
            let inner = &mut self.inner;
            self.g.op(IoKind::Write, bytes, || inner.append(data))
        } else {
            self.since += n;
            self.inner.append(data)
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        self.since = 0;
        let bytes = std::mem::take(&mut self.pending);
        let inner = &mut self.inner;
        self.g.op(IoKind::Write, bytes, || inner.flush())
    }
    fn sync(&mut self) -> io::Result<()> {
        self.since = 0;
        let bytes = std::mem::take(&mut self.pending);
        let inner = &mut self.inner;
        self.g.op(IoKind::Write, bytes, || inner.sync())
    }
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        // No data goes to the device.
        self.inner.preallocate(len)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

/// Any other file's writes, counted.
#[derive(Debug)]
struct CountedWrite {
    inner: Box<dyn WritableFile>,
    g: Arc<Shared>,
}

impl WritableFile for CountedWrite {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.g.ungated.op(data.len() as u64);
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.g.ungated.op(0);
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.g.ungated.op(0);
        self.inner.sync()
    }
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        // One op of 0 bytes: no data goes to the device.
        self.g.ungated.op(0);
        self.inner.preallocate(len)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for GatedFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let inner = self.inner.create(path)?;
        let g = Arc::clone(&self.g);
        Ok(if GatedFs::file_name_is_table(path) {
            Box::new(GatedWrite {
                inner,
                g,
                since: 0,
                pending: 0,
            })
        } else {
            Box::new(CountedWrite { inner, g })
        })
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        let g = Arc::clone(&self.g);
        Ok(if GatedFs::file_name_is_table(path) {
            Arc::new(GatedRead { inner, g })
        } else {
            Arc::new(CountedRead { inner, g })
        })
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn hard_link(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.hard_link(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
    fn simulated(&self) -> bool {
        self.inner.simulated()
    }
}
