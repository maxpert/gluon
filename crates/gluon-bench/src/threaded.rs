//! The multi-threaded runner: N reader threads and M writer threads over
//! one `Db` (slice 007 requirement 5, acceptance criterion 5).
//!
//! Contract (pinned by `tests/threaded.rs`):
//!
//! - **Readers.** `reads` may hold only [`Op::Read`], [`Op::Scan`] and
//!   [`Op::ScanAll`]. Reader `r` executes `reads[i]` for every `i` with
//!   `i % readers == r`, in order, so `reader_ops[r]` is the size of that
//!   share.
//! - **Writers.** `writes` may hold only [`Op::Insert`], [`Op::Update`] and
//!   [`Op::ReadModifyWrite`]. Each write goes to the writer chosen by a
//!   deterministic function of its key alone, and each writer executes its
//!   share in stream order. So every key's writes keep their order, and the
//!   final store state is the same for any reader and writer count.
//!   Writers run their whole share; they do not stop when the readers end.
//! - Any other op kind, `readers == 0` with reads, or `writers == 0` with
//!   writes, is `Error::InvalidArgument`, and nothing is executed.
//! - Each op executes as in [`crate::runner::run`]. Threads start together;
//!   `elapsed_ns` runs from the start to the last thread's end, and `io` is
//!   the counting `Fs`'s change over that window.
//! - **Throughput** is ops per second of wall time:
//!   `read_ops_per_sec = read_counts.ops / elapsed`, and likewise for
//!   writes. Scaling uses the read throughput.
//! - **Scaling efficiency** at N readers is `throughput(N) / (N ×
//!   throughput(1))`.
//!
//! The thread counts are parameters, never constants of one machine
//! (`the design notes`, no machine-specific tuning).

use std::fmt::Write as _;
use std::io;
use std::sync::Barrier;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use gluon_storage::{Db, Error, Result};

use crate::counting_fs::{CountingFs, IoCounts};
use crate::engine::{Engine, IoProbe};
use crate::histogram::{LatencyHistogram, LatencySummary};
use crate::runner::{OpCounts, QueryReads, exec_op, io_delta};
use crate::workload::{Op, Workload, WorkloadSpec, generate};

/// Reader and writer thread counts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Threads {
    /// Reader threads.
    pub readers: usize,
    /// Writer threads.
    pub writers: usize,
}

/// The outcome of [`run_threaded`].
#[derive(Debug, Clone, PartialEq)]
pub struct ThreadedReport {
    /// Reader threads.
    pub readers: usize,
    /// Writer threads.
    pub writers: usize,
    /// Ops each reader executed; `readers` entries.
    pub reader_ops: Vec<u64>,
    /// Ops each writer executed; `writers` entries.
    pub writer_ops: Vec<u64>,
    /// Result counts summed over the readers.
    pub read_counts: OpCounts,
    /// Result counts summed over the writers.
    pub write_counts: OpCounts,
    /// I/O during the run.
    pub io: IoCounts,
    /// Wall time from the start to the last thread's end.
    pub elapsed_ns: u64,
    /// `read_counts.ops` per second of `elapsed_ns`.
    pub read_ops_per_sec: f64,
    /// `write_counts.ops` per second of `elapsed_ns`.
    pub write_ops_per_sec: f64,
    /// Latency percentiles of the readers' ops.
    pub read_latency: LatencySummary,
}

/// Splits an op stream into its reads (`Read`, `Scan`, `ScanAll`) and its
/// writes (`Insert`, `Update`, `ReadModifyWrite`), each in stream order.
pub fn split_ops(ops: impl IntoIterator<Item = Op>) -> (Vec<Op>, Vec<Op>) {
    let mut reads = Vec::new();
    let mut writes = Vec::new();
    for op in ops {
        if is_read(&op) {
            reads.push(op);
        } else {
            writes.push(op);
        }
    }
    (reads, writes)
}

fn is_read(op: &Op) -> bool {
    matches!(op, Op::Read { .. } | Op::Scan { .. } | Op::ScanAll)
}

fn is_write(op: &Op) -> bool {
    matches!(
        op,
        Op::Insert { .. } | Op::Update { .. } | Op::ReadModifyWrite { .. }
    )
}

/// The writer that owns `key`: FNV-1a of the key bytes, modulo the writer
/// count. A function of the key alone, so one key's writes stay on one
/// thread, in order.
fn writer_of(key: &[u8], writers: usize) -> usize {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in key {
        h = (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01B3);
    }
    (h % writers as u64) as usize
}

fn write_key(op: &Op) -> &[u8] {
    match op {
        Op::Insert { key, .. } | Op::Update { key, .. } | Op::ReadModifyWrite { key, .. } => key,
        // Validated away before any thread starts.
        _ => &[],
    }
}

/// What one thread did.
struct Done {
    counts: OpCounts,
    hist: LatencyHistogram,
    query: QueryReads,
    span: Span,
}

/// When a thread was busy, in nanoseconds after the common start: from its
/// first op's start to its last op's end (both 0 for a thread with no ops).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Span {
    /// First op started.
    pub start_ns: u64,
    /// Last op ended.
    pub end_ns: u64,
}

/// What [`run_threaded_detailed`] reports beyond [`ThreadedReport`] (whose
/// fields the frozen tests construct, so it cannot grow).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ThreadedDetail {
    /// Each reader's active span.
    pub reader_spans: Vec<Span>,
    /// Each writer's active span.
    pub writer_spans: Vec<Span>,
    /// Read ops done inside `get` and `scan` calls, all threads.
    pub query_read_ops: u64,
    /// Bytes of those reads.
    pub query_read_bytes: u64,
}

fn union(spans: &[Span]) -> Option<Span> {
    let mut live = spans.iter().filter(|s| s.end_ns > s.start_ns);
    let first = *live.next()?;
    Some(live.fold(first, |u, s| Span {
        start_ns: u.start_ns.min(s.start_ns),
        end_ns: u.end_ns.max(s.end_ns),
    }))
}

impl ThreadedDetail {
    /// The share of the readers' window (earliest reader start to latest
    /// reader end) that the writers' window overlaps; `None` without both.
    pub fn writer_coverage(&self) -> Option<f64> {
        let r = union(&self.reader_spans)?;
        let w = union(&self.writer_spans)?;
        let overlap = r
            .end_ns
            .min(w.end_ns)
            .saturating_sub(r.start_ns.max(w.start_ns));
        Some(overlap as f64 / (r.end_ns - r.start_ns) as f64)
    }
}

/// Seed offset of the writer's own op stream (review 1, H3): without it the
/// writer replays the readers' random draws and writes the keys they read.
pub const WRITER_SEED_XOR: u64 = 0x5752_4954_4552_5EED;

/// `count` puts for a writer: `fillrandom` over `spec`'s key space with its
/// own seed, so its keys are independent of the readers'.
pub fn writer_stream(spec: &WorkloadSpec, count: u64) -> Vec<Op> {
    let spec = WorkloadSpec {
        seed: spec.seed ^ WRITER_SEED_XOR,
        op_count: count,
        ..spec.clone()
    };
    generate(Workload::FillRandom, &spec).collect()
}

/// Reader ops between updates of the shared progress counter.
const PROGRESS_BATCH: u64 = 16;
/// How long a writer that is ahead of the readers sleeps before looking again.
const PACE_SLEEP: Duration = Duration::from_micros(20);

/// Progress of the readers, which paces the writers.
struct Pace {
    /// Reader ops done (updated in batches).
    reads_done: AtomicU64,
    /// Readers that have returned, with or without error.
    readers_finished: AtomicUsize,
    readers: usize,
    /// Total reader ops.
    reads_total: u64,
}

impl Pace {
    /// Blocks until the readers have done enough that writer op `k` of a
    /// share of `share` ops may start: `k / share` of the reads. Returns at
    /// once when every reader has finished, so a writer always completes.
    fn wait_for(&self, k: u64, share: u64) {
        let need = (u128::from(k) * u128::from(self.reads_total) / u128::from(share.max(1))) as u64;
        while self.reads_done.load(Ordering::Relaxed) < need
            && self.readers_finished.load(Ordering::Acquire) < self.readers
        {
            std::thread::sleep(PACE_SLEEP);
        }
    }
}

fn ns_since(start: Instant, t: Instant) -> u64 {
    t.saturating_duration_since(start).as_nanos() as u64
}

fn work<'a, E: Engine + ?Sized>(
    db: &E,
    ops: impl ExactSizeIterator<Item = &'a Op>,
    start: Instant,
    role: Role<'_>,
) -> Result<Done> {
    let mut counts = OpCounts::default();
    let mut q = QueryReads::default();
    let mut hist = LatencyHistogram::new();
    let share = ops.len() as u64;
    let (mut first, mut last) = (None, start);
    let mut batch = 0u64;
    let result: Result<()> = (|| {
        for (k, op) in ops.enumerate() {
            if let Role::Writer(pace) = role {
                pace.wait_for(k as u64, share);
            }
            let t = Instant::now();
            first.get_or_insert(t);
            exec_op(db, op, &mut counts, &mut q)?;
            let end = Instant::now();
            last = end;
            if let Role::Reader(pace) = role {
                hist.record(end.duration_since(t).as_nanos() as u64);
                batch += 1;
                if batch == PROGRESS_BATCH {
                    pace.reads_done.fetch_add(batch, Ordering::Relaxed);
                    batch = 0;
                }
            }
        }
        Ok(())
    })();
    if let Role::Reader(pace) = role {
        pace.reads_done.fetch_add(batch, Ordering::Relaxed);
        pace.readers_finished.fetch_add(1, Ordering::Release);
    }
    result?;
    let span = first.map_or(Span::default(), |f| Span {
        start_ns: ns_since(start, f),
        end_ns: ns_since(start, last),
    });
    Ok(Done {
        counts,
        hist,
        query: q,
        span,
    })
}

#[derive(Clone, Copy)]
enum Role<'a> {
    Reader(&'a Pace),
    Writer(&'a Pace),
}

fn sum(into: &mut OpCounts, c: &OpCounts) {
    into.ops += c.ops;
    into.reads += c.reads;
    into.read_hits += c.read_hits;
    into.writes += c.writes;
    into.scans += c.scans;
    into.scanned_entries += c.scanned_entries;
}

/// Runs `reads` on `threads.readers` threads and `writes` on
/// `threads.writers` threads, concurrently, against `db`.
///
/// Decisions: threads are scoped (`std::thread::scope`), so none outlives
/// the call; if a thread fails, the others still run their shares and the
/// first error (readers first, then writers, by index) is returned; a
/// panicking thread is reported as an I/O error.
///
/// **Pacing** (review 1, H1): writer op `k` of a share of `S` ops does not
/// start until the readers have done `k / S` of their ops, so the writer is
/// active across the whole reader window at the workload's write ratio,
/// whatever the reader count. Pacing only delays: every writer still runs
/// its whole share, and the final state does not change.
pub fn run_threaded(
    db: &Db,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &CountingFs,
) -> Result<ThreadedReport> {
    run_threaded_detailed(db, reads, writes, threads, io).map(|(r, _)| r)
}

/// [`run_threaded`] over any [`Engine`], with I/O from any [`IoProbe`].
pub fn run_threaded_engine<E: Engine + ?Sized, P: IoProbe + ?Sized>(
    db: &E,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &P,
) -> Result<ThreadedReport> {
    run_threaded_engine_detailed(db, reads, writes, threads, io).map(|(r, _)| r)
}

/// [`run_threaded`], plus each thread's active span and the query reads.
pub fn run_threaded_detailed(
    db: &Db,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &CountingFs,
) -> Result<(ThreadedReport, ThreadedDetail)> {
    run_threaded_engine_detailed(db, reads, writes, threads, io)
}

/// [`run_threaded_detailed`] over any [`Engine`] and [`IoProbe`].
pub fn run_threaded_engine_detailed<E: Engine + ?Sized, P: IoProbe + ?Sized>(
    db: &E,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &P,
) -> Result<(ThreadedReport, ThreadedDetail)> {
    if let Some(op) = reads.iter().find(|op| !is_read(op)) {
        return Err(Error::InvalidArgument(format!(
            "a write among the reads: {op:?}"
        )));
    }
    if let Some(op) = writes.iter().find(|op| !is_write(op)) {
        return Err(Error::InvalidArgument(format!(
            "a read among the writes: {op:?}"
        )));
    }
    if threads.readers == 0 && !reads.is_empty() {
        return Err(Error::InvalidArgument("reads need a reader".to_string()));
    }
    if threads.writers == 0 && !writes.is_empty() {
        return Err(Error::InvalidArgument("writes need a writer".to_string()));
    }

    let (n, m) = (threads.readers, threads.writers);
    let mut shares: Vec<Vec<&Op>> = vec![Vec::new(); m];
    for op in &writes {
        shares[writer_of(write_key(op), m)].push(op);
    }
    let mut read_shares: Vec<Vec<&Op>> = vec![Vec::new(); n];
    for (i, op) in reads.iter().enumerate() {
        read_shares[i % n].push(op);
    }

    let pace = Pace {
        reads_done: AtomicU64::new(0),
        readers_finished: AtomicUsize::new(0),
        readers: n,
        reads_total: reads.len() as u64,
    };
    let barrier = Barrier::new(n + m + 1);
    let io_before = io.counts();
    let start_cell: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();
    let (start, results) = std::thread::scope(|scope| {
        let (barrier, pace, start_cell) = (&barrier, &pace, &start_cell);
        let mut handles = Vec::with_capacity(n + m);
        for share in &read_shares {
            handles.push(scope.spawn(move || {
                barrier.wait();
                let start = *start_cell.get_or_init(Instant::now);
                work(db, share.iter().copied(), start, Role::Reader(pace))
            }));
        }
        for share in &shares {
            handles.push(scope.spawn(move || {
                barrier.wait();
                let start = *start_cell.get_or_init(Instant::now);
                work(db, share.iter().copied(), start, Role::Writer(pace))
            }));
        }
        barrier.wait();
        let start = *start_cell.get_or_init(Instant::now);
        let results: Vec<Result<Done>> = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Error::Io(io::Error::other("bench thread panicked"))))
            })
            .collect();
        (start, results)
    });
    let _ = start;
    let io_after = io.counts();

    let mut done = Vec::with_capacity(results.len());
    for r in results {
        done.push(r?);
    }
    let elapsed_ns = done.iter().map(|d| d.span.end_ns).max().unwrap_or(0).max(1);

    let mut read_counts = OpCounts::default();
    let mut write_counts = OpCounts::default();
    let mut hist = LatencyHistogram::new();
    let mut reader_ops = Vec::with_capacity(n);
    let mut writer_ops = Vec::with_capacity(m);
    let mut detail = ThreadedDetail::default();
    for (i, d) in done.iter().enumerate() {
        detail.query_read_ops += d.query.ops;
        detail.query_read_bytes += d.query.bytes;
        if i < n {
            sum(&mut read_counts, &d.counts);
            hist.merge(&d.hist);
            reader_ops.push(d.counts.ops);
            detail.reader_spans.push(d.span);
        } else {
            sum(&mut write_counts, &d.counts);
            writer_ops.push(d.counts.ops);
            detail.writer_spans.push(d.span);
        }
    }
    let per_sec = |ops: u64| ops as f64 * 1e9 / elapsed_ns as f64;
    let report = ThreadedReport {
        readers: n,
        writers: m,
        reader_ops,
        writer_ops,
        read_ops_per_sec: per_sec(read_counts.ops),
        write_ops_per_sec: per_sec(write_counts.ops),
        read_counts,
        write_counts,
        io: io_delta(io_after, io_before),
        elapsed_ns,
        read_latency: hist.summary(),
    };
    Ok((report, detail))
}

/// `throughput_n / (n × throughput_1)`; `None` when `n == 0` or
/// `throughput_1` is not a positive finite number.
pub fn scaling_efficiency(throughput_n: f64, n: usize, throughput_1: f64) -> Option<f64> {
    if n == 0 || !throughput_1.is_finite() || throughput_1 <= 0.0 {
        return None;
    }
    Some(throughput_n / (n as f64 * throughput_1))
}

/// One row of a reader-scaling table.
#[derive(Debug, Clone, PartialEq)]
pub struct ScalingRow {
    /// Reader threads.
    pub readers: usize,
    /// Writer threads.
    pub writers: usize,
    /// Read throughput, ops per second.
    pub read_ops_per_sec: f64,
    /// [`scaling_efficiency`] against the row with one reader and the same
    /// writer count; `None` if there is no such row.
    pub efficiency: Option<f64>,
}

/// One row per report, in input order.
pub fn scaling_rows(reports: &[ThreadedReport]) -> Vec<ScalingRow> {
    reports
        .iter()
        .map(|r| {
            let base = reports
                .iter()
                .find(|b| b.readers == 1 && b.writers == r.writers);
            ScalingRow {
                readers: r.readers,
                writers: r.writers,
                read_ops_per_sec: r.read_ops_per_sec,
                efficiency: base.and_then(|b| {
                    scaling_efficiency(r.read_ops_per_sec, r.readers, b.read_ops_per_sec)
                }),
            }
        })
        .collect()
}

/// A human-readable table: a header, then a row per [`ScalingRow`].
pub fn format_scaling(rows: &[ScalingRow]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:>7} {:>7} {:>14} {:>11}",
        "readers", "writers", "read_ops/s", "efficiency"
    );
    for r in rows {
        let eff = match r.efficiency {
            Some(e) => format!("{:.1}%", e * 100.0),
            None => "-".to_string(),
        };
        let _ = writeln!(
            out,
            "{:>7} {:>7} {:>14.0} {:>11}",
            r.readers, r.writers, r.read_ops_per_sec, eff
        );
    }
    out
}
