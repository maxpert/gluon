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
use std::time::Instant;

use gluon_storage::{Db, Error, Result};

use crate::counting_fs::{CountingFs, IoCounts};
use crate::engine::{Engine, IoProbe};
use crate::histogram::{LatencyHistogram, LatencySummary};
use crate::runner::{OpCounts, exec_op, io_delta};
use crate::workload::Op;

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
    ended: Instant,
}

fn work<'a, E: Engine + ?Sized>(
    db: &E,
    ops: impl Iterator<Item = &'a Op>,
    timed: bool,
) -> Result<Done> {
    let mut counts = OpCounts::default();
    let mut hist = LatencyHistogram::new();
    for op in ops {
        if timed {
            let t = Instant::now();
            exec_op(db, op, &mut counts)?;
            hist.record(t.elapsed().as_nanos() as u64);
        } else {
            exec_op(db, op, &mut counts)?;
        }
    }
    Ok(Done {
        counts,
        hist,
        ended: Instant::now(),
    })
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
pub fn run_threaded(
    db: &Db,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &CountingFs,
) -> Result<ThreadedReport> {
    run_threaded_engine(db, reads, writes, threads, io)
}

/// [`run_threaded`] over any [`Engine`], with I/O from any [`IoProbe`].
pub fn run_threaded_engine<E: Engine + ?Sized, P: IoProbe + ?Sized>(
    db: &E,
    reads: Vec<Op>,
    writes: Vec<Op>,
    threads: Threads,
    io: &P,
) -> Result<ThreadedReport> {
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

    let barrier = Barrier::new(n + m + 1);
    let io_before = io.counts();
    let reads = &reads;
    let (start, results) = std::thread::scope(|scope| {
        let barrier = &barrier;
        let mut handles = Vec::with_capacity(n + m);
        for r in 0..n {
            handles.push(scope.spawn(move || {
                barrier.wait();
                work(db, reads.iter().skip(r).step_by(n), true)
            }));
        }
        for share in &shares {
            handles.push(scope.spawn(move || {
                barrier.wait();
                work(db, share.iter().copied(), false)
            }));
        }
        barrier.wait();
        let start = Instant::now();
        let results: Vec<Result<Done>> = handles
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| Err(Error::Io(io::Error::other("bench thread panicked"))))
            })
            .collect();
        (start, results)
    });
    let io_after = io.counts();

    let mut done = Vec::with_capacity(results.len());
    for r in results {
        done.push(r?);
    }
    let end = done.iter().map(|d| d.ended).max().unwrap_or(start);
    let elapsed_ns = (end.saturating_duration_since(start).as_nanos() as u64).max(1);

    let mut read_counts = OpCounts::default();
    let mut write_counts = OpCounts::default();
    let mut hist = LatencyHistogram::new();
    let mut reader_ops = Vec::with_capacity(n);
    let mut writer_ops = Vec::with_capacity(m);
    for (i, d) in done.iter().enumerate() {
        if i < n {
            sum(&mut read_counts, &d.counts);
            hist.merge(&d.hist);
            reader_ops.push(d.counts.ops);
        } else {
            sum(&mut write_counts, &d.counts);
            writer_ops.push(d.counts.ops);
        }
    }
    let per_sec = |ops: u64| ops as f64 * 1e9 / elapsed_ns as f64;
    Ok(ThreadedReport {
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
    })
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
