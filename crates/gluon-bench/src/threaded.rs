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

use gluon_storage::{Db, Result};

use crate::counting_fs::{CountingFs, IoCounts};
use crate::histogram::LatencySummary;
use crate::runner::OpCounts;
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
pub fn split_ops(_ops: impl IntoIterator<Item = Op>) -> (Vec<Op>, Vec<Op>) {
    todo!("slice 007: split ops")
}

/// Runs `reads` on `threads.readers` threads and `writes` on
/// `threads.writers` threads, concurrently, against `db`.
pub fn run_threaded(
    _db: &Db,
    _reads: Vec<Op>,
    _writes: Vec<Op>,
    _threads: Threads,
    _io: &CountingFs,
) -> Result<ThreadedReport> {
    todo!("slice 007: threaded runner")
}

/// `throughput_n / (n × throughput_1)`; `None` when `n == 0` or
/// `throughput_1` is not a positive finite number.
pub fn scaling_efficiency(_throughput_n: f64, _n: usize, _throughput_1: f64) -> Option<f64> {
    todo!("slice 007: scaling efficiency")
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
pub fn scaling_rows(_reports: &[ThreadedReport]) -> Vec<ScalingRow> {
    todo!("slice 007: scaling rows")
}

/// A human-readable table: a header, then a row per [`ScalingRow`].
pub fn format_scaling(_rows: &[ScalingRow]) -> String {
    todo!("slice 007: scaling table")
}
