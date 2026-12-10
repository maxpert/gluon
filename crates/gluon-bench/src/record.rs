//! The JSON-line record of one run, and the human-readable table.
//!
//! A record is one line of JSON (no `\n` or `\r` inside) with at least the
//! fields of [`RunRecord`], under those names. Field types:
//!
//! - strings: `engine`, `io_mode`, `workload`, `distribution`, `dir`;
//! - unsigned integers: `seed`, `key_count`, `key_size`, `value_size`,
//!   `op_count`, `threads`, `ops`, `elapsed_ns`, `p50_ns`, `p99_ns`,
//!   `p999_ns`, `read_ops`, `read_bytes`, `write_ops`, `write_bytes`,
//!   `peak_rss_bytes`;
//! - numbers: `ops_per_sec`, `reads_per_query`, `cpu_ns_per_op`;
//! - number or `null`: `zipf_theta`, `peak_phys_footprint_bytes`.
//!
//! Every field, floats included, parses back to the identical value.

use serde::{Deserialize, Serialize};

use crate::runner::RunReport;
use crate::workload::{Workload, WorkloadSpec};

/// One run, as written to the JSON-lines output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunRecord {
    /// Engine measured: `gluon-m0` for this slice.
    pub engine: String,
    /// `buffered`: M0 reads through the OS page cache.
    pub io_mode: String,
    /// [`Workload`]'s name.
    pub workload: String,
    /// The spec's seed.
    pub seed: u64,
    /// The spec's key count.
    pub key_count: u64,
    /// The spec's key size.
    pub key_size: u64,
    /// The spec's value size.
    pub value_size: u64,
    /// The spec's op count.
    pub op_count: u64,
    /// `uniform` or `zipf`.
    pub distribution: String,
    /// θ for `zipf`, `None` for `uniform`.
    pub zipf_theta: Option<f64>,
    /// Client threads (1 in M0).
    pub threads: u64,
    /// Data directory (empty when not on a real file system).
    pub dir: String,
    /// Ops executed.
    pub ops: u64,
    /// Wall time of the run.
    pub elapsed_ns: u64,
    /// `ops / elapsed`.
    pub ops_per_sec: f64,
    /// Median latency.
    pub p50_ns: u64,
    /// p99 latency.
    pub p99_ns: u64,
    /// p99.9 latency.
    pub p999_ns: u64,
    /// Read ops through the counting `Fs`.
    pub read_ops: u64,
    /// Bytes read through the counting `Fs`.
    pub read_bytes: u64,
    /// Write ops through the counting `Fs`.
    pub write_ops: u64,
    /// Bytes written through the counting `Fs`.
    pub write_bytes: u64,
    /// See [`RunReport::reads_per_query`].
    pub reads_per_query: f64,
    /// `getrusage` max RSS, in bytes.
    pub peak_rss_bytes: u64,
    /// macOS peak physical footprint, where available.
    pub peak_phys_footprint_bytes: Option<u64>,
    /// CPU time per op.
    pub cpu_ns_per_op: f64,
}

impl RunRecord {
    /// The record of `report`, a run of `workload` under `spec`: engine
    /// `gluon-m0`, io mode `buffered`, one thread, an empty `dir`, and the
    /// process metrics sampled now.
    pub fn new(_workload: Workload, _spec: &WorkloadSpec, _report: &RunReport) -> RunRecord {
        todo!("slice 007: record")
    }

    /// One JSON line, without a trailing newline.
    pub fn to_json_line(&self) -> String {
        todo!("slice 007: record")
    }

    /// Parses a line [`RunRecord::to_json_line`] wrote.
    pub fn from_json_line(_line: &str) -> Result<RunRecord, String> {
        todo!("slice 007: record")
    }
}

/// A human-readable table: a header, then a row per record.
pub fn format_table(_records: &[RunRecord]) -> String {
    todo!("slice 007: table")
}
