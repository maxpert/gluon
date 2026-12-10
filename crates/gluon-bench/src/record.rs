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

use std::fmt::Write as _;

use serde::{Deserialize, Serialize};

use crate::process;
use crate::runner::RunReport;
use crate::workload::{Distribution, Workload, WorkloadSpec};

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
    pub fn new(workload: Workload, spec: &WorkloadSpec, report: &RunReport) -> RunRecord {
        let (distribution, zipf_theta) = match spec.distribution {
            Distribution::Uniform => ("uniform", None),
            Distribution::Zipf { theta } => ("zipf", Some(theta)),
        };
        let ops = report.counts.ops;
        RunRecord {
            engine: "gluon-m0".to_string(),
            io_mode: "buffered".to_string(),
            workload: workload.to_string(),
            seed: spec.seed,
            key_count: spec.key_count,
            key_size: spec.key_size as u64,
            value_size: spec.value_size as u64,
            op_count: spec.op_count,
            distribution: distribution.to_string(),
            zipf_theta,
            threads: 1,
            dir: String::new(),
            ops,
            elapsed_ns: report.elapsed_ns,
            ops_per_sec: if report.elapsed_ns == 0 {
                0.0
            } else {
                ops as f64 * 1e9 / report.elapsed_ns as f64
            },
            p50_ns: report.latency.p50_ns,
            p99_ns: report.latency.p99_ns,
            p999_ns: report.latency.p999_ns,
            read_ops: report.io.read_ops,
            read_bytes: report.io.read_bytes,
            write_ops: report.io.write_ops,
            write_bytes: report.io.write_bytes,
            reads_per_query: report.reads_per_query,
            peak_rss_bytes: process::peak_rss_bytes(),
            peak_phys_footprint_bytes: process::peak_phys_footprint_bytes(),
            cpu_ns_per_op: if ops == 0 {
                0.0
            } else {
                report.cpu_ns as f64 / ops as f64
            },
        }
    }

    /// One JSON line, without a trailing newline.
    pub fn to_json_line(&self) -> String {
        // serde_json escapes control characters, so the line has no raw
        // newline. A struct of plain fields cannot fail to serialise, but a
        // non-finite float would; JSON has no such number, so write null
        // fields as 0 rather than panic.
        let mut clean = self.clone();
        for f in [
            &mut clean.ops_per_sec,
            &mut clean.reads_per_query,
            &mut clean.cpu_ns_per_op,
        ] {
            if !f.is_finite() {
                *f = 0.0;
            }
        }
        if clean.zipf_theta.is_some_and(|t| !t.is_finite()) {
            clean.zipf_theta = None;
        }
        serde_json::to_string(&clean).unwrap_or_default()
    }

    /// Parses a line [`RunRecord::to_json_line`] wrote.
    pub fn from_json_line(line: &str) -> Result<RunRecord, String> {
        serde_json::from_str(line).map_err(|e| e.to_string())
    }
}

/// A human-readable table: a header, then a row per record.
pub fn format_table(records: &[RunRecord]) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "{:<15} {:>4} {:>12} {:>9} {:>9} {:>10} {:>9} {:>9} {:>11} {:>11} {:>8} {:>9} {:>9}",
        "workload",
        "thr",
        "ops/s",
        "p50_us",
        "p99_us",
        "p99.9_us",
        "rd_ops",
        "wr_ops",
        "read_MiB",
        "write_MiB",
        "rd/query",
        "cpu_ns/op",
        "rss_MiB"
    );
    let mib = |b: u64| b as f64 / (1u64 << 20) as f64;
    let us = |ns: u64| ns as f64 / 1000.0;
    for r in records {
        let _ = writeln!(
            out,
            "{:<15} {:>4} {:>12.0} {:>9.1} {:>9.1} {:>10.1} {:>9} {:>9} {:>11.1} {:>11.1} {:>8.2} {:>9.0} {:>9.0}",
            r.workload,
            r.threads,
            r.ops_per_sec,
            us(r.p50_ns),
            us(r.p99_ns),
            us(r.p999_ns),
            r.read_ops,
            r.write_ops,
            mib(r.read_bytes),
            mib(r.write_bytes),
            r.reads_per_query,
            r.cpu_ns_per_op,
            mib(r.peak_rss_bytes),
        );
    }
    out
}
