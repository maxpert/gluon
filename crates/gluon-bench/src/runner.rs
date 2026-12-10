//! Executes an op stream against a `Db`.
//!
//! Contract (pinned by `tests/harness.rs`):
//!
//! - [`Op::Read`]: one `Db::get`. [`Op::Insert`] and [`Op::Update`]: one
//!   `Db::put`. [`Op::ReadModifyWrite`]: one `Db::get`, then one `Db::put`
//!   of the op's value. [`Op::Scan`]: up to `limit` pairs from `start`.
//!   [`Op::ScanAll`]: every live pair, in pages of the runner's choice.
//! - [`OpCounts`] counts what the store returned (see its fields).
//! - [`RunReport::io`] is the change in the [`CountingFs`]'s counters over
//!   the run, so I/O done before the call (open, load) is not in it.
//! - [`RunReport::reads_per_query`] is `io.read_ops / (reads + scans)`, and
//!   `0.0` when the run issued no read or scan.
//! - The first engine error ends the run with that error.
//! - Decision (the spec left it open): [`RunReport::elapsed_ns`] is the sum
//!   of the ops' own durations, so it excludes the time the op iterator
//!   takes to generate the next op. `cpu_ns` is process CPU and does
//!   include the generator.

use std::time::Instant;

use gluon_storage::{Db, Result};

use crate::counting_fs::{CountingFs, IoCounts};
use crate::engine::{Engine, IoProbe};
use crate::histogram::{LatencyHistogram, LatencySummary};
use crate::process;
use crate::workload::Op;

/// What the ops of a run did, as the store reported it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OpCounts {
    /// Ops executed.
    pub ops: u64,
    /// Point gets: one per `Read` and one per `ReadModifyWrite`.
    pub reads: u64,
    /// Point gets that found a value.
    pub read_hits: u64,
    /// Puts: one per `Insert`, `Update` and `ReadModifyWrite`.
    pub writes: u64,
    /// One per `Scan` and per `ScanAll`.
    pub scans: u64,
    /// Pairs all scans returned.
    pub scanned_entries: u64,
}

/// The outcome of [`run`].
#[derive(Debug, Clone, PartialEq)]
pub struct RunReport {
    /// Result counts.
    pub counts: OpCounts,
    /// I/O during the run.
    pub io: IoCounts,
    /// `io.read_ops / (counts.reads + counts.scans)`; 0 with no query.
    pub reads_per_query: f64,
    /// Per-op latency percentiles.
    pub latency: LatencySummary,
    /// Time the ops took: the sum of their durations.
    pub elapsed_ns: u64,
    /// Process CPU time (user plus system) spent during the run.
    pub cpu_ns: u64,
}

/// Pairs per page of a full scan.
const SCAN_PAGE: usize = 4096;

/// Executes one op and tallies what the store returned.
pub(crate) fn exec_op<E: Engine + ?Sized>(db: &E, op: &Op, c: &mut OpCounts) -> Result<()> {
    c.ops += 1;
    match op {
        Op::Read { key } => {
            c.reads += 1;
            c.read_hits += u64::from(db.get(key)?.is_some());
        }
        Op::Insert { key, value } | Op::Update { key, value } => {
            c.writes += 1;
            db.write_batch(&[(key.as_slice(), value.as_slice())])?;
        }
        Op::ReadModifyWrite { key, value } => {
            c.reads += 1;
            c.read_hits += u64::from(db.get(key)?.is_some());
            c.writes += 1;
            db.write_batch(&[(key.as_slice(), value.as_slice())])?;
        }
        Op::Scan { start, limit } => {
            c.scans += 1;
            c.scanned_entries += db.scan(start, *limit)?.len() as u64;
        }
        Op::ScanAll => {
            c.scans += 1;
            // Page through the store: each page starts just after the last
            // key of the one before (that key followed by a zero byte).
            let mut start: Vec<u8> = Vec::new();
            loop {
                let page = db.scan(&start, SCAN_PAGE)?;
                c.scanned_entries += page.len() as u64;
                match page.last() {
                    Some((last, _)) if page.len() == SCAN_PAGE => {
                        start.clear();
                        start.extend_from_slice(last);
                        start.push(0);
                    }
                    _ => break,
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn reads_per_query(io: &IoCounts, counts: &OpCounts) -> f64 {
    let queries = counts.reads + counts.scans;
    if queries == 0 {
        0.0
    } else {
        io.read_ops as f64 / queries as f64
    }
}

pub(crate) fn io_delta(after: IoCounts, before: IoCounts) -> IoCounts {
    IoCounts {
        read_ops: after.read_ops - before.read_ops,
        read_bytes: after.read_bytes - before.read_bytes,
        write_ops: after.write_ops - before.write_ops,
        write_bytes: after.write_bytes - before.write_bytes,
        syncs: after.syncs - before.syncs,
        dir_syncs: after.dir_syncs - before.dir_syncs,
    }
}

/// Executes `ops` against `db`, measuring I/O through `io`, which must be
/// (a clone of) a [`CountingFs`] on the path between `db` and the storage.
pub fn run(db: &Db, ops: impl IntoIterator<Item = Op>, io: &CountingFs) -> Result<RunReport> {
    run_engine(db, ops, io)
}

/// Executes `ops` against any [`Engine`], measuring I/O through `io`.
pub fn run_engine<E: Engine + ?Sized, P: IoProbe + ?Sized>(
    db: &E,
    ops: impl IntoIterator<Item = Op>,
    io: &P,
) -> Result<RunReport> {
    let mut counts = OpCounts::default();
    let mut hist = LatencyHistogram::new();
    let io_before = io.counts();
    let cpu_before = process::cpu_time_ns();
    let mut elapsed_ns = 0u64;
    for op in ops {
        // The op generator runs lazily between the clock reads, so its
        // cost is in `cpu_ns` but not in the latencies or `elapsed_ns`.
        let t = Instant::now();
        exec_op(db, &op, &mut counts)?;
        let ns = t.elapsed().as_nanos() as u64;
        hist.record(ns);
        elapsed_ns = elapsed_ns.saturating_add(ns);
    }
    // At least 1 ns, so a throughput is always defined.
    let elapsed_ns = elapsed_ns.max(1);
    let cpu_ns = process::cpu_time_ns().saturating_sub(cpu_before);
    let io = io_delta(io.counts(), io_before);
    Ok(RunReport {
        counts,
        io,
        reads_per_query: reads_per_query(&io, &counts),
        latency: hist.summary(),
        elapsed_ns,
        cpu_ns,
    })
}
