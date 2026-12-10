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

use gluon_storage::{Db, Result};

use crate::counting_fs::{CountingFs, IoCounts};
use crate::histogram::LatencySummary;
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
    /// Wall time of the run.
    pub elapsed_ns: u64,
    /// Process CPU time (user plus system) spent during the run.
    pub cpu_ns: u64,
}

/// Executes `ops` against `db`, measuring I/O through `io`, which must be
/// (a clone of) a [`CountingFs`] on the path between `db` and the storage.
pub fn run(_db: &Db, _ops: impl IntoIterator<Item = Op>, _io: &CountingFs) -> Result<RunReport> {
    todo!("slice 007: runner")
}
