//! Benchmark harness for the Gluon storage engine (slice 007).
//!
//! Measures the M0 engine as it stands, through its public API only
//! (`Db`, `Options`, `WriteBatch`) and the `Fs` trait. Seams:
//!
//! - [`workload`]: the seeded, deterministic op generator for YCSB A–F,
//!   `fillrandom`, `readrandom`, `readmissing` and `scanall`, plus the
//!   bulk load.
//! - [`counting_fs`]: an `Fs` wrapper that counts read and write ops and
//!   bytes. No engine change is needed for I/O counts.
//! - [`runner`]: executes an op stream against a `Db` on any `Fs` and
//!   returns result counts, I/O deltas and latencies.
//! - [`histogram`]: the HDR-style latency histogram.
//! - [`process`]: peak RSS, macOS physical footprint and CPU time.
//! - [`record`]: the JSON-line record of one run and the human table.
//! - [`threaded`]: N readers and M writers over one `Db`, and reader
//!   scaling efficiency.
//! - [`profile`]: top frames by self time and lock waits from a profile
//!   in folded-stack form (`scripts/profile`).

// Red-commit stubs: used by the implementation (process metrics, records).
use libc as _;
use serde_json as _;

pub mod counting_fs;
pub mod engine;
pub mod histogram;
pub mod process;
pub mod profile;
pub mod record;
#[cfg(feature = "rocksdb")]
pub mod rocksdb_engine;
pub mod runner;
pub mod threaded;
pub mod workload;

pub use counting_fs::{CountingFs, IoCounts};
pub use engine::{Engine, IoProbe};
pub use histogram::{LatencyHistogram, LatencySummary};
pub use record::{RunRecord, format_table};
pub use runner::{OpCounts, RunReport, run, run_engine};
pub use workload::{Distribution, LoadOrder, Op, OpStream, Workload, WorkloadSpec};
