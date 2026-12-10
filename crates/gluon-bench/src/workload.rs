//! Seeded, deterministic workload generation.
//!
//! Contract (pinned by `tests/harness.rs`):
//!
//! - **Keys.** [`key`]`(i, key_size)` is exactly `key_size` bytes, distinct
//!   for distinct `i`, and order-preserving: `i < j` implies
//!   `key(i) < key(j)` bytewise. Tests use `key_size >= 16`.
//! - **Load.** [`load_ops`] yields exactly `key_count` [`Op::Insert`]s, one
//!   per `key(i)` for `i` in `0..key_count`, each with a `value_size`-byte
//!   value: in ascending `i` for [`LoadOrder::Sequential`], and as a
//!   seeded permutation for [`LoadOrder::Random`].
//! - **Run.** [`generate`] yields exactly `op_count` ops and assumes the
//!   store holds the loaded keys `key(0..key_count)`:
//!   - YCSB A: [`Op::Read`] and [`Op::Update`], 50/50;
//!   - YCSB B: `Read` and `Update`, 95/5;
//!   - YCSB C: `Read` only;
//!   - YCSB D: `Read` and [`Op::Insert`], 95/5; inserts are fresh keys and
//!     reads favour the most recently inserted keys ("read latest");
//!   - YCSB E: [`Op::Scan`] and `Insert`, 95/5; a scan starts at an
//!     existing key and has `1 <= limit <= scan_len`;
//!   - YCSB F: `Read` and [`Op::ReadModifyWrite`], 50/50;
//!   - `fillrandom`: `Insert` of keys drawn from `key(0..key_count)`;
//!   - `readrandom`: `Read` of keys drawn from `key(0..key_count)`;
//!   - `readmissing`: `Read` of `key_size`-byte keys that are never loaded
//!     or inserted, strictly between the smallest and largest loaded key;
//!   - `scanall`: [`Op::ScanAll`] only.
//!
//!   Reads, updates and read-modify-writes name existing keys; every value
//!   is `value_size` bytes. Keys are drawn per [`Distribution`].
//! - **Determinism.** The same workload and spec give the same ops; a
//!   different seed gives different ops (except `scanall`, which has no
//!   randomness).

use std::fmt;
use std::str::FromStr;

/// How keys are drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Distribution {
    /// Every existing key equally likely.
    Uniform,
    /// Zipfian with exponent `theta` (YCSB uses 0.99).
    Zipf {
        /// The Zipf exponent.
        theta: f64,
    },
}

/// The run workloads of slice 007 requirement 1.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Workload {
    /// 50% read, 50% update.
    YcsbA,
    /// 95% read, 5% update.
    YcsbB,
    /// 100% read.
    YcsbC,
    /// 95% read latest, 5% insert.
    YcsbD,
    /// 95% seek plus a short scan, 5% insert.
    YcsbE,
    /// 50% read, 50% read-modify-write.
    YcsbF,
    /// Puts of random keys from the load key space.
    FillRandom,
    /// Gets of random existing keys.
    ReadRandom,
    /// Gets of keys that do not exist.
    ReadMissing,
    /// Full scans of the store.
    ScanAll,
}

impl Workload {
    /// Every workload, in this order.
    pub const ALL: [Workload; 10] = [
        Workload::YcsbA,
        Workload::YcsbB,
        Workload::YcsbC,
        Workload::YcsbD,
        Workload::YcsbE,
        Workload::YcsbF,
        Workload::FillRandom,
        Workload::ReadRandom,
        Workload::ReadMissing,
        Workload::ScanAll,
    ];
}

/// The command-line and JSON name: `ycsb-a` .. `ycsb-f`, `fillrandom`,
/// `readrandom`, `readmissing`, `scanall`.
impl fmt::Display for Workload {
    fn fmt(&self, _f: &mut fmt::Formatter<'_>) -> fmt::Result {
        todo!("slice 007: Workload names")
    }
}

/// Parses the names [`Workload`]'s `Display` prints; anything else is `Err`.
impl FromStr for Workload {
    type Err = String;
    fn from_str(_s: &str) -> Result<Self, Self::Err> {
        todo!("slice 007: Workload names")
    }
}

/// Parameters of a workload (slice 007 requirement 2).
#[derive(Debug, Clone, PartialEq)]
pub struct WorkloadSpec {
    /// Keys loaded before a run: `key(0..key_count)`.
    pub key_count: u64,
    /// Bytes per key.
    pub key_size: usize,
    /// Bytes per value.
    pub value_size: usize,
    /// Ops a run generates.
    pub op_count: u64,
    /// How keys are drawn.
    pub distribution: Distribution,
    /// YCSB E's largest scan length.
    pub scan_len: usize,
    /// Seed of every random choice.
    pub seed: u64,
}

/// Order of a bulk load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadOrder {
    /// Ascending key order.
    Sequential,
    /// A seeded permutation of the keys.
    Random,
}

/// One benchmark operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    /// A point get.
    Read {
        /// The key.
        key: Vec<u8>,
    },
    /// A put of a new key (or, for `fillrandom` and load, any key).
    Insert {
        /// The key.
        key: Vec<u8>,
        /// The value.
        value: Vec<u8>,
    },
    /// A put of an existing key.
    Update {
        /// The key.
        key: Vec<u8>,
        /// The value.
        value: Vec<u8>,
    },
    /// A get of an existing key, then a put of `value` to it.
    ReadModifyWrite {
        /// The key.
        key: Vec<u8>,
        /// The value written.
        value: Vec<u8>,
    },
    /// Up to `limit` live pairs with key `>= start`, in key order.
    Scan {
        /// The first key.
        start: Vec<u8>,
        /// Most pairs returned.
        limit: usize,
    },
    /// Every live pair in the store, in key order.
    ScanAll,
}

/// An iterator over generated ops.
#[derive(Debug)]
pub struct OpStream {
    _todo: (),
}

impl Iterator for OpStream {
    type Item = Op;
    fn next(&mut self) -> Option<Op> {
        todo!("slice 007: op generation")
    }
}

/// The `index`-th key of the key space, `key_size` bytes.
pub fn key(_index: u64, _key_size: usize) -> Vec<u8> {
    todo!("slice 007: key encoding")
}

/// The bulk load of `spec`: one insert per key of `key(0..key_count)`.
pub fn load_ops(_spec: &WorkloadSpec, _order: LoadOrder) -> OpStream {
    todo!("slice 007: load generation")
}

/// The `op_count` ops of `workload` under `spec`.
pub fn generate(_workload: Workload, _spec: &WorkloadSpec) -> OpStream {
    todo!("slice 007: workload generation")
}
