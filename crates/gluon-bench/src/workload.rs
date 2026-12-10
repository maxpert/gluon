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

    /// The command-line and JSON name.
    pub fn name(self) -> &'static str {
        match self {
            Workload::YcsbA => "ycsb-a",
            Workload::YcsbB => "ycsb-b",
            Workload::YcsbC => "ycsb-c",
            Workload::YcsbD => "ycsb-d",
            Workload::YcsbE => "ycsb-e",
            Workload::YcsbF => "ycsb-f",
            Workload::FillRandom => "fillrandom",
            Workload::ReadRandom => "readrandom",
            Workload::ReadMissing => "readmissing",
            Workload::ScanAll => "scanall",
        }
    }
}

/// The command-line and JSON name: `ycsb-a` .. `ycsb-f`, `fillrandom`,
/// `readrandom`, `readmissing`, `scanall`.
impl fmt::Display for Workload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Parses the names [`Workload`]'s `Display` prints; anything else is `Err`.
impl FromStr for Workload {
    type Err = String;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Workload::ALL
            .into_iter()
            .find(|w| w.name() == s)
            .ok_or_else(|| format!("unknown workload {s:?}"))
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
pub struct OpStream {
    inner: Box<dyn Iterator<Item = Op> + Send>,
}

impl fmt::Debug for OpStream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OpStream").finish_non_exhaustive()
    }
}

impl Iterator for OpStream {
    type Item = Op;
    fn next(&mut self) -> Option<Op> {
        self.inner.next()
    }
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.inner.size_hint()
    }
}

// ---------------------------------------------------------------------------
// Keys

/// The `index`-th key of the key space, `key_size` bytes.
///
/// Decision (the spec left the encoding open): the first 8 bytes are the
/// big-endian `2 * index`, the rest are zero; for `key_size < 8` the low
/// `key_size` bytes are kept. Even numbers leave an unused odd number
/// between neighbours, which is where `readmissing` keys live. Big-endian
/// makes the keys order-preserving, and the layout is the same on every
/// platform.
pub fn key(index: u64, key_size: usize) -> Vec<u8> {
    encode(index.saturating_mul(2), key_size)
}

/// A key that is never loaded or inserted: it sorts between `key(index)`
/// and `key(index + 1)`.
fn missing_key(index: u64, key_size: usize) -> Vec<u8> {
    encode(index.saturating_mul(2).saturating_add(1), key_size)
}

fn encode(n: u64, key_size: usize) -> Vec<u8> {
    let be = n.to_be_bytes();
    let mut k = vec![0u8; key_size];
    if key_size >= 8 {
        k[..8].copy_from_slice(&be);
    } else {
        k.copy_from_slice(&be[8 - key_size..]);
    }
    k
}

// ---------------------------------------------------------------------------
// Random numbers

/// SplitMix64: tiny, fast, and the same on every platform.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }

    /// Uniform in `0..n` (0 when `n == 0`).
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn value(&mut self, size: usize) -> Vec<u8> {
        let mut v = Vec::with_capacity(size + 8);
        while v.len() < size {
            v.extend_from_slice(&self.next_u64().to_le_bytes());
        }
        v.truncate(size);
        v
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Zipfian ranks over `0..n` (Gray et al., as in YCSB), growable by one
/// item at a time so YCSB D and E can add keys. Rank 0 is the hottest.
#[derive(Debug, Clone)]
struct Zipf {
    n: u64,
    theta: f64,
    zeta2: f64,
    zetan: f64,
    alpha: f64,
    eta: f64,
}

impl Zipf {
    /// `theta` is clamped to `0.0..=0.999`: the formula divides by
    /// `1 - theta`.
    fn new(n: u64, theta: f64) -> Zipf {
        let theta = if theta.is_nan() {
            0.0
        } else {
            theta.clamp(0.0, 0.999)
        };
        let mut z = Zipf {
            n: 0,
            theta,
            zeta2: 1.0 + 0.5f64.powf(theta),
            zetan: 0.0,
            alpha: 1.0 / (1.0 - theta),
            eta: 0.0,
        };
        z.grow_to(n);
        z
    }

    fn grow_to(&mut self, n: u64) {
        if self.n >= n {
            return;
        }
        while self.n < n {
            self.n += 1;
            self.zetan += 1.0 / (self.n as f64).powf(self.theta);
        }
        if self.n >= 2 {
            self.eta = (1.0 - (2.0 / self.n as f64).powf(1.0 - self.theta))
                / (1.0 - self.zeta2 / self.zetan);
        }
    }

    /// A rank in `0..n`.
    fn rank(&mut self, rng: &mut Rng) -> u64 {
        if self.n < 2 {
            return 0;
        }
        let u = rng.unit();
        let uz = u * self.zetan;
        if uz < 1.0 {
            return 0;
        }
        if uz < 1.0 + 0.5f64.powf(self.theta) {
            return 1;
        }
        let r = (self.n as f64 * (self.eta * u - self.eta + 1.0).powf(self.alpha)) as u64;
        r.min(self.n - 1)
    }
}

/// Draws key indexes per a [`Distribution`].
#[derive(Debug, Clone)]
enum Chooser {
    Uniform,
    /// Zipf ranks over a fixed item space, scrambled over it by a hash so
    /// the hot keys are spread out (YCSB's ScrambledZipfian). The item
    /// space is fixed so the hot set does not move as inserts grow the
    /// live key count `n`: a draw at or above `n` is redrawn.
    Zipf(Zipf),
}

/// Added to the rank before hashing, so that rank 0 is not always key 0.
const SCRAMBLE_SALT: u64 = 0xA076_1D64_78BD_642F;
/// Redraws before falling back to a modulo, bounding the loop.
const MAX_REDRAWS: u32 = 64;

impl Chooser {
    /// `space` is the item space: at least every `n` later passed to `pick`.
    fn new(d: Distribution, space: u64) -> Chooser {
        match d {
            Distribution::Uniform => Chooser::Uniform,
            Distribution::Zipf { theta } => Chooser::Zipf(Zipf::new(space, theta)),
        }
    }

    /// An index in `0..n`.
    fn pick(&mut self, rng: &mut Rng, n: u64) -> u64 {
        if n == 0 {
            return 0;
        }
        match self {
            Chooser::Uniform => rng.below(n),
            Chooser::Zipf(z) => {
                let space = z.n.max(n);
                for _ in 0..MAX_REDRAWS {
                    let i = mix(z.rank(rng).wrapping_add(SCRAMBLE_SALT)) % space;
                    if i < n {
                        return i;
                    }
                }
                mix(z.rank(rng).wrapping_add(SCRAMBLE_SALT)) % n
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Load and run

/// The bulk load of `spec`: one insert per key of `key(0..key_count)`.
pub fn load_ops(spec: &WorkloadSpec, order: LoadOrder) -> OpStream {
    let (key_size, value_size) = (spec.key_size, spec.value_size);
    let mut rng = Rng::new(spec.seed);
    let inner: Box<dyn Iterator<Item = Op> + Send> = match order {
        LoadOrder::Sequential => Box::new((0..spec.key_count).map(move |i| Op::Insert {
            key: key(i, key_size),
            value: rng.value(value_size),
        })),
        LoadOrder::Random => {
            let mut perm: Vec<u64> = (0..spec.key_count).collect();
            for i in (1..perm.len()).rev() {
                let j = rng.below(i as u64 + 1) as usize;
                perm.swap(i, j);
            }
            Box::new(perm.into_iter().map(move |i| Op::Insert {
                key: key(i, key_size),
                value: rng.value(value_size),
            }))
        }
    };
    OpStream { inner }
}

/// The `op_count` ops of `workload` under `spec`.
///
/// Decisions the contract left open:
/// - YCSB D's "latest" draws a Zipf rank counted back from the newest key,
///   with `theta` from the distribution (0.99 for `Uniform`).
/// - YCSB E's scan lengths are uniform in `1..=scan_len`, as in YCSB.
/// - Zipf draws use `f64::powf`, so op sequences are reproducible on one
///   platform; they are not promised to match across libms.
pub fn generate(workload: Workload, spec: &WorkloadSpec) -> OpStream {
    let gen_ = RunGen {
        workload,
        spec: spec.clone(),
        rng: Rng::new(spec.seed),
        chooser: Chooser::new(spec.distribution, item_space(workload, spec)),
        latest: Zipf::new(
            spec.key_count,
            match spec.distribution {
                Distribution::Zipf { theta } => theta,
                Distribution::Uniform => 0.99,
            },
        ),
        inserted: 0,
        emitted: 0,
    };
    OpStream {
        inner: Box::new(gen_),
    }
}

/// The item space of the key chooser: the loaded keys, plus for YCSB E the
/// inserts expected (5% of the ops, with a margin of several standard
/// deviations), as YCSB's ScrambledZipfian sizes its space.
fn item_space(workload: Workload, spec: &WorkloadSpec) -> u64 {
    if workload != Workload::YcsbE {
        return spec.key_count;
    }
    let mean = spec.op_count as f64 * 0.05;
    let margin = 6.0 * mean.sqrt() + 16.0;
    spec.key_count.saturating_add((mean + margin).ceil() as u64)
}

struct RunGen {
    workload: Workload,
    spec: WorkloadSpec,
    rng: Rng,
    chooser: Chooser,
    latest: Zipf,
    /// Fresh keys inserted so far (YCSB D and E).
    inserted: u64,
    emitted: u64,
}

impl RunGen {
    fn existing_key(&mut self) -> Vec<u8> {
        let n = self.spec.key_count + self.inserted;
        key(self.chooser.pick(&mut self.rng, n), self.spec.key_size)
    }

    fn fresh_insert(&mut self) -> Op {
        let k = key(self.spec.key_count + self.inserted, self.spec.key_size);
        self.inserted += 1;
        Op::Insert {
            key: k,
            value: self.rng.value(self.spec.value_size),
        }
    }

    fn value(&mut self) -> Vec<u8> {
        self.rng.value(self.spec.value_size)
    }

    fn step(&mut self) -> Op {
        let spec_keys = self.spec.key_count;
        match self.workload {
            Workload::YcsbA | Workload::YcsbB => {
                let p = if self.workload == Workload::YcsbA {
                    0.5
                } else {
                    0.05
                };
                let key = self.existing_key();
                if self.rng.chance(p) {
                    Op::Update {
                        key,
                        value: self.value(),
                    }
                } else {
                    Op::Read { key }
                }
            }
            Workload::YcsbC | Workload::ReadRandom => Op::Read {
                key: self.existing_key(),
            },
            Workload::YcsbD => {
                if self.rng.chance(0.05) {
                    self.fresh_insert()
                } else {
                    let n = spec_keys + self.inserted;
                    self.latest.grow_to(n);
                    let rank = self.latest.rank(&mut self.rng);
                    Op::Read {
                        key: key(n.saturating_sub(1 + rank), self.spec.key_size),
                    }
                }
            }
            Workload::YcsbE => {
                if self.rng.chance(0.05) {
                    self.fresh_insert()
                } else {
                    let start = self.existing_key();
                    let limit = 1 + self.rng.below(self.spec.scan_len.max(1) as u64) as usize;
                    Op::Scan { start, limit }
                }
            }
            Workload::YcsbF => {
                let key = self.existing_key();
                if self.rng.chance(0.5) {
                    Op::ReadModifyWrite {
                        key,
                        value: self.value(),
                    }
                } else {
                    Op::Read { key }
                }
            }
            Workload::FillRandom => Op::Insert {
                key: self.existing_key(),
                value: self.value(),
            },
            Workload::ReadMissing => {
                // A gap exists after every key but the last.
                let i = self.rng.below(spec_keys.saturating_sub(1).max(1));
                Op::Read {
                    key: missing_key(i, self.spec.key_size),
                }
            }
            Workload::ScanAll => Op::ScanAll,
        }
    }
}

impl Iterator for RunGen {
    type Item = Op;
    fn next(&mut self) -> Option<Op> {
        if self.emitted >= self.spec.op_count {
            return None;
        }
        self.emitted += 1;
        Some(self.step())
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let left = usize::try_from(self.spec.op_count - self.emitted).unwrap_or(usize::MAX);
        (left, Some(left))
    }
}
