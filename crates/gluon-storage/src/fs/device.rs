//! Slice 046 (§5): `SimDevice`, a simulated device's cost curve, shared by
//! `SimFs` (its virtual clock) and the controller's discrete-event tests
//! (`tests/aio_util/des.rs`).
//!
//! Service of an op of `p` pages is `base_ns + ns_per_page × p` on one of
//! `channels` channels, then paced by `iops_cap` completions per second (0:
//! no cap). `jitter_pct` scales each service by a factor drawn uniformly
//! from `[1 − j/100, 1 + j/100]` with a `SimRng` seeded by `seed`.

/// A simulated device (§5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SimDevice {
    /// K: ops served at once.
    pub channels: u32,
    /// a: the fixed cost of an op, in ns.
    pub base_ns: u64,
    /// b: the cost per 4 KiB page, in ns.
    pub ns_per_page: u64,
    /// Completions per second at most; 0 is no cap.
    pub iops_cap: u64,
    /// Service jitter, in percent of the service time (0: none).
    pub jitter_pct: u32,
    /// Seed of the jitter's `SimRng`.
    pub seed: u64,
}

impl SimDevice {
    /// The fit of the bench disk's evidence table (§5): K = 8, a = 9.3 µs,
    /// b = 0.29 µs, 235K completions/s, no jitter. Its knee is 3.
    pub const fn mac() -> SimDevice {
        SimDevice {
            channels: 8,
            base_ns: 9_300,
            ns_per_page: 290,
            iops_cap: 235_000,
            jitter_pct: 0,
            seed: 0,
        }
    }
}
