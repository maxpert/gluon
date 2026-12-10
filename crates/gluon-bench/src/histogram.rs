//! An HDR-style latency histogram.
//!
//! Contract (pinned by `tests/harness.rs`): values from 0 to at least one
//! hour in nanoseconds are recorded with relative error at most 1%.
//! `value_at_quantile(q)` is, within that error, the smallest recorded
//! value `v` such that at least a fraction `q` of the recorded values are
//! `<= v`. An empty histogram reports 0 for every quantile.

/// p50, p99 and p99.9 of a run, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct LatencySummary {
    /// Median.
    pub p50_ns: u64,
    /// 99th percentile.
    pub p99_ns: u64,
    /// 99.9th percentile.
    pub p999_ns: u64,
}

/// Records op latencies in nanoseconds.
#[derive(Debug, Clone, Default)]
pub struct LatencyHistogram {
    _todo: (),
}

impl LatencyHistogram {
    /// An empty histogram.
    pub fn new() -> Self {
        todo!("slice 007: histogram")
    }
    /// Records one value.
    pub fn record(&mut self, _ns: u64) {
        todo!("slice 007: histogram")
    }
    /// Values recorded.
    pub fn len(&self) -> u64 {
        todo!("slice 007: histogram")
    }
    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The value at quantile `q` in `0.0..=1.0`.
    pub fn value_at_quantile(&self, _q: f64) -> u64 {
        todo!("slice 007: histogram")
    }
    /// p50, p99 and p99.9.
    pub fn summary(&self) -> LatencySummary {
        todo!("slice 007: histogram")
    }
}
