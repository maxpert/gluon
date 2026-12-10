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

/// Sub-buckets per power of two: relative error below 1/256 (0.4%).
const SUB: u64 = 256;
/// Largest bucket index for a `u64`: `55 * 256 + 511`.
const BUCKETS: usize = 55 * 256 + 512;

/// Records op latencies in nanoseconds.
///
/// Log-linear buckets: values below 256 are exact; above, each power of two
/// is split into 256 equal buckets. A quantile reports the top of its
/// bucket, capped at the largest value recorded.
#[derive(Debug, Clone, Default)]
pub struct LatencyHistogram {
    /// Allocated on the first record, so `Default` is cheap.
    counts: Vec<u64>,
    total: u64,
    max: u64,
}

fn bucket_of(v: u64) -> usize {
    let bits = 64 - u64::from(v.leading_zeros());
    let shift = bits.saturating_sub(9);
    (shift * SUB + (v >> shift)) as usize
}

/// The largest value that falls in bucket `idx`.
fn bucket_high(idx: usize) -> u64 {
    let idx = idx as u64;
    if idx < 2 * SUB {
        return idx;
    }
    let shift = idx / SUB - 1;
    let mantissa = idx - shift * SUB;
    // Top of the bucket; saturates at u64::MAX for the last buckets.
    ((mantissa + 1) << shift)
        .wrapping_sub(1)
        .max(mantissa << shift)
}

impl LatencyHistogram {
    /// An empty histogram.
    pub fn new() -> Self {
        LatencyHistogram::default()
    }
    /// Records one value.
    pub fn record(&mut self, ns: u64) {
        if self.counts.is_empty() {
            self.counts = vec![0; BUCKETS];
        }
        self.counts[bucket_of(ns)] += 1;
        self.total += 1;
        self.max = self.max.max(ns);
    }
    /// Adds every value of `other`.
    pub fn merge(&mut self, other: &LatencyHistogram) {
        if other.counts.is_empty() {
            return;
        }
        if self.counts.is_empty() {
            self.counts = vec![0; BUCKETS];
        }
        for (a, b) in self.counts.iter_mut().zip(&other.counts) {
            *a += b;
        }
        self.total += other.total;
        self.max = self.max.max(other.max);
    }
    /// Values recorded.
    pub fn len(&self) -> u64 {
        self.total
    }
    /// Whether nothing was recorded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// The value at quantile `q` in `0.0..=1.0`.
    pub fn value_at_quantile(&self, q: f64) -> u64 {
        if self.total == 0 {
            return 0;
        }
        let q = if q.is_nan() { 0.0 } else { q.clamp(0.0, 1.0) };
        let target = ((q * self.total as f64).ceil() as u64).clamp(1, self.total);
        let mut seen = 0u64;
        for (idx, &c) in self.counts.iter().enumerate() {
            seen += c;
            if seen >= target {
                return bucket_high(idx).min(self.max);
            }
        }
        self.max
    }
    /// p50, p99 and p99.9.
    pub fn summary(&self) -> LatencySummary {
        LatencySummary {
            p50_ns: self.value_at_quantile(0.5),
            p99_ns: self.value_at_quantile(0.99),
            p999_ns: self.value_at_quantile(0.999),
        }
    }
}
