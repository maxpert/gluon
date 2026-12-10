//! Reading CPU profiles: top frames by self time, and lock waits.
//!
//! `scripts/profile` records with `samply` (macOS) or `perf` (Linux) and
//! converts the result to **folded stacks**, the common text form of
//! `stackcollapse-perf.pl` and `inferno-collapse-*`: one stack per line,
//! frames from root to leaf joined by `;`, then a space and a sample count.
//! Frame names may contain spaces; the count is after the last space.
//! Blank lines are ignored. Lines with the same stack add up.
//!
//! Contract (pinned by `tests/threaded.rs`):
//!
//! - A frame's **self samples** are the samples of the stacks whose leaf it
//!   is. [`top_self_frames`] returns the `n` frames with the most self
//!   samples, most first, ties by frame name ascending, with
//!   `self_fraction = self_samples / total samples`.
//! - [`lock_wait`] classifies each stack by the frame nearest its leaf whose
//!   name contains a mutex-wait or rwlock-wait marker ([`MUTEX_WAIT`],
//!   [`RWLOCK_WAIT`]); a stack with no such frame is not a wait. Time per op
//!   is `samples × sample_interval_ns / ops`, and 0 when `ops == 0`.
//! - Malformed input (a line without a count, a count that is not a `u64`,
//!   an empty stack, a total that overflows `u64`) is `Err`, never a panic.

/// Substrings that mark a frame as a mutex wait.
pub const MUTEX_WAIT: &[&str] = &["pthread_mutex_lock", "psynch_mutexwait"];

/// Substrings that mark a frame as a rwlock wait.
pub const RWLOCK_WAIT: &[&str] = &[
    "pthread_rwlock_rdlock",
    "pthread_rwlock_wrlock",
    "psynch_rw_rdlock",
    "psynch_rw_wrlock",
];

/// One parsed line: frames from root to leaf, and its sample count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FoldedStack {
    /// Frames, root first.
    pub frames: Vec<String>,
    /// Samples.
    pub samples: u64,
}

/// A frame's self time.
#[derive(Debug, Clone, PartialEq)]
pub struct FrameCost {
    /// Frame name.
    pub frame: String,
    /// Samples with this frame as the leaf.
    pub self_samples: u64,
    /// `self_samples / total samples`.
    pub self_fraction: f64,
}

/// Lock waits found in a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct LockWait {
    /// Every sample in the profile.
    pub total_samples: u64,
    /// Samples blocked in a mutex.
    pub mutex_samples: u64,
    /// Samples blocked in a rwlock.
    pub rwlock_samples: u64,
    /// `mutex_samples × sample_interval_ns / ops`.
    pub mutex_ns_per_op: f64,
    /// `rwlock_samples × sample_interval_ns / ops`.
    pub rwlock_ns_per_op: f64,
}

/// Parses folded stacks, one entry per non-blank line, in input order.
pub fn parse_folded(_text: &str) -> Result<Vec<FoldedStack>, String> {
    todo!("slice 007: folded stacks")
}

/// The `n` frames with the most self samples.
pub fn top_self_frames(_text: &str, _n: usize) -> Result<Vec<FrameCost>, String> {
    todo!("slice 007: top frames")
}

/// Mutex and rwlock waits in a profile sampled every `sample_interval_ns`
/// over a run of `ops` ops.
pub fn lock_wait(_text: &str, _sample_interval_ns: u64, _ops: u64) -> Result<LockWait, String> {
    todo!("slice 007: lock waits")
}
