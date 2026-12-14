//! Slice 046 (§5): the I/O clock.
//!
//! [`Fs::io_clock`](super::Fs::io_clock) is the only clock the store reads,
//! as [`Fs::nonce`](super::Fs::nonce) is its only randomness. `StdFs`
//! returns an `Instant`-based clock; `SimFs` a virtual one, after
//! `SimFs::set_device`; every other `Fs` none, and the gate then runs in
//! static mode.

use std::fmt::Debug;

/// A monotonic clock, in nanoseconds from an arbitrary origin.
pub trait IoClock: Send + Sync + Debug {
    /// The time now. Never smaller than an earlier reading of this clock.
    fn now_ns(&self) -> u64;
}
