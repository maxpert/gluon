//! The free list of a [`WiredFrames`](crate::WiredFrames) arena: a
//! lock-free stack (Treiber) of slot numbers, described with the arena in
//! `lib.rs`. Each free slot's successor lies in a link the caller keeps,
//! which `pop` and `push` look up through a closure.
//!
//! Slice TST-3: `models/tests/free_list.rs` compiles this file against
//! loom's atomics, so it names them only through `super::sync` and uses
//! nothing else of the crate.

use super::sync::{AtomicU32, AtomicU64, Ordering};

/// The low half of a free-list head: the top slot plus one, 0 for empty.
#[inline]
fn head_slot(h: u64) -> u32 {
    h as u32
}

/// A head after `h` with top `slot_plus_1`: the tag bumped.
#[inline]
fn head_with(h: u64, slot_plus_1: u32) -> u64 {
    ((h >> 32).wrapping_add(1) << 32) | u64::from(slot_plus_1)
}

/// A stack of free slots.
pub(crate) struct FreeList {
    /// `tag << 32 | (slot + 1)`, 0 in the low half for empty.
    head: AtomicU64,
}

impl FreeList {
    /// An empty list.
    pub(crate) fn new() -> FreeList {
        FreeList {
            head: AtomicU64::new(0),
        }
    }

    /// Pops a free slot. `link` gives a slot's link.
    pub(crate) fn pop<'a>(&self, link: impl Fn(usize) -> Option<&'a AtomicU32>) -> Option<usize> {
        let mut h = self.head.load(Ordering::Acquire);
        loop {
            let top = head_slot(h);
            let slot = top.checked_sub(1)? as usize;
            // A stale read when another thread popped `slot` meanwhile: the
            // tag has changed, so the compare-exchange below fails. The
            // slot's slab stays open while the arena lives.
            let next = link(slot).map_or(0, |n| n.load(Ordering::Relaxed));
            match self.head.compare_exchange_weak(
                h,
                head_with(h, next),
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(slot),
                Err(now) => h = now,
            }
        }
    }

    /// Pushes `slot`, which the caller holds. `link` gives a slot's link.
    pub(crate) fn push<'a>(&self, slot: usize, link: impl Fn(usize) -> Option<&'a AtomicU32>) {
        let Some(link) = link(slot) else {
            return;
        };
        // `slot < frames <= u32::MAX - 1` (checked at `WiredFrames::new`).
        let me = slot as u32 + 1;
        let mut h = self.head.load(Ordering::Relaxed);
        loop {
            link.store(head_slot(h), Ordering::Relaxed);
            // Release: the frame's bytes, and `link`, are seen by the next
            // taker of `slot`, whose pop acquires this head.
            match self.head.compare_exchange_weak(
                h,
                head_with(h, me),
                Ordering::Release,
                Ordering::Relaxed,
            ) {
                Ok(_) => return,
                Err(now) => h = now,
            }
        }
    }
}
