//! Slice TST-3: the frame arena's free list (`gluon-sys/src/free_list.rs`)
//! under loom, which runs a program in every interleaving and with every
//! value the C11 orderings let a load return.
//!
//! What loom 0.7 leaves out (its README and source): a `SeqCst` access is
//! checked as `AcqRel`, load buffering is not explored, and
//! `compare_exchange_weak` never fails spuriously. The list has no `SeqCst`
//! access, and a spurious failure only takes the retry a real one takes.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;

use loom::cell::UnsafeCell;
use loom::sync::Arc;
use loom::thread;

/// What `free_list.rs` takes its atomics from.
mod sync {
    pub(crate) use loom::sync::atomic::{AtomicU32, AtomicU64, Ordering};
}

#[path = "../../src/free_list.rs"]
mod free_list;

use free_list::FreeList;

const SLOTS: usize = 2;

/// An arena of two frames, both free, slot 0 on top.
struct Arena {
    free: FreeList,
    links: [sync::AtomicU32; SLOTS],
    frames: [UnsafeCell<u32>; SLOTS],
}

impl Arena {
    fn new() -> Arena {
        let a = Arena {
            free: FreeList::new(),
            links: std::array::from_fn(|_| sync::AtomicU32::new(0)),
            frames: std::array::from_fn(|_| UnsafeCell::new(0)),
        };
        a.push(1);
        a.push(0);
        a
    }

    /// Pops a slot and writes its frame. Loom fails the model if another
    /// thread's access to the frame does not happen before the write.
    fn pop(&self) -> Option<usize> {
        let slot = self.free.pop(|s| self.links.get(s))?;
        // SAFETY: the pointer is valid for the call, and loom has checked
        // that no other access is concurrent with this one.
        self.frames[slot].with_mut(|f| unsafe { *f += 1 });
        Some(slot)
    }

    fn push(&self, slot: usize) {
        self.free.push(slot, |s| self.links.get(s));
    }
}

/// One thread pops; the other pops twice and pushes its first slot back,
/// the ABA of a stack. Then whatever is free is popped: every slot is held
/// or free, exactly once. A pop that took a stale successor shows only
/// there, as a slot both held and free.
fn pop_against_pop_pop_push() {
    let arena = Arc::new(Arena::new());
    let a = Arc::clone(&arena);
    let one = thread::spawn(move || a.pop());
    let a = Arc::clone(&arena);
    let two = thread::spawn(move || {
        let first = a.pop();
        let second = a.pop();
        if let Some(slot) = first {
            a.push(slot);
        }
        second
    });

    let mut seen = [false; SLOTS];
    let mut see = |slot: usize, how: &str| {
        assert!(!seen[slot], "slot {slot} {how}, and seen before");
        seen[slot] = true;
    };
    let held = [one.join().unwrap(), two.join().unwrap()];
    for slot in held.into_iter().flatten() {
        see(slot, "is held");
    }
    while let Some(slot) = arena.pop() {
        see(slot, "is free");
    }
    assert_eq!(seen, [true; SLOTS], "a slot is neither held nor free");
}

/// Runs `program` in every interleaving and prints how many there were.
fn check(name: &str, program: fn()) {
    let runs = std::sync::Arc::new(AtomicUsize::new(0));
    let count = std::sync::Arc::clone(&runs);
    let mut model = loom::model::Builder::new();
    // No `LOOM_*` variable may cut the search short.
    model.preemption_bound = None;
    model.max_permutations = None;
    model.max_duration = None;
    let start = Instant::now();
    model.check(move || {
        count.fetch_add(1, Relaxed);
        program();
    });
    eprintln!(
        "{name}: {} executions in {:.2?}",
        runs.load(Relaxed),
        start.elapsed()
    );
}

#[test]
fn a_slot_is_held_or_free_exactly_once() {
    check("pop | pop pop push", pop_against_pop_pop_push);
}
