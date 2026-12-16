//! Slice 054: shared helpers for `tests/wired_frames*.rs` (the arena's
//! tests in `gluon-sys`).
//!
//! # The interface under test (slice 054, `gluon_sys`)
//!
//! ```text
//! WiredFrames::new(frames, wire) -> io::Result<WiredFrames>
//!                                   frames of 4 KiB in slabs of at most 1 MiB
//!                                   (256 frames), each 16 KiB-aligned and
//!                                   allocated by the take that first needs it
//!                                   (§10 ruling R1: no slab at `new`);
//!                                   wire: mlock each slab as it opens (macOS only)
//! WiredFrames::capacity(), available(), frames_out()
//! WiredFrames::take() -> Option<WiredFrame>
//!                                   None: exhausted, or the slab could not be wired
//! drop(WiredFrame)                  gives the frame back to its arena
//! WiredFrame: Deref/DerefMut<Target = [u8; 4096]>, addr()
//! WiredFrames::is_wired(), wired_bytes()
//! WiredFrames::slab_count(), slab_regions()
//!                                   the opened slabs' frames, in slot order:
//!                                   slab k holds slots 256k .. 256k + len/4096
//! WiredFrames::region()             the first slab's frames (0..0 before any take)
//! WiredFrames::fail_mlock(on)       test hook: every mlock fails (process-wide)
//! WiredFrames::plant_double_handout(on)
//!                                   canary ArenaDoubleHandout (--cfg gluon_canary)
//! vm_wired(addr, len) -> io::Result<bool>
//!                                   macOS oracle: user_wired_count > 0 over the range
//! ```
//!
//! Seeds: `GLUON_WIRED_SEED` replays one seed; otherwise
//! `0..GLUON_WIRED_SEEDS` (default per test). Every failure message names
//! its seed.

#![allow(dead_code)]

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_sys::{WiredFrame, WiredFrames};

/// Bytes of a frame.
pub const FRAME: usize = 4096;
/// The arena's region alignment (a 16 KiB VM page).
pub const REGION_ALIGN: usize = 16 << 10;
/// The largest slab the arena wires at once.
pub const SLAB: usize = 1 << 20;
/// Frames per (full) slab.
pub const SLAB_FRAMES: usize = SLAB / FRAME;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_WIRED_SEED` replays one seed; otherwise `0..GLUON_WIRED_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_WIRED_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_WIRED_SEEDS").unwrap_or(default)).collect()
}

/// A small deterministic generator (xorshift64*).
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0054_A4E4_A5EE_D5ED | 1)
    }

    pub fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n.max(1)
    }
}

/// The slot of `f` in `a`: (slab `k`, index `i` in the slab) as one
/// number, `k × 256 + i`. Checks first that the frame is 4 KiB-aligned,
/// lies wholly inside exactly one of `a`'s opened slabs
/// ([`WiredFrames::slab_regions`], in slot order), and that its bytes are
/// at its address. A frame handed out lies in a slab opened before the
/// take returned, so the slabs read after it hold it, also while other
/// threads open more.
pub fn slot_of(a: &WiredFrames, f: &WiredFrame, ctx: &str) -> usize {
    let regions = a.slab_regions();
    let addr = f.addr();
    assert!(
        addr.is_multiple_of(FRAME),
        "{ctx}: frame at {addr:#x} is not 4 KiB-aligned"
    );
    let hits: Vec<usize> = regions
        .iter()
        .enumerate()
        .filter(|(_, r)| addr >= r.start && addr + FRAME <= r.end)
        .map(|(k, _)| k)
        .collect();
    assert_eq!(
        hits.len(),
        1,
        "{ctx}: frame at {addr:#x} lies in slabs {hits:?} of the opened slabs {regions:x?} \
         (want exactly one)"
    );
    let k = hits[0];
    assert_eq!(
        f.as_ptr().addr(),
        addr,
        "{ctx}: the frame's bytes are not at its address"
    );
    k * SLAB_FRAMES + (addr - regions[k].start) / FRAME
}

/// Fills `f` with `stamp`.
pub fn stamp(f: &mut WiredFrame, stamp: u8) {
    f.fill(stamp);
}

/// Whether every byte of `f` is `stamp`; the first byte that is not.
pub fn check_stamp(f: &WiredFrame, stamp: u8) -> Option<(usize, u8)> {
    f.iter()
        .enumerate()
        .find(|&(_, &b)| b != stamp)
        .map(|(i, &b)| (i, b))
}

/// Panic text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with a non-string payload".to_string()
    }
}

/// Acceptance 1, the concurrency case: `threads` threads take and return
/// frames of one arena of `frames` frames, `iters` steps each, chosen by
/// `seed`. Each thread holds up to `hold` frames at once; `frames` below
/// `threads × hold` makes takes meet an exhausted arena under contention.
///
/// A frame handed out is marked held (an atomic flag per slot, the slot
/// being (slab, index) by [`slot_of`]): a slot
/// handed out while marked is a duplicate. Each holder fills its frame
/// with a stamp of its own and checks it is intact before returning it
/// (clearing the flag first, then dropping the frame): another holder of
/// the same memory would have overwritten it. After every thread joins,
/// no slot is lost or duplicated: `available() == capacity()`, and
/// `capacity()` takes return distinct frames and the next returns `None`.
///
/// `setup` runs on the arena before the threads start (the canary test
/// plants its bug there). Panics, naming the seed, on any violation.
#[allow(clippy::too_many_arguments)]
pub fn concurrency_case(
    seed: u64,
    frames: usize,
    wire: bool,
    threads: usize,
    hold: usize,
    iters: usize,
    setup: &dyn Fn(&WiredFrames),
) {
    let ctx = format!("seed {seed}, {frames} frames, wire {wire}, {threads} threads");
    let arena =
        Arc::new(WiredFrames::new(frames, wire).unwrap_or_else(|e| panic!("{ctx}: new: {e}")));
    setup(&arena);
    let held: Arc<Vec<AtomicBool>> =
        Arc::new((0..frames).map(|_| AtomicBool::new(false)).collect());
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let arena = Arc::clone(&arena);
            let held = Arc::clone(&held);
            let ctx = format!("{ctx}, thread {t}");
            std::thread::spawn(move || {
                let mut rng = Rng::new(seed ^ ((t as u64 + 1) << 40));
                let mut mine: Vec<(WiredFrame, usize, u8)> = Vec::with_capacity(hold);
                for i in 0..iters {
                    let give = !mine.is_empty() && (mine.len() == hold || rng.below(2) == 0);
                    if give {
                        let j = rng.below(mine.len() as u64) as usize;
                        let (f, slot, s) = mine.swap_remove(j);
                        if let Some((at, b)) = check_stamp(&f, s) {
                            panic!(
                                "{ctx}, step {i}: slot {slot} was overwritten while held \
                                 (byte {at} is {b:#04x}, want {s:#04x}): handed out twice"
                            );
                        }
                        held[slot].store(false, Ordering::SeqCst);
                        drop(f);
                    } else if let Some(mut f) = arena.take() {
                        let slot = slot_of(&arena, &f, &format!("{ctx}, step {i}"));
                        assert!(
                            !held[slot].swap(true, Ordering::SeqCst),
                            "{ctx}, step {i}: slot {slot} handed out while another holder has it"
                        );
                        let s = (t as u8).wrapping_mul(37).wrapping_add(i as u8) | 1;
                        stamp(&mut f, s);
                        mine.push((f, slot, s));
                    }
                }
                for (f, slot, s) in mine {
                    if let Some((at, b)) = check_stamp(&f, s) {
                        panic!(
                            "{ctx}, at the end: slot {slot} was overwritten while held \
                             (byte {at} is {b:#04x}, want {s:#04x}): handed out twice"
                        );
                    }
                    held[slot].store(false, Ordering::SeqCst);
                    drop(f);
                }
            })
        })
        .collect();
    let mut failure = None;
    for h in handles {
        if let Err(p) = h.join() {
            failure.get_or_insert_with(|| panic_text(p.as_ref()));
        }
    }
    if let Some(f) = failure {
        panic!("{f}");
    }
    assert_eq!(
        arena.available(),
        arena.capacity(),
        "{ctx}: after every frame came back, {} of {} frames are available",
        arena.available(),
        arena.capacity()
    );
    let mut all = Vec::with_capacity(frames);
    let mut slots = std::collections::BTreeSet::new();
    for k in 0..frames {
        let f = arena.take().unwrap_or_else(|| {
            panic!("{ctx}: take {k} of {frames} after the run: a slot was lost")
        });
        let slot = slot_of(&arena, &f, &ctx);
        assert!(
            slots.insert(slot),
            "{ctx}: slot {slot} handed out twice after the run"
        );
        all.push(f);
    }
    assert!(
        arena.take().is_none(),
        "{ctx}: a frame past the capacity after the run: a slot was duplicated"
    );
}
