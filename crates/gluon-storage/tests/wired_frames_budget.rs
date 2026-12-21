//! Slice 054, §10 rulings R1, R2 and 5: with the frame arena on, the heap
//! the arena holds tracks the frames it has handed out, plus at most one
//! slab and the slabs' side tables. This is the property behind
//! `table_cache_metadata::metadata_within_share` (the arena must not hold
//! the block cache's whole capacity as heap while the cache is not full),
//! at a small size, in a fast file.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, tracks the net bytes allocated minus freed
//! and their peak. Each case runs on a fresh thread with
//! `Background::Inline`, so only its own open and gets count.
//!
//! **The fixture.** One store of a single table of 100-byte values (about
//! 36 entries per 4 KiB page) is built twice, identically, on two
//! `SimFs`. Each is reopened with a 16 MiB block cache (about 3,900 pages,
//! far more than the fill reads), once with `wire_frames = false` (boxed
//! frames: every page its own 4 KiB heap frame) and once with
//! `wire_frames = true` (the arena). With the allocator armed from before
//! the open, the thread reads one key per page in key order: a pure fill,
//! no eviction. After each get it records the net heap, the cache's pages
//! and charge, and the arena's stats.
//!
//! **What is asserted.**
//!
//! - Premise: both runs cache the same pages and charge the same bytes
//!   after every get (the cache's charge is unchanged by the arena, §2).
//! - The wired run's arena hands out the frames (`FrameStats::frames_out`
//!   at least the pages cached, no fallback), and its slabs hold them: `slabs × 256 >=
//!   frames_out`, with at most one slab beyond what they fill
//!   (`slabs <= frames_out / 256 + 1`, ruling R1).
//! - **The bound.** The boxed run is the oracle for everything but the
//!   frames: it holds one 4 KiB heap frame per frame in use. So after each
//!   get, the wired run's net heap is at most the boxed run's plus one slab
//!   of frames (1 MiB, the one partly used) plus, per slab allocated, its
//!   side table (4 bytes per frame, ruling R2) and one 16 KiB VM page of
//!   alignment slack, plus the staging slots allocated with the arena
//!   ([`STAGING`], slice 058), plus [`SLACK`]. The same bound holds for the peak
//!   over the whole open and fill.
//!
//! The eager arena of 4599bda allocates the cache's whole capacity at open
//! (about 16.5 MiB here), so it fails the bound from the first get.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::{Background, FrameStats};
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, Options, WriteBatch};
use gluon_sys::StagingSlots;

// ---------------------------------------------------------------------------
// Counting allocator

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static NET: Cell<i64> = const { Cell::new(0) };
    static PEAK: Cell<i64> = const { Cell::new(0) };
}

fn net(delta: i64) {
    let armed = ARMED.try_with(Cell::get).unwrap_or(false);
    if armed {
        let _ = NET.try_with(|n| {
            let now = n.get() + delta;
            n.set(now);
            let _ = PEAK.try_with(|p| p.set(p.get().max(now)));
        });
    }
}

struct Counting;

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            net(layout.size() as i64);
        }
        p
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        let p = unsafe { System.alloc_zeroed(layout) };
        if !p.is_null() {
            net(layout.size() as i64);
        }
        p
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            net(new_size as i64 - layout.size() as i64);
        }
        p
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) };
        net(-(layout.size() as i64));
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn arm() {
    NET.with(|n| n.set(0));
    PEAK.with(|p| p.set(0));
    ARMED.with(|a| a.set(true));
}

fn disarm() {
    ARMED.with(|a| a.set(false));
}

fn net_now() -> i64 {
    NET.with(Cell::get)
}

fn peak_now() -> i64 {
    PEAK.with(Cell::get)
}

// ---------------------------------------------------------------------------
// Fixture

const KEYS: u64 = 48_000;
const VALUE: usize = 100;
/// Keys between two gets: more than a page's entries, so each get reads a
/// page of its own.
const STEP: u64 = 40;
const CACHE: u64 = 16 << 20;
const DIR: &str = "/db";

/// Frames of a whole slab (a slab is at most 1 MiB of frames).
const SLAB_FRAMES: u64 = (1 << 20) / 4096;
/// One slab's frames: the most of the arena's heap that is not frames in
/// use (the slab partly used).
const ONE_SLAB: i64 = 1 << 20;
/// Per slab allocated: its side table (4 bytes per frame, ruling R2) and
/// one 16 KiB VM page of alignment slack.
const PER_SLAB: i64 = 4 * SLAB_FRAMES as i64 + (16 << 10);
/// Slice 058: the arena's packed staging slots, allocated with it (only
/// with `wire_frames`): `SLOTS` x `SLOT_BYTES` (256 KiB) in one allocation,
/// plus one 16 KiB VM page of alignment slack (16 KiB aligned).
const STAGING: i64 = (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as i64 + (16 << 10);
/// What the two runs may differ by beyond the arena: the arena's own small
/// structures (its spare pools' shards, a slab directory) and noise.
const SLACK: i64 = 64 << 10;

fn key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&i.to_be_bytes());
    k
}

fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; VALUE];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn opts(wire: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = CACHE;
    o.background = Background::Inline;
    o.wire_frames = wire;
    o
}

/// The store: one table holding every key, on a fresh `SimFs`.
fn build() -> SimFs {
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), Path::new(DIR), opts(false)).expect("build: open");
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
        b.put(&key(i), &value(i));
        if b.len() == 256 {
            db.write(&b, false).expect("build: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("build: write");
    }
    db.flush().expect("build: flush");
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(1),
        "fixture: one L0 table"
    );
    db.close().expect("build: close");
    sim
}

/// One run's observations after each get of the fill.
struct Run {
    /// Net heap from before the open.
    nets: Vec<i64>,
    entries: Vec<u64>,
    usage: Vec<u64>,
    stats: Vec<FrameStats>,
    /// Peak net heap over the open and the fill.
    peak: i64,
}

/// Opens the store on `sim` with `wire_frames = wire` and fills the cache,
/// measured from before the open, on a fresh thread.
fn fill(sim: SimFs, wire: bool) -> Run {
    std::thread::spawn(move || {
        let gets = KEYS.div_ceil(STEP) as usize;
        let mut run = Run {
            nets: Vec::with_capacity(gets),
            entries: Vec::with_capacity(gets),
            usage: Vec::with_capacity(gets),
            stats: Vec::with_capacity(gets),
            peak: 0,
        };
        arm();
        let db = Db::open(Arc::new(sim), Path::new(DIR), opts(wire)).expect("open");
        for i in (0..KEYS).step_by(STEP as usize) {
            let v = db.get(&key(i)).expect("get");
            assert_eq!(v.as_deref(), Some(&value(i)[..]), "wire {wire}: get {i}");
            drop(v);
            // Each push fits the capacity reserved above: no allocation.
            run.nets.push(net_now());
            run.entries.push(db.cache_entries());
            run.usage.push(db.cache_usage());
            run.stats.push(db.frame_stats());
        }
        run.peak = peak_now();
        disarm();
        db.close().expect("close");
        run
    })
    .join()
    .expect("fill thread")
}

/// Slice 054 (§10, rulings R1, R2 and 5): see the module notes.
#[test]
fn arena_heap_tracks_the_frames_in_use_through_a_fill() {
    let off = fill(build(), false);
    let on = fill(build(), true);
    let gets = off.nets.len();
    assert_eq!(
        on.nets.len(),
        gets,
        "test bug: the runs made different gets"
    );

    // Premise: a pure fill, alike in both runs.
    let last = gets - 1;
    assert!(
        off.entries.windows(2).all(|w| w[0] <= w[1]) && off.entries[last] >= gets as u64 / 2,
        "fixture: the fill should admit about a page per get and evict nothing: {} pages after \
         {gets} gets",
        off.entries[last]
    );
    for j in 0..gets {
        assert_eq!(
            (on.entries[j], on.usage[j]),
            (off.entries[j], off.usage[j]),
            "premise: after get {j}, the wired run caches (pages, charged bytes) unlike the \
             boxed run"
        );
        assert_eq!(
            off.stats[j],
            FrameStats::default(),
            "premise: no arena without wire_frames"
        );
    }

    let st = on.stats[last];
    // The bound, after every get.
    let bound = |s: &FrameStats| ONE_SLAB + s.slabs.max(1) as i64 * PER_SLAB + STAGING + SLACK;
    let mut worst: Option<(usize, i64, i64)> = None;
    for j in 0..gets {
        let over = on.nets[j] - off.nets[j];
        let b = bound(&on.stats[j]);
        if over > b && worst.is_none_or(|(_, o, bb)| over - b > o - bb) {
            worst = Some((j, over, b));
        }
    }
    let most_slabs = on.stats.iter().map(|s| s.slabs).max().unwrap_or(0);
    eprintln!(
        "{gets} gets, {} pages cached: net heap boxed {} B, wired {} B; peak boxed {} B, wired \
         {} B; {st:?}",
        on.entries[last], off.nets[last], on.nets[last], off.peak, on.peak
    );
    if let Some((j, over, b)) = worst {
        panic!(
            "after get {j} ({} pages cached, {:?}), the wired run holds {over} B more heap than \
             the boxed run ({} B against {} B): the arena holds more than the frames in use \
             plus one slab ({ONE_SLAB} B), the slabs' side tables and alignment \
             ({PER_SLAB} B each) and the staging slots ({STAGING} B), bound {b} B",
            on.entries[j], on.stats[j], on.nets[j], off.nets[j]
        );
    }

    // The bound, at the peak over the open and the fill.
    let peak_bound = ONE_SLAB + most_slabs.max(1) as i64 * PER_SLAB + STAGING + SLACK;
    assert!(
        on.peak - off.peak <= peak_bound,
        "peak live heap over the open and the fill: wired {} B ({} MiB), boxed {} B; the arena \
         may add at most one slab, the side tables and the staging slots ({peak_bound} B with \
         {most_slabs} slabs), \
         it added {} B",
        on.peak,
        on.peak >> 20,
        off.peak,
        on.peak - off.peak
    );

    // The arena hands out the frames, and its slabs hold them, with at
    // most one slab beyond what they fill (ruling R1).
    assert!(
        st.arena_frames > 0 && st.fallbacks == 0,
        "premise: the wired run's frames all come from its arena: {st:?}"
    );
    assert!(
        st.frames_out >= on.entries[last] && st.frames_out > 0,
        "the arena reports {} frames handed out with {} pages cached, each in a frame of its \
         own: {st:?}",
        st.frames_out,
        on.entries[last]
    );
    for (j, s) in on.stats.iter().enumerate() {
        assert!(
            s.slabs * SLAB_FRAMES >= s.frames_out && s.slabs <= s.frames_out / SLAB_FRAMES + 1,
            "after get {j}: {} slabs for {} frames handed out: the slabs must hold them, with \
             at most one beyond what they fill ({s:?})",
            s.slabs,
            s.frames_out
        );
    }
}
