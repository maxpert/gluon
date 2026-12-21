//! Slice 025 (design 04 §4.6, §4.8 "Charge" and "Off means off"): the
//! entry cache's allocations, counted.
//!
//! This binary installs a global allocator that forwards to `System` and,
//! on the thread that armed it, counts allocations and the bytes allocated
//! and freed (`realloc` counts as a free of the old size and an
//! allocation of the new). Tests run on their own threads, so other tests
//! never count.
//!
//! What is asserted:
//!
//! - **The charge is exact.** The heap bytes `EntryCache` construction
//!   leaves live equal `allocated_bytes()`, and are at most the share.
//! - **Nothing after construction.** Under random entry sizes, `fill`,
//!   `stamp`, `kill` and a missing `get` allocate nothing; a value hit
//!   allocates only the returned value (one allocation, none for an empty
//!   value); an absent hit allocates nothing. So the live bytes never pass
//!   the share.
//! - **Off means off.** With the share at 0, `Db::open` leaves live, past
//!   the store's other fixed structures (the block cache's arena slabs and
//!   staging slots, the decoder pool), less than the stamp table alone
//!   (512 KiB): nothing of the entry cache. A
//!   `put` and a first `get` allocate the same with the cache on as off:
//!   the stamp, the kill and the fill allocate nothing on the paths of
//!   today.
//! - **A hit allocates only the value**, as `get_alloc_*` holds a cached
//!   `get` to.
//!
//! Seeds: `GLUON_EC_ALLOC_SEEDS` (default 4), `GLUON_EC_ALLOC_SEED=n`.

mod entry_cache_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use entry_cache_util::{off, on, open, panic_text, rand_bytes, seeds};
use gluon_storage::budget::decoder_pool_bytes;
use gluon_storage::db::Background;
use gluon_storage::entry_cache::{EntryCache, Fill, STAMP_TABLE_BYTES, entry_bytes};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::key_hash;
use gluon_storage::{Db, Options};
use gluon_sys::StagingSlots;

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<u64> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<u64> = const { Cell::new(0) };
    static FREED_BYTES: Cell<u64> = const { Cell::new(0) };
}

fn armed() -> bool {
    ARMED.try_with(Cell::get).unwrap_or(false)
}

fn on_alloc(size: usize) {
    if armed() {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        let _ = ALLOC_BYTES.try_with(|c| c.set(c.get() + size as u64));
    }
}

fn on_free(size: usize) {
    if armed() {
        let _ = FREED_BYTES.try_with(|c| c.set(c.get() + size as u64));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counters only touch
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        on_alloc(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        on_free(layout.size());
        on_alloc(new_size);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        on_free(layout.size());
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// What one measured closure did on this thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Count {
    allocs: u64,
    alloc_bytes: u64,
    freed_bytes: u64,
}

impl Count {
    /// Bytes left live.
    fn live(&self) -> i64 {
        self.alloc_bytes as i64 - self.freed_bytes as i64
    }
}

fn measure<T>(f: impl FnOnce() -> T) -> (T, Count) {
    ALLOCS.with(|c| c.set(0));
    ALLOC_BYTES.with(|c| c.set(0));
    FREED_BYTES.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let t = f();
    ARMED.with(|a| a.set(false));
    let n = Count {
        allocs: ALLOCS.with(Cell::get),
        alloc_bytes: ALLOC_BYTES.with(Cell::get),
        freed_bytes: FREED_BYTES.with(Cell::get),
    };
    (t, n)
}

const MIB: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// The charge

#[test]
fn construction_allocates_exactly_its_charge_within_the_share() {
    for share in [4 * MIB, 4 * MIB + 4_097, 16 * MIB, 40 * MIB + 3] {
        for stripes in [1u32, 2, 8] {
            let (c, n) = measure(|| EntryCache::with_stripes(share, 1024, stripes).unwrap());
            let ctx = format!("share {share}, stripes {stripes}: {n:?}");
            assert!(n.live() > 0, "{ctx}");
            let live = n.live() as u64;
            assert!(live <= share, "{ctx}: {live} bytes live, above the share");
            assert_eq!(
                c.allocated_bytes(),
                live,
                "{ctx}: the charge is what is allocated"
            );
            assert!(
                live + 1024 * u64::from(stripes) + 4096 >= share,
                "{ctx}: the rings take the rest of the share"
            );
        }
        let (c, n) = measure(|| EntryCache::new(share, 1024).unwrap());
        let live = n.live() as u64;
        assert!(live <= share, "share {share}, default stripes: {live}");
        assert_eq!(c.allocated_bytes(), live);
    }
}

#[test]
fn operations_allocate_nothing_but_returned_values() {
    for seed in seeds("GLUON_EC_ALLOC_SEEDS", "GLUON_EC_ALLOC_SEED", 4) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| ops_case(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_EC_ALLOC_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

fn ops_case(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0xA110C);
    let share = 4 * MIB;
    let stripes = [1u32, 4][(seed % 2) as usize];
    let (c, n) = measure(|| EntryCache::with_stripes(share, 1024, stripes).unwrap());
    let base = n.live() as u64;
    let mut seq = 1u64;
    // Keys and values are built outside the measured calls.
    let keys: Vec<Vec<u8>> = (0..3_000)
        .map(|i| {
            let mut k = format!("key{i}").into_bytes();
            let extra = rng.below(40);
            k.extend(rand_bytes(&mut rng, extra));
            k
        })
        .collect();
    let mut live = 0i64;
    for op in 0..20_000u32 {
        let k = &keys[rng.below(keys.len() as u64) as usize];
        let h = key_hash(k);
        let ctx = format!("op {op}");
        match rng.below(10) {
            0..=3 => {
                let vlen = match rng.below(8) {
                    0 => 0,
                    1 => 900 + rng.below(200),
                    _ => rng.below(300),
                };
                let v = rand_bytes(&mut rng, vlen);
                let absent = rng.chance(1, 5);
                let ans = if absent { None } else { Some(v.as_slice()) };
                let as_of = seq;
                let (f, n) = measure(|| c.fill(h, k, ans, as_of, as_of));
                assert_eq!(n.allocs, 0, "{ctx}: fill allocated: {n:?}");
                let size = entry_bytes(k.len(), if absent { 0 } else { v.len() });
                if size > 1024 {
                    assert_eq!(f, Fill::TooLarge, "{ctx}");
                }
                live += n.live();
            }
            4..=7 => {
                let s = seq;
                let (got, n) = measure(|| {
                    let g = c.get(h, k, s);
                    let shape = g.as_ref().map(|v| v.as_ref().map(Vec::len));
                    drop(g);
                    shape
                });
                let want = match got {
                    Some(Some(len)) if len > 0 => 1,
                    _ => 0,
                };
                assert_eq!(n.allocs, want, "{ctx}: get {got:?} allocated: {n:?}");
                live += n.live();
            }
            8 => {
                seq += 1;
                let s = seq;
                let (_, n) = measure(|| {
                    c.stamp(h, s);
                    c.kill(h, k);
                });
                assert_eq!(n.allocs, 0, "{ctx}: stamp and kill allocated: {n:?}");
                live += n.live();
            }
            _ => {
                let (_, n) = measure(|| c.stats());
                assert_eq!(n.allocs, 0, "{ctx}: stats allocated");
            }
        }
        assert!(
            live >= 0 && base + live as u64 <= share,
            "{ctx}: live {}",
            base as i64 + live
        );
        if op % 1000 == 0 {
            assert_eq!(c.allocated_bytes(), base, "{ctx}: the charge does not move");
        }
    }
}

// ---------------------------------------------------------------------------
// Off means off, and the paths of today

fn steady_db(opts: Options) -> (SimFs, Db) {
    let fs = SimFs::new();
    let db = open(Arc::new(fs.clone()), opts).unwrap();
    (fs, db)
}

/// Frames of a whole slab of the block cache's frame arena (slice 054: a
/// slab is at most 1 MiB of 4 KiB frames).
const SLAB_FRAMES: u64 = (1 << 20) / 4096;
/// The most heap one slab of the frame arena may hold (slice 054, rulings
/// R1 and R2): its 1 MiB of frames, its side table (4 bytes per frame),
/// and one 16 KiB VM page of alignment slack.
const SLAB_HEAP: u64 = (1 << 20) + 4 * SLAB_FRAMES + (16 << 10);

/// What the open leaves live, less the fixed structures of the store that
/// are not the entry cache's, is below `STAMP_TABLE_BYTES`. Subtracted:
///
/// - the block cache's frame arena (slice 054, §10, ruling 4), which holds
///   heap lazily, one slab at a time (ruling R1): [`SLAB_HEAP`] for each
///   slab the open left, at most one;
/// - its staging slots (slice 058), one allocation of `SLOTS` x
///   `SLOT_BYTES` made with the arena and charged to metadata at open;
/// - the decoder pool (slice CC, C7), made whole at every open, codec or
///   not, and charged as its own share: `budget::decoder_pool_bytes`.
///
/// What is left is mostly the block cache's shard tables (maps, rings,
/// free lists and ghosts, sized at creation: slice 041), about 380 KB at
/// this 8 MiB cache's 16 shards.
#[test]
fn off_open_allocates_nothing_of_the_cache() {
    let opts = off(Background::Inline);
    let pool = decoder_pool_bytes(&opts);
    let ((_fs, db), n) = measure(|| steady_db(opts));
    let frames = db.frame_stats();
    assert!(
        frames.slabs <= 1,
        "open with the cache off left {} slabs of the block cache's arena: at most one \
         ({frames:?})",
        frames.slabs
    );
    let arena = frames.slabs * SLAB_HEAP;
    let staging = if db.staging_slots().is_some() {
        (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64
    } else {
        0
    };
    let live = n.live() - (arena + staging + pool) as i64;
    assert!(
        live < STAMP_TABLE_BYTES as i64,
        "open with the cache off left {live} bytes live beyond the block cache's arena slabs \
         ({arena} B, {frames:?}), its staging slots ({staging} B) and the decoder pool \
         ({pool} B); {} B in all: the stamp table alone is {STAMP_TABLE_BYTES}",
        n.live()
    );
    drop(db);
}

#[test]
fn on_open_allocates_the_share() {
    let opts = on(Background::Inline);
    let share = opts.block_cache_bytes * u64::from(opts.entry_cache_share) / 100;
    let ((_fs, db), n) = measure(|| steady_db(opts));
    let live = n.live() as u64;
    let stats = db.entry_cache_stats().expect("cache on");
    assert_eq!(stats.share_bytes, share);
    assert!(stats.allocated_bytes <= share, "{stats:?}");
    assert!(
        stats.allocated_bytes + (64 << 10) >= share,
        "the share is allocated at open, rings included: {stats:?}"
    );
    assert!(
        live >= stats.allocated_bytes,
        "open left {live} live: {stats:?}"
    );
}

/// Allocations of `f` on `db` after two warm-up calls of `warm`.
fn count_after_warmup(db: &Db, warm: impl Fn(&Db, u32), f: impl FnOnce(&Db)) -> Count {
    warm(db, 0);
    warm(db, 1);
    measure(|| f(db)).1
}

#[test]
fn a_put_allocates_the_same_with_the_cache_on_as_off() {
    let mut counts = Vec::new();
    for opts in [off(Background::Inline), on(Background::Inline)] {
        let (_fs, db) = steady_db(opts);
        // A cached entry for the key, so that the kill has work.
        db.put(b"target", b"v0").unwrap();
        let n = count_after_warmup(
            &db,
            |db, i| {
                db.put(format!("warm{i}").as_bytes(), b"w").unwrap();
                let _ = db.get(b"target").unwrap();
            },
            |db| {
                db.put(b"target", b"v1").unwrap();
            },
        );
        counts.push(n.allocs);
    }
    assert_eq!(
        counts[0], counts[1],
        "put allocations off vs on: {counts:?}"
    );
}

#[test]
fn a_filling_get_allocates_the_same_with_the_cache_on_as_off() {
    let mut counts = Vec::new();
    for opts in [off(Background::Inline), on(Background::Inline)] {
        let (_fs, db) = steady_db(opts);
        for i in 0..200u32 {
            db.put(format!("k{i:04}").as_bytes(), &[7u8; 77]).unwrap();
        }
        db.flush().unwrap();
        let n = count_after_warmup(
            &db,
            |db, i| {
                let _ = db.get(format!("k{:04}", 100 + i).as_bytes()).unwrap();
            },
            |db| {
                assert_eq!(db.get(b"k0150").unwrap(), Some(vec![7u8; 77]));
            },
        );
        counts.push(n.allocs);
    }
    assert_eq!(
        counts[0], counts[1],
        "first get allocations off vs on: {counts:?}"
    );
}

#[test]
fn a_hit_allocates_only_the_value_and_an_absent_hit_nothing() {
    let (_fs, db) = steady_db(on(Background::Inline));
    for i in 0..200u32 {
        db.put(format!("k{i:04}").as_bytes(), &[7u8; 77]).unwrap();
    }
    db.flush().unwrap();
    db.compact().unwrap();
    // Fill, then hit once unmeasured (thread registration, warm paths).
    assert!(db.get(b"k0042").unwrap().is_some());
    assert!(db.get(b"k0042").unwrap().is_some());
    assert!(db.get(b"absent").unwrap().is_none());
    assert!(db.get(b"absent").unwrap().is_none());
    assert!(db.entry_cache_peek(b"k0042").is_some());
    assert!(db.entry_cache_peek(b"absent").is_some());
    let (v, n) = measure(|| db.get(b"k0042").unwrap());
    assert_eq!(v, Some(vec![7u8; 77]));
    assert_eq!(n.allocs, 1, "a value hit: only the value: {n:?}");
    let (v, n) = measure(|| db.get(b"absent").unwrap());
    assert_eq!(v, None);
    assert_eq!(n.allocs, 0, "an absent hit: nothing: {n:?}");
}
