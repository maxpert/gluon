//! Slice 058: packed read staging slots.
//!
//! [`StagingSlots`] is one 16 KiB-aligned allocation of
//! [`StagingSlots::SLOTS`] (64) slots of 4 KiB each, adjacent, so four
//! slots share one 16 KiB VM page. A reader claims the lowest free slot
//! ([`StagingSlots::claim`], an atomic bitmap updated by compare-exchange
//! on an `AtomicU64`), reads a page into it, copies the page out, and
//! drops the [`SlotGuard`], which frees the slot. The lowest-free rule
//! packs concurrent readers into the fewest VM pages (spec §1, evidence 3
//! and 4).
//!
//! The allocation is wired with `mlock` when asked and possible (macOS); a
//! failure to wire is ignored.
//!
//! Every `unsafe` block of the slice lives in this file, with a
//! `// SAFETY:` comment.
//!
//! # The interface under test (slice 058, §2.1)
//!
//! ```text
//! StagingSlots::SLOTS = 64, StagingSlots::SLOT_BYTES = 4096
//! StagingSlots::new(wire) -> io::Result<StagingSlots>
//! StagingSlots::claim(&self) -> Option<SlotGuard<'_>>   lowest free slot
//! StagingSlots::available(&self) -> usize                free slots now
//! StagingSlots::region(&self) -> Range<usize>            the allocation's slots
//! SlotGuard: Deref/DerefMut<Target = [u8; 4096]>, Drop frees the slot
//! SlotGuard::index(&self) -> usize, SlotGuard::addr(&self) -> usize
//! ```
//!
//! # Design
//!
//! - The bitmap `held` has bit `i` set while slot `i` is claimed. A claim
//!   picks the lowest clear bit of a fresh load and sets it with one
//!   compare-exchange (`Acquire` on success: it sees every byte the slot's
//!   last holder wrote before its release); a drop clears the bit with
//!   `fetch_and` (`Release`). A slot is so handed to one holder at a time,
//!   and its bytes are reached only through that holder's guard.
//! - The allocation is zeroed at `new`, so every byte a guard exposes is
//!   initialised. It is freed (after `munlock`, when wired) only when the
//!   `StagingSlots` drops, which no guard outlives (each borrows it).

use std::alloc::Layout;
use std::io;
use std::ops::{Deref, DerefMut, Range};
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};

/// A 16 KiB VM page (Apple silicon's): the allocation's alignment.
const VM_PAGE: usize = 16 << 10;

/// The allocation: every slot, 16 KiB-aligned.
const LAYOUT: Layout =
    match Layout::from_size_align(StagingSlots::SLOTS * StagingSlots::SLOT_BYTES, VM_PAGE) {
        Ok(l) => l,
        Err(_) => panic!("the staging slots are a layout"),
    };

// One bit per slot in the bitmap.
const _: () = assert!(StagingSlots::SLOTS == u64::BITS as usize);

/// Packed 4 KiB staging slots shared by every reader of a store (slice
/// 058). `Send` and `Sync`: any thread claims and frees slots.
pub struct StagingSlots {
    /// The allocation (`LAYOUT`), zeroed at `new`.
    base: NonNull<u8>,
    /// Bit `i` set: slot `i` is claimed.
    held: AtomicU64,
    /// The allocation was wired (`mlock` succeeded): unwired before free.
    wired: bool,
}

// SAFETY: `base` names an allocation this value owns outright (freed only
// by its drop). Its bytes are reached only through `SlotGuard`s, each
// slot by one guard at a time (the bitmap hands a slot to one claimant,
// and only that guard's drop frees it); `held` is an atomic.
unsafe impl Send for StagingSlots {}
// SAFETY: as above; `&StagingSlots` touches only the atomic bitmap and
// immutable fields, and a slot's bytes only through its one guard.
unsafe impl Sync for StagingSlots {}

impl std::fmt::Debug for StagingSlots {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StagingSlots")
            .field("region", &self.region())
            .field("available", &self.available())
            .field("wired", &self.wired)
            .finish()
    }
}

/// One claimed slot of a [`StagingSlots`]: its 4,096 bytes, held by this
/// guard alone. Dropping it frees the slot.
pub struct SlotGuard<'a> {
    slots: &'a StagingSlots,
    index: usize,
}

impl std::fmt::Debug for SlotGuard<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SlotGuard")
            .field("index", &self.index)
            .finish_non_exhaustive()
    }
}

impl StagingSlots {
    /// Slots in the allocation.
    pub const SLOTS: usize = 64;
    /// Bytes of a slot.
    pub const SLOT_BYTES: usize = 4096;

    /// The slots: one allocation of `SLOTS × SLOT_BYTES` bytes, 16 KiB
    /// aligned, every slot free. `wire`: wire it with `mlock` (macOS); a
    /// failure to wire is ignored. Out of memory is an error.
    pub fn new(wire: bool) -> io::Result<StagingSlots> {
        // SAFETY: `LAYOUT` has a non-zero size and a power-of-two alignment.
        let base = NonNull::new(unsafe { std::alloc::alloc_zeroed(LAYOUT) }).ok_or_else(|| {
            io::Error::new(io::ErrorKind::OutOfMemory, "the staging slots' allocation")
        })?;
        let wired = wire && wire_range(base);
        Ok(StagingSlots {
            base,
            held: AtomicU64::new(0),
            wired,
        })
    }

    /// The lowest free slot, claimed; `None` when every slot is held.
    #[inline]
    pub fn claim(&self) -> Option<SlotGuard<'_>> {
        let mut h = self.held.load(Ordering::Relaxed);
        loop {
            if h == u64::MAX {
                return None;
            }
            let index = (!h).trailing_zeros() as usize;
            // Acquire: the slot's bytes as its last holder left them (its
            // drop released the bit) happen before this holder's use.
            match self.held.compare_exchange_weak(
                h,
                h | (1 << index),
                Ordering::Acquire,
                Ordering::Relaxed,
            ) {
                Ok(_) => return Some(SlotGuard { slots: self, index }),
                Err(now) => h = now,
            }
        }
    }

    /// The number of slots free now.
    pub fn available(&self) -> usize {
        self.held.load(Ordering::Relaxed).count_zeros() as usize
    }

    /// The addresses of the slots: `SLOTS × SLOT_BYTES` bytes from a
    /// 16 KiB-aligned start; slot `i` is at `start + i × SLOT_BYTES`.
    pub fn region(&self) -> Range<usize> {
        let start = self.base.as_ptr().addr();
        start..start + LAYOUT.size()
    }

    /// Slot `index`'s first byte, with the allocation's provenance.
    #[inline]
    fn slot_ptr(&self, index: usize) -> *mut u8 {
        debug_assert!(index < Self::SLOTS);
        self.base
            .as_ptr()
            .wrapping_add((index % Self::SLOTS) * Self::SLOT_BYTES)
    }
}

impl Drop for StagingSlots {
    fn drop(&mut self) {
        if self.wired {
            unwire_range(self.base);
        }
        // SAFETY: `base` was allocated by `new` with `LAYOUT`; every guard
        // borrowed `self`, so none is left, and this is its only free.
        unsafe { std::alloc::dealloc(self.base.as_ptr(), LAYOUT) };
    }
}

impl SlotGuard<'_> {
    /// The slot's index, `0..SLOTS`.
    #[inline]
    pub fn index(&self) -> usize {
        self.index
    }

    /// The slot's address.
    #[inline]
    pub fn addr(&self) -> usize {
        self.slots.slot_ptr(self.index).addr()
    }
}

impl Deref for SlotGuard<'_> {
    type Target = [u8; 4096];
    #[inline]
    fn deref(&self) -> &[u8; 4096] {
        // SAFETY: the slot's 4,096 bytes lie inside the live allocation
        // (`index < SLOTS`), zeroed at `new` so initialised, and aligned for
        // `u8`; this guard alone holds the slot (its bit stays set until
        // its drop), so no `&mut` to them exists elsewhere while the shared
        // borrow of `self` lasts.
        unsafe { &*self.slots.slot_ptr(self.index).cast::<[u8; 4096]>() }
    }
}

impl DerefMut for SlotGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [u8; 4096] {
        // SAFETY: as in `deref`; the exclusive borrow of this guard, the
        // slot's only holder, makes the returned reference unique.
        unsafe { &mut *self.slots.slot_ptr(self.index).cast::<[u8; 4096]>() }
    }
}

impl Drop for SlotGuard<'_> {
    /// Frees the slot.
    #[inline]
    fn drop(&mut self) {
        // Release: this holder's writes to the slot happen before the next
        // claimant's (whose compare-exchange acquires the bit).
        self.slots
            .held
            .fetch_and(!(1u64 << self.index), Ordering::Release);
    }
}

/// `mlock`s the allocation at `base` (macOS); false on failure and
/// elsewhere.
fn wire_range(base: NonNull<u8>) -> bool {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `[base, base + LAYOUT.size())` is the live allocation just
        // made; `mlock` only wires its pages and changes none of its bytes.
        unsafe { libc::mlock(base.as_ptr().cast_const().cast(), LAYOUT.size()) == 0 }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = base;
        false
    }
}

/// `munlock`s the allocation at `base` (macOS); a failure leaves the pages
/// wired until the free that follows returns them.
fn unwire_range(base: NonNull<u8>) {
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `[base, base + LAYOUT.size())` is the live, wired
        // allocation; `munlock` only unwires its pages.
        let _ = unsafe { libc::munlock(base.as_ptr().cast_const().cast(), LAYOUT.size()) };
    }
    #[cfg(not(target_os = "macos"))]
    let _ = base;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicBool, Ordering};

    const N: usize = StagingSlots::SLOTS;
    const SLOT: usize = StagingSlots::SLOT_BYTES;
    const VM_PAGE: usize = 16 << 10;

    fn env_u64(name: &str) -> Option<u64> {
        std::env::var(name).ok().map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
    }

    /// `GLUON_STAGING_SEED` replays one seed; otherwise
    /// `0..GLUON_STAGING_SEEDS` (default `default`).
    fn seeds(default: u64) -> Vec<u64> {
        if let Some(s) = env_u64("GLUON_STAGING_SEED") {
            return vec![s];
        }
        (0..env_u64("GLUON_STAGING_SEEDS").unwrap_or(default)).collect()
    }

    /// SplitMix64: a seeded generator (gluon-sys has no `SimRng`).
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }

        fn below(&mut self, n: u64) -> u64 {
            self.next() % n
        }
    }

    fn slots(wire: bool) -> StagingSlots {
        StagingSlots::new(wire).expect("StagingSlots::new")
    }

    /// Claims every free slot, in claim order.
    fn claim_all(s: &StagingSlots) -> Vec<SlotGuard<'_>> {
        let mut out = Vec::new();
        while let Some(g) = s.claim() {
            out.push(g);
            assert!(out.len() <= N, "more than {N} slots claimed");
        }
        out
    }

    #[test]
    fn staging_slots_are_send_and_sync() {
        fn send_sync<T: Send + Sync>() {}
        send_sync::<StagingSlots>();
    }

    #[test]
    fn the_constants_are_the_spec() {
        assert_eq!(N, 64);
        assert_eq!(SLOT, 4096);
    }

    #[test]
    fn claim_returns_distinct_slots_up_to_n_then_none() {
        for wire in [false, true] {
            let s = slots(wire);
            assert_eq!(s.available(), N, "wire {wire}: a new store's free slots");
            let mut idx = BTreeSet::new();
            let mut addrs = BTreeSet::new();
            let mut held = Vec::new();
            for i in 0..N {
                let g = s
                    .claim()
                    .unwrap_or_else(|| panic!("wire {wire}: claim {i} of {N} found none free"));
                assert!(g.index() < N, "wire {wire}: claim {i}: index {}", g.index());
                assert!(
                    idx.insert(g.index()),
                    "wire {wire}: index {} twice",
                    g.index()
                );
                assert!(
                    addrs.insert(g.addr()),
                    "wire {wire}: address {:#x} twice",
                    g.addr()
                );
                // Lowest free first: from empty, claims go 0, 1, 2, ...
                assert_eq!(g.index(), i, "wire {wire}: claim {i} from empty");
                held.push(g);
                assert_eq!(s.available(), N - i - 1, "wire {wire}: after claim {i}");
            }
            assert!(s.claim().is_none(), "wire {wire}: a claim past {N} slots");
            assert!(s.claim().is_none(), "wire {wire}: a second claim past {N}");
            assert_eq!(s.available(), 0, "wire {wire}");
            drop(held);
            assert_eq!(s.available(), N, "wire {wire}: after every guard dropped");
        }
    }

    #[test]
    fn a_dropped_guard_frees_its_slot() {
        let s = slots(false);
        let mut held = claim_all(&s);
        assert_eq!(held.len(), N);
        for k in [0, 1, 17, 31, 32, 62, 63] {
            let g = held.swap_remove(held.iter().position(|g| g.index() == k).unwrap());
            drop(g);
            assert_eq!(s.available(), 1, "after slot {k} was dropped");
            let g = s
                .claim()
                .unwrap_or_else(|| panic!("slot {k} dropped, and no slot free"));
            assert_eq!(g.index(), k, "the slot freed was {k}");
            assert!(s.claim().is_none(), "only slot {k} was freed");
            held.push(g);
        }
        // One guard claimed and dropped, many times, on an empty store.
        drop(held);
        for round in 0..3 * N {
            let g = s
                .claim()
                .unwrap_or_else(|| panic!("round {round}: none free"));
            assert_eq!(g.index(), 0, "round {round}: the lowest slot");
            assert_eq!(s.available(), N - 1, "round {round}");
            drop(g);
            assert_eq!(s.available(), N, "round {round}: after the drop");
        }
    }

    #[test]
    fn the_lowest_free_slot_is_reused_first() {
        let s = slots(false);
        // Fixed case: freed 40, 7, 23 come back as 7, 23, 40.
        let mut held: Vec<Option<SlotGuard<'_>>> = claim_all(&s).into_iter().map(Some).collect();
        for k in [40, 7, 23] {
            held[k] = None;
        }
        for want in [7, 23, 40] {
            let g = s.claim().expect("a freed slot");
            assert_eq!(g.index(), want, "lowest free first");
            held[want] = Some(g);
        }
        assert!(s.claim().is_none());
        drop(held);
        // Seeded cases: any freed subset comes back in ascending order; the
        // bitmap word boundary is no different from any other slot.
        for seed in seeds(20) {
            let mut rng = Rng(seed);
            let mut held: Vec<Option<SlotGuard<'_>>> =
                claim_all(&s).into_iter().map(Some).collect();
            assert_eq!(held.len(), N, "seed {seed}: a full claim");
            for round in 0..20 {
                let mut freed = BTreeSet::new();
                for _ in 0..1 + rng.below(N as u64) {
                    let k = rng.below(N as u64) as usize;
                    if held[k].take().is_some() {
                        freed.insert(k);
                    }
                }
                assert_eq!(
                    s.available(),
                    freed.len(),
                    "seed {seed}, round {round}: free slots after freeing {freed:?}"
                );
                for &want in &freed {
                    let g = s.claim().unwrap_or_else(|| {
                        panic!("seed {seed}, round {round}: {want} freed, none free")
                    });
                    assert_eq!(
                        g.index(),
                        want,
                        "seed {seed}, round {round}: freed {freed:?}: lowest free first"
                    );
                    held[want] = Some(g);
                }
                assert!(
                    s.claim().is_none(),
                    "seed {seed}, round {round}: a claim with every slot held"
                );
            }
            drop(held);
            assert_eq!(s.available(), N, "seed {seed}: every guard dropped");
        }
    }

    #[test]
    fn slots_are_4k_aligned_and_lie_inside_one_allocation() {
        for wire in [false, true] {
            let s = slots(wire);
            let r = s.region();
            assert_eq!(
                r.end - r.start,
                N * SLOT,
                "wire {wire}: the region {:#x}..{:#x}",
                r.start,
                r.end
            );
            assert_eq!(
                r.start % VM_PAGE,
                0,
                "wire {wire}: the allocation at {:#x} is not 16 KiB-aligned",
                r.start
            );
            let mut held = claim_all(&s);
            assert_eq!(held.len(), N, "wire {wire}");
            for g in &mut held {
                let i = g.index();
                let a = g.addr();
                assert_eq!(a % SLOT, 0, "wire {wire}: slot {i} at {a:#x}");
                assert_eq!(
                    a,
                    r.start + i * SLOT,
                    "wire {wire}: slot {i} is not at its place in the region"
                );
                assert!(r.start <= a && a + SLOT <= r.end, "wire {wire}: slot {i}");
                assert_eq!(
                    g.as_ptr().addr(),
                    a,
                    "wire {wire}: slot {i}: deref is not the slot's address"
                );
                assert_eq!(
                    g.as_mut_ptr().addr(),
                    a,
                    "wire {wire}: slot {i}: deref_mut is not the slot's address"
                );
                assert_eq!(g.len(), SLOT);
            }
            // Packed: slots 0..4 share the first VM page.
            assert_eq!(held[0].addr() / VM_PAGE, held[3].addr() / VM_PAGE);
            // Each slot's bytes are its own: fill all, then check all.
            for g in &mut held {
                let tag = g.index() as u8 ^ 0xA5;
                g.fill(tag);
            }
            for g in &held {
                let tag = g.index() as u8 ^ 0xA5;
                assert!(
                    g.iter().all(|&b| b == tag),
                    "wire {wire}: slot {} was written by another slot's holder",
                    g.index()
                );
            }
        }
    }

    #[test]
    fn many_stores_have_their_own_slots() {
        let a = slots(false);
        let b = slots(false);
        let (ra, rb) = (a.region(), b.region());
        assert!(
            ra.end <= rb.start || rb.end <= ra.start,
            "two stores' slots overlap: {ra:#x?} and {rb:#x?}"
        );
        let ga = claim_all(&a);
        assert_eq!(b.available(), N, "claims on one store took another's slots");
        drop(ga);
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn the_slots_are_wired_when_asked() {
        let s = slots(true);
        let r = s.region();
        assert!(
            crate::vm_wired(r.start, r.end - r.start).expect("vm_wired"),
            "asked to wire, the slots at {:#x}..{:#x} are not wired",
            r.start,
            r.end
        );
        let s = slots(false);
        let r = s.region();
        assert!(
            !crate::vm_wired(r.start, r.end - r.start).expect("vm_wired"),
            "not asked to wire, the slots at {:#x}..{:#x} are wired",
            r.start,
            r.end
        );
    }

    /// Threads × claims, each holder writing its tag across its slot and
    /// checking it before the drop: no two holders ever share a slot.
    #[test]
    fn threaded_claims_never_share_a_slot() {
        const THREADS: usize = 8;
        // Each thread holds at most this many guards at once: 8 × 8 = 64,
        // so a claim never legitimately finds every slot held.
        const HOLD: usize = N / THREADS;
        let claims = env_u64("GLUON_STAGING_CLAIMS").unwrap_or(20_000) as usize;
        for seed in seeds(2) {
            let s = slots(false);
            let owner: Vec<AtomicBool> = (0..N).map(|_| AtomicBool::new(false)).collect();
            let start = Barrier::new(THREADS);
            std::thread::scope(|sc| {
                for t in 0..THREADS {
                    let (s, owner, start) = (&s, &owner, &start);
                    sc.spawn(move || {
                        let mut rng = Rng(seed ^ ((t as u64 + 1) << 40));
                        let mut held: Vec<(SlotGuard<'_>, u64)> = Vec::with_capacity(HOLD);
                        start.wait();
                        for c in 0..claims {
                            if held.len() == HOLD || (!held.is_empty() && rng.below(2) == 0) {
                                let (g, tag) = held.swap_remove(rng.below(held.len() as u64) as usize);
                                check(&g, tag, seed, t, c);
                                assert!(
                                    owner[g.index()].swap(false, Ordering::AcqRel),
                                    "seed {seed}, thread {t}, claim {c}: slot {} freed with no owner",
                                    g.index()
                                );
                                drop(g);
                            }
                            let mut g = s.claim().unwrap_or_else(|| {
                                panic!(
                                    "seed {seed}, thread {t}, claim {c}: none free with at most \
                                     {N} held"
                                )
                            });
                            let i = g.index();
                            assert!(i < N, "seed {seed}, thread {t}: index {i}");
                            assert!(
                                !owner[i].swap(true, Ordering::AcqRel),
                                "seed {seed}, thread {t}, claim {c}: slot {i} handed to two \
                                 holders"
                            );
                            let tag = ((t as u64) << 56) | c as u64;
                            for w in g.as_chunks_mut::<8>().0 {
                                *w = tag.to_le_bytes();
                            }
                            if rng.below(4) == 0 {
                                std::thread::yield_now();
                            }
                            check(&g, tag, seed, t, c);
                            held.push((g, tag));
                        }
                        for (g, tag) in held {
                            check(&g, tag, seed, t, claims);
                            assert!(owner[g.index()].swap(false, Ordering::AcqRel));
                            drop(g);
                        }
                    });
                }
            });
            assert_eq!(s.available(), N, "seed {seed}: every guard dropped");
            assert_eq!(claim_all(&s).len(), N, "seed {seed}: every slot free after");
        }
    }

    fn check(g: &SlotGuard<'_>, tag: u64, seed: u64, t: usize, c: usize) {
        for (w, b) in g.as_chunks::<8>().0.iter().enumerate() {
            let got = u64::from_le_bytes(*b);
            assert_eq!(
                got,
                tag,
                "seed {seed}, thread {t}, claim {c}: slot {} word {w} holds {got:#x}, its holder \
                 wrote {tag:#x}",
                g.index()
            );
        }
    }
}
