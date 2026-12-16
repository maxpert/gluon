//! Slice 055, rulings on review 1 (§9 of the slice file).
//!
//! - **F1 and F3** (`meta_share_100_full_shard_*`): one shard sized for
//!   pages (`sized_for`, so its ghost is allocated and charged at
//!   creation), `meta_page_share` 100, 1,000 `Meta` inserts of
//!   `PAGE_CHARGE`. Every insert is held (no bypass, the full shard
//!   included), and after every insert the shard's entries' charge plus
//!   its ghost's bytes fit its capacity. The shard sizes are the
//!   reviewer's: 512 KiB (the h2h shard: `cap mod C` above the ghost's
//!   bytes), 2 MiB and 242·C + 1,000 (`cap mod C` below them, where the
//!   `Meta` list froze).
//! - **F2, ruling R6** (`ghost_readmission_leaves_before_evictions`): a
//!   key found in the ghost leaves it before the insert's evictions, so
//!   the key the small queue evicts for that insert does not push the
//!   ghost's oldest other key out of a ghost at its bound.
//! - **Re-review, ruling §10.1** (`protected_insert_beside_full_meta_is_bypassed`):
//!   with `Meta` holding all the room beside the ghost, a `Protected`
//!   insert finds nothing to evict and is bypassed: `admit`'s room check
//!   is what keeps the entries plus the ghost within the shard.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test s3fifo_review1`.

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, PAGE_CHARGE, Priority, S3Queue};

/// One page entry's charge.
const C: u64 = PAGE_CHARGE + ENTRY_OVERHEAD;

/// The reviewer's F1 setup at shard capacity `cap`: asserts after each
/// of 1,000 `Meta` inserts that the entries plus the ghost fit the
/// shard, and that the insert was held.
fn meta_share_100(cap: u64) {
    let c: BlockCache<u64> = BlockCache::sized_for(cap, 1, PAGE_CHARGE, 100, 100);
    assert_eq!(c.shards(), 1, "cap {cap}");
    let shard_cap = c.shard_capacity();
    assert_eq!(shard_cap, cap, "cap {cap}: one shard holds it all");
    let ghost = c.s3fifo_stats(0).ghost_bytes;
    assert!(
        ghost > 0,
        "cap {cap}: a sized cache's ghost is charged from creation"
    );
    let mut filled = false;
    for f in 0..1_000u64 {
        c.insert_with(f, 0, Arc::new(f), PAGE_CHARGE, Priority::Meta);
        let usage = c.shard_charges(0).usage;
        let st = c.s3fifo_stats(0);
        // F3: the entries beside the ghost never exceed the shard.
        assert!(
            usage + st.ghost_bytes <= shard_cap,
            "cap {cap} (cap mod C {}): after Meta insert {f}, entries {usage} B + ghost {} B \
             past the shard's {shard_cap} B: {st:?}, meta {:?}",
            cap % C,
            st.ghost_bytes,
            c.meta_usage()
        );
        // F1: the newest `Meta` page is held, the shard full or not.
        assert_eq!(
            c.file_usage(f).0,
            1,
            "cap {cap} (cap mod C {}): Meta insert {f} bypassed (shard {}full): entries {} \
             ({usage} B), ghost {} B, meta {:?}",
            cap % C,
            if filled { "" } else { "not yet " },
            c.entries(),
            st.ghost_bytes,
            c.meta_usage()
        );
        if usage + st.ghost_bytes + C > shard_cap {
            filled = true;
        }
    }
    // The run reached the full shard, so the checks above covered it.
    assert!(
        filled,
        "cap {cap}: 1,000 pages never filled the shard (entries {})",
        c.entries()
    );
    assert_eq!(c.file_usage(999).0, 1, "cap {cap}: the newest is held");
}

#[test]
fn meta_share_100_full_shard_512k() {
    // The h2h shard: cap mod C above the ghost's bytes.
    meta_share_100(512 << 10);
}

#[test]
fn meta_share_100_full_shard_2m() {
    // cap mod C below the ghost's bytes.
    meta_share_100(2 << 20);
}

#[test]
fn meta_share_100_full_shard_242c_plus_1000() {
    meta_share_100(242 * C + 1_000);
}

/// F2 (ruling R6). A one-shard sized cache of 64 pages, `Normal` inserts
/// only, never hit: each eviction is small's head, its key to the ghost.
/// Once the ghost is at its bound, readmitting its newest key `k` (which
/// goes to main and evicts small's head into the ghost) keeps the ghost's
/// oldest key `o`: `k` left the ghost before that eviction, so the ghost
/// had room for the evicted key without dropping `o`.
#[test]
fn ghost_readmission_leaves_before_evictions() {
    let cap = 64 * C;
    let c: BlockCache<u64> = BlockCache::sized_for(cap, 1, PAGE_CHARGE, 0, 0);
    assert_eq!(c.shards(), 1);
    let ins = |i: u64| c.insert_with(1, i, Arc::new(i), PAGE_CHARGE, Priority::Normal);
    // Far more inserts than the shard and the ghost hold together.
    let n = 400u64;
    for i in 0..n {
        ins(i);
    }
    let bound = c.s3fifo_stats(0).ghost_entries;
    assert!(bound >= 4, "the ghost holds keys: {:?}", c.s3fifo_stats(0));
    // At its bound: one more eviction leaves the count as it was.
    ins(n);
    let st = c.s3fifo_stats(0);
    assert_eq!(
        st.ghost_entries, bound,
        "the ghost is at its bound after {n} inserts: {st:?}"
    );
    // The ghost's keys, oldest first (evictions follow insertion order).
    let held: Vec<u64> = (0..=n).filter(|&i| c.s3fifo_ghost_holds(1, i)).collect();
    assert_eq!(held.len() as u64, bound, "ghost keys {held:?}");
    let (o, k) = (held[0], *held.last().unwrap());
    assert!(o < k);
    assert_eq!(
        c.s3fifo_place(1, k),
        None,
        "the ghost's newest key {k} is not held"
    );
    let small_head = (0..=n).find(|&i| c.s3fifo_place(1, i).is_some()).unwrap();

    // Readmit `k`: straight to main, evicting small's head into the ghost.
    ins(k);
    assert_eq!(
        c.s3fifo_place(1, k).map(|p| p.0),
        Some(S3Queue::Main),
        "readmitted {k} goes to main"
    );
    assert!(!c.s3fifo_ghost_holds(1, k), "readmitted {k} left the ghost");
    assert!(
        c.s3fifo_place(1, small_head).is_none() && c.s3fifo_ghost_holds(1, small_head),
        "the insert evicted small's head {small_head} into the ghost"
    );
    // R6: `k` left before that eviction, so the ghost (bound - 1 keys
    // then) took the evicted key without dropping its oldest.
    assert!(
        c.s3fifo_ghost_holds(1, o),
        "the ghost dropped its oldest key {o} beside readmitted {k}: {:?}",
        c.s3fifo_stats(0)
    );
    assert_eq!(c.s3fifo_stats(0).ghost_entries, bound, "ghost keys");
}

/// Ruling §10.1 (the re-review's case). One shard sized for pages,
/// `key_page_share` and `meta_page_share` 100, capacity 64·C + 500.
/// `Meta` inserts of distinct keys fill `Meta` to its bound,
/// `floor(min(meta_cap, cap - ghost) / C)·C`. A `Protected` insert then
/// has nothing it may evict (no `Low`, no small or main entry, and only a
/// `Meta` insert demotes), so the room check in `admit` must bypass it:
/// it is not held, and the entries plus the ghost still fit the shard.
#[test]
fn protected_insert_beside_full_meta_is_bypassed() {
    let cap = 64 * C + 500;
    let c: BlockCache<u64> = BlockCache::sized_for(cap, 1, PAGE_CHARGE, 100, 100);
    assert_eq!(c.shards(), 1);
    let shard_cap = c.shard_capacity();
    assert_eq!(shard_cap, cap, "one shard holds it all");
    let meta_cap = c.meta_caps()[0];
    let ghost = c.s3fifo_stats(0).ghost_bytes;
    assert!(ghost > 0, "a sized cache's ghost is charged from creation");
    let bound = (meta_cap.min(shard_cap - ghost) / C) * C;
    assert!(bound >= C, "Meta holds at least one page: bound {bound}");

    // Far more distinct `Meta` pages than the shard holds.
    let meta_file = 100u64;
    for i in 0..200u64 {
        c.insert_with(meta_file, i, Arc::new(i), PAGE_CHARGE, Priority::Meta);
    }
    let before = c.shard_charges(0);
    let st = c.s3fifo_stats(0);
    assert_eq!(
        st.ghost_bytes, ghost,
        "the ghost's charge is fixed at creation: {st:?}"
    );
    assert_eq!(
        before.meta, bound,
        "Meta fills to floor(min(meta_cap {meta_cap}, cap {shard_cap} - ghost {ghost}) / C)·C: \
         {before:?}"
    );
    assert_eq!(before.usage, before.meta, "only Meta is held: {before:?}");
    assert!(
        before.usage + st.ghost_bytes + C > shard_cap,
        "no room for one more page beside Meta and the ghost: {before:?} {st:?}"
    );
    assert!(
        c.get(meta_file, 199).is_some(),
        "the newest Meta page is held"
    );

    // One `Protected` page: nothing it may evict, so it is bypassed.
    c.insert_with(1, 0, Arc::new(u64::MAX), PAGE_CHARGE, Priority::Protected);
    let after = c.shard_charges(0);
    let st = c.s3fifo_stats(0);
    assert!(
        after.usage + st.ghost_bytes <= shard_cap,
        "Protected insert beside full Meta: entries {} B + ghost {} B past the shard's \
         {shard_cap} B: {after:?} {st:?}",
        after.usage,
        st.ghost_bytes
    );
    assert_eq!(
        c.file_usage(1),
        (0, 0),
        "the Protected page is bypassed, not held: {after:?}"
    );
    assert!(c.get(1, 0).is_none(), "the Protected page is not held");
    assert_eq!(after.protected, 0, "nothing held Protected: {after:?}");
    assert_eq!(after, before, "the bypass changed nothing held");
}
