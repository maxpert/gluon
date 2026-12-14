//! Slice 050, item E: the block cache's `Priority::Meta`.
//!
//! - **Admission:** a `Meta` entry is held as `Meta` while the shard's
//!   `Meta` charge plus the entry stays within `meta_page_share` percent of
//!   the shard.
//! - **Above the share:** the oldest `Meta` entry (CLOCK) is demoted to
//!   `Normal` with its bit set: it survives the next CLOCK pass over the
//!   `Normal` list, which evicts an entry behind it whose bit is clear.
//! - **Protection:** `Protected`, `Normal` and `Low` inserts never evict
//!   `Meta` entries.
//! - **Carried over:** charges are `len + ENTRY_OVERHEAD`; `erase_files`
//!   removes a table's `Meta` entries; 043's bypass counts `Meta` as
//!   protected; `meta_usage` reports each shard's `Meta` charge.
//!
//! One shard (`with_shares(_, 1, ..)`) makes the order observable.
//!
//! Not pinned (the spec does not settle it): what a `Meta` insert larger
//! than the whole `Meta` share does (043 admits such a `Protected` entry
//! as `Normal`); here only that the share holds.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_cache`.

use std::sync::Arc;

use gluon_storage::cache::{BlockCache, ENTRY_OVERHEAD, Priority};

const C: u64 = 1_000;

fn len(charge: u64) -> u64 {
    charge - ENTRY_OVERHEAD
}

/// A one-shard cache of 4C: `Protected` share 50 (2C), `Meta` share 50
/// (2C).
fn cache() -> BlockCache<u32> {
    let c: BlockCache<u32> = BlockCache::with_shares(4 * C, 1, 50, 50);
    assert_eq!(c.shards(), 1);
    c
}

fn put(c: &BlockCache<u32>, file: u64, index: u64, charge: u64, p: Priority) {
    c.insert_with(
        file,
        index,
        Arc::new((file * 100 + index) as u32),
        len(charge),
        p,
    );
}

fn held(c: &BlockCache<u32>, file: u64, index: u64) -> bool {
    c.get(file, index).is_some()
}

#[test]
fn meta_is_admitted_within_its_share_and_charged_exactly() {
    let c = cache();
    put(&c, 1, 0, C, Priority::Meta);
    assert_eq!(c.meta_usage(), vec![C]);
    put(&c, 1, 1, C, Priority::Meta);
    assert_eq!(c.meta_usage(), vec![2 * C]);
    assert_eq!(c.usage(), 2 * C);
    assert_eq!(c.entries(), 2);
    assert!(held(&c, 1, 0) && held(&c, 1, 1));
}

#[test]
fn above_the_share_the_oldest_meta_is_demoted_with_its_bit_set() {
    let c = cache();
    put(&c, 1, 0, C, Priority::Meta); // D: the oldest
    put(&c, 1, 1, C, Priority::Meta);
    put(&c, 1, 2, C, Priority::Meta); // past 2C: D demoted to Normal
    assert_eq!(
        c.meta_usage(),
        vec![2 * C],
        "the Meta charge past its share"
    );
    assert_eq!(c.usage(), 3 * C, "a demotion evicts nothing");
    assert!(held(&c, 1, 0) && held(&c, 1, 1) && held(&c, 1, 2));
    // Full: [Meta 1/1, 1/2], Normal [D, X].
    put(&c, 2, 0, C, Priority::Normal); // X, bit clear
    assert_eq!(c.usage(), 4 * C);
    // Y needs C: CLOCK on Normal passes D (bit set) and evicts X.
    put(&c, 3, 0, C, Priority::Normal);
    assert!(
        held(&c, 1, 0),
        "the demoted Meta entry was evicted first: it was demoted with its bit clear"
    );
    assert!(
        !held(&c, 2, 0),
        "X (bit clear, behind the demoted entry) was kept"
    );
    assert!(
        held(&c, 1, 1) && held(&c, 1, 2),
        "a Meta entry was evicted by a Normal insert"
    );
    assert_eq!(c.meta_usage(), vec![2 * C]);
}

#[test]
fn other_priorities_never_evict_meta() {
    let c = cache();
    put(&c, 1, 0, C, Priority::Meta);
    put(&c, 1, 1, C, Priority::Meta);
    let mut f = 10;
    for p in [Priority::Protected, Priority::Normal, Priority::Low] {
        for _ in 0..20 {
            put(&c, f, 0, C / 2, p);
            put(&c, f, 1, C, p);
            f += 1;
            assert!(
                held(&c, 1, 0) && held(&c, 1, 1),
                "a {p:?} insert evicted a Meta entry (file {f})"
            );
            assert_eq!(c.meta_usage(), vec![2 * C], "after a {p:?} insert");
            assert!(c.usage() <= 4 * C);
        }
    }
}

/// 043's bypass, with `Meta` counted as protected: a `Normal` insert that
/// only evicting `Meta` entries would make room for is not kept, and
/// evicts nothing.
#[test]
fn bypass_counts_meta_as_protected() {
    let c = cache();
    put(&c, 1, 0, C, Priority::Meta);
    put(&c, 1, 1, C, Priority::Meta);
    put(&c, 2, 0, C, Priority::Normal);
    put(&c, 3, 0, 5 * C / 2, Priority::Normal); // 4C - 2C Meta < 2.5C
    assert!(
        !held(&c, 3, 0),
        "the insert of 2.5C past 2C of Meta was kept"
    );
    assert!(
        held(&c, 2, 0),
        "the Normal entry was evicted for a bypassed insert"
    );
    assert!(held(&c, 1, 0) && held(&c, 1, 1));
    assert_eq!(c.usage(), 3 * C);
    assert_eq!(c.meta_usage(), vec![2 * C]);
}

#[test]
fn erase_files_removes_meta_entries() {
    let c = cache();
    put(&c, 1, 0, C, Priority::Meta);
    put(&c, 1, 1, C / 2, Priority::Meta);
    put(&c, 2, 0, C / 2, Priority::Meta);
    put(&c, 1, 2, C, Priority::Normal);
    assert_eq!(c.erase_files(&[1]), 3);
    assert_eq!(c.meta_usage(), vec![C / 2]);
    assert_eq!(c.usage(), C / 2);
    assert!(held(&c, 2, 0));
}

#[test]
fn meta_usage_is_per_shard_and_within_each_cap() {
    let shards = 4;
    let cap = 64 * C;
    let c: BlockCache<u32> = BlockCache::with_shares(cap, shards, 25, 50);
    assert_eq!(c.shards(), shards);
    let per = cap / shards as u64;
    let mut inserted = 0;
    for i in 0..200u64 {
        put(&c, 7, i, C, Priority::Meta);
        inserted += C;
        let m = c.meta_usage();
        assert_eq!(m.len(), shards);
        for (s, &b) in m.iter().enumerate() {
            assert!(
                b <= per / 2,
                "shard {s}: Meta {b} B above its cap {} B",
                per / 2
            );
        }
        if inserted <= C * 4 {
            // Too few to reach any cap: every one is Meta.
            assert_eq!(m.iter().sum::<u64>(), inserted, "after {} inserts", i + 1);
        }
        assert!(c.usage() <= cap);
    }
}

#[test]
fn a_zero_share_holds_no_meta() {
    let c: BlockCache<u32> = BlockCache::with_shares(4 * C, 1, 50, 0);
    for i in 0..10 {
        put(&c, 1, i, C, Priority::Meta);
        assert_eq!(c.meta_usage(), vec![0]);
        assert!(c.usage() <= 4 * C);
    }
}
