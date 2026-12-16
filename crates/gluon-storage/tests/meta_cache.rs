//! Slice 050, item E: the block cache's `Priority::Meta`.
//!
//! - **Admission:** a `Meta` entry is held as `Meta` while the shard's
//!   `Meta` charge plus the entry stays within `meta_page_share` percent of
//!   the shard.
//! - **Above the share:** the oldest `Meta` entry is demoted to `Normal`,
//!   evicting nothing, and then competes as `Normal`. Slice 055 (ruling 5
//!   on its red tests): CLOCK's reference bit on the demoted entry is no
//!   longer pinned; where it goes on the S3-FIFO queues is the
//!   implementer's choice.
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

/// Slice 055 (ruling 5 on its red tests): "above the share, the oldest
/// `Meta` entry is demoted", restated without CLOCK's reference bit
/// (where a demoted entry goes on the S3-FIFO queues is the
/// implementer's choice). Each entry has a file of its own and a charge
/// of its own, so `meta_usage` names the entry demoted and `file_usage`
/// tells whether an entry is held without counting as a hit:
///
/// - past the share, the oldest `Meta` entry (none was hit) is demoted,
///   and a demotion evicts nothing;
/// - a second insert past the share demotes the next oldest;
/// - the demoted entries compete as `Normal`: a stream of `Normal` entries,
///   each hit twice (so they reach S3-FIFO's main queue and churn it),
///   evicts them, and never a `Meta` entry.
#[test]
fn above_the_share_the_oldest_meta_is_demoted() {
    const D: u64 = 11;
    const M1: u64 = 12;
    const M2: u64 = 13;
    const M3: u64 = 14;
    let held = |c: &BlockCache<u32>, f: u64| -> bool {
        let (n, _) = c.file_usage(f);
        assert!(n <= 1, "file {f} holds {n} entries");
        n == 1
    };
    let c = cache();
    put(&c, D, 0, C, Priority::Meta); // the oldest
    put(&c, M1, 0, 600, Priority::Meta);
    assert_eq!(c.meta_usage(), vec![1_600]);
    // 1,600 + 700 past the share of 2C: D (1,000) demoted, so 1,300.
    put(&c, M2, 0, 700, Priority::Meta);
    assert_eq!(
        c.meta_usage(),
        vec![1_300],
        "past the share, the oldest Meta entry (1,000 B) is demoted: 1,700 if M1 (600 B) was"
    );
    assert_eq!(c.usage(), 2_300, "a demotion evicts nothing");
    assert!(held(&c, D) && held(&c, M1) && held(&c, M2));
    // 1,300 + 800 past 2,000: M1 (600), now the oldest, demoted.
    put(&c, M3, 0, 800, Priority::Meta);
    assert_eq!(
        c.meta_usage(),
        vec![1_500],
        "the next oldest Meta entry (M1, 600 B) is demoted: 1,400 if M2 (700 B) was"
    );
    assert_eq!(c.usage(), 3_100, "a demotion evicts nothing");
    assert!(held(&c, D) && held(&c, M1) && held(&c, M2) && held(&c, M3));
    // The demoted entries compete as Normal.
    for f in 100..300u64 {
        put(&c, f, 0, 500, Priority::Normal);
        for _ in 0..2 {
            let _ = c.get(f, 0);
        }
        assert!(
            held(&c, M2) && held(&c, M3),
            "a Normal insert (file {f}) evicted a Meta entry"
        );
        assert_eq!(c.meta_usage(), vec![1_500], "after Normal file {f}");
        assert!(c.usage() <= 4 * C, "after Normal file {f}: {} B", c.usage());
    }
    assert!(
        !held(&c, D) && !held(&c, M1),
        "a demoted Meta entry outlived 200 Normal entries, each hit twice: it was not demoted \
         to Normal (D held: {}, M1 held: {})",
        held(&c, D),
        held(&c, M1)
    );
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
