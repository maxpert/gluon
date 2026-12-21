//! Slice 028 (one memory budget, phase 1), acceptance 1: validation.
//!
//! - A budget below 256 MiB is refused, whatever the shares.
//! - Every way the shares can overflow the budget is refused with
//!   `InvalidArgument`, and the message names every share and its size:
//!   the memtables (`memtable_bytes`, `max_imms`), the block cache, the
//!   background reserve, and the 16 MiB metadata floor. Overflowing
//!   arithmetic is a refusal, never a panic.
//! - The defaults open, with the shares the slice states.
//! - The 2.5 GiB-cache configuration of the head-to-heads
//!   (`the design notes`: bench defaults,
//!   `--block-cache 2560M --gluon-background threads`) opens with a
//!   matching budget, and is refused one byte below it.
//!
//! The background formula is the implementer's; the boundary tests read
//! it back with `memory_budget_util::background_limit`.

mod memory_budget_util;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::fs::control::CONTROL_CHARGE;
use gluon_storage::{Error, Options};
use gluon_sys::StagingSlots;
use memory_budget_util::*;

#[test]
fn default_budget_is_256_mib() {
    assert_eq!(Options::default().memory_budget, MIN_BUDGET);
}

/// Below 256 MiB is refused even when every share is tiny, so the floor
/// is a rule of its own and not a consequence of the shares.
#[test]
fn a_budget_below_256_mib_is_refused() {
    for mode in MODES {
        for budget in [0, 1, MIB, 128 * MIB, 255 * MIB, MIN_BUDGET - 1] {
            let mut o = tiny(mode);
            o.memory_budget = budget;
            let fs = SimFs::new();
            invalid(open_sim(&fs, o), &format!("{mode:?}, budget {budget}"));
        }
    }
}

/// Exactly 256 MiB with tiny shares opens, and the limits add up.
#[test]
fn exactly_256_mib_opens() {
    for mode in MODES {
        let mut o = tiny(mode);
        o.memory_budget = MIN_BUDGET;
        let fs = SimFs::new();
        let db = open_sim(&fs, o.clone())
            .unwrap_or_else(|e| panic!("{mode:?}: 256 MiB with tiny shares: {e}"));
        let u = db.memory_usage();
        check_usage(&u, &o, &format!("{mode:?}"));
        db.close().unwrap();
    }
}

/// The defaults open: 64 MiB memtables × (2 + 1) = 192 MiB, an 8 MiB
/// cache, and the background reserve and metadata in the other 56 MiB. A
/// new store holds nothing, so every share's live bytes are 0, but for the
/// I/O controller's state, charged to metadata at open while
/// `adaptive_io` is on (slice 046, ruling 9): `CONTROL_CHARGE`, and 0 with
/// `adaptive_io` off. Slice 058: metadata also holds the page cache's
/// staging slots (`StagingSlots`, `SLOTS` x `SLOT_BYTES`), charged at open
/// while the cache has a frame arena (the defaults: an 8 MiB cache and
/// `wire_frames`), with `adaptive_io` on or off.
#[test]
fn the_defaults_open() {
    let staging = (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64;
    let o = Options::legacy_runs();
    assert!(o.wire_frames && o.block_cache_bytes > 0, "fixture: {o:?}");
    let fs = SimFs::new();
    let db = open_sim(&fs, o.clone()).unwrap_or_else(|e| panic!("defaults: {e}"));
    let u = db.memory_usage();
    check_usage(&u, &o, "defaults");
    assert_eq!(u.budget, 256 * MIB);
    assert_eq!(u.memtables.limit, 192 * MIB);
    assert_eq!(u.block_cache.limit, 8 * MIB);
    assert!(
        u.background.limit
            <= 256 * MIB
                - 192 * MIB
                - 8 * MIB
                - gluon_storage::budget::decoder_pool_bytes(&o)
                - MIN_METADATA,
        "the defaults leave 40 MiB for the background reserve: {u:?}"
    );
    assert_eq!(
        (
            u.memtables.live,
            u.block_cache.live,
            u.background.live,
            u.metadata.live
        ),
        (0, 0, 0, CONTROL_CHARGE as u64 + staging),
        "a new store holds nothing but its controller and staging slots: {u:?}"
    );
    assert!(!u.over, "{u:?}");
    db.close().unwrap();

    let mut o = Options::legacy_runs();
    o.adaptive_io = false;
    let fs = SimFs::new();
    let db = open_sim(&fs, o.clone()).unwrap_or_else(|e| panic!("adaptive_io off: {e}"));
    let u = db.memory_usage();
    check_usage(&u, &o, "adaptive_io off");
    assert_eq!(
        (
            u.memtables.live,
            u.block_cache.live,
            u.background.live,
            u.metadata.live
        ),
        (0, 0, 0, staging),
        "adaptive_io off: a new store holds nothing but its staging slots: {u:?}"
    );
    db.close().unwrap();
}

/// The memtables share alone overflows: a large memtable, many sealed
/// memtables, and a `max_imms` whose `+ 1` or product overflows.
#[test]
fn memtable_share_overflow_is_refused() {
    let cases: [(usize, usize); 6] = [
        (128 << 20, 2),            // 384 MiB
        (64 << 20, 3),             // 256 MiB: nothing left for the rest
        (1 << 30, 2),              // 3 GiB
        (1 << 30, 1),              // 2 GiB
        (64 << 10, usize::MAX),    // max_imms + 1 overflows
        (1 << 30, usize::MAX / 2), // the product overflows u64
    ];
    for mode in MODES {
        for (mem, imms) in cases {
            let mut o = tiny(mode);
            o.memtable_bytes = mem;
            o.max_imms = imms;
            let ctx = format!("{mode:?}, memtable_bytes {mem}, max_imms {imms}");
            let msg = invalid(open_sim(&SimFs::new(), o.clone()), &ctx);
            let lower = msg.to_lowercase();
            assert!(
                SHARE_NAMES.iter().all(|n| lower.contains(n)),
                "{ctx}: the message must name every share: {msg:?}"
            );
            if let Some(share) = memtables_share(&o) {
                assert!(
                    mentions_size(&msg, share),
                    "{ctx}: the message must state the memtables share {share} B: {msg:?}"
                );
            }
        }
    }
}

/// The block cache alone overflows, up to `u64::MAX`, where the sum of
/// the shares overflows too.
#[test]
fn block_cache_overflow_is_refused() {
    for mode in MODES {
        for cache in [MIN_BUDGET, MIN_BUDGET - MIN_METADATA, 2 * GIB, u64::MAX] {
            let mut o = tiny(mode);
            o.block_cache_bytes = cache;
            let ctx = format!("{mode:?}, block_cache_bytes {cache}");
            let msg = invalid(open_sim(&SimFs::new(), o.clone()), &ctx);
            let mem = memtables_share(&o).unwrap();
            assert_names_shares(
                &msg,
                &[("memtables", &[mem]), ("block cache", &[cache])],
                &ctx,
            );
        }
    }
}

/// A budget of `u64::MAX` must not overflow anything: the defaults open,
/// and metadata gets the rest of it. A cache of `u64::MAX` under it is
/// still refused (the shares plus the 16 MiB floor exceed it).
#[test]
fn a_u64_max_budget_does_not_overflow() {
    for mode in MODES {
        let mut o = Options::legacy_runs();
        o.background = mode;
        o.memory_budget = u64::MAX;
        let db = open_sim(&SimFs::new(), o.clone())
            .unwrap_or_else(|e| panic!("{mode:?}: u64::MAX budget: {e}"));
        let u = db.memory_usage();
        check_usage(&u, &o, &format!("{mode:?}, u64::MAX budget"));
        db.close().unwrap();

        o.block_cache_bytes = u64::MAX;
        invalid(
            open_sim(&SimFs::new(), o),
            &format!("{mode:?}, u64::MAX budget and cache"),
        );
    }
}

/// The background reserve alone overflows: with 1 GiB blocks (the
/// largest `block_bytes`) and 1 GiB tables, a flush or a compaction
/// builds a block of up to 1 GiB in memory, so any reserve that covers a
/// job's working buffers exceeds a 256 MiB budget. (Assumption, see the
/// report: the formula covers at least one block per job.)
#[test]
fn background_share_overflow_is_refused() {
    for mode in MODES {
        let mut o = tiny(mode);
        o.block_bytes = 1 << 30;
        o.table_bytes = 1 << 30;
        let ctx = format!("{mode:?}, 1 GiB blocks and tables");
        let msg = invalid(open_sim(&SimFs::new(), o.clone()), &ctx);
        let bg = background_limit(&o);
        let mem = memtables_share(&o).unwrap();
        assert_names_shares(
            &msg,
            &[
                ("memtables", &[mem]),
                ("block cache", &[0]),
                ("background", &[bg]),
            ],
            &ctx,
        );
    }
}

/// The metadata floor is exact: with the cache filling the budget up to
/// memtables + cache + background + 16 MiB the store opens with metadata
/// at exactly 16 MiB, and one more cache byte is refused with a message
/// that names every share and its size. In every mode (the number of
/// concurrent jobs may differ by mode) and for several block and table
/// sizes (the reserve depends on them).
#[test]
fn the_16_mib_metadata_floor_is_exact() {
    let shapes: [(usize, u64, usize, usize); 4] = [
        (4096, 64 << 20, 64 << 20, 2), // the defaults
        (512, 64 << 10, 64 << 10, 1),
        (64 << 10, 8 << 20, 16 << 20, 3),
        (0, 1 << 20, 1 << 20, 4), // one entry per block
    ];
    for mode in MODES {
        for (block, table, mem, imms) in shapes {
            let mut o = tiny(mode);
            o.block_bytes = block;
            o.table_bytes = table;
            o.memtable_bytes = mem;
            o.max_imms = imms;
            let ctx = format!("{mode:?}, block {block}, table {table}, memtable {mem} × {imms}");
            let bg = background_limit(&o);
            let mem_share = memtables_share(&o).unwrap();
            // Slice CC (C7, m5): the decoder pool's term is fixed too.
            let pool = gluon_storage::budget::decoder_pool_bytes(&o);
            let fixed = mem_share + bg + pool + MIN_METADATA;
            assert!(
                fixed <= MIN_BUDGET,
                "{ctx}: fixture: memtables {mem_share} + background {bg} + pool {pool} + 16 MiB \
                 exceed 256 MiB"
            );

            o.memory_budget = MIN_BUDGET;
            o.block_cache_bytes = MIN_BUDGET - fixed;
            let db = open_sim(&SimFs::new(), o.clone())
                .unwrap_or_else(|e| panic!("{ctx}: metadata at exactly 16 MiB: {e}"));
            let u = db.memory_usage();
            check_usage(&u, &o, &ctx);
            assert_eq!(
                u.background.limit, bg,
                "{ctx}: the reserve depends on the budget"
            );
            assert_eq!(u.metadata.limit, MIN_METADATA, "{ctx}: {u:?}");
            db.close().unwrap();

            o.block_cache_bytes += 1;
            let msg = invalid(open_sim(&SimFs::new(), o.clone()), &format!("{ctx}, +1 B"));
            assert_names_shares(
                &msg,
                &[
                    ("memtables", &[mem_share]),
                    ("block cache", &[o.block_cache_bytes]),
                    ("background", &[bg]),
                    ("decoder pool", &[pool]),
                    // Its floor, or what the other shares leave of the
                    // budget: the slice does not say which.
                    ("metadata", &[MIN_METADATA, MIN_METADATA - 1]),
                ],
                &format!("{ctx}, +1 B"),
            );
        }
    }
}

/// The same boundary through the budget rather than the cache: one byte
/// short of memtables + cache + background + 16 MiB is refused.
#[test]
fn one_byte_short_of_the_shares_is_refused() {
    for mode in MODES {
        let mut o = Options::legacy_runs();
        o.background = mode;
        o.block_cache_bytes = 100 * MIB;
        let bg = background_limit(&o);
        let pool = gluon_storage::budget::decoder_pool_bytes(&o);
        let need = memtables_share(&o).unwrap() + o.block_cache_bytes + bg + pool + MIN_METADATA;
        o.memory_budget = need;
        let db = open_sim(&SimFs::new(), o.clone())
            .unwrap_or_else(|e| panic!("{mode:?}: budget {need} = the shares: {e}"));
        let u = db.memory_usage();
        check_usage(&u, &o, &format!("{mode:?}"));
        assert_eq!(u.metadata.limit, MIN_METADATA, "{mode:?}: {u:?}");
        db.close().unwrap();

        o.memory_budget = need - 1;
        let ctx = format!("{mode:?}, budget {}", need - 1);
        let msg = invalid(open_sim(&SimFs::new(), o.clone()), &ctx);
        assert_names_shares(
            &msg,
            &[
                ("memtables", &[memtables_share(&o).unwrap()]),
                ("block cache", &[o.block_cache_bytes]),
                ("background", &[bg]),
                ("decoder pool", &[pool]),
            ],
            &ctx,
        );
    }
}

/// The 2.5 GiB-cache head-to-head configuration: bench defaults with a
/// 2,560 MiB block cache in `Threads` mode. Refused at the default
/// budget; opens with the matching budget (memtables + cache + background
/// + 16 MiB), and not one byte below it. Also in the other two modes.
#[test]
fn the_2_5_gib_cache_configuration_opens_with_a_matching_budget() {
    for mode in [Background::Threads, Background::Inline, Background::Manual] {
        let mut o = Options::legacy_runs();
        o.block_cache_bytes = 2560 * MIB;
        o.background = mode;
        let ctx = format!("{mode:?}, 2.5 GiB cache");
        invalid(
            open_sim(&SimFs::new(), o.clone()),
            &format!("{ctx}, default budget"),
        );

        let bg = background_limit(&o);
        let budget = 192 * MIB
            + 2560 * MIB
            + bg
            + gluon_storage::budget::decoder_pool_bytes(&o)
            + MIN_METADATA;
        o.memory_budget = budget;
        let db = open_sim(&SimFs::new(), o.clone())
            .unwrap_or_else(|e| panic!("{ctx}: budget {budget}: {e}"));
        let u = db.memory_usage();
        check_usage(&u, &o, &ctx);
        assert_eq!(u.block_cache.limit, 2560 * MIB);
        db.close().unwrap();

        o.memory_budget = budget - 1;
        invalid(open_sim(&SimFs::new(), o), &format!("{ctx}, budget − 1"));
    }
}

/// A refused open is `InvalidArgument`, not `Corruption` or an I/O error,
/// and leaves the `Fs` usable: a later open with good options succeeds on
/// the same `SimFs`.
#[test]
fn a_refused_open_leaves_the_store_openable() {
    let fs = SimFs::new();
    let mut o = Options::legacy_runs();
    o.memory_budget = MIN_BUDGET - 1;
    assert!(matches!(open_sim(&fs, o), Err(Error::InvalidArgument(_))));
    let db = open_sim(&fs, Options::legacy_runs()).expect("open after a refusal");
    db.put(b"k", b"v").unwrap();
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
    db.close().unwrap();
}
