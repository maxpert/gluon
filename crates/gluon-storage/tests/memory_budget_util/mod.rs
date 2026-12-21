//! Shared helpers for the slice 028 tests (`tests/memory_budget_*.rs`):
//! one memory budget, phase 1.
//!
//! # What the slice fixes (`the design notes`)
//!
//! - `Options::memory_budget`, default and minimum 256 MiB; below it,
//!   `open` is `InvalidArgument`.
//! - Four shares, fixed at open: memtables `memtable_bytes × (max_imms +
//!   1)`, block cache `block_cache_bytes`, background (a fixed formula over
//!   `block_bytes`, `table_bytes` and the number of concurrent jobs, which
//!   the implementer names), and metadata, the rest of the budget and at
//!   least 16 MiB. Shares that do not fit are `InvalidArgument`, and the
//!   message names every share and its size.
//! - `Db::memory_usage()`: each share's limit and live bytes, and `over`
//!   when metadata's live bytes exceed its share.
//!
//! The background formula is the implementer's, so these tests never
//! assume its value: where they need it they read it back from
//! `memory_usage()` of a store opened with a large budget
//! ([`background_limit`]). The formula does not depend on the budget
//! (requirement: "a fixed formula over `block_bytes`, `table_bytes` and
//! the number of concurrent jobs").

#![allow(dead_code)]

use std::env;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::budget::MemoryUsage;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Kind;
use gluon_storage::memtable::Memtable;
use gluon_storage::{Db, Error, Options};

pub const KIB: u64 = 1 << 10;
pub const MIB: u64 = 1 << 20;
pub const GIB: u64 = 1 << 30;

/// The minimum budget (decision "Minimum memory budget", slice 028).
pub const MIN_BUDGET: u64 = 256 * MIB;
/// The metadata share's floor (slice 028, the shares table).
pub const MIN_METADATA: u64 = 16 * MIB;

pub const DIR: &str = "/db";

pub const MODES: [Background; 3] = [Background::Inline, Background::Manual, Background::Threads];

/// Seeds from `GLUON_BUDGET_SEED` (replay one) or `GLUON_BUDGET_SEEDS`
/// (how many, default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_BUDGET_SEED") {
        return vec![s.trim().parse().expect("GLUON_BUDGET_SEED must be a u64")];
    }
    let n = env::var("GLUON_BUDGET_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_BUDGET_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

pub fn open_sim(fs: &SimFs, opts: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts)
}

/// The memtables share `opts` asks for, or `None` if it overflows `u64`.
pub fn memtables_share(opts: &Options) -> Option<u64> {
    (opts.memtable_bytes as u64).checked_mul((opts.max_imms as u64).checked_add(1)?)
}

/// The background share a store with `opts` gets, read back from
/// `memory_usage()` of a store opened on a fresh `SimFs` with a budget
/// large enough for any shares (the formula does not depend on the
/// budget).
pub fn background_limit(opts: &Options) -> u64 {
    let mut o = opts.clone();
    o.memory_budget = 1 << 50;
    let fs = SimFs::new();
    let db = open_sim(&fs, o).unwrap_or_else(|e| {
        panic!("probe open with a 1 PiB budget failed: {e}");
    });
    let u = db.memory_usage();
    db.close().expect("probe close");
    u.background.limit
}

/// The charge `Memtable` gives one insert of `(key, kind, value)`: its
/// `approximate_bytes` after that insert alone (slice 016's honest charge,
/// read from the structure rather than restated).
pub fn insert_charge(key: &[u8], kind: Kind, value: &[u8]) -> u64 {
    let m = Memtable::new();
    m.insert(key, 1, kind, value);
    m.approximate_bytes() as u64
}

/// Checks the shape every `MemoryUsage` must have for `opts`:
///
/// - the budget and the configured shares' limits;
/// - metadata's limit at least 16 MiB, and the four limits summing to the
///   budget exactly ("metadata: the rest of the budget");
/// - every share's live bytes within its limit, except metadata, whose
///   `over` flag says exactly whether it exceeds its limit.
pub fn check_usage(u: &MemoryUsage, opts: &Options, ctx: &str) {
    assert_eq!(u.budget, opts.memory_budget, "{ctx}: budget; {u:?}");
    assert_eq!(
        Some(u.memtables.limit),
        memtables_share(opts),
        "{ctx}: memtables limit = memtable_bytes × (max_imms + 1); {u:?}"
    );
    assert_eq!(
        u.block_cache.limit, opts.block_cache_bytes,
        "{ctx}: block cache limit = block_cache_bytes; {u:?}"
    );
    assert!(
        u.background.limit > 0,
        "{ctx}: the background reserve is empty; {u:?}"
    );
    assert!(
        u.metadata.limit >= MIN_METADATA,
        "{ctx}: metadata limit below 16 MiB; {u:?}"
    );
    // Slice CC (C7, m5): the decoder pool's fixed term N ×
    // DECODER_CONTEXT_BYTES is taken from the metadata share and reported
    // as its own share, charged whole from the open (limit = live).
    let pool = gluon_storage::budget::decoder_pool_bytes(opts);
    assert_eq!(
        (u.decoder_pool.limit, u.decoder_pool.live),
        (pool, pool),
        "{ctx}: decoder pool (limit, live) = decoder_contexts × DECODER_CONTEXT_BYTES; {u:?}"
    );
    let sum = [
        u.memtables.limit,
        u.block_cache.limit,
        u.background.limit,
        u.decoder_pool.limit,
        u.metadata.limit,
    ]
    .iter()
    .try_fold(0u64, |a, &b| a.checked_add(b));
    assert_eq!(
        sum,
        Some(u.budget),
        "{ctx}: the five limits must sum to the budget; {u:?}"
    );
    assert!(
        u.memtables.live <= u.memtables.limit,
        "{ctx}: memtables over their share; {u:?}"
    );
    assert!(
        u.block_cache.live <= u.block_cache.limit,
        "{ctx}: block cache over its share; {u:?}"
    );
    assert!(
        u.background.live <= u.background.limit,
        "{ctx}: background over its share; {u:?}"
    );
    assert_eq!(
        u.over,
        u.metadata.live > u.metadata.limit,
        "{ctx}: `over` must say whether metadata exceeds its share; {u:?}"
    );
}

/// Whether `msg` states `bytes`: as a decimal byte count, or exactly in
/// KiB, MiB or GiB when it is a whole number of them. The slice does not
/// fix the format, so any of these is accepted.
pub fn mentions_size(msg: &str, bytes: u64) -> bool {
    let mut forms = vec![bytes.to_string()];
    for (unit, name) in [(GIB, "GiB"), (MIB, "MiB"), (KIB, "KiB")] {
        if bytes > 0 && bytes.is_multiple_of(unit) {
            forms.push(format!("{} {name}", bytes / unit));
            forms.push(format!("{}{name}", bytes / unit));
        }
    }
    forms.iter().any(|f| msg.contains(f.as_str()))
}

/// The share names a refusal must contain (case-insensitive): the slice
/// calls them memtables, block cache, background and metadata.
pub const SHARE_NAMES: [&str; 5] = [
    "memtable",
    "cache",
    "background",
    "decoder pool",
    "metadata",
];

/// Asserts `r` is `InvalidArgument` and returns its message.
pub fn invalid(r: gluon_storage::Result<Db>, ctx: &str) -> String {
    match r {
        Err(Error::InvalidArgument(m)) => m,
        Err(e) => panic!("{ctx}: expected InvalidArgument, got {e}"),
        Ok(_) => panic!("{ctx}: expected InvalidArgument, the store opened"),
    }
}

/// Asserts a share refusal's message names every share, and states each
/// size in `sizes`: `(share name, accepted values)`, where the message must
/// state one of the values.
pub fn assert_names_shares(msg: &str, sizes: &[(&str, &[u64])], ctx: &str) {
    let lower = msg.to_lowercase();
    for name in SHARE_NAMES {
        assert!(
            lower.contains(name),
            "{ctx}: the message must name the {name} share: {msg:?}"
        );
    }
    for &(name, values) in sizes {
        assert!(
            values.iter().any(|&b| mentions_size(msg, b)),
            "{ctx}: the message must state the {name} share's size (one of {values:?} B): {msg:?}"
        );
    }
}

/// Small shares: a 64 KiB memtable and one sealed one, no block cache,
/// 4 KiB blocks and 64 KiB tables. Far inside any budget.
pub fn tiny(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.block_cache_bytes = 0;
    o.block_bytes = 4096;
    o.table_bytes = 64 << 10;
    o.background = mode;
    o
}

/// The `Fs` a test passes to `Db::open`.
pub fn arc(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}
