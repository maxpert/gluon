//! Shared support for slice 059b's review-1 regression tests
//! (`tests/isolate_review1_*.rs`,
//! `the design notes` §9).
//!
//! The store: [`KEYS`] keys, merged by `compact_all` into L1 (several
//! tables: `table_bytes` is well below the data), nothing in L0, built
//! once per test binary and forked per test ([`fresh`]). The tests rot one
//! key page of one L1 table at rest ([`rot_key_page`]); open reads no key
//! page, so the store opens, and the first compaction that reads the page
//! isolates the table.

#![allow(dead_code)]

use std::sync::OnceLock;

use gluon_storage::Options;
use gluon_storage::db::Background;
use gluon_storage::fs::{Rot, SimFs};

use crate::isolate_util::{key_index, open_with, write_synced};
use crate::verify_util::{self, PAGE, TableInfo, fill, in_page, key, key_page_near, rot_in};

/// Keys of the base store: `key(0..KEYS)`.
pub const KEYS: u64 = 4_000;

/// The base store's value of key `i`.
pub fn value(i: u64) -> Vec<u8> {
    fill(i.wrapping_mul(0x59B_F00D), 200)
}

/// A value of key `i` written in round `round` (never the base value).
pub fn round_value(i: u64, round: u64) -> Vec<u8> {
    fill(i.wrapping_mul(7_919) ^ (round << 40) ^ 0x5EED, 200)
}

/// The tests' options: L0's compaction trigger 2, its stop trigger 4, no
/// level trigger within reach (L1's target is far above the data), no
/// block cache (every get reads its pages through the store's `Fs`).
pub fn opts(background: Background) -> Options {
    let mut o = verify_util::opts();
    o.background = background;
    o.table_bytes = 128 << 10;
    o.level_base_bytes = 64 << 20;
    o.level_multiplier = 64;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.block_cache_bytes = 0;
    o
}

/// The stop trigger [`opts`] sets (`Options::l0_stop` is crate-private:
/// `max(l0_stop_trigger, l0_compaction_trigger)`, here 4).
pub const STOP: usize = 4;

fn build() -> SimFs {
    let fs = SimFs::new();
    let mut o = opts(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    let db = open_with(&fs, o).expect("base: open");
    for c in 0..KEYS / 100 {
        let pairs: Vec<_> = (c * 100..c * 100 + 100)
            .map(|i| (key(i), Some(value(i))))
            .collect();
        write_synced(&db, &pairs).expect("base: write");
    }
    db.compact_all().expect("base: compact_all");
    let shape = db.shape();
    assert_eq!(
        shape.tables.first().copied(),
        Some(0),
        "test bug: {shape:?}"
    );
    assert!(
        shape.tables.get(1).copied().unwrap_or(0) >= 5 && shape.tables.len() == 2,
        "test bug: want 5+ tables, all in L1: {shape:?}"
    );
    db.close().expect("base: close");
    fs
}

/// The base store, built once per test binary (closed: every byte synced).
pub fn base() -> &'static SimFs {
    static BASE: OnceLock<SimFs> = OnceLock::new();
    BASE.get_or_init(build)
}

/// A private copy of the base store.
pub fn fresh() -> SimFs {
    base().fork()
}

/// The L1 tables of `fs`'s current version, in key order.
pub fn l1_tables(fs: &SimFs) -> Vec<TableInfo> {
    verify_util::sim_tables(fs)
        .into_iter()
        .filter(|t| t.level == 1)
        .collect()
}

/// Rots one bit of the key page near `frac` of `t`.
pub fn rot_key_page(fs: &SimFs, t: &TableInfo, frac: f64) -> (u32, Rot) {
    let p = key_page_near(t, frac);
    (p, rot_in(fs, &t.path, in_page(p, 0, PAGE)))
}

/// The base key indices `t` holds: `key_index` of its smallest and
/// largest keys.
pub fn index_range(t: &TableInfo) -> (u64, u64) {
    let lo = key_index(&t.meta.smallest).expect("test bug: a base key");
    let hi = key_index(&t.meta.largest).expect("test bug: a base key");
    (lo, hi)
}

/// L0's table count.
pub fn l0(db: &gluon_storage::Db) -> usize {
    db.shape().tables.first().copied().unwrap_or(0)
}
