//! Seeds, knobs and the mixed store of `g5_*.rs` and `getcpu_*.rs`.
//!
//! `GLUON_G5_SEED` replays one seed; otherwise `0..GLUON_G5_SEEDS`.

#![allow(dead_code)]

use crate::g4_util::{Region, Store, all_long, all_short, mixed, quarter_long};

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

pub fn g5_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_G5_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_G5_SEEDS").unwrap_or(default)).collect()
}

pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

fn deleted(i: usize) -> bool {
    i % 17 == 9
}

/// Every eighth value 3,000 B, the rest short.
fn eighth_big(i: usize) -> usize {
    if i.is_multiple_of(8) { 3_000 } else { 100 }
}

/// Every third value 700 B, the rest short.
fn third_runs(i: usize) -> usize {
    if i.is_multiple_of(3) { 700 } else { 100 }
}

/// Every sixteenth value 1,500 B, the rest short.
fn sparse_runs(i: usize) -> usize {
    if i.is_multiple_of(16) { 1_500 } else { 100 }
}

/// Every fourth value 2,000 B, the rest short.
fn fourth_2000(i: usize) -> usize {
    if i.is_multiple_of(4) { 2_000 } else { 100 }
}

/// Every fourth value 2,500 B, the rest short.
fn fourth_2500(i: usize) -> usize {
    if i.is_multiple_of(4) { 2_500 } else { 100 }
}

/// A store with frames of short values, of long ones and of every mix, with
/// empty values and tombstones.
pub fn mixed_store(ctx: &str) -> Store {
    Store::build(
        ctx,
        &[
            Region::new("a", 600, all_short),
            Region {
                deleted,
                ..Region::new("b", 1_200, mixed)
            },
            Region::new("c", 1_200, quarter_long),
            Region::new("d", 1_200, third_runs),
            Region::new("e", 1_600, eighth_big),
            Region::new("f", 500, all_long),
            Region::new("g", 1_200, sparse_runs),
            Region::new("h", 800, fourth_2000),
            Region::new("i", 800, fourth_2500),
        ],
    )
}
