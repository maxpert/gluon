//! The `GLUON_CRASH_CODEC` knob of the crash harnesses `crash`, `bg_crash` and `compact_all_crash`.
//!
//! - `GLUON_CRASH_CODEC=on`: every open has `compression.codec: Simdlz`
//!   (flush and every compaction write packed tables);
//! - `GLUON_CRASH_CODEC=switch`: cycle `c` opens with `Simdlz` when `c` is
//!   odd and `None` when it is even, so stores hold raw and packed tables
//!   and compactions convert them;
//! - unset: compression off and the harness writes no extra values.
//!
//! With the knob set, one value in four the harness writes is compressible
//! text of 513-2,000 B (a candidate that packs), drawn from the harness's
//! own seeded `SimRng`; every recovered store must verify clean
//! (`Db::verify` decodes every packed value); and a test whose recoveries
//! were verified must have verified some packed value (else the knob tested
//! nothing): [`begin`] and [`end`] around a test's seeds, [`note`] at each
//! verify, on the test's thread.

#![allow(dead_code)]

use std::cell::Cell;

use gluon_storage::Options;
use gluon_storage::compress::Codec;
use gluon_storage::fs::SimRng;
use gluon_storage::verify::VerifyReport;

/// The knob's value, if set.
pub fn knob() -> Option<String> {
    std::env::var("GLUON_CRASH_CODEC")
        .ok()
        .map(|s| s.trim().to_owned())
}

/// Whether the knob is set.
pub fn on() -> bool {
    knob().is_some()
}

/// Sets `o.compression.codec` for an open of cycle `cycle`.
pub fn apply(o: &mut Options, cycle: u32) {
    match knob().as_deref() {
        None => {}
        Some("on") => o.compression.codec = Codec::Simdlz,
        Some("switch") => {
            o.compression.codec = if cycle % 2 == 1 {
                Codec::Simdlz
            } else {
                Codec::None
            }
        }
        Some(v) => panic!("GLUON_CRASH_CODEC must be `on` or `switch`, not {v:?}"),
    }
}

const WORDS: [&str; 8] = [
    "gluon", "packed", "crash", "power", "process", "recover", "stream", "page",
];

/// With the knob set, one value in four is compressible text of 513-2,000
/// B; otherwise (and without the knob) `f`'s value.
pub fn value(rng: &mut SimRng, f: impl FnOnce(&mut SimRng) -> Vec<u8>) -> Vec<u8> {
    if !on() || !rng.chance(1, 4) {
        return f(rng);
    }
    text(rng)
}

/// Compressible text of 513-2,000 B.
pub fn text(rng: &mut SimRng) -> Vec<u8> {
    let n = 513 + rng.below(1_488) as usize;
    let mut v = Vec::with_capacity(n + 64);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"w\":\"{} {}\",\"ok\":{}}}\n",
            rng.below(10_000),
            WORDS[rng.below(8) as usize],
            WORDS[rng.below(8) as usize],
            rng.chance(1, 2)
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

thread_local! {
    /// (recoveries verified, packed values they decoded) on this thread.
    static SEEN: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// Starts counting for one test (on its thread).
pub fn begin() {
    SEEN.with(|s| s.set((0, 0)));
}

/// Counts one verified recovery and its packed values.
pub fn note(r: &VerifyReport) {
    let p: u64 = r.table_reports.iter().map(|t| t.packed_values).sum();
    SEEN.with(|s| {
        let (v, n) = s.get();
        s.set((v + 1, n + p));
    });
}

/// The packed values that the recoveries verified since [`begin`] decoded.
pub fn packed() -> u64 {
    SEEN.with(Cell::get).1
}

/// With the knob set: a test that verified recoveries must have seen
/// packed values.
pub fn end(test: &str) {
    let Some(k) = knob() else {
        return;
    };
    let (v, p) = SEEN.with(Cell::get);
    eprintln!("{test}: GLUON_CRASH_CODEC={k}: {v} recoveries verified, {p} packed values");
    assert!(
        v == 0 || p > 0,
        "{test}: GLUON_CRASH_CODEC={k}: {v} recoveries verified and none held a packed value"
    );
}
