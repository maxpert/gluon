//! A compaction drops the versions a range delete covers. A version `(k, p)`
//! is dropped when `gc(k) > p`, where `gc(k)` is the newest range delete at or
//! below `oldest` that holds `k`; this is tested before `DropRule::keep`. The
//! kept set is `rdel_gc_util::kept_set`.
//!
//! - `gc_drops_covered_versions`;
//! - `gc_keeps_versions_for_a_snapshot` (the `GcIgnoresOldest` case);
//! - `gc_point_tombstones_and_values` (the `GcAfterFloorDrop` case);
//! - `gc_same_key_mixed`.
//!
//! The bodies live in `rdel_gc_util/cases.rs`, shared with
//! `rdel_gc_canary.rs`. Seeds: `GLUON_RDEL_SEEDS`, `GLUON_RDEL_SEED=n`.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_gc_drop`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_gc_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_gc_util/cases.rs"]
mod cases;

#[test]
fn gc_drops_covered_versions() {
    cases::gc_drops_covered_versions();
}

#[test]
fn gc_keeps_versions_for_a_snapshot() {
    cases::gc_keeps_versions_for_a_snapshot();
}

#[test]
fn gc_point_tombstones_and_values() {
    cases::gc_point_tombstones_and_values();
}

#[test]
fn gc_same_key_mixed() {
    cases::gc_same_key_mixed();
}
