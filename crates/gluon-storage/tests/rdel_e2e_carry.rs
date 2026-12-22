//! Range tombstones through a flush and through a compaction, which
//! carries them into its outputs.
//!
//! - `compaction_carries_fragments`: test-made tag 8 tables at L0 and L1
//!   compacted; each output section is
//!   `clip(canonical(prune(merge(inputs), oldest)), cut[i-1], cut[i])`,
//!   and the union equals the inputs'.
//! - `outputs_are_tag8_with_extended_bounds`: engine-made inputs; tag 8
//!   outputs with extended bounds (FORMAT.md section 3.3), `rd_covered =
//!   0`, disjoint bounds where a cut clips a fragment, `check_version` on
//!   reopen.
//! - `entry_free_outputs`: every entry dropped; nothing left; a run of
//!   fragments past the cap.
//! - `section_cap`: `table_range_del_bytes = 4 KiB`.
//! - `snapshots_keep_lists`: a snapshot below a range delete, at flush and
//!   at compaction.
//! - A refused carry: `carry_refusal_does_not_poison_or_loop` and
//!   `refused_l0_pick_write_returns_over_budget` (every call under a
//!   watchdog; no sleeps).
//!
//! That a flush's `TooLarge` poisons the store and does not panic is a lib
//! test: `range_del::e2e_tests`.
//!
//! The bodies live in `rdel_e2e_util/carry_cases.rs`, shared with
//! `rdel_e2e_canary.rs`. Seeds: `GLUON_RDEL_SEEDS`, `GLUON_RDEL_SEED=n`.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_e2e_carry`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/carry_cases.rs"]
mod carry_cases;

#[test]
fn compaction_carries_fragments() {
    carry_cases::compaction_carries_fragments();
}

#[test]
fn outputs_are_tag8_with_extended_bounds() {
    carry_cases::outputs_are_tag8_with_extended_bounds();
}

#[test]
fn entry_free_outputs() {
    carry_cases::entry_free_outputs();
}

#[test]
fn section_cap() {
    carry_cases::section_cap();
}

#[test]
fn snapshots_keep_lists() {
    carry_cases::snapshots_keep_lists();
}

#[test]
fn carry_refusal_does_not_poison_or_loop() {
    carry_cases::carry_refusal_does_not_poison_or_loop();
}

#[test]
fn refused_l0_pick_write_returns_over_budget() {
    carry_cases::refused_l0_pick_write_returns_over_budget();
}
