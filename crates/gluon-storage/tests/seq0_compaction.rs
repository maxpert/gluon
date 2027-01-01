//! Sequence numbers zeroed at the bottom level, end to end on `SimFs`, with
//! `Options::lean_pages` set. The rule and the interface are in
//! `seq0_util/mod.rs`; the cases in `seq0_util/cases.rs`.
//!
//! Seeds: the first test runs `0..GLUON_SEQ0_SEEDS` (default 4), or the one
//! seed `GLUON_SEQ0_SEED`. Run: `cargo test -p gluon-storage --release --test
//! seq0_compaction`.

mod seq0_util;

use seq0_util::{cases, identity};

#[test]
fn s4_1_1_no_snapshot_compact_all_zeroes_everything() {
    for seed in seq0_util::seeds("GLUON_SEQ0_SEEDS", "GLUON_SEQ0_SEED", 4) {
        cases::no_snapshot_compact_all(seed);
    }
}

#[test]
fn s4_1_2_one_snapshot_held() {
    cases::one_snapshot_held();
}

#[test]
fn s4_1_3_not_the_bottom_zeroes_nothing() {
    cases::not_the_bottom();
}

#[test]
fn s4_1_4_flush_never_zeroes() {
    cases::flush_never_zeroes();
}

#[test]
fn s4_1_5_kept_tombstone_keeps_its_seq() {
    cases::kept_tombstone_keeps_its_seq();
}

#[test]
fn s4_1_6_i_range_then_newer_put_snapshot_above() {
    cases::range_i();
}

#[test]
fn s4_1_6_ii_snapshot_between_range_and_put() {
    cases::range_ii();
}

#[test]
fn s4_1_6_iii_snapshot_below_range_older_version_under_it() {
    cases::range_iii();
}

#[test]
fn s4_1_6_iv_newer_range_over_zeroed_keys() {
    cases::range_iv();
}

#[test]
fn s4_1_7_entry_cache_fills_a_zeroed_version_with_vseq_as_of() {
    cases::fill_of_a_zeroed_version();
}

#[test]
fn s4_1_8_seq_continuity_after_full_zeroing() {
    cases::seq_continuity();
}

#[test]
fn s4_1_9_f2_with_the_wal_deleted_on_a_zeroed_store() {
    cases::f2_on_a_zeroed_store();
}

#[test]
fn s4_1_10_repair_manifest_intact() {
    cases::repair_manifest_intact();
}

#[test]
fn s4_1_10_repair_manifest_lost() {
    cases::repair_manifest_lost();
}

#[test]
fn s4_1_10_repair_manifest_lost_with_a_leftover_wal_segment() {
    cases::repair_manifest_lost_with_leftover_wal();
}

#[test]
fn s4_1_10_repair_with_an_obsolete_bottom_input() {
    cases::repair_obsolete_bottom_input();
}

#[test]
fn s4_1_11_rdel_gc_over_zeroed_tables_keeps_and_drops_the_same() {
    cases::gc_interplay();
}

// ──────────────────── a table's `max_seq` after zeroing ────────────────────

/// Repair over a zeroed store, manifest intact, then the WAL lost: each
/// table's `max_seq` still bounds its original seqs, so the open finds a table
/// that holds the manifest's last seq.
#[test]
fn r1_f1_repair_keeps_the_original_bound_manifest_intact() {
    cases::repair_keeps_the_original_bound(false);
}

/// The same with the manifest rebuilt (`rebuild_manifest`).
#[test]
fn r1_f1_repair_keeps_the_original_bound_manifest_rebuilt() {
    cases::repair_keeps_the_original_bound(true);
}

/// A zeroed bottom compacted again into several outputs, no newer write: each
/// output's `max_seq` bounds its originals, and the store still opens after
/// the WAL is lost.
#[test]
fn r1_f2_recompaction_of_zeroed_inputs_keeps_the_bound() {
    cases::recompaction_keeps_the_zero_bound();
}

/// With `lean_pages` off no sequence number is zeroed.
#[test]
fn lean_off_keeps_every_sequence() {
    identity::engine_identity_with_lean_off();
}

/// The same script with `lean_pages` on zeroes them all.
#[test]
fn lean_on_zeroes_the_same_script() {
    identity::engine_lean_on_differs();
}
