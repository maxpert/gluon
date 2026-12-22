//! A compaction drops a fragment's floor (its newest sequence at or below
//! `oldest`) only when no deeper table meets the fragment's range: "nothing
//! beneath". Each case is one triggered pick over a hand-built store
//! (`cases::pick_opts`): the outputs' sections equal `clip(canonical(prune(M,
//! oldest, nothing_beneath)))`, with `M` the merge of the inputs' lists,
//! computed from the manifest's deeper tables' extended bounds; the outputs'
//! versions equal the kept set (`rdel_gc_util::kept_set`); the GC counters
//! rise by the expected counts; every read path equals the model, and again
//! after a reopen.
//!
//! - `floor_kept_with_data_beneath_L1/L2/L3` (L2: the
//!   `DropWithDataBeneath` case), each then `compact_all` to the bottom;
//! - `floor_dropped_nothing_beneath_non_bottom`;
//! - the edges: a deeper table's smallest at the fragment's end; its
//!   inclusive largest at the fragment's start; a tag 8 table's exclusive
//!   end at the fragment's start; an unbounded fragment and a far-right
//!   table; a fragment met in part;
//! - `floor_above_oldest_never_dropped`;
//! - `clip_keeps_both_pieces_over_data_beneath` (`ClipDropsPiece`).
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_gc_beneath`.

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
#[allow(non_snake_case)]
fn floor_kept_with_data_beneath_L1() {
    cases::floor_kept_with_data_beneath(1);
}

#[test]
#[allow(non_snake_case)]
fn floor_kept_with_data_beneath_L2() {
    cases::floor_kept_with_data_beneath(2);
}

#[test]
#[allow(non_snake_case)]
fn floor_kept_with_data_beneath_L3() {
    cases::floor_kept_with_data_beneath(3);
}

#[test]
fn floor_dropped_nothing_beneath_non_bottom() {
    cases::floor_dropped_nothing_beneath_non_bottom();
}

#[test]
fn edge_deeper_smallest_at_fragment_end() {
    cases::edge_deeper_smallest_at_fragment_end();
}

#[test]
fn edge_deeper_inclusive_largest_at_fragment_start() {
    cases::edge_deeper_inclusive_largest_at_fragment_start();
}

#[test]
fn edge_deeper_exclusive_end_at_fragment_start() {
    cases::edge_deeper_exclusive_end_at_fragment_start();
}

#[test]
fn edge_unbounded_fragment_far_right_table() {
    cases::edge_unbounded_fragment_far_right_table();
}

#[test]
fn edge_fragment_met_in_part() {
    cases::edge_fragment_met_in_part();
}

#[test]
fn floor_above_oldest_never_dropped() {
    cases::floor_above_oldest_never_dropped();
}

#[test]
fn clip_keeps_both_pieces_over_data_beneath() {
    cases::clip_keeps_both_pieces_over_data_beneath();
}
