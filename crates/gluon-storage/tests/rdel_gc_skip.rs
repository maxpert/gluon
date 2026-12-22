//! A compaction skips a lower input whose every entry and fragment is covered.
//! A lower input inside one run of touching upper fragments, each with `gc`
//! above both its `max_seq` and its `rd_max_seq`, is never loaded or read (a
//! counting file system over `SimFs`, with the table cache emptied first); the
//! edit removes it, and its file is deleted after the synced edit (or later,
//! while a reader holds the old version).
//!
//! - `skip_never_reads_covered_input`;
//! - `skip_disabled_under_snapshot` (the `SkipIgnoresSnapshot` case);
//! - `skip_conditions` (the `SkipIgnoresRdSeq` case);
//! - `skip_with_held_iterator`.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_gc_skip`.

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
fn skip_never_reads_covered_input() {
    cases::skip_never_reads_covered_input();
}

#[test]
fn skip_disabled_under_snapshot() {
    cases::skip_disabled_under_snapshot();
}

#[test]
fn skip_conditions() {
    cases::skip_conditions();
}

#[test]
fn skip_with_held_iterator() {
    cases::skip_with_held_iterator();
}
