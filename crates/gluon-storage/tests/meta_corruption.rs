//! **A corrupt metadata page read on demand is `Corruption`, never a panic.**
//!
//! Through `Db::get`, a scan and a walk in reverse over a table that is a shell (the
//! metadata share at 1 byte, so every table is one):
//!
//! - one flipped bit in the footer, the root, a level 0 page, a filter page and a
//!   level 1 page (long keys);
//! - pages exchanged and sealed anew, so that their checksums and all rules within
//!   the page hold: neighbour pages of level 0, of two and of three levels, of level
//!   1, and two filter pages.
//!
//! The `get` reads no region, so it goes through the shell; the bad page is not
//! cached (a repeat reads it from the file again); a `get` of another table is right.
//! The same cases fail a table that is loaded whole.
//!
//! What else an index page may say wrong is refused in the unit tests of
//! `src/table/index.rs`, when a table is loaded whole.
//!
//! Run: `cargo test -p gluon-storage --release --test meta_corruption`.

mod meta_util;

#[path = "meta_util/forge.rs"]
mod forge;

use forge::{
    check_full, check_paged, check_reverse, exchanged_filter_pages, exchanged_index_pages, flips,
    judge,
};

#[test]
fn flipped_bits_through_a_shell() {
    judge(flips(), check_paged);
}

#[test]
fn exchanged_index_pages_through_a_shell() {
    judge(exchanged_index_pages(), check_paged);
}

#[test]
fn exchanged_filter_pages_through_a_shell() {
    judge(exchanged_filter_pages(), check_paged);
}

#[test]
fn a_reverse_walk_over_exchanged_index_pages_gives_no_wrong_pair() {
    judge(exchanged_index_pages(), check_reverse);
}

#[test]
fn every_case_fails_a_full_table_at_load() {
    let mut all = flips();
    all.extend(exchanged_index_pages());
    all.extend(exchanged_filter_pages());
    judge(all, check_full);
}
