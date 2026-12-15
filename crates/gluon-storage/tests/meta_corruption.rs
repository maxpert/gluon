//! Slice 050, acceptance 3: **corruption on demand is `Corruption`, never a
//! panic.** Through `Db::get` and a scan of a table read as a shell (the
//! metadata share at 16 KiB: below any Full table, so every table of the
//! fixture loads as a shell; `meta_util::forge::check_paged`):
//!
//! - one flipped bit in the footer, the root, a level 0 page and a filter
//!   page (small fixture), and a level 1 page (long keys): `Corruption`;
//!   the get reads no region (the shell path); the bad page is not cached
//!   (a repeat get fails again and reads it from the file again); a good
//!   get on another table is right; a scan through the page is
//!   `Corruption` too (not for the filter page: a scan reads no filter);
//! - checksum-valid forgeries, resealed under the object seed (the index
//!   pages re-encoded by slice 038's reference encoder): a separator that
//!   is not its child's last entry (key; seq alone), a child's first entry
//!   not after the previous separator, `CONT_PREV` wrong at a page start,
//!   the wrong `ilevel`, `aux` outside the index region or past
//!   `group_pages`, a level 0 value of 1 byte, `run` or `front`
//!   disagreeing with the key page, a successor level 0 page out of order,
//!   and a filter page with the wrong `planes`, `plane`, `n_blocks`,
//!   `first_block` or `slots`, or a non-zero unused slot;
//! - review T2 and T3: a level 0 page's first entry before the separator
//!   carried down from its grandparent (long keys, `index_levels` ≥ 3),
//!   and a level 0 separator whose seq alone differs from its key page's
//!   last entry.
//!
//! The same cases on a Full table (an unlimited share) still fail at load
//! (`check_full`), as on `main`.
//!
//! Red on `main`: every table is loaded whole, so each failing get reads
//! the region.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test meta_corruption`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod meta_util;

#[path = "meta_util/forge.rs"]
mod forge;

use forge::{
    check_full, check_paged, flips, forged_carried_bounds, forged_filters, forged_level0_seq,
    forged_lower_bounds, forged_pages, forged_separators, forged_successor, judge,
};

#[test]
fn flipped_bits_through_a_shell() {
    judge(flips(), check_paged);
}

#[test]
fn forged_separators_through_a_shell() {
    judge(forged_separators(), check_paged);
}

#[test]
fn forged_lower_bounds_through_a_shell() {
    judge(forged_lower_bounds(), check_paged);
}

/// Review T2: B3 rule 2 with the bound carried from a grandparent page
/// (`index_levels` ≥ 3).
#[test]
fn forged_carried_bounds_through_a_shell() {
    judge(forged_carried_bounds(), check_paged);
}

/// Review T3: B3 rule 4, the seq part of "the key page's last entry is its
/// level 0 separator".
#[test]
fn forged_level0_seq_through_a_shell() {
    judge(forged_level0_seq(), check_paged);
}

#[test]
fn forged_pages_through_a_shell() {
    judge(forged_pages(), check_paged);
}

#[test]
fn forged_successor_through_a_shell() {
    judge(forged_successor(), check_paged);
}

#[test]
fn forged_filter_pages_through_a_shell() {
    judge(forged_filters(), check_paged);
}

#[test]
fn every_case_fails_a_full_table_at_load() {
    let mut all = flips();
    all.extend(forged_separators());
    all.extend(forged_lower_bounds());
    all.extend(forged_pages());
    all.extend(forged_successor());
    all.extend(forged_filters());
    all.extend(forged_carried_bounds());
    all.extend(forged_level0_seq());
    judge(all, check_full);
}
