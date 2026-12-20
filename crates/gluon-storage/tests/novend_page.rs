//! Slice 060 §3 and §4.4 (`the design notes`):
//! `NO_VEND` key pages, at the builder, the parser (`parse_key_page`) and
//! the view (`validate_key_page`, `KeyPageView::parse_with_kernels`,
//! `KeyPageView::trusted`) at every SIMD level this CPU has.
//!
//! # The rule (§0 item 1, §3, ruling R1 (A))
//!
//! - `NO_VEND` is key-page header flag bit 8. Bit 7 is design 06's
//!   `FLAG_REGION` and stays an unknown bit until VR1; bit 9 and above stay
//!   unknown. The known mask of a key page becomes 0x17F.
//! - With `BuilderConfig::lean_pages`, the builder sets `NO_VEND` exactly
//!   when `vheap_len` = 0 and then omits the `vend` column: `vend_off` = 0,
//!   and the section after the seq column (or the groups, at `seq_w` 0)
//!   starts at the next multiple of 8. A page holding a large reference
//!   or a non-empty inline value keeps the column.
//! - `NO_VEND` ⇒ `vheap_len` = 0 and `vend_off` = 0, every offset derived
//!   without the column, and every entry's `vend` is 0 (so a `LargeValue`
//!   fails its 16-byte slot rule).
//! - `NO_VEND` on an index page is `Corruption`.
//! - `NO_VEND` clear: the rules are unchanged, including `vheap_len` 0
//!   with a (zero) column present: old pages parse identically.
//!
//! The expected bytes come from the spec oracle (`tests/g1_util`, which
//! this slice's red commit taught `NO_VEND`: `layout_lean`,
//! `encode_key_page_lean`, `oracle_region` under `lean_pages`). Hostile
//! pages are built from the oracle's lean pages, so they do not depend on
//! the builder; every checksum is recomputed. Each hostile test first
//! checks that its unbroken page is accepted by every parser: at the red
//! commit that control fails (bit 8 is unknown), which is the reason these
//! tests are red.
//!
//! The cases are in `novend_page_util/mod.rs`.
//!
//! Seeds: `GLUON_G1_SEEDS` / `GLUON_G1_SEED` (g1_util). Run:
//! `scripts/heavy cargo test -p gluon-storage --release --test novend_page`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod novend_page_util;

use novend_page_util as cases;

#[test]
fn lean_builder_writes_no_vend_pages() {
    cases::lean_builder_writes_no_vend_pages();
}

#[test]
fn lean_builder_keeps_vend_for_heap_bytes() {
    cases::lean_builder_keeps_vend_for_heap_bytes();
}

#[test]
fn lean_off_builder_keeps_the_column() {
    cases::lean_off_builder_keeps_the_column();
}

#[test]
fn lean_partition_equals_the_oracle() {
    cases::lean_partition_equals_the_oracle();
}

#[test]
fn first_large_value_costs_the_column() {
    cases::first_large_value_costs_the_column();
}

#[test]
fn hostile_no_vend_with_a_value_heap() {
    cases::hostile_no_vend_with_a_value_heap();
}

#[test]
fn hostile_no_vend_with_vend_off() {
    cases::hostile_no_vend_with_vend_off();
}

#[test]
fn hostile_no_vend_with_the_column_layout() {
    cases::hostile_no_vend_with_the_column_layout();
}

#[test]
fn hostile_no_vend_with_a_large_kind() {
    cases::hostile_no_vend_with_a_large_kind();
}

#[test]
fn hostile_unknown_flag_bits() {
    cases::hostile_unknown_flag_bits();
}

#[test]
fn hostile_byte_in_the_gap_after_the_seq_column() {
    cases::hostile_byte_in_the_gap_after_the_seq_column();
}

#[test]
fn hostile_no_vend_on_index_pages() {
    cases::hostile_no_vend_on_index_pages();
}

#[test]
fn legacy_zero_column_equals_the_no_vend_page() {
    cases::legacy_zero_column_equals_the_no_vend_page();
}

#[test]
fn trusted_view_of_a_no_vend_page_equals_the_verified_view() {
    cases::trusted_view_of_a_no_vend_page_equals_the_verified_view();
}
