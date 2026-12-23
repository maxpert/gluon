//! Table goldens of the interleaved (ILV) builder.
//!
//! Each test builds a fixed entry list with the independent reference
//! writer of `tests/ilv_util` and with the engine (`Table2Builder` under
//! `value_layout: Interleaved`), through a sink that takes whole runs and
//! one that takes a page per call. It checks:
//!
//! - the reference table's XXH3-64 (seed 0, every byte) against the
//!   golden below;
//! - the reference table against the independent reader (all entries, rules I2,
//!   I4 to I8 and M7 of `verify::Rule`, `p − base ≤ max_back`) and the open
//!   checks (M1-M6);
//! - the engine's bytes against the reference, page by page.
//!
//! No test here reads an ILV table through the engine's read paths.
//!
//! `GLUON_ILV3_BLESS=1` prints each reference hash instead of checking it.

mod g1_util;
mod g2_util;
mod g3a_util;
mod ilv_map_util;
mod ilv_page_util;
mod ilv_util;

use ilv_util::named;

#[test]
fn page_boundary() {
    named::page_boundary(0x072e_ea59_2fda_8b9d);
}

#[test]
fn max_back_close_1() {
    named::max_back_close(1, 0x7abe_51e0_25f4_f55e);
}

#[test]
fn max_back_close_4() {
    named::max_back_close(4, 0x6084_35a3_e4c8_de7d);
}

#[test]
fn max_back_close_16() {
    named::max_back_close(16, 0x5a7c_b587_d293_8d1e);
}

#[test]
fn twenty_valueless_key_pages() {
    named::twenty_valueless(0x2403_41e6_3d82_435e);
}

#[test]
fn range_of_64_pages() {
    named::range_64(0xa03b_56e9_e61c_da4d);
}

#[test]
fn no_out_of_line_value() {
    named::no_out_of_line(0x131a_6dd6_e352_d423);
}

#[test]
fn one_entry() {
    named::one_entry(0x3cef_39f8_738e_a80d);
}

#[test]
fn value_page_shared_by_three() {
    named::shared_by_three(0xd668_ab23_71f2_6774);
}

#[test]
fn value_page_shared_by_max_back_plus_one() {
    named::shared_by_max_back_plus_one(0xcc88_670b_a9f4_4981);
}

/// The page-full rule uses the head after the eager close.
#[test]
fn fit_uses_the_post_close_head() {
    named::post_close_head(0x8232_9d82_1a28_953c);
}

/// A value is placed by its raw length.
#[test]
fn placement_tests_the_raw_length_first() {
    named::placement_order(0x31e3_1cce_00c9_6275);
}

/// The small-value run cap closes an ILV key page too.
#[test]
fn rule5_closes_an_ilv_key_page() {
    named::rule5_closes(0x2338_ae38_a4f2_e081);
}

/// The tie rule's run share gates on an ILV key page too.
#[test]
fn tie_rule_run_share_gates_on_ilv() {
    named::tie_run_share(0x86c8_49ba_385c_4cdb);
}
