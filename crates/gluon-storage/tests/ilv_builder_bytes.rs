//! Slice IL3 (design 06 revision 7, §I.4.1, §I.2.2, §I.8): table goldens of
//! the ILV builder.
//!
//! Each test builds a fixed entry list with the independent reference
//! writer of `tests/ilv_util` and with the engine (`Table2Builder` under
//! `value_layout: Interleaved`), through a sink that takes whole runs and
//! one that takes a page per call. It checks:
//!
//! - the reference table's XXH3-64 (seed 0, every byte) against the frozen
//!   golden below;
//! - the reference table against the independent reader (all entries, I2,
//!   I4, I5, I6, I7, I8, M7 recomputed, `p − base ≤ max_back`) and IL2's
//!   open checks (M1-M6);
//! - the engine's bytes against the reference, page by page.
//!
//! No test reads an ILV table through the engine's read paths (IL4's).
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
    named::page_boundary(0xa567_092e_625a_8962);
}

#[test]
fn max_back_close_1() {
    named::max_back_close(1, 0x6fc0_af2f_c181_8639);
}

#[test]
fn max_back_close_4() {
    named::max_back_close(4, 0xfcf7_18d9_655a_e181);
}

#[test]
fn max_back_close_16() {
    named::max_back_close(16, 0x8057_828b_01fc_5599);
}

#[test]
fn twenty_valueless_key_pages() {
    named::twenty_valueless(0xdf09_d91b_ab2c_067c);
}

#[test]
fn range_of_64_pages() {
    named::range_64(0x1b23_af08_019d_f175);
}

#[test]
fn no_out_of_line_value() {
    named::no_out_of_line(0x5549_91ab_ea06_3e8e);
}

#[test]
fn one_entry() {
    named::one_entry(0xe585_dbc0_7ed1_ab27);
}

#[test]
fn value_page_shared_by_three() {
    named::shared_by_three(0x9958_17ab_5621_3810);
}

#[test]
fn value_page_shared_by_max_back_plus_one() {
    named::shared_by_max_back_plus_one(0x6969_59d4_1387_6f3d);
}

/// §I.2.2 "Bytes", round-2 ruling 5: close rule 1 uses the head after the
/// eager close.
#[test]
fn fit_uses_the_post_close_head() {
    named::post_close_head(0xcc48_099b_1dd3_7d25);
}

/// §I.4.1 step 1, m3.
#[test]
fn placement_tests_the_raw_length_first() {
    named::placement_order(0xade7_4df3_a3e3_35f4);
}

/// §I.4.1 step 4, M1.
#[test]
fn rule5_closes_an_ilv_key_page() {
    named::rule5_closes(0x60d8_aff7_e41b_36d0);
}

/// §I.4.1 step 4, M1.
#[test]
fn tie_rule_run_share_gates_on_ilv() {
    named::tie_run_share(0xb4f9_8e09_ddb0_5863);
}
