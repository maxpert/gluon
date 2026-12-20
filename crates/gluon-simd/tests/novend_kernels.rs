//! Slice 060 §4.4 (`the design notes`):
//! K17 (`value_rules`) with `vend_off` = 0, "no column, every `vend` is
//! 0", equals the scalar oracle at every level this CPU has, for every
//! role and `n` of 1, 15, 16, 17, 255 and 256, with the header bytes
//! `page[0..512]` random and non-zero (a kernel that reads them as the
//! column fails). The rules and cases are in `tests/novend_util`.
//!
//! The x86 levels (SSE4.2, AVX2) are checked here only on x86 hardware;
//! on the dev Mac this runs scalar and NEON (the guidelines).
//!
//! Run: `scripts/heavy cargo test -p gluon-simd --release --test novend_kernels`.

mod novend_util;

#[test]
fn k17_without_a_column_matches_the_spec() {
    novend_util::k17_without_a_column_matches_the_spec();
}

#[test]
fn absent_column_equals_a_zero_column() {
    novend_util::absent_column_equals_a_zero_column();
}
