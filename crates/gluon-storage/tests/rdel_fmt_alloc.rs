//! Hostile totals cannot size an allocation, checked under a counting
//! `GlobalAlloc` (per thread, forwarding to `System`; `rdel_fmt_util/alloc.rs`): a
//! one-page section whose footer claims the largest `rd_fragments`, `rd_seqs` or
//! `rd_key_bytes` one page allows fails with at most 64 KiB plus one page
//! allocated.
//!
//! That a store charges a section before it decodes it is tested in
//! `rdel_e2e_charge.rs`.

mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;
mod table_util;

#[path = "rdel_fmt_util/alloc.rs"]
mod alloc;

#[test]
fn hostile_totals_cannot_size_an_allocation() {
    alloc::hostile_totals_cannot_size_an_allocation();
}
