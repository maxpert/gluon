//! Slice 049a §4.3 (`the design notes`):
//! the charge comes before the allocation, under a counting `GlobalAlloc`
//! (per thread, forwarding to `System`; `rdel_fmt_util/alloc.rs`).
//!
//! - `charge_before_section_allocation`: inside `Table2::open_charged`'s
//!   `before_meta(&footer)`, `Table2::implied_bytes(&footer, pages)`
//!   already includes `FragList::column_bytes(...)` of the footer's
//!   totals; the open has allocated less than the list's columns and
//!   nothing as large as its key block; after `before_meta`, it allocates
//!   at most the raw section pages, `memory_bytes`, the list's `Arc` block
//!   and one transient as large as the fence more than the same table
//!   without a section. With entries and entry-free.
//! - Hostile totals cannot size an allocation: a one-page section whose
//!   footer claims the largest `rd_fragments`, `rd_seqs` or `rd_key_bytes`
//!   rule 3 allows fails with at most 64 KiB plus one page allocated.
//!
//! Not observable here: the order of the charge and the decode inside the
//! engine's loads (`full_estimate`, `shell_charge`). The engine's charges
//! are pinned by `rdel_fmt_engine.rs`; the order by the
//! `RdChargeAfterDecode` canary of this test.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_fmt_util/alloc.rs"]
mod alloc;

#[test]
fn charge_before_section_allocation() {
    alloc::charge_before_section_allocation();
}

#[test]
fn hostile_totals_cannot_size_an_allocation() {
    alloc::hostile_totals_cannot_size_an_allocation();
}
