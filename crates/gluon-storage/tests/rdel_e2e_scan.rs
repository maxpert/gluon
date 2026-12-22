//! Scans and iterators under range tombstones.
//!
//! - **The trap** (`trap_cases_both_ways`): fixed cases, forward and
//!   reverse, where looking for tombstones only in the table under the
//!   point cursor gives a wrong answer — a level table whose fragment
//!   starts before its first entry, with covered keys deeper; the point
//!   cursor still in the table before `T`; a fragment past `T`'s last
//!   entry while the merge is inside it; an unbounded fragment at a
//!   level's last table (and two more: an entry-free `["", inf)` table,
//!   and nested fragments in two levels). Full and shell tables,
//!   `max_open_files = 4`. Direction switches inside covered spans and at
//!   their edges; scan and iterator bounds inside a span.
//! - **Laziness** (`laziness`): a 100-key scan loads every marked table
//!   its walk crosses and no unmarked table beyond it, by the load counts
//!   after the cache is emptied; forward and reverse.
//! - **Charges** (`held_list_is_charged`): a `DbIter` holding a level's
//!   `Arc<FragList>` counts it in the reader-held charge, also after the
//!   table cache is emptied; released when the iterator drops.
//! - **No tombstones** (`no_tombstones_no_span_cursor`): `rd_static` false
//!   and the memtable flag clear.
//!
//! The bodies live in `rdel_e2e_util/scan_cases.rs`, shared with
//! `rdel_e2e_canary.rs`.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_e2e_scan`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/scan_cases.rs"]
mod scan_cases;

#[test]
fn trap_cases_both_ways() {
    scan_cases::trap_cases_both_ways();
}

#[test]
fn laziness() {
    scan_cases::laziness();
}

#[test]
fn held_list_is_charged() {
    scan_cases::held_list_is_charged();
}

#[test]
fn no_tombstones_no_span_cursor() {
    scan_cases::no_tombstones_no_span_cursor();
}
