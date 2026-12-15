//! Slice 049d §4.4 (`the design notes`;
//! design 05 §5.2, §5.3): point gets under range tombstones.
//!
//! - **Cover before the filter** (`cover_before_the_filter`): a table
//!   whose filter rejects `k` and whose fragment covers `k` above an older
//!   table's version of `k`; absent by `get` and `multi_get`.
//! - **Early stop** (`early_stop`): a get under a tombstone loads no table
//!   older than the tombstone's holder, by the table cache's load counts
//!   after the cache is emptied.
//! - **Extended bounds** (`extended_bounds_built`,
//!   `extended_bounds_engine`): `level_find` chooses a table for a key only
//!   its fragment covers, beyond its last entry; entry-free tables at L0
//!   and L1 answer through their fragments; engine-made tag 8 records carry
//!   the extended bounds.
//! - **Same source** (`same_source`): a put after the range delete in the
//!   same memtable and the same table is visible; one before it is not.
//!
//! The bodies live in `rdel_e2e_util/get_cases.rs`, shared with
//! `rdel_e2e_canary.rs`.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_get`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/get_cases.rs"]
mod get_cases;

#[test]
fn cover_before_the_filter() {
    get_cases::cover_before_the_filter();
}

#[test]
fn early_stop() {
    get_cases::early_stop();
}

#[test]
fn extended_bounds_built() {
    get_cases::extended_bounds_built();
}

#[test]
fn extended_bounds_engine() {
    get_cases::extended_bounds_engine();
}

#[test]
fn same_source() {
    get_cases::same_source();
}
