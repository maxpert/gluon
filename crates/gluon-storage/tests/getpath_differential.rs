//! **Results of the get path** against a model.
//!
//! - **Engine** ([`db_matches_the_model`]): `get`, `get_at`, `multi_get`
//!   and a full scan against a model, with the cache off, at 8 pages and
//!   on; an empty memtable, a full one and sealed ones; snapshots at every
//!   version of three hot keys; absent keys; key lengths 0 to 24 and
//!   1,024, prefixes 0 to 16, head ties; tombstones, short and long
//!   values. Seeds: `GLUON_GETPATH_SEEDS` (default 2).
//!
//! Scans and `multi_get` are checked for their results here, not for their reads.
//!
//! Run: `cargo test -p gluon-storage --release --test getpath_differential`.

mod g3c_util;
mod g4_util;
mod getpath_util;

use getpath_util::named;
use getpath_util::seeds;

#[test]
fn db_matches_the_model() {
    for seed in seeds(2) {
        named::db_matches_the_model(seed);
    }
}
