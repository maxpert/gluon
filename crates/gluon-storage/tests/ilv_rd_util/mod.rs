//! Slice IL2, review round 1: a store holding an ILV table with range
//! tombstones, for `tests/ilv_map_format.rs`, `tests/ilv_verify.rs` and
//! `tests/ilv_repair.rs`.
//!
//! The store is made as slice 049a's engine tests make theirs
//! (`rdel_fmt_util::store`): an empty store from `Db::open`, then table
//! files written by the tests' own encoders and one hand-written manifest
//! edit that adds them (tag 8 for the ILV table, tag 7 for the other):
//!
//! - table [`ILV_N`] at L1: the golden ILV table (`ilv_map_util::golden_spec`,
//!   4 key pages, keys `ilv2/..`, sequences 1,000..1,008) with a
//!   range-tombstone section between its filter and its map
//!   (`ilv_map_util::with_rd`), as the store's object [`ILV_N`];
//! - table [`DEEP_N`] at L2: slice 049a's `E200` (keys `k0000..k0199`,
//!   16-byte values, sequences 1,000..1,199), a runs table by slice 038's
//!   reference writer.
//!
//! The fragments' sequences are above every point's, so a key of `E200`
//! that a fragment covers reads as deleted. `LastSeq` is the largest
//! sequence of either table.
//!
//! Every binary that includes this module also includes `g1_util`,
//! `g2_util`, `g3a_util`, `g3b_util`, `ilv_map_util`, `ilv_page_util`,
//! `meta_util`, `rdel_fmt_util` and `rdel_util`.

#![allow(dead_code, unused_imports)]

use std::sync::Arc;

use gluon_storage::db::Db;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::page::PageBuf;
use gluon_storage::table_cache::{TableCharge, TableForm};

use crate::ilv_map_util::{Built, RdFrag, golden_spec, ilv_meta, rd_stream, with_rd};
use crate::rdel_fmt_util::store::{self as rstore, Placed, Wal};
use crate::rdel_fmt_util::{e200, section::rd_table};

/// The ILV table's number (and object id).
pub const ILV_N: u64 = 100;
/// The L2 runs table's number.
pub const DEEP_N: u64 = 200;
/// Keys of the L2 table.
pub const DEEP_KEYS: u64 = 200;

pub struct RdStore {
    pub sim: SimFs,
    /// The ILV table as assembled (under `ilv_page_util::ID`).
    pub t: Built,
    /// Its pages as the store's object [`ILV_N`].
    pub pages: Vec<PageBuf>,
    /// The fragments (`t.spec.range_dels`).
    pub frags: Vec<RdFrag>,
}

/// The store, with `frags` (canonical, every sequence above 1,199, keys
/// above `ilv2/..`) on the ILV table.
pub fn build(frags: Vec<RdFrag>) -> RdStore {
    let (sim, ident) = rstore::base_store();
    let t = with_rd(golden_spec(), frags.clone());
    let id = rstore::table_id(&ident, ILV_N);
    let pages = t.with_identity(&id);
    rstore::write_table(&sim, ILV_N, &pages);
    let o = crate::g3a_util::topts(crate::g1_util::cfg(0, 0, 75, 128, 2));
    let deep = rd_table(&e200(), &o, rstore::table_id(&ident, DEEP_N), &[]);
    rstore::write_table(&sim, DEEP_N, &deep.pages);
    let rd_max = t.footer.rd.expect("fixture: rd").max_seq;
    assert!(rd_max > 1199, "fixture: the fragments are the newest");
    rstore::add_tables(
        &sim,
        &[
            Placed {
                level: 1,
                meta: ilv_meta(&t, &id),
                tag8: true,
            },
            Placed {
                level: 2,
                meta: deep.meta(),
                tag8: false,
            },
        ],
        &[],
        rd_max,
        Wal::Empty(90),
    );
    RdStore {
        sim,
        t,
        pages,
        frags,
    }
}

/// The store directory (`rdel_fmt_util::store`'s).
pub fn dir() -> &'static std::path::Path {
    rstore::dir()
}

/// `rdel_fmt_util`'s options: inline background work, no compaction of
/// the hand-placed tables, no reserve file.
pub fn opts() -> gluon_storage::Options {
    rstore::opts()
}

/// [`opts`] with every table below L0 a shell.
pub fn shell_opts() -> gluon_storage::Options {
    rstore::shell_opts()
}

pub fn open_on(fs: Arc<dyn Fs>, o: gluon_storage::Options) -> gluon_storage::Result<Db> {
    rstore::open_on(fs, o)
}

pub fn charge(db: &Db) -> Option<TableCharge> {
    db.table_charges().into_iter().find(|c| c.number == ILV_N)
}

pub fn form(db: &Db) -> Option<TableForm> {
    charge(db).map(|c| c.form)
}

/// Key `i` of the L2 table.
pub fn deep_key(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// Whether a fragment of `frags` covers `key`.
pub fn covered(frags: &[RdFrag], key: &[u8]) -> bool {
    frags
        .iter()
        .any(|f| f.start.as_slice() <= key && f.end.as_deref().is_none_or(|e| key < e))
}

/// Every key of the L2 table reads as the ILV table's fragments say: a
/// covered key deleted, the rest their values.
pub fn check_reads(db: &Db, frags: &[RdFrag], what: &str) {
    for i in 0..DEEP_KEYS {
        let k = deep_key(i);
        let want = (!covered(frags, &k)).then(|| format!("value-{i:010}").into_bytes());
        let got = db
            .get(&k)
            .unwrap_or_else(|e| panic!("{what}: get k{i:04}: {e}"));
        assert_eq!(got, want, "{what}: get k{i:04}");
    }
}

/// The ILV table's list as the store holds it (`Db::range_del_stats`):
/// its level, its fragment count and its section's stream bytes.
pub fn check_list(db: &Db, s: &RdStore, what: &str) {
    let st = db.range_del_stats();
    let r = st
        .tables
        .iter()
        .find(|r| r.number == ILV_N)
        .unwrap_or_else(|| panic!("{what}: no range tombstones for the ILV table: {st:?}"));
    assert_eq!(
        (r.level, r.rd_fragments as usize, r.section_bytes),
        (1, s.frags.len(), rd_stream(&s.frags).len() as u64),
        "{what}: the ILV table's list"
    );
}
