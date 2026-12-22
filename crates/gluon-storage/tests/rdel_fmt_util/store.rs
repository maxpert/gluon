//! Engine stores holding hand-built tables (slice 049a §4.3, §4.5, §4.7):
//! an empty store made by `Db::open`, then table files written from the
//! reference encoder and one manifest edit, written by the spec encoders
//! (`g3b_util` for tags 2, 3 and 7; [`super::tag8`] for tag 8), that adds
//! them. The WAL is replaced by one empty segment whose `first_seq` is
//! `last_seq + 1`, or removed ([`Wal::None`]).
//!
//! Nothing here calls the engine's table or manifest writers, so a store
//! reads tag 8 tables before the engine can write them.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::Seq;
use gluon_storage::manifest::{Identity, TableMeta};
use gluon_storage::page::{ObjectIdentity, PageBuf};
use gluon_storage::wal::{WalWriter, segment_path};
use gluon_storage::{Db, Options};

use crate::g3b_util::{self, Tag};

use super::tag8;

// Some binaries that include this module have an `audit_util` of their own.
#[allow(clippy::duplicate_mod)]
#[path = "../audit_util/mod.rs"]
mod audit_util;

/// The store directory (`g3b_util`'s).
pub fn dir() -> &'static Path {
    g3b_util::dir()
}

/// Options for these stores: no background work that could compact the
/// hand-placed tables (049a's compaction does not carry fragments), and no
/// reserve file.
pub fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Inline;
    o.reserve_bytes = Some(0);
    o.memtable_bytes = 1 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.level_base_bytes = 1 << 40;
    o
}

/// [`opts`] with the metadata share capped at 1 byte: every table below L0
/// loads as a shell (slice 050's hidden knob).
pub fn shell_opts() -> Options {
    let mut o = opts();
    o.metadata_limit = Some(1);
    o
}

/// An empty store's file system and its identity.
pub fn base_store() -> (SimFs, Identity) {
    let fs = g3b_util::new_fs();
    let db = Db::open(g3b_util::dynfs(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("fixture: create the store: {e}"));
    db.close()
        .unwrap_or_else(|e| panic!("fixture: close the new store: {e}"));
    let (_, _, b) = g3b_util::current_manifest(&fs);
    let m = g3b_util::parse_strict(&b).unwrap_or_else(|e| panic!("fixture: manifest: {e}"));
    let edits: Vec<Vec<Tag>> = m.records.into_iter().map(|r| r.tags).collect();
    let id = g3b_util::ident_of(&edits);
    (fs, id)
}

/// A per-number nonce for hand-built tables.
pub fn nonce_of(number: u64) -> u64 {
    number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x0049_a0f0_726d_7400
}

/// The identity table `number` of the store `ident` gets.
pub fn table_id(ident: &Identity, number: u64) -> ObjectIdentity {
    ObjectIdentity {
        store_uuid: ident.store_uuid,
        origin_shard: ident.origin_shard,
        object_id: number,
        nonce: nonce_of(number),
    }
}

/// `{number:016x}.gtb` in the store directory.
pub fn table_path(number: u64) -> PathBuf {
    dir().join(format!("{number:016x}.gtb"))
}

/// Writes table `number`'s pages, synced, and syncs the directory.
pub fn write_table(fs: &SimFs, number: u64, pages: &[PageBuf]) {
    let p = table_path(number);
    if fs.exists(&p) {
        fs.remove(&p).unwrap();
    }
    let mut f = fs.create(&p).unwrap();
    f.append(pages.as_flattened()).unwrap();
    f.sync().unwrap();
    fs.sync_dir(dir()).unwrap();
}

/// What the WAL holds after [`add_tables`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Wal {
    /// One empty segment (`number`) whose `first_seq` is `last_seq + 1`.
    Empty(u64),
    /// No segment at all; `LogNumber` names `number`, which does not exist.
    None(u64),
}

/// One table to place: its level, its manifest record, and whether the
/// record is written as tag 8 (`meta.rd` must then be `Some`) or as tag 7.
#[derive(Debug, Clone)]
pub struct Placed {
    pub level: u8,
    pub meta: TableMeta,
    pub tag8: bool,
}

/// The raw tag bytes of `p`.
pub fn tag_of(p: &Placed) -> Vec<u8> {
    if p.tag8 {
        tag8::tag8(p.level, &p.meta)
    } else {
        tag8::tag7(p.level, &p.meta)
    }
}

fn wal_dir() -> PathBuf {
    segment_path(dir(), 1).parent().unwrap().to_path_buf()
}

/// The store key the store's newest segment names (slice FMT-W): 0 before
/// it, and without a segment.
pub fn wal_key(fs: &SimFs) -> u64 {
    let newest = fs.list(&wal_dir()).unwrap_or_default().into_iter().max();
    newest.map_or(0, |n| {
        audit_util::wal_header_key(&fs.read_all(&wal_dir().join(n)).unwrap())
    })
}

/// Gives segment `n`, which `WalWriter` wrote without a store, to the store
/// with the key `key`.
pub fn rekey_segment(fs: &SimFs, n: u64, key: u64) {
    let path = segment_path(dir(), n);
    let mut b = fs.read_all(&path).unwrap();
    if key == audit_util::wal_header_key(&b) {
        return;
    }
    audit_util::wal_rekey(&path, &mut b, key);
    fs.remove(&path).unwrap();
    let mut f = fs.create(&path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    fs.sync_dir(&wal_dir()).unwrap();
}

/// Appends one edit to the store's manifest that adds `tables` (as raw
/// tags `extra` after them, for hostile records), sets `LastSeq(last_seq)`
/// and `NextFile` above every number, and points `LogNumber` at the WAL
/// `wal` describes, whose old segments are removed.
pub fn add_tables(fs: &SimFs, tables: &[Placed], extra: &[Vec<u8>], last_seq: Seq, wal: Wal) {
    let wal_n = match wal {
        Wal::Empty(n) | Wal::None(n) => n,
    };
    let key = wal_key(fs);
    for name in fs.list(&wal_dir()).unwrap_or_default() {
        fs.remove(&wal_dir().join(name)).unwrap();
    }
    fs.sync_dir(&wal_dir()).unwrap();
    if let Wal::Empty(n) = wal {
        let w = WalWriter::create(&g3b_util::dynfs(fs), dir(), n, 0, 0, last_seq + 1)
            .unwrap_or_else(|e| panic!("fixture: WAL segment {n}: {e}"));
        drop(w);
        rekey_segment(fs, n, key);
    }
    let top = tables
        .iter()
        .map(|t| t.meta.number)
        .chain([wal_n])
        .max()
        .unwrap_or(0);
    g3b_util::rewrite_manifest(fs, |edits| {
        let mut e: Vec<Tag> = tables.iter().map(|t| Tag::Raw(tag_of(t))).collect();
        e.extend(extra.iter().cloned().map(Tag::Raw));
        e.push(Tag::LogNumber(wal_n));
        e.push(Tag::NextFile(top + 16));
        e.push(Tag::LastSeq(last_seq));
        edits.push(e);
    });
}

/// Opens the store read-write with `o`.
pub fn open(fs: &SimFs, o: Options) -> gluon_storage::Result<Db> {
    Db::open(g3b_util::dynfs(fs), dir(), o)
}

/// Opens the store read-only with `o`.
pub fn open_ro(fs: &SimFs, mut o: Options) -> gluon_storage::Result<Db> {
    o.read_only = true;
    Db::open(g3b_util::dynfs(fs), dir(), o)
}

/// Opens the store through `fs` (a wrapper over its `SimFs`).
pub fn open_on(fs: Arc<dyn Fs>, o: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, dir(), o)
}
