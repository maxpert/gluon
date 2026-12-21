//! Slice CD (C8 + C10; design 06 §5.1-§5.5, §I.3, §I.8): shared support
//! for `tests/cd_get.rs` and `tests/cd_scan.rs`. Built on `tests/cc_util`'s
//! packed store (read its module docs); binaries that include this module
//! also include `cc_util`, `verify_util` and `audit_util`.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! gluon_storage::Db::decoder_pool_stats() -> compress::PoolStats
//! gluon_storage::compress::PoolStats { .., decodes: u64 }   the decode counter
//! gluon_storage::IterOptions { .., keys_only: bool }, IterOptions::keys_only()
//! gluon_storage::compress::canary::Canary::RebindPanics       (cfg gluon_canary)
//! ```
//!
//! # The oracles
//!
//! - **The raw twin** (`cc_util::Twin::Raw`): the uncompressed store built
//!   by the CB builder from the same entries. Every read of the packed
//!   store answers what the raw twin answers.
//! - **The stored twin** (`cc_util::Twin::Stored`): each packed value's
//!   stored bytes written as a raw value. The builder places a value by
//!   its stored length, so the twin's group region is the packed table's
//!   page for page ([`check_same_layout`] asserts it); a packed get or scan
//!   must read and cache exactly what the twin does (§5.1: "the cache
//!   holds stored pages, exactly as today"; §5.2: "No second page"), plus
//!   the dictionary region once (§5.3 "Cold dictionary").
//! - **The decode counter**: `Db::decoder_pool_stats().decodes`.
//! - **Reads**: [`ReadLog`], every read of a table file.

#![allow(dead_code, unused_imports)]

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::compress::{Packed, TableDict, TableEncDict, ValueDecoder, ValueEncoder};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::{key_hash, tag};
use gluon_storage::page::PAGE_SIZE;
use gluon_storage::{Db, Options, WriteBatch};

use crate::cc_util::{self, *};
use crate::verify_util::{self, TableInfo};

// ───────────────────────────── reads ─────────────────────────────

/// One read of a table file: the table's number, offset and length.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Io {
    pub table: u64,
    pub offset: u64,
    pub len: u64,
}

/// A wrapper `Fs` that logs every read of every table file
/// (`{number:016x}.gtb`) opened through it.
#[derive(Debug, Clone)]
pub struct ReadLog {
    inner: Arc<dyn Fs>,
    log: Arc<Mutex<Vec<Io>>>,
}

impl ReadLog {
    pub fn over(inner: Arc<dyn Fs>) -> ReadLog {
        ReadLog {
            inner,
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    pub fn clear(&self) {
        self.log.lock().unwrap().clear();
    }

    /// The reads logged so far, emptying the log.
    pub fn take(&self) -> Vec<Io> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[derive(Debug)]
struct LogReader {
    inner: Arc<dyn ReadableFile>,
    table: Option<u64>,
    log: Arc<Mutex<Vec<Io>>>,
}

impl LogReader {
    fn note(&self, offset: u64, len: usize) {
        if let Some(t) = self.table {
            self.log.lock().unwrap().push(Io {
                table: t,
                offset,
                len: len as u64,
            });
        }
    }
}

impl ReadableFile for LogReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(offset, len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

fn table_number(p: &Path) -> Option<u64> {
    if p.extension().is_none_or(|e| e != "gtb") {
        return None;
    }
    u64::from_str_radix(p.file_stem()?.to_str()?, 16).ok()
}

impl Fs for ReadLog {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(LogReader {
            inner: self.inner.open(path)?,
            table: table_number(path),
            log: Arc::clone(&self.log),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
}

/// The fixture's options with a static reader gap (`adaptive_io` off: the
/// reads of a get depend only on the layout and the cache), changed by `f`.
pub fn read_opts(fx: &Fixture, f: impl FnOnce(&mut Options)) -> Options {
    let mut o = fx.opts.clone();
    o.adaptive_io = false;
    f(&mut o);
    o
}

/// The store opened with `o` over a [`ReadLog`], every table loaded (its
/// dictionaries not: they load at the first packed read), the log empty.
#[track_caller]
pub fn open_logged(fx: &Fixture, o: Options) -> (Db, ReadLog) {
    let log = ReadLog::over(fx.dyn_fs());
    let db = Db::open(log.arc(), verify_util::dir(), o)
        .unwrap_or_else(|e| panic!("{}: open: {e}", fx.what()));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{}: load the tables: {e}", fx.what()));
    log.clear();
    (db, log)
}

/// Erases every cached page of the store's tables (not their metadata or
/// dictionaries).
pub fn cold(db: &Db, fx: &Fixture) {
    if let Some(c) = db.page_cache() {
        let mut ids = vec![fx.table.footer.object_id];
        if let Some(o) = &fx.other {
            ids.push(o.footer.object_id);
        }
        c.erase_files(&ids);
    }
}

/// `t`'s group-region reads among `ios`, as `(first page, pages)`.
pub fn group_reads(t: &TableInfo, ios: &[Io]) -> Vec<(u32, u32)> {
    let gp = u64::from(t.footer.group_pages);
    ios.iter()
        .filter(|r| r.table == t.meta.number && r.offset / (PAGE_SIZE as u64) < gp)
        .map(|r| {
            (
                (r.offset / PAGE_SIZE as u64) as u32,
                r.len.div_ceil(PAGE_SIZE as u64) as u32,
            )
        })
        .collect()
}

/// `t`'s reads that touch its dictionary region.
pub fn dict_reads(t: &TableInfo, ios: &[Io]) -> usize {
    let c = &t.footer.codec;
    if c.dict_pages == 0 {
        return 0;
    }
    let lo = u64::from(c.dict_first) * PAGE_SIZE as u64;
    let hi = lo + u64::from(c.dict_pages) * PAGE_SIZE as u64;
    ios.iter()
        .filter(|r| r.table == t.meta.number && r.offset < hi && r.offset + r.len > lo)
        .count()
}

/// The decode counter.
pub fn decodes(db: &Db) -> u64 {
    db.decoder_pool_stats().decodes
}

// ───────────────────────────── twins ─────────────────────────────

/// The packed store of `spec` and its `twin`.
pub fn with_twin(spec: &Spec, twin: Twin) -> (Fixture, Fixture) {
    let fx = packed_store(spec);
    let tw = packed_store(&spec.clone().twin(twin));
    assert_eq!(
        tw.table.meta.number,
        fx.table.meta.number,
        "{}: fixture: the twin's table number",
        tw.what()
    );
    if twin == Twin::Stored {
        check_same_layout(&fx, &tw);
    }
    (fx, tw)
}

/// The stored twin's group region is the packed table's page for page:
/// the same group pages and the same key pages (page and run pages).
#[track_caller]
pub fn check_same_layout(fx: &Fixture, tw: &Fixture) {
    let what = tw.what();
    assert_eq!(
        (fx.table.footer.group_pages, fx.table.footer.key_pages),
        (tw.table.footer.group_pages, tw.table.footer.key_pages),
        "{what}: fixture: the stored twin's (group_pages, key_pages) are the packed table's"
    );
    assert_eq!(
        key_pages(&fx.table),
        key_pages(&tw.table),
        "{what}: fixture: the stored twin's key pages are the packed table's"
    );
}

/// Every spec: L0 and L1, runs and ILV, with a dictionary and without.
pub fn all_specs() -> Vec<Spec> {
    let mut v = Vec::new();
    for shape in [Shape::L0, Shape::L1] {
        for layout in [ValueLayout::Runs, ilv4()] {
            for dict in [true, false] {
                v.push(Spec::new(shape, layout, dict));
            }
        }
    }
    v
}

/// Keys that no table holds, between and around the fixture's keys.
pub fn absent_keys() -> Vec<Vec<u8>> {
    vec![
        b"cc/key".to_vec(),
        b"cc/key000003x".to_vec(),
        b"cc/key000150~".to_vec(),
        b"cc/key999999".to_vec(),
        b"a".to_vec(),
        vec![0xFF; 12],
    ]
}

/// The file offset of an entry's stored bytes in the packed table, when
/// they lie contiguous in the file (`None`: split around a key page).
pub fn stored_at(fx: &Fixture, e: &Ent) -> Option<usize> {
    let Form::Packed { stored, .. } = &e.form else {
        return None;
    };
    let b = &fx.table.bytes;
    let hits: Vec<usize> = b
        .windows(stored.len())
        .enumerate()
        .filter(|(_, w)| *w == &stored[..])
        .map(|(i, _)| i)
        .take(2)
        .collect();
    (hits.len() == 1).then(|| hits[0])
}

/// Whether a kind 5 entry's stored bytes cross a page boundary of the
/// file (or lie split around a key page).
pub fn crosses_pages(fx: &Fixture, e: &Ent) -> bool {
    let Form::Packed { stored, .. } = &e.form else {
        return false;
    };
    match stored_at(fx, e) {
        Some(at) => at / PAGE_SIZE != (at + stored.len() - 1) / PAGE_SIZE,
        None => true,
    }
}

// ───────────────────────────── edge values ─────────────────────────────

/// The decoder bytes of the fixture's dictionary.
pub fn fixture_dict() -> Vec<u8> {
    TableEncDict::from_bytes(&dict_source())
        .expect("dictionary")
        .as_bytes()
        .to_vec()
}

/// Decodes `stored` under `dict` (decoder bytes; `None`: slot 0).
pub fn unpack(stored: &[u8], dict: Option<&[u8]>) -> gluon_storage::Result<Vec<u8>> {
    let d = match dict {
        Some(b) => TableDict::new(b)?,
        None => TableDict::none(),
    };
    let mut c = ValueDecoder::new(&d)?;
    let mut out = Vec::new();
    c.unpack_into(stored, &mut out)?;
    Ok(out)
}

/// A value the packer stores in exactly `target` bytes (so a kind 2 entry
/// at `target` = `C`, a kind 5 one at `C + 1`), under the fixture's
/// dictionary or none: a noise unit repeated, searched deterministically.
pub fn packs_to(target: usize, dict: bool) -> (Vec<u8>, Vec<u8>) {
    let enc = dict.then(|| TableEncDict::from_bytes(&dict_source()).expect("dictionary"));
    let mut e = ValueEncoder::new().expect("encoder");
    for seed in 0..64u64 {
        for unit in (target.saturating_sub(120)..=target + 40).rev() {
            let mut r = SimRng::new(0xCD_0000 ^ (seed << 20) ^ unit as u64);
            let u = noise(&mut r, unit);
            let n = 2 * target + 400;
            let raw: Vec<u8> = u.iter().copied().cycle().take(n).collect();
            let mut out = Vec::new();
            if let Packed::Stored(len) = e.pack(&raw, enc.as_ref(), MIN_VALUE, &mut out)
                && len == target
            {
                return (raw, out);
            }
        }
    }
    panic!("test bug: no value packs to exactly {target} B (dictionary {dict})");
}

/// The largest stored value, 65,535 B (`PACKED_RUN_MAX`), of a 65,536 B
/// raw value: noise in which bytes `300..300 + z` repeat bytes
/// `100..100 + z` (one match of about `z` bytes near the start, before a
/// stretch of noise makes the parser step over short matches: a block is
/// `20 + literals + max(32, sequences)` bytes, so `z` = 56 stores 65,535;
/// noise literals, so no RLE section),
/// encoded by simdlz directly (the adapter's 12.5% gate would refuse it;
/// the builder checks only F6), `z` searched; checked to decode back.
pub fn stored_65535(dict: bool) -> (Vec<u8>, Vec<u8>) {
    let dbytes = dict.then(fixture_dict);
    let enc = dbytes
        .as_ref()
        .map(|d| simdlz::EncoderDict::new(d).expect("dictionary"));
    let mut c = simdlz::Compressor::new();
    // Each change of the stored length: (seed, z, stored).
    let mut steps: Vec<(u64, usize, usize)> = Vec::new();
    for seed in 0..8u64 {
        let base = noise(&mut SimRng::new(0xCD_FFFF ^ seed), 65_536);
        for z in 8..=200usize {
            let mut raw = base.clone();
            raw.copy_within(100..100 + z, 300);
            let mut out = leb(65_536);
            c.compress_block_append(&raw, enc.as_ref(), &mut out)
                .expect("simdlz encode");
            if steps.len() < 48 && steps.last().is_none_or(|l| l.2 != out.len()) {
                steps.push((seed, z, out.len()));
            }
            if out.len() == 65_535 {
                let back = unpack(&out, dbytes.as_deref()).unwrap_or_else(|e| {
                    panic!("test bug: the 65,535 B value does not decode: {e}")
                });
                assert!(back == raw, "test bug: the 65,535 B value decodes wrong");
                return (raw, out);
            }
        }
    }
    panic!(
        "test bug: no 65,536 B value stores in exactly 65,535 B (dictionary {dict}); \
         (seed, z, stored) at each change: {steps:?}"
    );
}

/// Keys the edge spec replaces (none deleted in the `L0` shape).
pub const EDGE_MAX: u64 = 3;
pub const EDGE_AT_C: u64 = 13;
pub const EDGE_OVER_C: u64 = 23;

/// `spec` with three values replaced: key [`EDGE_MAX`] a 65,536 B value
/// stored in 65,535 B (kind 5), key [`EDGE_AT_C`] one the packer stores in
/// exactly `C` = 512 B (kind 2 at the cutoff) and key [`EDGE_OVER_C`] one
/// stored in `C + 1` B (kind 5).
pub fn edge_spec(spec: Spec) -> Spec {
    let (r1, s1) = stored_65535(spec.dict);
    let (r2, s2) = packs_to(C, spec.dict);
    let (r3, s3) = packs_to(C + 1, spec.dict);
    spec.with_value(EDGE_MAX, r1, Some(s1))
        .with_value(EDGE_AT_C, r2, Some(s2))
        .with_value(EDGE_OVER_C, r3, Some(s3))
}

// ───────────────────────────── several tables ─────────────────────────────

/// One table of [`several_tables`]: its `(key, value)` entries, and its
/// dictionary's source bytes (`None`: slot 0).
pub type TableSpec = (Vec<(Vec<u8>, Vec<u8>)>, Option<Vec<u8>>);

/// Slice CD: a store of several L0 tables, each one flush, each repacked
/// with its own dictionary (or none).
#[derive(Debug, Clone)]
pub struct Multi {
    pub fs: SimFs,
    pub opts: Options,
    pub model: Model,
    /// The tables, oldest first.
    pub tables: Vec<Repacked>,
    pub what: String,
}

impl Multi {
    pub fn open(&self, o: Options) -> Db {
        Db::open(verify_util::arc(&self.fs), verify_util::dir(), o)
            .unwrap_or_else(|e| panic!("{}: open: {e}", self.what))
    }

    /// Live packed entries, over every table (the newest version of each
    /// key is the only one: the tables hold disjoint keys).
    pub fn packed(&self) -> usize {
        self.tables
            .iter()
            .map(|t| t.ents.iter().filter(|e| e.is_packed()).count())
            .sum()
    }
}

/// `tables[t]` = (its entries, its dictionary's source bytes or `None`):
/// one write and flush per table (oldest first), then each repacked under
/// `layout` as `twin` says.
pub fn several_tables(layout: ValueLayout, tables: &[TableSpec], twin: Twin, what: &str) -> Multi {
    let fs = SimFs::new();
    let mut o = cc_util::opts(layout);
    o.l0_compaction_trigger = 256;
    o.l0_stop_trigger = 512;
    let db = Db::open(verify_util::arc(&fs), verify_util::dir(), o.clone())
        .unwrap_or_else(|e| panic!("{what}: fixture open: {e}"));
    let mut model = Model::new();
    for (ents, _) in tables {
        let mut b = WriteBatch::new();
        for (k, v) in ents {
            b.put(k, v);
            model.insert(k.clone(), Some(v.clone()));
        }
        db.write(&b, true).expect("fixture: write");
        db.flush().expect("fixture: flush");
    }
    db.close().expect("fixture: close");
    let mut ts = verify_util::sim_tables(&fs);
    ts.sort_by_key(|t| t.meta.number);
    assert_eq!(
        ts.len(),
        tables.len(),
        "{what}: fixture: one L0 table per flush"
    );
    let none = BTreeMap::new();
    let rps: Vec<Repacked> = ts
        .iter()
        .zip(tables)
        .map(|(t, (_, d))| {
            repack(
                &fs,
                t,
                &RepackSpec {
                    layout,
                    dict_source: d.as_deref(),
                    plants: &[],
                    forced: &none,
                    twin,
                },
                what,
            )
        })
        .collect();
    install_tables(&fs, &rps.iter().collect::<Vec<_>>());
    if twin == Twin::Packed {
        for (rp, (_, d)) in rps.iter().zip(tables) {
            assert!(
                rp.ents.iter().any(Ent::is_packed),
                "{what}: fixture: table {} holds no packed value",
                rp.number
            );
            assert_eq!(
                rp.footer.codec.dicts.len(),
                usize::from(d.is_some()),
                "{what}: fixture: table {}'s dictionary",
                rp.number
            );
        }
    }
    Multi {
        fs,
        opts: o,
        model,
        tables: rps,
        what: what.to_owned(),
    }
}

/// A dictionary source of `n` bytes, salted (distinct bytes per salt).
pub fn dict_of(n: usize, salt: u64) -> Vec<u8> {
    text(&mut SimRng::new(0xCD_D1C7 ^ salt), n)
}

/// The current `(key, value)` of a valid iterator, under the lazy-decode
/// ruling (modelled on RocksDB's iterator status): `value()` decodes on
/// its first call; if that fails it returns `None`, the iterator records
/// a sticky `Corruption`, and the next step (`next` when `!rev`, else
/// `prev`) returns it. So a `None` here takes that step and returns its
/// `Err`; a step that then succeeds breaks the ruling and panics.
pub fn pair(
    it: &mut gluon_storage::DbIter<'_>,
    rev: bool,
) -> gluon_storage::Result<(Vec<u8>, Vec<u8>)> {
    let k = it.key().expect("valid: a key").to_vec();
    if let Some(v) = it.value() {
        return Ok((k, v.to_vec()));
    }
    let step = if rev { it.prev() } else { it.next() };
    match step {
        Err(e) => Err(e),
        Ok(()) => panic!(
            "value() None while valid on {}, then {} returned Ok (want the sticky Corruption)",
            show(&k),
            if rev { "prev()" } else { "next()" }
        ),
    }
}

/// Every `(key, value)` the store holds, by a full forward scan.
pub fn scan_all(db: &Db) -> gluon_storage::Result<Vec<(Vec<u8>, Vec<u8>)>> {
    let mut it = db.iter(gluon_storage::IterOptions::default())?;
    it.seek_to_first()?;
    let mut out = Vec::new();
    while it.valid() {
        out.push(pair(&mut it, false)?);
        it.next()?;
    }
    Ok(out)
}

/// The model's live pairs.
pub fn live(m: &Model) -> Vec<(Vec<u8>, Vec<u8>)> {
    m.iter()
        .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
        .collect()
}
