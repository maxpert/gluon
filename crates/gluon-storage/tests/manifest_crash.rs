//! Slice 004 (manifest): tests for `the design notes`,
//! against the format and interface of `the design notes` §P4.
//!
//! - A spec encoder and decoder (`header_bytes`, `record`, `payload`,
//!   `current_bytes`, `parse_manifest`), written from P4 without looking at
//!   `manifest.rs`. Reader tests build files with the encoder, so a reader
//!   bug cannot hide behind a matching writer bug; the writer's output is
//!   checked against the decoder.
//! - A naive model (`Model`): tables per level in `BTreeMap`s, compared to
//!   the recovered `VersionState` without regard to order inside a level.
//! - Format and round trip: criteria 1 and 2.
//! - Reader tests over hand-built files: criteria 3 (truncation), 5 and 6.
//! - Durability over `SimFs`: criteria 3 and 4, exhaustive over the fs
//!   operation index, plus seeded multi-cycle crash runs. Criterion 7 (the
//!   canary) is what `install_power_cut_at_every_op` checks once `create`
//!   returns `Ok`.
//!
//! Seeds: `GLUON_CRASH_SEEDS` sets the count (default 200), and
//! `GLUON_CRASH_SEED=n` replays one seed. A seeded failure names its seed;
//! an exhaustive failure names the cut index, the crash kind and the image
//! seed.
//!
//! The tests hold under both the current `SimFs` and the corrected model of
//! slice 001 (a `Process` crash keeps unsynced state pending; a directory is
//! durable only after `sync_dir` of its parent): the store directory is made
//! durable in setup, and an unacknowledged state stays a candidate until a
//! later operation is acknowledged.
//!
//! Interpretations of P4 these tests rely on (confirmed by the maintainer
//! as decisions 1 and 3, and moved to frame v1 by decision 7 of review
//! round 1):
//! - Header: `flags` = 0; bytes 0x18..0x20 hold the `u64` LE nonce, which
//!   comes from `Fs::nonce`; bytes 0x20..0x38 are zero; the header checksum
//!   covers the nonce.
//! - Edit record (frame v1, 32 bytes, then the payload): `u32 len` (payload
//!   bytes), `u8 type = 1`, 3 zero bytes, `u64 index` (the record's ordinal
//!   in the file; the snapshot is 0), `u64 hcheck = XXH3-64(frame[0x00..0x10],
//!   seed = nonce)`, `u64 pcheck = XXH3-64(payload, seed = hcheck)`.
//! - Edit payload: a sequence of `u8 tag` + fields until the payload ends (no
//!   count). Every number is `u64` LE, `level` is `u8`, and `smallest` and
//!   `largest` are a canonical LEB128 length followed by the bytes. Tags
//!   appear in the order the `VersionEdit` builder methods were called.
//! - `CURRENT` is `MANIFEST-{n:016x}\n{h:016x}\n`, where `h` is
//!   `XXH3-64(b"MANIFEST-{n:016x}\n", SEED_FILE)` in lowercase hex.
//! - `ManifestWriter::create` performs the whole install: on `Ok`, the new
//!   manifest is durable and `CURRENT` names it. `append` returns after the
//!   edit is synced.
//! - A new manifest holds exactly one snapshot record in the pinned tag
//!   order (decision 3); `writer_golden_bytes` checks the whole file through
//!   a wrapper `Fs` that fixes the nonce.
//! - Replaying edits starts from `VersionState::default()`. `RemoveTable`
//!   removes `number` from `level`; a level is compared as a set of tables.
//!
//! Slice 039 re-baseline (G3b, design 03 §11.1): every manifest now starts
//! with tag 6 `Identity` (the first tag of record 0, nowhere else), and
//! tables are added with tag 7 `AddTable2` (`u32 pages`, a nonce, the
//! writer's uuid and shard) instead of tag 4. The spec encoder, decoder and
//! model below follow: `Model` carries the identity, `snapshot_tags` starts
//! with it, `Add` is tag 7, table sizes are whole 4 KiB pages, random
//! `NextFile` values never fall (a falling one is now `Corruption`), the
//! unknown-tag test no longer counts 6 and 7, the malformed-payload cases
//! use tag 7, and the golden fingerprints are re-pinned.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`), all off by
//! default, honoured by the seeded harness (`crash_cycles`):
//!
//! - `tears` (slice 030): zero extension on power loss, partial process
//!   writes and counted `create_dir_all` (G5, G6, G9);
//! - `reorder`, `stale`, `torn-sector` (slice 031): device models on the
//!   harness's `SimFs` (G3, G4, G14): the install's directory operations
//!   may survive out of order, a dropped tail may hold an older manifest's
//!   bytes, and an edit may tear inside a sector;
//!
//! Not honoured, each for a reason:
//! - `evict` (slice 031): no sync fails in this suite, so a process image
//!   never holds a lost write to evict (its firing counter stays 0);
//! - `open-cut`: recovery here is `manifest::recover`, which writes
//!   nothing, so there is no open to cut; the harness already cuts the
//!   install (`ManifestWriter::create`) and every append at random;
//! - `faults`: the harness's oracle is "the state after the last
//!   acknowledged call"; a failed call is modelled only as a power cut.
//!   One-off faults on the manifest are covered at the engine level by
//!   `crash.rs` and `table_cache_crash.rs` (`Target::Manifest`);
//! - `rot`: criterion 5 below flips every byte of a manifest
//!   deterministically, which subsumes a seeded flip;
//! - `full`: the manifest writer has no reserve or `NoSpace` contract of
//!   its own; a full disk is covered at the engine level (`full_disk_*`,
//!   `crash.rs`).

mod audit_util;
#[path = "rdel_fmt_util/tag8.rs"]
mod tag8;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::manifest::{
    Identity, ManifestWriter, TableMeta, TableRd, VersionEdit, VersionState, manifest_path, recover,
};

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
/// Manifest header length.
const HDR: usize = 64;
/// Edit record frame v1: `u32 len, u8 type, 3 zero bytes, u64 index,
/// u64 hcheck, u64 pcheck`.
const FRAME: usize = 32;
/// The nonce of hand-built manifests (any value is valid).
const NONCE: u64 = 0x4e4f_4e43_452d_3031;
/// `PowerLoss` images per cut index in the exhaustive tests.
const IMAGES: u64 = 8;
/// Masks XORed into a byte by the flip tests.
const MASKS: [u8; 4] = [0x01, 0x10, 0x80, 0xFF];

// ---------------------------------------------------------------------------
// Spec encoder (P4), independent of manifest.rs.
// ---------------------------------------------------------------------------

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// One entry of an edit's tagged list.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(Seq),
    /// Tag 7 `AddTable2` (slice 039).
    Add(u8, TableMeta),
    Remove(u8, u64),
    /// Tag 6 `Identity` (slice 039).
    Ident(Identity),
}

use Tag::{Add, Ident, LastSeq, LogNumber, NextFile, Remove};

/// The largest key: 1 KiB, engine-wide (decision Q1, API-12; slice 033).
/// Written out rather than taken from `key::MAX_KEY_LEN` so that the
/// maximum-size scenarios pin the limit.
const MAX_KEY_LEN: usize = 1024;

/// Tag 7 records sizes in 4 KiB pages.
const PAGE: u64 = 4096;

/// The identity of the fixed manifests (slice 039).
const IDENT: Identity = Identity {
    store_uuid: *b"manifest-crash-1",
    origin_shard: 0,
    writer_epoch: 0,
};

/// A per-number nonce for fixed tables.
fn nonce_of(number: u64) -> u64 {
    number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x6d61_6e69_6665_7374
}

/// A table of `pages` 4 KiB pages, with a nonce from its number, written
/// by the store [`IDENT`] names.
fn meta(
    number: u64,
    pages: u32,
    smallest: &[u8],
    largest: &[u8],
    min_seq: Seq,
    max_seq: Seq,
    entries: u64,
) -> TableMeta {
    TableMeta {
        number,
        size: u64::from(pages) * PAGE,
        smallest: smallest.to_vec(),
        largest: largest.to_vec(),
        min_seq,
        max_seq,
        entries,
        nonce: nonce_of(number),
        store_uuid: IDENT.store_uuid,
        origin_shard: IDENT.origin_shard,
        rd: None,
    }
}

/// The payload of one edit.
fn payload(tags: &[Tag]) -> Vec<u8> {
    let mut p = Vec::new();
    for t in tags {
        match t {
            LogNumber(v) => {
                p.push(1);
                put_u64(&mut p, *v);
            }
            NextFile(v) => {
                p.push(2);
                put_u64(&mut p, *v);
            }
            LastSeq(v) => {
                p.push(3);
                put_u64(&mut p, *v);
            }
            // Slice 049a: a table with range tombstones is tag 8 (design 05
            // §2.4): tag 7's fields, then its five.
            Add(level, m) if m.rd.is_some() => p.extend_from_slice(&tag8::tag8(*level, m)),
            Add(level, m) => {
                assert_eq!(m.size % PAGE, 0, "fixture: size in whole pages");
                p.push(7);
                p.push(*level);
                put_u64(&mut p, m.number);
                p.extend_from_slice(&u32::try_from(m.size / PAGE).unwrap().to_le_bytes());
                put_u64(&mut p, m.nonce);
                p.extend_from_slice(&m.store_uuid);
                p.extend_from_slice(&m.origin_shard.to_le_bytes());
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
            }
            Remove(level, n) => {
                p.push(5);
                p.push(*level);
                put_u64(&mut p, *n);
            }
            Ident(id) => {
                p.push(6);
                p.extend_from_slice(&id.store_uuid);
                p.extend_from_slice(&id.origin_shard.to_le_bytes());
                p.extend_from_slice(&[0; 4]);
                put_u64(&mut p, id.writer_epoch);
            }
        }
    }
    p
}

/// A header with arbitrary fields and a correct checksum.
fn header_raw(magic: &[u8; 8], version: u32, flags: u32, number: u64, nonce: u64) -> Vec<u8> {
    let mut h = magic.to_vec();
    h.extend_from_slice(&version.to_le_bytes());
    h.extend_from_slice(&flags.to_le_bytes());
    put_u64(&mut h, number);
    put_u64(&mut h, nonce);
    h.resize(0x38, 0);
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

fn header_bytes(number: u64, nonce: u64) -> Vec<u8> {
    header_raw(b"GLUONMAN", 1, 0, number, nonce)
}

/// The 16 hashed frame bytes: `len, type, 3 zero bytes, index`.
fn frame_head(rtype: u8, index: u64, len: usize) -> Vec<u8> {
    let mut f = u32::try_from(len).unwrap().to_le_bytes().to_vec();
    f.push(rtype);
    f.extend_from_slice(&[0, 0, 0]);
    put_u64(&mut f, index);
    f
}

/// Edit record `index` of type `rtype` in a manifest with `nonce`.
fn record_raw(rtype: u8, index: u64, payload: &[u8], nonce: u64) -> Vec<u8> {
    let mut r = frame_head(rtype, index, payload.len());
    let hcheck = xxh3(&r, nonce);
    put_u64(&mut r, hcheck);
    put_u64(&mut r, xxh3(payload, hcheck));
    r.extend_from_slice(payload);
    r
}

fn record(index: u64, payload: &[u8], nonce: u64) -> Vec<u8> {
    record_raw(1, index, payload, nonce)
}

/// A manifest file and where each record sits in it.
struct Built {
    bytes: Vec<u8>,
    /// `(start, end)` of each record.
    recs: Vec<(usize, usize)>,
}

/// Header `number` with nonce [`NONCE`], then one record per `(type,
/// payload)`.
fn manifest_raw(number: u64, payloads: &[(u8, Vec<u8>)]) -> Built {
    manifest_with_header(header_bytes(number, NONCE), payloads)
}

/// `header`, then one record per `(type, payload)`, indexed from 0 and
/// hashed with the nonce stored in `header`.
fn manifest_with_header(header: Vec<u8>, payloads: &[(u8, Vec<u8>)]) -> Built {
    let mut bytes = header;
    let nonce = get_u64(&bytes, 0x18);
    let mut recs = Vec::new();
    for (i, (rtype, p)) in payloads.iter().enumerate() {
        let r = record_raw(*rtype, i as u64, p, nonce);
        let start = bytes.len();
        bytes.extend_from_slice(&r);
        recs.push((start, bytes.len()));
    }
    Built { bytes, recs }
}

fn manifest_bytes(number: u64, edits: &[Vec<Tag>]) -> Built {
    manifest_bytes_with_nonce(number, NONCE, edits)
}

fn manifest_bytes_with_nonce(number: u64, nonce: u64, edits: &[Vec<Tag>]) -> Built {
    let payloads: Vec<(u8, Vec<u8>)> = edits.iter().map(|e| (1, payload(e))).collect();
    manifest_with_header(header_bytes(number, nonce), &payloads)
}

fn current_bytes(number: u64) -> Vec<u8> {
    let line = format!("MANIFEST-{number:016x}\n");
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

// ---------------------------------------------------------------------------
// Spec decoder, for checking what the writer produced.
// ---------------------------------------------------------------------------

struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
    ctx: &'a str,
}

impl Cur<'_> {
    fn take(&mut self, n: usize) -> &[u8] {
        assert!(
            self.pos + n <= self.b.len(),
            "{}: payload truncated at {}",
            self.ctx,
            self.pos
        );
        let s = &self.b[self.pos..self.pos + n];
        self.pos += n;
        s
    }
    fn u8(&mut self) -> u8 {
        self.take(1)[0]
    }
    fn u64(&mut self) -> u64 {
        get_u64(self.take(8), 0)
    }
    fn u32(&mut self) -> u32 {
        get_u32(self.take(4), 0)
    }
    fn uuid(&mut self) -> [u8; 16] {
        self.take(16).try_into().unwrap()
    }
    fn bytes(&mut self) -> Vec<u8> {
        let start = self.pos;
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.u8();
            v |= u64::from(b & 0x7F) << (7 * i);
            if b & 0x80 == 0 {
                break;
            }
        }
        let mut canon = Vec::new();
        put_varint(&mut canon, v);
        assert_eq!(
            &self.b[start..self.pos],
            &canon[..],
            "{}: non-canonical varint",
            self.ctx
        );
        self.take(usize::try_from(v).unwrap()).to_vec()
    }
}

fn decode_payload(p: &[u8], ctx: &str) -> Vec<Tag> {
    let mut c = Cur { b: p, pos: 0, ctx };
    let mut tags = Vec::new();
    while c.pos < p.len() {
        let t = match c.u8() {
            1 => LogNumber(c.u64()),
            2 => NextFile(c.u64()),
            3 => LastSeq(c.u64()),
            t @ (7 | 8) => {
                let level = c.u8();
                let number = c.u64();
                let pages = c.u32();
                let nonce = c.u64();
                let store_uuid = c.uuid();
                let origin_shard = c.u32();
                let smallest = c.bytes();
                let largest = c.bytes();
                let min_seq = c.u64();
                let max_seq = c.u64();
                let entries = c.u64();
                // Slice 049a: tag 8's five fields.
                let rd = (t == 8).then(|| TableRd {
                    bound_flags: c.u8(),
                    fragments: c.u32(),
                    min_seq: c.u64(),
                    max_seq: c.u64(),
                    covered: c.u64(),
                });
                Add(
                    level,
                    TableMeta {
                        number,
                        size: u64::from(pages) * PAGE,
                        smallest,
                        largest,
                        min_seq,
                        max_seq,
                        entries,
                        nonce,
                        store_uuid,
                        origin_shard,
                        rd,
                    },
                )
            }
            5 => {
                let level = c.u8();
                Remove(level, c.u64())
            }
            6 => {
                let store_uuid = c.uuid();
                let origin_shard = c.u32();
                assert_eq!(c.u32(), 0, "{ctx}: Identity reserved field");
                let writer_epoch = c.u64();
                Ident(Identity {
                    store_uuid,
                    origin_shard,
                    writer_epoch,
                })
            }
            other => panic!("{ctx}: unknown tag {other}"),
        };
        tags.push(t);
    }
    tags
}

/// A record the decoder found.
struct Parsed {
    start: usize,
    end: usize,
    index: u64,
    payload: Vec<u8>,
    tags: Vec<Tag>,
}

/// The number and nonce of a header.
fn header_ids(b: &[u8]) -> (u64, u64) {
    (get_u64(b, 0x10), get_u64(b, 0x18))
}

/// Strictly parses a whole manifest: the header must be byte-exact for its
/// number and nonce, every record must be valid with indexes 0, 1, 2, ...,
/// and the file must end on a record boundary.
fn parse_manifest(b: &[u8], ctx: &str) -> (u64, Vec<Parsed>) {
    assert!(b.len() >= HDR, "{ctx}: manifest shorter than its header");
    let (number, nonce) = header_ids(b);
    assert_eq!(
        &b[..HDR],
        &header_bytes(number, nonce)[..],
        "{ctx}: header is not byte-exact"
    );
    let mut pos = HDR;
    let mut out = Vec::new();
    while pos < b.len() {
        assert!(pos + FRAME <= b.len(), "{ctx}: truncated frame at {pos}");
        let len = get_u32(b, pos) as usize;
        assert_eq!(b[pos + 4], 1, "{ctx}: record type at {pos}");
        assert_eq!(
            &b[pos + 5..pos + 8],
            &[0, 0, 0],
            "{ctx}: zero bytes at {pos}"
        );
        let index = get_u64(b, pos + 8);
        assert_eq!(index, out.len() as u64, "{ctx}: index of record at {pos}");
        let hcheck = get_u64(b, pos + 0x10);
        assert_eq!(
            hcheck,
            xxh3(&b[pos..pos + 0x10], nonce),
            "{ctx}: hcheck of record at {pos}"
        );
        let end = pos + FRAME + len;
        assert!(end <= b.len(), "{ctx}: record at {pos} runs past the end");
        let p = &b[pos + FRAME..end];
        assert_eq!(
            get_u64(b, pos + 0x18),
            xxh3(p, hcheck),
            "{ctx}: pcheck of record at {pos}"
        );
        out.push(Parsed {
            start: pos,
            end,
            index,
            payload: p.to_vec(),
            tags: decode_payload(p, ctx),
        });
        pos = end;
    }
    (number, out)
}

// ---------------------------------------------------------------------------
// Model.
// ---------------------------------------------------------------------------

/// The naive model of a version: tables per level as sets keyed by number.
/// Empty levels are absent.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Model {
    levels: BTreeMap<u8, BTreeMap<u64, TableMeta>>,
    log_number: u64,
    next_file: u64,
    last_seq: Seq,
    /// Slice 039: the store's identity.
    identity: Identity,
}

impl Model {
    fn apply(&mut self, tags: &[Tag]) {
        for t in tags {
            match t {
                Ident(id) => self.identity = *id,
                LogNumber(v) => self.log_number = *v,
                NextFile(v) => self.next_file = *v,
                LastSeq(v) => self.last_seq = *v,
                Add(l, m) => {
                    let old = self
                        .levels
                        .entry(*l)
                        .or_default()
                        .insert(m.number, m.clone());
                    assert!(old.is_none(), "edit adds table {} to L{l} twice", m.number);
                }
                Remove(l, n) => {
                    let lv = self
                        .levels
                        .get_mut(l)
                        .unwrap_or_else(|| panic!("edit removes table {n} from empty L{l}"));
                    assert!(
                        lv.remove(n).is_some(),
                        "edit removes missing table {n} from L{l}"
                    );
                    if lv.is_empty() {
                        self.levels.remove(l);
                    }
                }
            }
        }
    }

    fn applied(&self, tags: &[Tag]) -> Model {
        let mut m = self.clone();
        m.apply(tags);
        m
    }

    /// Normalizes a recovered state. A table listed twice in one level is
    /// reported as an error.
    fn of(v: &VersionState) -> Result<Model, String> {
        let mut m = Model {
            levels: BTreeMap::new(),
            log_number: v.log_number,
            next_file: v.next_file,
            last_seq: v.last_seq,
            identity: v.identity,
        };
        for (l, tables) in v.levels.iter().enumerate() {
            if tables.is_empty() {
                continue;
            }
            let l = u8::try_from(l).map_err(|_| format!("level {l} does not fit a u8"))?;
            let lv = m.levels.entry(l).or_default();
            for t in tables {
                if lv.insert(t.number, t.clone()).is_some() {
                    return Err(format!("table {} listed twice in L{l}", t.number));
                }
            }
        }
        Ok(m)
    }

    /// The `VersionState` the writer is given: L0 newest (highest number)
    /// first, deeper levels sorted by smallest key.
    fn state(&self) -> VersionState {
        let depth = self
            .levels
            .keys()
            .next_back()
            .map_or(0, |&l| usize::from(l) + 1);
        let mut levels = vec![Vec::new(); depth];
        for (&l, tables) in &self.levels {
            let mut v: Vec<TableMeta> = tables.values().cloned().collect();
            if l == 0 {
                v.reverse();
            } else {
                v.sort_by(|a, b| a.smallest.cmp(&b.smallest));
            }
            levels[usize::from(l)] = v;
        }
        VersionState {
            levels,
            log_number: self.log_number,
            next_file: self.next_file,
            last_seq: self.last_seq,
            identity: self.identity,
        }
    }

    /// One full-snapshot edit, as the spec encoder writes it: `Identity`
    /// first (slice 039), then the pinned order.
    fn snapshot_tags(&self) -> Vec<Tag> {
        let mut t = vec![
            Ident(self.identity),
            LogNumber(self.log_number),
            NextFile(self.next_file),
            LastSeq(self.last_seq),
        ];
        for (&l, tables) in &self.levels {
            for m in tables.values() {
                t.push(Add(l, m.clone()));
            }
        }
        t
    }

    fn tables(&self) -> Vec<(u8, u64)> {
        self.levels
            .iter()
            .flat_map(|(&l, ts)| ts.keys().map(move |&n| (l, n)))
            .collect()
    }

    /// A short description for failure messages (keys can be 1 KiB).
    fn summary(&self) -> String {
        format!(
            "identity {:02x?} log_number {} next_file {} last_seq {} tables {:?}",
            self.identity.store_uuid,
            self.log_number,
            self.next_file,
            self.last_seq,
            self.tables()
        )
    }
}

fn edit_of(tags: &[Tag]) -> VersionEdit {
    let mut e = VersionEdit::new();
    for t in tags {
        match t {
            LogNumber(v) => e.log_number(*v),
            NextFile(v) => e.next_file(*v),
            LastSeq(v) => e.last_seq(*v),
            Add(l, m) => e.add_table(*l, m.clone()),
            Remove(l, n) => e.remove_table(*l, *n),
            Ident(_) => panic!("fixture: the writer writes the Identity itself"),
        };
    }
    e
}

/// The recovered state equals `want`.
fn check_state(got: &VersionState, want: &Model, ctx: &str) {
    check_one_of(got, std::slice::from_ref(want), ctx);
}

/// The recovered state equals one of `cands`.
fn check_one_of(got: &VersionState, cands: &[Model], ctx: &str) {
    let g = Model::of(got).unwrap_or_else(|e| panic!("{ctx}: recovered state is malformed: {e}"));
    if cands.contains(&g) {
        return;
    }
    let want: Vec<String> = cands.iter().map(Model::summary).collect();
    let field_diff = if cands.len() == 1 && g.tables() == cands[0].tables() {
        " (same table set: a table's fields differ)"
    } else {
        ""
    };
    panic!(
        "{ctx}: recovered state is not an allowed one{field_diff}\n  got:  {}\n  want one of:\n    {}",
        g.summary(),
        want.join("\n    ")
    );
}

// ---------------------------------------------------------------------------
// File-system helpers.
// ---------------------------------------------------------------------------

fn dir() -> &'static Path {
    Path::new("/db")
}

fn current_path() -> PathBuf {
    dir().join("CURRENT")
}

fn current_tmp_path() -> PathBuf {
    dir().join("CURRENT.tmp")
}

fn spec_manifest_path(n: u64) -> PathBuf {
    dir().join(format!("MANIFEST-{n:016x}"))
}

/// A file system whose store directory exists durably.
fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    // Durable under the corrected model too, where a new directory is a
    // pending entry in its parent.
    fs.sync_dir(Path::new("/")).unwrap();
    fs
}

fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A file system holding exactly `files` in the store directory, all durable.
fn build(files: &[(PathBuf, Vec<u8>)]) -> SimFs {
    let fs = new_fs();
    for (path, bytes) in files {
        let mut f = fs.create(path).unwrap();
        if !bytes.is_empty() {
            f.append(bytes).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(dir()).unwrap();
    fs
}

/// A store whose `CURRENT` names manifest `number` holding `bytes`.
fn build_store(number: u64, bytes: &[u8]) -> SimFs {
    build(&[
        (spec_manifest_path(number), bytes.to_vec()),
        (current_path(), current_bytes(number)),
    ])
}

/// Every file in the store directory with its contents.
fn dir_image(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    fs.list(dir())
        .unwrap()
        .into_iter()
        .map(|name| {
            let data = fs.read_all(&dir().join(&name)).unwrap();
            (name, data)
        })
        .collect()
}

fn recover_fs(fs: &SimFs) -> gluon_storage::Result<VersionState> {
    recover(&dynfs(fs), dir())
}

fn recover_ok(fs: &SimFs, ctx: &str) -> VersionState {
    recover_fs(fs).unwrap_or_else(|e| panic!("{ctx}: recover failed: {e}"))
}

fn describe(r: &gluon_storage::Result<VersionState>) -> String {
    match r {
        Ok(v) => match Model::of(v) {
            Ok(m) => format!("Ok({})", m.summary()),
            Err(e) => format!("Ok(malformed: {e})"),
        },
        Err(e) => format!("Err({e})"),
    }
}

fn is_corruption(r: &gluon_storage::Result<VersionState>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// Recovery fails with `Corruption` and leaves every file as it was.
/// Slice FMT-A: `fs` is refused as another build's, naming its manifest, and
/// recovery changes nothing.
fn expect_unsupported_untouched(fs: &SimFs, ctx: &str) {
    let before = dir_image(fs);
    match recover_fs(fs) {
        Err(Error::UnsupportedVersion { path, .. }) => assert!(
            path.ends_with("MANIFEST-0000000000000009"),
            "{ctx}: names {}",
            path.display()
        ),
        r => panic!("{ctx}: expected UnsupportedVersion, got {r:?}"),
    }
    assert!(
        dir_image(fs) == before,
        "{ctx}: recovery changed the directory"
    );
}

fn expect_corruption_untouched(fs: &SimFs, ctx: &str) {
    let before = dir_image(fs);
    let r = recover_fs(fs);
    assert!(
        is_corruption(&r),
        "{ctx}: expected Error::Corruption, got {}",
        describe(&r)
    );
    assert!(
        dir_image(fs) == before,
        "{ctx}: a failed recovery changed the store directory"
    );
}

/// Recovery returns `Ok(want)` or `Corruption`, nothing else.
fn expect_state_or_corruption(fs: &SimFs, want: &Model, ctx: &str) {
    let r = recover_fs(fs);
    match &r {
        Err(Error::Corruption(_)) => {}
        Ok(v) => check_state(v, want, ctx),
        Err(_) => panic!(
            "{ctx}: expected Ok({}) or Corruption, got {}",
            want.summary(),
            describe(&r)
        ),
    }
}

fn try_create(fs: &SimFs, number: u64, snap: &Model) -> gluon_storage::Result<ManifestWriter> {
    ManifestWriter::create(&dynfs(fs), dir(), number, &snap.state())
}

fn create(fs: &SimFs, number: u64, snap: &Model) -> ManifestWriter {
    try_create(fs, number, snap).unwrap_or_else(|e| panic!("create manifest {number}: {e}"))
}

fn append(w: &mut ManifestWriter, tags: &[Tag]) {
    w.append(&edit_of(tags))
        .unwrap_or_else(|e| panic!("append {tags:?}: {e}"));
}

/// How a test crashes a file system.
#[derive(Debug, Clone, Copy)]
enum Mode {
    Power,
    Process,
    /// A process crash, then a power loss on the restarted image before it
    /// writes anything: what the process crash left unsynced may still go.
    ProcessThenPower,
}

fn crash_with(fs: &SimFs, mode: Mode, rng: &mut SimRng) -> SimFs {
    match mode {
        Mode::Power => fs.crash(CrashKind::PowerLoss, rng),
        Mode::Process => fs.crash(CrashKind::Process, rng),
        Mode::ProcessThenPower => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

/// Every crash mode, with `IMAGES` images for the random ones. Each entry is
/// `(mode, image seed)`.
fn crash_modes(base: u64) -> Vec<(Mode, u64)> {
    let mut v = vec![(Mode::Process, base)];
    for i in 0..IMAGES {
        v.push((Mode::Power, base.wrapping_add(i)));
    }
    for i in 0..IMAGES / 2 {
        v.push((Mode::ProcessThenPower, base.wrapping_add(1000 + i)));
    }
    v
}

// ---------------------------------------------------------------------------
// Seeds and random workloads.
// ---------------------------------------------------------------------------

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(200);
    (0..n).collect()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!("{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {msg}");
        }
    }
}

fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_u64(rng: &mut SimRng) -> u64 {
    match rng.below(4) {
        0 => 0,
        1 => u64::MAX,
        2 => rng.below(1 << 20),
        _ => rng.next_u64(),
    }
}

/// A sequence range inside `1..=last_seq` (`last_seq >= 1`).
fn rand_seq_range(rng: &mut SimRng, last_seq: Seq) -> (Seq, Seq) {
    let last = last_seq.max(1);
    let min = 1 + rng.below(last);
    let max = min + rng.below(last - min + 1);
    (min, max)
}

/// Keys for an L0 table: empty, all-`FF`, maximum length, shared prefixes.
fn edge_keys(rng: &mut SimRng) -> (Vec<u8>, Vec<u8>) {
    match rng.below(5) {
        0 => (Vec::new(), Vec::new()),
        1 => (Vec::new(), vec![0xFF; 1 + rng.below(16) as usize]),
        2 => {
            let k = vec![0xFF; 1 + rng.below(600) as usize];
            (k.clone(), k)
        }
        3 => (b"shared/prefix/a".to_vec(), b"shared/prefix/b".to_vec()),
        _ => {
            if rng.chance(1, 10) {
                (vec![0xFF; MAX_KEY_LEN - 1], vec![0xFF; MAX_KEY_LEN])
            } else {
                (vec![0x00], vec![0xFF; 64])
            }
        }
    }
}

/// A table at `level`. Tables below L0 use keys prefixed by their big-endian
/// number, so a level never overlaps; L0 tables sometimes get edge keys.
fn rand_meta(rng: &mut SimRng, number: u64, level: u8, last_seq: Seq) -> TableMeta {
    let (smallest, largest) = if level == 0 && rng.chance(1, 3) {
        edge_keys(rng)
    } else {
        let mut s = number.to_be_bytes().to_vec();
        let extra = if rng.chance(1, 8) {
            rng.below(4000)
        } else {
            rng.below(24)
        };
        s.extend(rand_bytes(rng, extra));
        let mut l = s.clone();
        l.extend(std::iter::repeat_n(0xFF, rng.below(4) as usize));
        (s, l)
    };
    let (min_seq, max_seq) = rand_seq_range(rng, last_seq);
    // Slice 039: whole pages, a random nonce, usually this store's uuid
    // (sometimes another store's: an inherited table).
    let pages = match rng.below(4) {
        0 => 0,
        1 => u32::MAX,
        2 => rng.below(1 << 20) as u32,
        _ => rng.next_u64() as u32,
    };
    let (store_uuid, origin_shard) = if rng.chance(1, 8) {
        (
            rand_bytes(rng, 16).try_into().unwrap(),
            rng.next_u64() as u32,
        )
    } else {
        (IDENT.store_uuid, IDENT.origin_shard)
    };
    TableMeta {
        number,
        size: u64::from(pages) * PAGE,
        smallest,
        largest,
        min_seq,
        max_seq,
        entries: rand_u64(rng),
        nonce: rand_u64(rng),
        store_uuid,
        origin_shard,
        rd: None,
    }
}

/// File numbers handed out by the test, never reused.
fn alloc(counter: &mut u64) -> u64 {
    let n = *counter;
    *counter += 1;
    n
}

/// A random version. Every table number is below `next_file`, and every
/// table's sequence range is within `1..=last_seq`.
fn rand_model(rng: &mut SimRng, counter: &mut u64) -> Model {
    // Slice 039: a random identity, sometimes all zero or all `FF`.
    let identity = match rng.below(4) {
        0 => Identity::default(),
        1 => Identity {
            store_uuid: [0xFF; 16],
            origin_shard: u32::MAX,
            writer_epoch: u64::MAX,
        },
        _ => Identity {
            store_uuid: rand_bytes(rng, 16).try_into().unwrap(),
            origin_shard: 0,
            writer_epoch: 0,
        },
    };
    let mut m = Model {
        last_seq: 1 + rng.below(MAX_SEQ),
        identity,
        ..Model::default()
    };
    for _ in 0..rng.below(13) {
        let level = rng.below(7) as u8;
        let n = alloc(counter);
        let t = rand_meta(rng, n, level, m.last_seq);
        m.apply(&[Add(level, t)]);
    }
    m.log_number = rng.below(*counter + 1);
    m.next_file = *counter;
    m
}

/// A random edit valid against `cur`: removals and moves name tables of
/// `cur`, each at most once; additions use new numbers.
fn rand_edit(rng: &mut SimRng, cur: &Model, counter: &mut u64) -> Vec<Tag> {
    let existing = cur.tables();
    let mut touched = BTreeSet::new();
    let mut last_seq = cur.last_seq;
    // Slice 039: `NextFile` never falls (a falling one is `Corruption`).
    let mut next_file = cur.next_file;
    let mut tags = Vec::new();
    for _ in 0..1 + rng.below(5) {
        match rng.below(6) {
            0 => tags.push(LogNumber(rng.below(*counter + 1))),
            1 => {
                next_file = next_file.max(*counter + rng.below(3));
                tags.push(NextFile(next_file));
            }
            2 => {
                last_seq = (last_seq + rng.below(1000)).min(MAX_SEQ);
                tags.push(LastSeq(last_seq));
            }
            3 => {
                let n = alloc(counter);
                let level = rng.below(7) as u8;
                tags.push(Add(level, rand_meta(rng, n, level, last_seq)));
            }
            k => {
                let free: Vec<(u8, u64)> = existing
                    .iter()
                    .copied()
                    .filter(|(_, n)| !touched.contains(n))
                    .collect();
                if free.is_empty() {
                    continue;
                }
                let (l, n) = free[rng.below(free.len() as u64) as usize];
                touched.insert(n);
                tags.push(Remove(l, n));
                if k == 5 && (1..=5).contains(&l) {
                    // A trivial move to the next level.
                    tags.push(Add(l + 1, cur.levels[&l][&n].clone()));
                }
            }
        }
    }
    if tags.is_empty() {
        tags.push(LastSeq(last_seq));
    }
    tags
}

// ---------------------------------------------------------------------------
// Fixed data.
// ---------------------------------------------------------------------------

const GOLDEN_NUMBER: u64 = 0x1f;
/// The nonce of the golden manifest; `writer_golden_bytes` hands it to the
/// writer through [`FixedNonceFs`].
const GOLDEN_NONCE: u64 = 0x0123_4567_89ab_cdef;

fn golden_snapshot() -> Model {
    Model::default().applied(&[
        Ident(IDENT),
        LogNumber(3),
        NextFile(0x20),
        LastSeq(100),
        Add(0, meta(5, 1000, b"apple", b"pear", 1, 50, 40)),
        Add(1, meta(6, 2048, b"", &[0xFF; 8], 51, 100, 60)),
    ])
}

fn golden_edits() -> Vec<Vec<Tag>> {
    vec![
        vec![LogNumber(9), NextFile(0x24), LastSeq(MAX_SEQ)],
        vec![
            Add(0, meta(0x21, 4096, b"a", b"zz", 101, 999, 50)),
            Add(
                6,
                meta(0x22, u32::MAX, b"", &[0xFF; 16], 1, MAX_SEQ, u64::MAX),
            ),
        ],
        vec![
            Remove(0, 5),
            Remove(1, 6),
            Add(2, meta(6, 2048, b"", &[0xFF; 8], 51, 100, 60)),
        ],
    ]
}

fn golden_final() -> Model {
    let mut m = golden_snapshot();
    for e in golden_edits() {
        m.apply(&e);
    }
    m
}

/// Fingerprints (XXH3-64, seed 0) of the spec encoding of the fixed data,
/// with nonce [`GOLDEN_NONCE`] (frame v1, decision 7).
const GOLDEN_HEADER_XXH3: u64 = 0xfbb6_4f40_4016_0f14;
const GOLDEN_CURRENT_XXH3: u64 = 0x6b5e_07e7_3886_9f21;
const GOLDEN_PAYLOADS_XXH3: u64 = 0x85e6_1d31_30ea_a796;
const GOLDEN_FILE_XXH3: u64 = 0x17fc_b815_070c_3bd4;

/// The golden manifest as the spec encoder writes it: one snapshot edit in
/// the pinned tag order (decision 3), then the golden edits.
fn golden_manifest() -> Built {
    golden_manifest_with_nonce(GOLDEN_NONCE)
}

fn golden_manifest_with_nonce(nonce: u64) -> Built {
    let mut edits = vec![golden_snapshot().snapshot_tags()];
    edits.extend(golden_edits());
    manifest_bytes_with_nonce(GOLDEN_NUMBER, nonce, &edits)
}

/// A hand-built manifest for the damage tests: a snapshot and four edits of
/// varied size (one spans several 512-byte sectors), with the model state
/// after each record (`states[k]` = after `k` records).
fn damage_fixture() -> (Built, Vec<Model>) {
    let snap = golden_snapshot();
    let mut edits = vec![snap.snapshot_tags()];
    edits.push(vec![LogNumber(10)]);
    edits.push(vec![Add(
        3,
        meta(0x23, 77, &[0x42; 700], &[0x43; 700], 7, 90, 12),
    )]);
    edits.push(vec![Remove(0, 5), LastSeq(5000)]);
    edits.push(vec![
        NextFile(0x30),
        Add(0, meta(0x24, 1, b"", &[0xFF; 3], 4000, 5000, 2)),
    ]);
    let mut states = vec![Model::default()];
    for e in &edits {
        let next = states.last().unwrap().applied(e);
        states.push(next);
    }
    (manifest_bytes(9, &edits), states)
}

// ---------------------------------------------------------------------------
// Criterion 1: format.
// ---------------------------------------------------------------------------

#[test]
fn manifest_path_is_manifest_dash_16_lower_hex() {
    assert_eq!(
        manifest_path(dir(), 0xab),
        PathBuf::from("/db/MANIFEST-00000000000000ab")
    );
    assert_eq!(
        manifest_path(dir(), 0),
        PathBuf::from("/db/MANIFEST-0000000000000000")
    );
    assert_eq!(
        manifest_path(dir(), u64::MAX),
        PathBuf::from("/db/MANIFEST-ffffffffffffffff")
    );
}

/// Pins the spec encoder itself, so the writer and reader tests can lean on
/// it. Passes before the implementation exists.
#[test]
fn spec_encoder_golden() {
    let h = header_bytes(GOLDEN_NUMBER, GOLDEN_NONCE);
    assert_eq!(h.len(), HDR);
    assert_eq!(&h[..8], b"GLUONMAN");
    assert_eq!(&h[8..16], &[1, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(get_u64(&h, 0x10), GOLDEN_NUMBER);
    assert_eq!(&h[0x18..0x20], &GOLDEN_NONCE.to_le_bytes());
    assert!(h[0x20..0x38].iter().all(|&b| b == 0));
    assert_eq!(get_u64(&h, 0x38), xxh3(&h[..0x38], SEED_FILE));

    let c = current_bytes(GOLDEN_NUMBER);
    assert_eq!(&c[..26], b"MANIFEST-000000000000001f\n");
    assert_eq!(c.len(), 26 + 17);
    assert_eq!(c[42], b'\n');

    let p = payload(&[LogNumber(9), NextFile(0x24), LastSeq(1000)]);
    let mut want = vec![1, 9, 0, 0, 0, 0, 0, 0, 0, 2, 0x24, 0, 0, 0, 0, 0, 0, 0, 3];
    want.extend_from_slice(&1000u64.to_le_bytes());
    assert_eq!(p, want);
    // Slice 039: tag 7 `AddTable2` (level, number, u32 pages, nonce, uuid,
    // shard, keys, seqs, entries) and tag 6 `Identity` (uuid, shard, u32 0,
    // epoch).
    let p = payload(&[Remove(6, 0x0102), Add(2, meta(7, 8, b"k", b"", 9, 10, 11))]);
    let want: Vec<u8> = [
        &[5u8, 6, 2, 1, 0, 0, 0, 0, 0, 0][..],
        &[7, 2, 7, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0],
        &nonce_of(7).to_le_bytes(),
        b"manifest-crash-1",
        &[0, 0, 0, 0],
        &[1, b'k', 0],
        &[9, 0, 0, 0, 0, 0, 0, 0, 10, 0, 0, 0, 0, 0, 0, 0],
        &[11, 0, 0, 0, 0, 0, 0, 0],
    ]
    .concat();
    assert_eq!(p, want);
    let p = payload(&[Ident(Identity {
        store_uuid: *b"0123456789abcdef",
        origin_shard: 0x0403_0201,
        writer_epoch: 0x0c0b_0a09_0807_0605,
    })]);
    let want: Vec<u8> = [
        &[6u8][..],
        b"0123456789abcdef",
        &[1, 2, 3, 4, 0, 0, 0, 0],
        &[5, 6, 7, 8, 9, 10, 11, 12],
    ]
    .concat();
    assert_eq!(p, want);

    let r = record(0x0102, b"xyz", 77);
    assert_eq!(r.len(), FRAME + 3);
    let head = [3, 0, 0, 0, 1, 0, 0, 0, 2, 1, 0, 0, 0, 0, 0, 0];
    assert_eq!(&r[..16], &head);
    let hcheck = xxh3(&head, 77);
    assert_eq!(get_u64(&r, 0x10), hcheck);
    assert_eq!(get_u64(&r, 0x18), xxh3(b"xyz", hcheck));
    assert_eq!(&r[32..], b"xyz");
    // The golden file's records are indexed from 0 (the snapshot).
    let g = golden_manifest();
    for (i, &(start, _)) in g.recs.iter().enumerate() {
        assert_eq!(get_u64(&g.bytes, start + 8), i as u64);
    }

    let payloads: Vec<u8> = golden_edits().iter().flat_map(|e| payload(e)).collect();
    let fingerprints = [
        xxh3(&h, 0),
        xxh3(&c, 0),
        xxh3(&payloads, 0),
        xxh3(&golden_manifest().bytes, 0),
    ];
    assert_eq!(
        fingerprints,
        [
            GOLDEN_HEADER_XXH3,
            GOLDEN_CURRENT_XXH3,
            GOLDEN_PAYLOADS_XXH3,
            GOLDEN_FILE_XXH3
        ],
        "spec encoder fingerprints (header, CURRENT, payloads, file) changed: {fingerprints:#018x?}"
    );
}

/// An `Fs` that delegates to a `SimFs` but returns a fixed nonce, so the
/// writer's bytes can be pinned.
#[derive(Debug)]
struct FixedNonceFs {
    inner: SimFs,
    nonce: u64,
}

impl Fs for FixedNonceFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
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
    fn nonce(&self) -> u64 {
        self.nonce
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// Writes the golden manifest through `fs`: the golden snapshot, then the
/// golden edits.
fn write_golden(fs: &Arc<dyn Fs>) {
    let mut w = ManifestWriter::create(fs, dir(), GOLDEN_NUMBER, &golden_snapshot().state())
        .unwrap_or_else(|e| panic!("create golden manifest: {e}"));
    assert_eq!(w.number(), GOLDEN_NUMBER);
    for e in golden_edits() {
        append(&mut w, &e);
    }
}

/// The writer's bytes with the nonce fixed through `Fs::nonce`: byte-exact
/// against the spec encoder, and pinned by fingerprint.
#[test]
fn writer_golden_bytes() {
    let fs = new_fs();
    write_golden(
        &(Arc::new(FixedNonceFs {
            inner: fs.clone(),
            nonce: GOLDEN_NONCE,
        }) as Arc<dyn Fs>),
    );

    let cur = fs.read_all(&current_path()).unwrap();
    assert_eq!(cur, current_bytes(GOLDEN_NUMBER), "CURRENT bytes");
    assert_eq!(xxh3(&cur, 0), GOLDEN_CURRENT_XXH3);
    assert!(
        !fs.exists(&current_tmp_path()),
        "CURRENT.tmp left after install"
    );

    let file = fs.read_all(&spec_manifest_path(GOLDEN_NUMBER)).unwrap();
    assert_eq!(
        header_ids(&file),
        (GOLDEN_NUMBER, GOLDEN_NONCE),
        "header number and nonce (the nonce must come from Fs::nonce)"
    );
    assert_eq!(
        &file[..HDR],
        &header_bytes(GOLDEN_NUMBER, GOLDEN_NONCE)[..],
        "header bytes"
    );
    assert_eq!(xxh3(&file[..HDR], 0), GOLDEN_HEADER_XXH3);

    let (number, recs) = parse_manifest(&file, "writer output");
    assert_eq!(number, GOLDEN_NUMBER);
    let edits = golden_edits();
    assert_eq!(
        recs.len(),
        1 + edits.len(),
        "expected one snapshot record and {} edits",
        edits.len()
    );
    let mut snap = Model::default();
    snap.apply(&recs[0].tags);
    assert_eq!(snap, golden_snapshot(), "snapshot record");
    assert_eq!(
        recs[0].tags,
        golden_snapshot().snapshot_tags(),
        "snapshot tag order"
    );

    let mut payloads = Vec::new();
    for (r, e) in recs[1..].iter().zip(&edits) {
        let want = record(r.index, &payload(e), GOLDEN_NONCE);
        assert_eq!(&file[r.start..r.end], &want[..], "edit {e:?}");
        payloads.extend_from_slice(&r.payload);
    }
    assert_eq!(xxh3(&payloads, 0), GOLDEN_PAYLOADS_XXH3);

    assert!(
        file == golden_manifest().bytes,
        "writer output differs from the spec encoding of the golden data"
    );
    assert_eq!(xxh3(&file, 0), GOLDEN_FILE_XXH3, "writer file fingerprint");
    check_state(
        &recover_ok(&fs, "writer golden"),
        &golden_final(),
        "writer golden",
    );
}

/// Under a plain `SimFs` the nonce comes from its deterministic sequence:
/// the writer's bytes are the spec encoding under the nonce in the header,
/// and identical on two fresh file systems.
#[test]
fn writer_bytes_under_simfs_nonce_are_deterministic() {
    let run = || {
        let fs = new_fs();
        write_golden(&dynfs(&fs));
        fs.read_all(&spec_manifest_path(GOLDEN_NUMBER)).unwrap()
    };
    let a = run();
    let (number, nonce) = header_ids(&a);
    assert_eq!(number, GOLDEN_NUMBER);
    assert!(
        a == golden_manifest_with_nonce(nonce).bytes,
        "writer output differs from the spec encoding under its own nonce {nonce:#018x}"
    );
    let b = run();
    assert!(
        a == b,
        "two fresh SimFs runs wrote different manifests (nonces {nonce:#018x} and {:#018x})",
        header_ids(&b).1
    );
}

#[test]
fn reader_reads_golden_manifest() {
    let m = golden_manifest();
    let fs = build_store(GOLDEN_NUMBER, &m.bytes);
    check_state(&recover_ok(&fs, "golden"), &golden_final(), "golden");
}

#[test]
fn writer_names_hex_numbers_in_lowercase() {
    let fs = new_fs();
    let mut snap = golden_snapshot();
    snap.next_file = 0xac;
    create(&fs, 0xab, &snap);
    assert!(fs.exists(&spec_manifest_path(0xab)));
    assert_eq!(fs.read_all(&current_path()).unwrap(), current_bytes(0xab));
    check_state(&recover_ok(&fs, "0xab"), &snap, "0xab");
}

// ---------------------------------------------------------------------------
// Criterion 2: round trip.
// ---------------------------------------------------------------------------

#[test]
fn empty_snapshot_round_trips() {
    let fs = new_fs();
    create(&fs, 1, &Model::default());
    let (_, recs) = parse_manifest(
        &fs.read_all(&spec_manifest_path(1)).unwrap(),
        "empty snapshot",
    );
    let mut m = Model::default();
    for r in &recs {
        m.apply(&r.tags);
    }
    assert_eq!(m, Model::default());
    check_state(&recover_ok(&fs, "empty"), &Model::default(), "empty");
}

#[test]
fn appended_edits_recover_in_order() {
    let fs = new_fs();
    let snap = golden_snapshot();
    let mut w = create(&fs, 0x40, &snap);
    let edits = vec![
        vec![LogNumber(10)],
        vec![LogNumber(11), LastSeq(200)],
        vec![Add(4, meta(0x41, 10, b"m", b"n", 1, 2, 3))],
        vec![Remove(4, 0x41)],
        vec![Add(4, meta(0x42, 10, b"m", b"n", 1, 2, 3))],
        // A move: removed from L4 and added to L5 in one edit.
        vec![Remove(4, 0x42), Add(5, meta(0x42, 10, b"m", b"n", 1, 2, 3))],
        vec![NextFile(0x50), LastSeq(150), LastSeq(300)],
    ];
    let mut model = snap;
    for e in &edits {
        append(&mut w, e);
        model.apply(e);
        check_state(&recover_ok(&fs, "live"), &model, "after each append");
    }
    for (mode, seed) in crash_modes(4) {
        let img = crash_with(&fs, mode, &mut SimRng::new(seed));
        let ctx = format!("{mode:?} image seed {seed}");
        check_state(&recover_ok(&img, &ctx), &model, &ctx);
    }
}

/// Extreme field values and key sizes, in the snapshot and in an edit.
#[test]
fn edge_tables_round_trip() {
    let big = vec![0xFF; MAX_KEY_LEN];
    let snap = Model::default().applied(&[
        Ident(Identity {
            store_uuid: [0xFF; 16],
            origin_shard: u32::MAX,
            writer_epoch: u64::MAX,
        }),
        LogNumber(u64::MAX - 1),
        NextFile(u64::MAX),
        LastSeq(MAX_SEQ),
        Add(0, meta(1, 0, b"", &big, 1, MAX_SEQ, 0)),
        Add(
            0,
            meta(
                u64::MAX - 1,
                u32::MAX,
                &big,
                &big,
                MAX_SEQ,
                MAX_SEQ,
                u64::MAX,
            ),
        ),
        Add(6, meta(2, 1, &[0x00], &[0x00, 0x00], 1, 1, 1)),
    ]);
    let fs = new_fs();
    let mut w = create(&fs, 3, &snap);
    let edit = vec![
        Add(6, meta(4, 0, b"", b"", 1, 1, 0)),
        Add(0, meta(5, 9, &big[..MAX_KEY_LEN - 1], &big, 2, 3, 4)),
        Remove(0, u64::MAX - 1),
    ];
    append(&mut w, &edit);
    let model = snap.applied(&edit);
    check_state(&recover_ok(&fs, "edge"), &model, "edge");
    let mut rng = SimRng::new(5);
    let img = fs.crash(CrashKind::PowerLoss, &mut rng);
    check_state(
        &recover_ok(&img, "edge after power loss"),
        &model,
        "edge after power loss",
    );
}

/// A snapshot of many tables survives a new manifest.
#[test]
fn large_snapshot_round_trips() {
    let mut rng = SimRng::new(6);
    let mut counter = 1;
    let mut snap = Model {
        last_seq: MAX_SEQ,
        ..Model::default()
    };
    for i in 0..2000u64 {
        let level = (i % 7) as u8;
        let n = alloc(&mut counter);
        let t = rand_meta(&mut rng, n, level, MAX_SEQ);
        snap.apply(&[Add(level, t)]);
    }
    let number = alloc(&mut counter);
    snap.next_file = counter;
    let fs = new_fs();
    create(&fs, number, &snap);
    check_state(&recover_ok(&fs, "large"), &snap, "large");
}

/// Writer differential: random edits, written and synced, recover to the
/// model; the writer's file also decodes to the model under the spec
/// decoder.
#[test]
fn random_edits_match_model() {
    for_each_seed("random_edits_match_model", |seed| {
        let mut rng = SimRng::new(seed);
        let mut counter = 1;
        let snap = rand_model(&mut rng, &mut counter);
        let number = alloc(&mut counter);
        let mut snap = snap;
        snap.next_file = counter;
        let fs = new_fs();
        let mut w = create(&fs, number, &snap);
        let mut model = snap;
        for _ in 0..1 + rng.below(12) {
            let e = rand_edit(&mut rng, &model, &mut counter);
            append(&mut w, &e);
            model.apply(&e);
        }
        check_state(&recover_ok(&fs, "live"), &model, "live");

        let (n, recs) =
            parse_manifest(&fs.read_all(&spec_manifest_path(number)).unwrap(), "writer");
        assert_eq!(n, number);
        let mut decoded = Model::default();
        for r in &recs {
            decoded.apply(&r.tags);
        }
        assert!(
            decoded == model,
            "spec decoding of the writer's file differs from the model"
        );

        for (mode, s) in crash_modes(seed) {
            let mut r = SimRng::new(s);
            let img = crash_with(&fs, mode, &mut r);
            let ctx = format!("{mode:?} image seed {s}");
            check_state(&recover_ok(&img, &ctx), &model, &ctx);
        }
    });
}

/// Reader differential: random manifests from the spec encoder, with random
/// nonces, recover to the model.
#[test]
fn reader_matches_model_on_spec_built_manifests() {
    for_each_seed("reader_matches_model_on_spec_built_manifests", |seed| {
        let mut rng = SimRng::new(seed);
        let mut counter = 1;
        let snap = rand_model(&mut rng, &mut counter);
        let mut model = snap.clone();
        let mut edits = vec![snap.snapshot_tags()];
        for _ in 0..rng.below(12) {
            let e = rand_edit(&mut rng, &model, &mut counter);
            model.apply(&e);
            edits.push(e);
        }
        let number = alloc(&mut counter);
        // Any nonce is valid, including 0 and u64::MAX.
        let nonce = rand_u64(&mut rng);
        let m = manifest_bytes_with_nonce(number, nonce, &edits);
        let fs = build_store(number, &m.bytes);
        check_state(&recover_ok(&fs, "spec-built"), &model, "spec-built");
    });
}

// ---------------------------------------------------------------------------
// Criterion 3: torn tail.
// ---------------------------------------------------------------------------

/// A power cut at every fs operation of one append, over many seeds and
/// crash images: recovery has every acknowledged edit, and all or none of
/// the interrupted one.
#[test]
fn power_cut_at_every_op_of_an_append() {
    for_each_seed("power_cut_at_every_op_of_an_append", |seed| {
        let mut rng = SimRng::new(seed);
        let mut counter = 1;
        let mut snap = rand_model(&mut rng, &mut counter);
        let number = alloc(&mut counter);
        snap.next_file = counter;
        let mut before = snap.clone();
        let mut edits = Vec::new();
        for _ in 0..rng.below(4) {
            let e = rand_edit(&mut rng, &before, &mut counter);
            before.apply(&e);
            edits.push(e);
        }
        // The interrupted edit spans several 512-byte sectors.
        let mut last = rand_edit(&mut rng, &before, &mut counter);
        let n = alloc(&mut counter);
        let mut big = rand_meta(&mut rng, n, 1, before.last_seq);
        big.smallest = n.to_be_bytes().to_vec();
        let extra = 600 + rng.below(4000);
        big.smallest.extend(rand_bytes(&mut rng, extra));
        big.largest = big.smallest.clone();
        big.largest.push(0xFF);
        last.push(Add(1, big));
        let after = before.applied(&last);

        let setup = || {
            let fs = new_fs();
            let mut w = create(&fs, number, &snap);
            for e in &edits {
                append(&mut w, e);
            }
            (fs, w)
        };
        let total = {
            let (fs, mut w) = setup();
            let start = fs.mutating_ops();
            append(&mut w, &last);
            fs.mutating_ops() - start
        };
        assert!(total > 0, "append did no fs operations");

        for cut in 0..=total {
            for (mode, s) in crash_modes(seed.wrapping_mul(1 << 20).wrapping_add(cut * 100)) {
                let (fs, mut w) = setup();
                fs.cut_power_after(cut);
                let acked = w.append(&edit_of(&last)).is_ok();
                let ctx = format!("append cut after {cut} of {total} ops, {mode:?} image seed {s}");
                assert_eq!(acked, cut >= total, "{ctx}: append result");
                let mut r = SimRng::new(s);
                let img = crash_with(&fs, mode, &mut r);
                let got = recover_ok(&img, &ctx);
                if acked {
                    check_state(&got, &after, &ctx);
                } else {
                    check_one_of(&got, &[before.clone(), after.clone()], &ctx);
                }
            }
        }
    });
}

/// Truncating a manifest anywhere: a truncation inside the final record (or
/// any record after the first, which leaves the same bytes as a torn final
/// record of a shorter manifest) recovers the records before it, and a
/// truncation on a record boundary recovers exactly those records.
#[test]
fn truncated_at_every_offset() {
    let (m, states) = damage_fixture();
    let ends: Vec<usize> = m.recs.iter().map(|r| r.1).collect();
    for len in 0..m.bytes.len() {
        let fs = build_store(9, &m.bytes[..len]);
        let ctx = format!("manifest truncated to {len} of {} bytes", m.bytes.len());
        // Records wholly inside the truncated file.
        let complete = ends.iter().filter(|&&e| e <= len).count();
        if len < HDR {
            expect_corruption_untouched(&fs, &ctx);
        } else if complete == 0 {
            // Header only, or a torn snapshot record: never written that way
            // by `create`, so rejecting it is allowed.
            expect_state_or_corruption(&fs, &states[0], &ctx);
        } else {
            check_state(&recover_ok(&fs, &ctx), &states[complete], &ctx);
        }
    }
}

/// Damage inside the final record loses only that edit (or is reported as
/// corruption), and never yields any other state.
#[test]
fn final_record_flip_drops_only_that_edit() {
    let (m, states) = damage_fixture();
    let n = m.recs.len();
    let (start, end) = m.recs[n - 1];
    for at in start..end {
        for mask in MASKS {
            let mut b = m.bytes.clone();
            b[at] ^= mask;
            let fs = build_store(9, &b);
            let ctx = format!("final record byte {at} ^ {mask:#04x}");
            expect_state_or_corruption(&fs, &states[n - 1], &ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// Criterion 4: install protocol.
// ---------------------------------------------------------------------------

/// An install: an optional old store (snapshot and edits in manifest 1),
/// then a new manifest `number` holding `new`.
struct Install {
    old: Option<(Model, Vec<Vec<Tag>>)>,
    number: u64,
    new: Model,
}

impl Install {
    /// Reopen of an existing store.
    fn reopen() -> Install {
        let old = golden_final();
        let mut new = old.clone();
        new.log_number = 0x23;
        new.next_file = 0x26;
        Install {
            old: Some((golden_snapshot(), golden_edits())),
            number: 0x25,
            new,
        }
    }

    /// The first install into an empty directory.
    fn first() -> Install {
        Install {
            old: None,
            number: 0x1f,
            new: golden_snapshot(),
        }
    }

    fn old_state(&self) -> Option<Model> {
        self.old.as_ref().map(|(s, edits)| {
            let mut m = s.clone();
            for e in edits {
                m.apply(e);
            }
            m
        })
    }

    fn setup(&self) -> SimFs {
        let fs = new_fs();
        if let Some((s, edits)) = &self.old {
            let mut w = create(&fs, 1, s);
            for e in edits {
                append(&mut w, e);
            }
        }
        fs
    }

    fn run(&self, fs: &SimFs) -> gluon_storage::Result<ManifestWriter> {
        try_create(fs, self.number, &self.new)
    }

    fn ops(&self) -> u64 {
        let fs = self.setup();
        if let Some(old) = self.old_state() {
            check_state(&recover_ok(&fs, "before install"), &old, "before install");
        }
        let start = fs.mutating_ops();
        self.run(&fs)
            .unwrap_or_else(|e| panic!("install without a power cut: {e}"));
        let total = fs.mutating_ops() - start;
        assert!(total > 0, "install did no fs operations");
        total
    }

    /// Checks a crash image: `Ok(new)` if acknowledged; otherwise the old or
    /// the new state, or, for a first install, no `CURRENT` at all.
    fn check(&self, img: &SimFs, acked: bool, ctx: &str) {
        if acked {
            check_state(&recover_ok(img, ctx), &self.new, ctx);
            return;
        }
        match self.old_state() {
            Some(old) => check_one_of(&recover_ok(img, ctx), &[old, self.new.clone()], ctx),
            None => {
                if img.exists(&current_path()) {
                    check_state(&recover_ok(img, ctx), &self.new, ctx);
                } else {
                    let r = recover_fs(img);
                    assert!(
                        is_corruption(&r),
                        "{ctx}: no CURRENT, expected Corruption, got {}",
                        describe(&r)
                    );
                }
            }
        }
    }
}

/// A power cut at every fs operation of the install, with both crash kinds
/// and several power-loss images per cut: the old state or the new state,
/// never neither, and the new state once `create` has returned `Ok`.
/// This is the criterion 7 canary: without the `sync_dir` after the rename,
/// or without the sync of `CURRENT.tmp`, the `Ok` case fails.
fn exhaustive_install(case: &Install, name: &str) {
    let total = case.ops();
    for cut in 0..=total {
        for (mode, s) in crash_modes(cut * 100) {
            let fs = case.setup();
            fs.cut_power_after(cut);
            let acked = case.run(&fs).is_ok();
            let ctx = format!("{name}: cut after {cut} of {total} ops, {mode:?} image seed {s}");
            assert_eq!(acked, cut >= total, "{ctx}: create result");
            let mut r = SimRng::new(s);
            let img = crash_with(&fs, mode, &mut r);
            case.check(&img, acked, &ctx);
        }
    }
}

#[test]
fn install_power_cut_at_every_op() {
    exhaustive_install(&Install::reopen(), "reopen");
}

#[test]
fn first_install_power_cut_at_every_op() {
    exhaustive_install(&Install::first(), "first install");
}

/// A crashed install never stops a later one: after a cut at any operation
/// (which can leave `CURRENT.tmp` or an unreferenced manifest behind), a new
/// install with a fresh number succeeds and is durable.
#[test]
fn install_after_crashed_install_succeeds() {
    for (name, case) in [("reopen", Install::reopen()), ("first", Install::first())] {
        let total = case.ops();
        for cut in 0..total {
            for (mode, s) in crash_modes(cut * 100 + 7) {
                let fs = case.setup();
                fs.cut_power_after(cut);
                assert!(case.run(&fs).is_err());
                let ctx =
                    format!("{name}: cut after {cut} of {total} ops, {mode:?} image seed {s}");
                let mut r = SimRng::new(s);
                let img = crash_with(&fs, mode, &mut r);
                // A first install cut before `CURRENT` leaves no store; the
                // next install then starts from any state.
                let base = recover_fs(&img)
                    .map(|v| Model::of(&v).unwrap())
                    .unwrap_or_else(|_| case.new.clone());
                let mut next = base;
                next.log_number = 0x27;
                next.next_file = 0x29;
                let mut w = try_create(&img, 0x28, &next)
                    .unwrap_or_else(|e| panic!("{ctx}: install after the crash failed: {e}"));
                let edit = vec![LastSeq(next.last_seq)];
                w.append(&edit_of(&edit))
                    .unwrap_or_else(|e| panic!("{ctx}: append after the crash failed: {e}"));
                let img2 = img.crash(CrashKind::PowerLoss, &mut r);
                check_state(&recover_ok(&img2, &ctx), &next, &ctx);
            }
        }
    }
}

/// Seeded runs of several crash cycles. Each cycle reopens (recover, then a
/// new manifest holding the recovered state), appends random edits, and is
/// cut at a random fs operation or not at all, then crashes with a random
/// kind. Recovery must always return a state that was written after the
/// last acknowledged one, inclusive.
#[test]
fn crash_cycles() {
    for_each_seed("crash_cycles", |seed| {
        let mut rng = SimRng::new(seed);
        let mut counter = 1;
        let mut fs = new_fs();
        audit_util::Knobs::from_env().apply(&fs);
        let mut s0 = rand_model(&mut rng, &mut counter);
        let n0 = alloc(&mut counter);
        s0.next_file = counter;
        create(&fs, n0, &s0);
        // States recovery may return: every one attempted since the last
        // acknowledged state, inclusive.
        let mut cands = vec![s0];

        for cycle in 0..5 {
            let ctx = format!("cycle {cycle}");
            let got = recover_ok(&fs, &ctx);
            check_one_of(&got, &cands, &ctx);
            let mut snap = Model::of(&got).unwrap();
            let number = alloc(&mut counter);
            snap.next_file = counter;
            if rng.chance(1, 2) {
                snap.log_number = rng.below(counter);
            }

            let cut = rng.chance(3, 4).then(|| rng.below(40));
            if let Some(c) = cut {
                fs.cut_power_after(c);
            }
            cands.push(snap.clone());
            match try_create(&fs, number, &snap) {
                Ok(mut w) => {
                    cands = vec![snap.clone()];
                    let mut cur = snap;
                    for _ in 0..1 + rng.below(8) {
                        let e = rand_edit(&mut rng, &cur, &mut counter);
                        let next = cur.applied(&e);
                        cands.push(next.clone());
                        match w.append(&edit_of(&e)) {
                            Ok(()) => {
                                cands = vec![next.clone()];
                                cur = next;
                            }
                            Err(err) => {
                                assert!(
                                    fs.is_powered_off(),
                                    "{ctx}: append failed without a power cut: {err}"
                                );
                                break;
                            }
                        }
                    }
                }
                Err(err) => assert!(
                    fs.is_powered_off(),
                    "{ctx}: create failed without a power cut: {err}"
                ),
            }
            let kind = if rng.chance(1, 3) {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            };
            fs = fs.crash(kind, &mut rng);
        }
        let got = recover_ok(&fs, "final");
        check_one_of(&got, &cands, "final");
    });
    // Slice 031 (review L5): what the new knobs changed.
    eprintln!(
        "manifest_crash: knob firings: {}",
        audit_util::knob_firings()
    );
}

// ---------------------------------------------------------------------------
// Criterion 5: corruption before the tail, and `CURRENT`.
// ---------------------------------------------------------------------------

/// A flipped byte anywhere before the final record (header included) is
/// `Corruption`, and recovery deletes nothing.
#[test]
fn non_tail_byte_flip_is_corruption() {
    let (m, _) = damage_fixture();
    let last_start = m.recs.last().unwrap().0;
    for at in 0..last_start {
        for mask in MASKS {
            let mut b = m.bytes.clone();
            b[at] ^= mask;
            let fs = build_store(9, &b);
            expect_corruption_untouched(&fs, &format!("byte {at} ^ {mask:#04x}"));
        }
    }
}

#[test]
fn missing_current_is_corruption() {
    let m = golden_manifest();
    let fs = build(&[(spec_manifest_path(GOLDEN_NUMBER), m.bytes.clone())]);
    expect_corruption_untouched(&fs, "manifest without CURRENT");
    let fs = build(&[]);
    expect_corruption_untouched(&fs, "empty directory");
    // A leftover CURRENT.tmp is not CURRENT.
    let fs = build(&[
        (spec_manifest_path(GOLDEN_NUMBER), m.bytes.clone()),
        (current_tmp_path(), current_bytes(GOLDEN_NUMBER)),
    ]);
    expect_corruption_untouched(&fs, "only CURRENT.tmp");
}

#[test]
fn current_truncated_or_flipped_is_corruption() {
    let m = golden_manifest();
    let cur = current_bytes(GOLDEN_NUMBER);
    for len in 0..cur.len() {
        let fs = build(&[
            (spec_manifest_path(GOLDEN_NUMBER), m.bytes.clone()),
            (current_path(), cur[..len].to_vec()),
        ]);
        expect_corruption_untouched(&fs, &format!("CURRENT truncated to {len}"));
    }
    for at in 0..cur.len() {
        for mask in MASKS {
            let mut c = cur.clone();
            c[at] ^= mask;
            let fs = build(&[
                (spec_manifest_path(GOLDEN_NUMBER), m.bytes.clone()),
                (current_path(), c),
            ]);
            expect_corruption_untouched(&fs, &format!("CURRENT byte {at} ^ {mask:#04x}"));
        }
    }
}

#[test]
fn current_naming_a_missing_manifest_is_corruption() {
    let m = golden_manifest();
    let fs = build(&[
        (spec_manifest_path(GOLDEN_NUMBER), m.bytes.clone()),
        (current_path(), current_bytes(GOLDEN_NUMBER + 1)),
    ]);
    expect_corruption_untouched(&fs, "CURRENT names a missing manifest");
}

/// A wrong magic is corruption; an unknown version is another build's (slice
/// FMT-A).
#[test]
fn header_with_valid_checksum_but_bad_magic_or_version_is_refused() {
    let payloads = vec![
        (1, payload(&golden_snapshot().snapshot_tags())),
        (1, payload(&[LogNumber(10)])),
    ];
    let cases: [(&str, Vec<u8>); 3] = [
        ("magic", header_raw(b"GLUONMAX", 1, 0, 9, NONCE)),
        ("version 0", header_raw(b"GLUONMAN", 0, 0, 9, NONCE)),
        ("version 2", header_raw(b"GLUONMAN", 2, 0, 9, NONCE)),
    ];
    for (what, h) in cases {
        // Records hashed with this header's own nonce, so only the header
        // field is wrong.
        let m = manifest_with_header(h.clone(), &payloads);
        let refused = if what == "magic" {
            expect_corruption_untouched
        } else {
            expect_unsupported_untouched
        };
        refused(&build_store(9, &m.bytes), &format!("header {what}"));
        refused(&build_store(9, &h), &format!("header-only {what}"));
    }
}

/// Slice FMT-A (ruling 5): an authentic record of another type is another
/// build's.
#[test]
fn record_type_other_than_1_is_unsupported() {
    let snap = golden_snapshot();
    for rtype in [0u8, 2, 0xFF] {
        let payloads = vec![
            (1, payload(&snap.snapshot_tags())),
            (rtype, payload(&[LogNumber(10)])),
            (1, payload(&[LogNumber(11)])),
        ];
        let m = manifest_raw(9, &payloads);
        expect_unsupported_untouched(&build_store(9, &m.bytes), &format!("record type {rtype}"));
    }
}

// ---------------------------------------------------------------------------
// Criterion 6: unknown tags, and malformed payloads with valid checksums.
// ---------------------------------------------------------------------------

/// Builds a manifest whose second record has payload `bad`, followed by a
/// valid record or not (`bad` is then the final record; its checksum is
/// valid, so it is not a torn tail).
fn with_bad_record(bad: Vec<u8>, last: bool) -> SimFs {
    let mut payloads = vec![(1, payload(&golden_snapshot().snapshot_tags())), (1, bad)];
    if !last {
        payloads.push((1, payload(&[LogNumber(11)])));
    }
    let m = manifest_raw(9, &payloads);
    build_store(9, &m.bytes)
}

/// Slice FMT-A: an unknown tag in an authentic record is another build's.
#[test]
fn unknown_edit_tag_is_unsupported() {
    // Slice 039: tags 6 and 7 are now known (`Identity`, `AddTable2`), and
    // 8 (`AddTable3`): a malformed one is corruption.
    for tag in [0u8, 8, 0x80, 0xFF] {
        let mut alone = vec![tag];
        alone.extend_from_slice(&[0; 8]);
        let mut after_valid = payload(&[LogNumber(10), LastSeq(5)]);
        after_valid.push(tag);
        after_valid.extend_from_slice(&[0; 8]);
        for (what, p) in [("alone", alone), ("after valid tags", after_valid)] {
            for last in [false, true] {
                let fs = with_bad_record(p.clone(), last);
                let refused = if tag == 8 {
                    expect_corruption_untouched
                } else {
                    expect_unsupported_untouched
                };
                refused(&fs, &format!("tag {tag} {what}, final record: {last}"));
            }
        }
    }
}

#[test]
fn malformed_payload_is_corruption() {
    // Slice 039: tables are added with tag 7 (tag 4 after an `Identity` is
    // refused whatever follows it), so the cases use its fixed fields.
    let add_prefix = |level: u8| {
        let mut p = vec![7, level];
        put_u64(&mut p, 0x30);
        p.extend_from_slice(&100u32.to_le_bytes());
        put_u64(&mut p, nonce_of(0x30));
        p.extend_from_slice(&IDENT.store_uuid);
        p.extend_from_slice(&IDENT.origin_shard.to_le_bytes());
        p
    };
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("LogNumber truncated", vec![1, 1, 2, 3, 4, 5, 6, 7]),
        ("NextFile without value", vec![2]),
        ("LastSeq truncated", vec![3, 0, 0, 0]),
        ("RemoveTable without level", vec![5]),
        ("RemoveTable truncated number", vec![5, 0, 1, 2, 3, 4]),
        ("AddTable without level", vec![7]),
        ("AddTable truncated number", vec![7, 0, 1, 2]),
        (
            "AddTable truncated pages",
            vec![7, 0, 0x30, 0, 0, 0, 0, 0, 0, 0, 1],
        ),
        ("Identity truncated", vec![6, 1, 2, 3]),
    ];
    let mut p = add_prefix(0);
    p.extend_from_slice(&[5, b'a', b'b']);
    cases.push(("AddTable smallest past the end", p));
    let mut p = add_prefix(0);
    p.extend_from_slice(&[0x80, 0x00]);
    cases.push(("AddTable non-canonical key length", p));
    let mut p = add_prefix(0);
    p.extend_from_slice(&[0xFF; 11]);
    cases.push(("AddTable key length varint too long", p));
    let mut p = add_prefix(0);
    put_varint(&mut p, u64::MAX);
    p.extend_from_slice(b"xyz");
    cases.push(("AddTable key length u64::MAX", p));
    let mut p = add_prefix(0);
    put_bytes(&mut p, b"a");
    put_bytes(&mut p, b"b");
    put_u64(&mut p, 1);
    put_u64(&mut p, 2);
    p.extend_from_slice(&[0, 0, 0, 0]);
    cases.push(("AddTable entries truncated", p));
    let mut p = payload(&[LogNumber(1)]);
    p.extend_from_slice(&[1, 2, 3]);
    cases.push(("trailing bytes after a complete tag", p));
    for (what, p) in cases {
        for last in [false, true] {
            let fs = with_bad_record(p.clone(), last);
            expect_corruption_untouched(&fs, &format!("{what}, final record: {last}"));
        }
    }
}

// ---------------------------------------------------------------------------
// Failed writes poison the writer.
// ---------------------------------------------------------------------------

#[test]
fn failed_append_poisons_the_writer() {
    let fs = new_fs();
    let snap = golden_snapshot();
    let mut w = create(&fs, 0x40, &snap);
    let e1 = vec![LogNumber(10)];
    append(&mut w, &e1);
    let s1 = snap.applied(&e1);
    let e2 = vec![LogNumber(11)];
    fs.set_fail_syncs(true);
    assert!(
        w.append(&edit_of(&e2)).is_err(),
        "append with a failing sync returned Ok"
    );
    fs.set_fail_syncs(false);
    let e3 = vec![LogNumber(12)];
    match w.append(&edit_of(&e3)) {
        Err(Error::Poisoned) => {}
        Err(e) => panic!("append after a failed sync: expected Poisoned, got {e}"),
        Ok(()) => panic!("append after a failed sync returned Ok"),
    }
    let s2 = s1.applied(&e2);
    for (mode, s) in crash_modes(40) {
        let mut r = SimRng::new(s);
        let img = crash_with(&fs, mode, &mut r);
        let ctx = format!("{mode:?} image seed {s}");
        check_one_of(&recover_ok(&img, &ctx), &[s1.clone(), s2.clone()], &ctx);
    }
}

// ---------------------------------------------------------------------------
// Slice 049a §4.4: tag 8 (`AddTable3`) in the spec encoder and in the
// random edits. `rand_meta` and `rand_edit` are unchanged; these wrap them.
// ---------------------------------------------------------------------------

/// `m` as a valid tag 8 record (design 05 §2.4's validation): a random
/// `bound_flags` with bounds that satisfy it, `entries = 0` (with both
/// point sequences 0) one time in four, `rd_fragments >= 1`, `1 <=
/// rd_min_seq <= rd_max_seq <= last_seq`, and `rd_covered` of 0, 1,
/// `u64::MAX` or random.
fn as_tag8(rng: &mut SimRng, mut m: TableMeta, last_seq: Seq) -> TableMeta {
    let flags = rng.below(3) as u8;
    if rng.chance(1, 4) && flags != 0 {
        m.entries = 0;
        m.min_seq = 0;
        m.max_seq = 0;
    } else if m.entries == 0 {
        m.entries = 1;
    }
    match flags {
        0 => {}
        1 => {
            if m.largest <= m.smallest {
                m.largest = m.smallest.clone();
                m.largest.push(0x00);
            }
        }
        _ => m.largest = Vec::new(),
    }
    let (min_seq, max_seq) = rand_seq_range(rng, last_seq);
    m.rd = Some(TableRd {
        bound_flags: flags,
        fragments: match rng.below(3) {
            0 => 1,
            1 => u32::MAX,
            _ => 1 + rng.below(1 << 20) as u32,
        },
        min_seq,
        max_seq,
        covered: match rng.below(4) {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            _ => rng.next_u64(),
        },
    });
    m
}

/// [`rand_edit`] with each added table turned into a tag 8 record half the
/// time (a trivial move keeps the moved table's record).
fn rand_edit8(rng: &mut SimRng, cur: &Model, counter: &mut u64) -> Vec<Tag> {
    let tags = rand_edit(rng, cur, counter);
    let mut last_seq = cur.last_seq;
    tags.into_iter()
        .map(|t| match t {
            LastSeq(v) => {
                last_seq = v;
                LastSeq(v)
            }
            Add(l, m) if m.rd.is_none() && !cur.tables().iter().any(|&(_, n)| n == m.number) => {
                if rng.chance(1, 2) {
                    Add(l, as_tag8(rng, m, last_seq))
                } else {
                    Add(l, m)
                }
            }
            other => other,
        })
        .collect()
}

/// [`rand_model`] with each table a tag 8 record half the time.
fn rand_model8(rng: &mut SimRng, counter: &mut u64) -> Model {
    let mut m = rand_model(rng, counter);
    let last = m.last_seq;
    for tables in m.levels.values_mut() {
        for t in tables.values_mut() {
            if rng.chance(1, 2) {
                *t = as_tag8(rng, t.clone(), last);
            }
        }
    }
    m
}

/// Slice 049a: the spec encoder's tag 8, read by `recover`: every
/// `bound_flags`, `entries = 0`, `rd_covered` 0, 1 and `u64::MAX`, in the
/// snapshot record and in an edit; and the writer's bytes for them equal
/// the spec encoder's.
#[test]
fn tag8_records_round_trip() {
    let mut snap = golden_snapshot();
    let mut rng = SimRng::new(0x049A);
    let mut n = 0x900;
    for flags in 0..3u8 {
        for (entries, covered) in [(5u64, 0u64), (0, 1), (7, u64::MAX)] {
            if flags == 0 && entries == 0 {
                continue;
            }
            let mut m = meta(n, 3, b"a", b"m", 3, 9, entries);
            if entries == 0 {
                m.min_seq = 0;
                m.max_seq = 0;
            }
            if flags == 2 {
                m.largest = Vec::new();
            }
            m.rd = Some(TableRd {
                bound_flags: flags,
                fragments: 1 + rng.below(9) as u32,
                min_seq: 2,
                max_seq: 11,
                covered,
            });
            snap.apply(&[Add(u8::from(n % 2 == 0), m)]);
            n += 1;
        }
    }
    snap.next_file = n + 10;
    snap.last_seq = snap.last_seq.max(11);
    let mut edit = Vec::new();
    for (i, t) in snap.tables().into_iter().take(3).enumerate() {
        let (l, num) = t;
        let mut m = snap.levels[&l][&num].clone();
        m.number = n + i as u64;
        edit.push(Add(l, as_tag8(&mut rng, m, snap.last_seq)));
    }
    let want = snap.applied(&edit);

    let built = manifest_bytes(5, &[snap.snapshot_tags(), edit.clone()]);
    let fs = build_store(5, &built.bytes);
    check_state(&recover_ok(&fs, "spec encoder"), &want, "spec encoder");

    let fs = new_fs();
    let mut w = try_create(&fs, 6, &snap).unwrap_or_else(|e| panic!("create with tag 8: {e}"));
    append(&mut w, &edit);
    check_state(&recover_ok(&fs, "writer"), &want, "writer");
    let (_, recs) = parse_manifest(&fs.read_all(&spec_manifest_path(6)).unwrap(), "writer");
    let mut decoded = Model::default();
    for r in &recs {
        decoded.apply(&r.tags);
    }
    assert!(
        decoded == want,
        "the writer's tag 8 bytes decode to the model"
    );
}

/// Slice 049a §4.4: [`crash_cycles`] with tag 8 tables in the snapshots and
/// the edits. `GLUON_CRASH_SEEDS` seeds (20 in Small).
#[test]
fn crash_cycles_with_tag8() {
    for_each_seed("crash_cycles_with_tag8", |seed| {
        let mut rng = SimRng::new(seed ^ 0x049A_0008);
        let mut counter = 1;
        let mut fs = new_fs();
        let mut s0 = rand_model8(&mut rng, &mut counter);
        let n0 = alloc(&mut counter);
        s0.next_file = counter;
        create(&fs, n0, &s0);
        let mut cands = vec![s0];
        for cycle in 0..5 {
            let ctx = format!("seed {seed} cycle {cycle}");
            let got = recover_ok(&fs, &ctx);
            check_one_of(&got, &cands, &ctx);
            let mut snap = Model::of(&got).unwrap();
            let number = alloc(&mut counter);
            snap.next_file = counter;
            let cut = rng.chance(3, 4).then(|| rng.below(40));
            if let Some(c) = cut {
                fs.cut_power_after(c);
            }
            cands.push(snap.clone());
            match try_create(&fs, number, &snap) {
                Ok(mut w) => {
                    cands = vec![snap.clone()];
                    let mut cur = snap;
                    for _ in 0..1 + rng.below(8) {
                        let e = rand_edit8(&mut rng, &cur, &mut counter);
                        let next = cur.applied(&e);
                        cands.push(next.clone());
                        match w.append(&edit_of(&e)) {
                            Ok(()) => {
                                cands = vec![next.clone()];
                                cur = next;
                            }
                            Err(err) => {
                                assert!(
                                    fs.is_powered_off(),
                                    "{ctx}: append failed without a power cut: {err}"
                                );
                                break;
                            }
                        }
                    }
                }
                Err(err) => assert!(
                    fs.is_powered_off(),
                    "{ctx}: create failed without a power cut: {err}"
                ),
            }
            let kind = if rng.chance(1, 3) {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            };
            fs = fs.crash(kind, &mut rng);
        }
        let got = recover_ok(&fs, &format!("seed {seed} final"));
        check_one_of(&got, &cands, &format!("seed {seed} final"));
    });
}
