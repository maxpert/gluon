//! Slice 039 (G3b, store identity): shared helpers for `tests/g3b_*.rs`.
//!
//! - A spec encoder and decoder of the manifest, written from the module
//!   docs of `manifest.rs` (frame v1, tags 1 to 5) and design 03 §11.1
//!   (tags 6 `Identity` and 7 `AddTable2`), without looking at the
//!   implementation of the new tags.
//! - File-system helpers over `SimFs`, a wrapper `Fs` that logs every
//!   `Fs::nonce` it hands out, and a rewriter that edits the manifest of an
//!   engine-built store in place (same number and nonce, valid checksums).
//!
//! Layouts (integers little-endian; `bytes` = canonical LEB128 length, then
//! the bytes):
//!
//! ```text
//! tag 6  Identity: 16 B store_uuid, u32 origin_shard, u32 0, u64 writer_epoch
//! tag 7  AddTable2: u8 level, u64 number, u32 pages, u64 nonce,
//!        16 B store_uuid, u32 origin_shard, bytes smallest, bytes largest,
//!        u64 min_seq, u64 max_seq, u64 entries
//! ```
//!
//! `pages` is the table's size in 4 KiB pages: these helpers encode tables
//! whose `size` is a whole number of pages, and decode `size = pages * 4096`.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::manifest::{Identity, TableMeta, VersionState, recover};
use gluon_storage::{Error, Options};

pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
/// Manifest header length.
pub const HDR: usize = 64;
/// Frame v1 length.
pub const FRAME: usize = 32;
/// One page: tag 7 records sizes in these.
pub const PAGE: u64 = 4096;
/// The store directory of every test.
pub const DIR: &str = "/db";
/// The nonce of hand-built manifests.
pub const NONCE: u64 = 0x6733_622d_6e6f_6e63;

/// The identity of hand-built manifests.
pub const IDENT: Identity = Identity {
    store_uuid: [
        0x10, 0x21, 0x32, 0x43, 0x54, 0x65, 0x76, 0x87, 0x98, 0xa9, 0xba, 0xcb, 0xdc, 0xed, 0xfe,
        0x0f,
    ],
    origin_shard: 0,
    writer_epoch: 0,
};

/// Another store's uuid (a "changed uuid", or a table inherited from it).
pub const OTHER_UUID: [u8; 16] = [0xEE; 16];

// ---------------------------------------------------------------------------
// Spec encoder

pub fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

pub fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

pub fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// One entry of an edit's tagged list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(u64),
    /// Tag 4, M0's `AddTable`: `size` in bytes, no nonce.
    Add4(u8, TableMeta),
    Remove(u8, u64),
    /// Tag 6.
    Ident(Identity),
    /// Tag 7.
    Add2(u8, TableMeta),
    /// Raw payload bytes, for malformed and hostile cases.
    Raw(Vec<u8>),
}

/// The 33 bytes of tag 6 with `reserved` at 0x14 (0 is the only valid one).
pub fn ident_bytes(id: &Identity, reserved: u32) -> Vec<u8> {
    let mut p = vec![6];
    p.extend_from_slice(&id.store_uuid);
    put_u32(&mut p, id.origin_shard);
    put_u32(&mut p, reserved);
    put_u64(&mut p, id.writer_epoch);
    p
}

/// The pages of a table whose size is a whole number of pages.
pub fn pages_of(m: &TableMeta) -> u32 {
    assert_eq!(
        m.size % PAGE,
        0,
        "fixture: table {} size {} is not whole pages",
        m.number,
        m.size
    );
    u32::try_from(m.size / PAGE).expect("fixture: pages fit a u32")
}

pub fn payload(tags: &[Tag]) -> Vec<u8> {
    let mut p = Vec::new();
    for t in tags {
        match t {
            Tag::LogNumber(v) => {
                p.push(1);
                put_u64(&mut p, *v);
            }
            Tag::NextFile(v) => {
                p.push(2);
                put_u64(&mut p, *v);
            }
            Tag::LastSeq(v) => {
                p.push(3);
                put_u64(&mut p, *v);
            }
            Tag::Add4(level, m) => {
                p.push(4);
                p.push(*level);
                put_u64(&mut p, m.number);
                put_u64(&mut p, m.size);
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
            }
            Tag::Remove(level, n) => {
                p.push(5);
                p.push(*level);
                put_u64(&mut p, *n);
            }
            Tag::Ident(id) => p.extend_from_slice(&ident_bytes(id, 0)),
            Tag::Add2(level, m) => {
                p.push(7);
                p.push(*level);
                put_u64(&mut p, m.number);
                put_u32(&mut p, pages_of(m));
                put_u64(&mut p, m.nonce);
                p.extend_from_slice(&m.store_uuid);
                put_u32(&mut p, m.origin_shard);
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
            }
            Tag::Raw(b) => p.extend_from_slice(b),
        }
    }
    p
}

/// A valid header for manifest `number` with `nonce`.
pub fn header(number: u64, nonce: u64) -> Vec<u8> {
    let mut h = b"GLUONMAN".to_vec();
    put_u32(&mut h, 1);
    put_u32(&mut h, 0);
    put_u64(&mut h, number);
    put_u64(&mut h, nonce);
    h.resize(0x38, 0);
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

/// A frame-v1 record.
pub fn record(index: u64, payload: &[u8], nonce: u64) -> Vec<u8> {
    let mut r = u32::try_from(payload.len()).unwrap().to_le_bytes().to_vec();
    r.extend_from_slice(&[1, 0, 0, 0]);
    put_u64(&mut r, index);
    let h = xxh3(&r, nonce);
    put_u64(&mut r, h);
    put_u64(&mut r, xxh3(payload, h));
    r.extend_from_slice(payload);
    r
}

/// A manifest file and where each record sits in it.
#[derive(Debug, Clone)]
pub struct Built {
    pub bytes: Vec<u8>,
    pub recs: Vec<(usize, usize)>,
}

/// Header `number` with `nonce`, then one record per edit.
pub fn manifest_with_nonce(number: u64, nonce: u64, edits: &[Vec<Tag>]) -> Built {
    let mut bytes = header(number, nonce);
    let mut recs = Vec::new();
    for (i, e) in edits.iter().enumerate() {
        let start = bytes.len();
        bytes.extend_from_slice(&record(i as u64, &payload(e), nonce));
        recs.push((start, bytes.len()));
    }
    Built { bytes, recs }
}

pub fn manifest(number: u64, edits: &[Vec<Tag>]) -> Built {
    manifest_with_nonce(number, NONCE, edits)
}

pub fn current_bytes(number: u64) -> Vec<u8> {
    let line = format!("MANIFEST-{number:016x}\n");
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

pub fn manifest_name(n: u64) -> String {
    format!("MANIFEST-{n:016x}")
}

// ---------------------------------------------------------------------------
// Spec decoder

struct Rd<'a> {
    b: &'a [u8],
    at: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| format!("payload cut at {} (+{n})", self.at))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn uuid(&mut self) -> Result<[u8; 16], String> {
        Ok(self.take(16)?.try_into().unwrap())
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let start = self.at;
        let mut v = 0u64;
        let mut done = false;
        for i in 0..10 {
            let b = self.u8()?;
            v |= u64::from(b & 0x7F) << (7 * i);
            if b & 0x80 == 0 {
                done = true;
                break;
            }
        }
        if !done {
            return Err("varint too long".into());
        }
        let mut canon = Vec::new();
        put_varint(&mut canon, v);
        if self.b[start..self.at] != canon[..] {
            return Err("non-canonical varint".into());
        }
        let n = usize::try_from(v).map_err(|e| e.to_string())?;
        Ok(self.take(n)?.to_vec())
    }
}

/// Decodes one payload: tags 1 to 7, strictly (tag 6's reserved field must
/// be zero here; what recovery does with a non-zero one is a test).
pub fn decode_payload(p: &[u8]) -> Result<Vec<Tag>, String> {
    let mut r = Rd { b: p, at: 0 };
    let mut tags = Vec::new();
    while r.at < p.len() {
        let t = match r.u8()? {
            1 => Tag::LogNumber(r.u64()?),
            2 => Tag::NextFile(r.u64()?),
            3 => Tag::LastSeq(r.u64()?),
            4 => {
                let level = r.u8()?;
                let number = r.u64()?;
                let size = r.u64()?;
                let smallest = r.bytes()?;
                let largest = r.bytes()?;
                let min_seq = r.u64()?;
                let max_seq = r.u64()?;
                let entries = r.u64()?;
                Tag::Add4(
                    level,
                    TableMeta {
                        number,
                        size,
                        smallest,
                        largest,
                        min_seq,
                        max_seq,
                        entries,
                        nonce: 0,
                        store_uuid: [0; 16],
                        origin_shard: 0,
                        rd: None,
                    },
                )
            }
            5 => {
                let level = r.u8()?;
                Tag::Remove(level, r.u64()?)
            }
            6 => {
                let store_uuid = r.uuid()?;
                let origin_shard = r.u32()?;
                let reserved = r.u32()?;
                if reserved != 0 {
                    return Err(format!("Identity reserved field {reserved:#x}"));
                }
                let writer_epoch = r.u64()?;
                Tag::Ident(Identity {
                    store_uuid,
                    origin_shard,
                    writer_epoch,
                })
            }
            7 => {
                let level = r.u8()?;
                let number = r.u64()?;
                let pages = r.u32()?;
                let nonce = r.u64()?;
                let store_uuid = r.uuid()?;
                let origin_shard = r.u32()?;
                let smallest = r.bytes()?;
                let largest = r.bytes()?;
                let min_seq = r.u64()?;
                let max_seq = r.u64()?;
                let entries = r.u64()?;
                Tag::Add2(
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
                        rd: None,
                    },
                )
            }
            other => return Err(format!("unknown tag {other}")),
        };
        tags.push(t);
    }
    Ok(tags)
}

/// One record of a manifest file.
#[derive(Debug, Clone)]
pub struct Rec {
    pub index: u64,
    pub start: usize,
    pub end: usize,
    pub tags: Vec<Tag>,
}

/// A manifest file: its number, nonce and records.
#[derive(Debug, Clone)]
pub struct ManFile {
    pub number: u64,
    pub nonce: u64,
    pub records: Vec<Rec>,
}

/// Parses a whole manifest file as a writer left it: every record valid,
/// the file ending on a record boundary.
pub fn parse_strict(b: &[u8]) -> Result<ManFile, String> {
    let (number, nonce, records, end) = parse_prefix(b)?;
    if end != b.len() {
        return Err(format!("invalid record at {end} of {}", b.len()));
    }
    Ok(ManFile {
        number,
        nonce,
        records,
    })
}

/// The valid records at the front of a manifest (a crash image may hold a
/// torn tail after them).
pub fn parse_accepted(b: &[u8]) -> Result<ManFile, String> {
    let (number, nonce, records, _) = parse_prefix(b)?;
    Ok(ManFile {
        number,
        nonce,
        records,
    })
}

#[allow(clippy::type_complexity)]
fn parse_prefix(b: &[u8]) -> Result<(u64, u64, Vec<Rec>, usize), String> {
    if b.len() < HDR {
        return Err(format!("{} bytes, shorter than a header", b.len()));
    }
    let number = get_u64(b, 0x10);
    let nonce = get_u64(b, 0x18);
    if b[..HDR] != header(number, nonce)[..] {
        return Err("header is not byte-exact".into());
    }
    let mut pos = HDR;
    let mut records = Vec::new();
    while pos + FRAME <= b.len() {
        let index = records.len() as u64;
        let h = xxh3(&b[pos..pos + 16], nonce);
        if h != get_u64(b, pos + 16)
            || get_u64(b, pos + 8) != index
            || b[pos + 4..pos + 8] != [1, 0, 0, 0]
        {
            break;
        }
        let end = pos + FRAME + get_u32(b, pos) as usize;
        if end > b.len() || xxh3(&b[pos + FRAME..end], h) != get_u64(b, pos + 24) {
            break;
        }
        let tags = decode_payload(&b[pos + FRAME..end])
            .map_err(|e| format!("record {index} at {pos}: {e}"))?;
        records.push(Rec {
            index,
            start: pos,
            end,
            tags,
        });
        pos = end;
    }
    Ok((number, nonce, records, pos))
}

/// What the format requires of the identity in `m`: tag 6 is the first tag
/// of record 0 and appears nowhere else, and no record holds tag 4.
/// Returns the identity.
pub fn check_identity_placement(m: &ManFile) -> Result<Identity, String> {
    let Some(first) = m.records.first() else {
        return Err("no snapshot record".into());
    };
    let id = match first.tags.first() {
        Some(Tag::Ident(id)) => *id,
        other => {
            return Err(format!(
                "record 0 does not start with Identity: first tag {other:?}"
            ));
        }
    };
    for r in &m.records {
        for (i, t) in r.tags.iter().enumerate() {
            match t {
                Tag::Ident(_) if r.index == 0 && i == 0 => {}
                Tag::Ident(_) => {
                    return Err(format!("Identity again in record {} at tag {i}", r.index));
                }
                Tag::Add4(_, m) => {
                    return Err(format!(
                        "record {} adds table {} with tag 4",
                        r.index, m.number
                    ));
                }
                _ => {}
            }
        }
    }
    Ok(id)
}

// ---------------------------------------------------------------------------
// Tables

/// A table of `pages` pages with keys derived from its number, nonce
/// `nonce`, written by the store `IDENT` names.
pub fn table(number: u64, pages: u32, nonce: u64) -> TableMeta {
    let k = number.to_be_bytes().to_vec();
    let mut l = k.clone();
    l.push(0xFF);
    TableMeta {
        number,
        size: u64::from(pages) * PAGE,
        smallest: k,
        largest: l,
        min_seq: 1,
        max_seq: 2,
        entries: 3,
        nonce,
        store_uuid: IDENT.store_uuid,
        origin_shard: IDENT.origin_shard,
        rd: None,
    }
}

/// A fixed per-number nonce for hand-built tables.
pub fn nonce_of(number: u64) -> u64 {
    number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x6e6f_6e63_652d_3339
}

/// What identifies a table's objects: nonce, uuid and shard.
pub type Origin = (u64, [u8; 16], u32);

pub fn origin(m: &TableMeta) -> Origin {
    (m.nonce, m.store_uuid, m.origin_shard)
}

/// Every table of a version, by number, with its level.
pub fn tables(v: &VersionState) -> BTreeMap<u64, (usize, TableMeta)> {
    let mut out = BTreeMap::new();
    for (l, ts) in v.levels.iter().enumerate() {
        for t in ts {
            out.insert(t.number, (l, t.clone()));
        }
    }
    out
}

// ---------------------------------------------------------------------------
// File systems

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

pub fn path(name: &str) -> PathBuf {
    dir().join(name)
}

/// A `SimFs` whose store directory exists durably.
pub fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs
}

pub fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A store whose `CURRENT` names manifest `number` holding `bytes`.
pub fn build_store(number: u64, bytes: &[u8]) -> SimFs {
    let fs = new_fs();
    for (name, b) in [
        (manifest_name(number), bytes.to_vec()),
        ("CURRENT".to_owned(), current_bytes(number)),
    ] {
        let mut f = fs.create(&path(&name)).unwrap();
        if !b.is_empty() {
            f.append(&b).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(dir()).unwrap();
    fs
}

pub fn recover_fs(fs: &SimFs) -> gluon_storage::Result<VersionState> {
    recover(&dynfs(fs), dir())
}

/// Every file under the store directory (one level of subdirectories) with
/// its bytes.
pub fn dir_image(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for name in fs.list(dir()).unwrap_or_default() {
        let p = path(&name);
        match fs.read_all(&p) {
            Ok(b) => {
                out.insert(name, b);
            }
            Err(_) => {
                for sub in fs.list(&p).unwrap_or_default() {
                    if let Ok(b) = fs.read_all(&p.join(&sub)) {
                        out.insert(format!("{name}/{sub}"), b);
                    }
                }
            }
        }
    }
    out
}

/// The store files a refused open must leave as they were: `CURRENT`, the
/// manifests, the tables and the WAL segments (not `LOCK` or `RESERVE`).
pub fn store_files(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    dir_image(fs)
        .into_iter()
        .filter(|(n, _)| n != "LOCK" && n != "RESERVE" && !n.starts_with("lost/"))
        .collect()
}

/// The number, path and bytes of the manifest `CURRENT` names.
pub fn current_manifest(fs: &dyn Fs) -> (u64, PathBuf, Vec<u8>) {
    let cur = fs.read_all(&path("CURRENT")).expect("read CURRENT");
    let line = std::str::from_utf8(&cur[..25]).expect("CURRENT is text");
    let n = u64::from_str_radix(&line[9..25], 16).expect("CURRENT names a manifest");
    let p = path(&manifest_name(n));
    let b = fs.read_all(&p).expect("read the current manifest");
    (n, p, b)
}

/// Rewrites the manifest `CURRENT` names: its records' tags go through
/// `edit`, and the file is written again under the same number and nonce,
/// with valid checksums, synced. The fixture panics if the manifest does
/// not parse.
pub fn rewrite_manifest(fs: &SimFs, edit: impl FnOnce(&mut Vec<Vec<Tag>>)) {
    let (n, p, b) = current_manifest(fs);
    let m = parse_strict(&b).unwrap_or_else(|e| panic!("fixture: the store's manifest: {e}"));
    let mut edits: Vec<Vec<Tag>> = m.records.into_iter().map(|r| r.tags).collect();
    edit(&mut edits);
    let out = manifest_with_nonce(n, m.nonce, &edits).bytes;
    fs.remove(&p).unwrap();
    let mut f = fs.create(&p).unwrap();
    f.append(&out).unwrap();
    f.sync().unwrap();
    fs.sync_dir(dir()).unwrap();
}

/// The identity in record 0 of `edits`, which must start with one.
pub fn ident_of(edits: &[Vec<Tag>]) -> Identity {
    match edits.first().and_then(|r| r.first()) {
        Some(Tag::Ident(id)) => *id,
        other => panic!(
            "fixture: the engine's manifest does not start with an Identity (first tag {other:?})"
        ),
    }
}

/// `M0` form of a manifest: the `Identity` dropped and every table added
/// with tag 4.
pub fn to_m0(edits: &mut [Vec<Tag>]) {
    for e in edits.iter_mut() {
        e.retain(|t| !matches!(t, Tag::Ident(_)));
        for t in e.iter_mut() {
            if let Tag::Add2(l, m) = t {
                *t = Tag::Add4(*l, m.clone());
            }
        }
    }
}

// ---------------------------------------------------------------------------
// An `Fs` that logs nonces

/// Every value `Fs::nonce` returned through a [`NonceFs`] sharing it.
pub type NonceLog = Arc<Mutex<Vec<u64>>>;

/// Delegates to `inner`, logging each nonce it returns.
#[derive(Debug)]
pub struct NonceFs {
    pub inner: Arc<dyn Fs>,
    pub log: NonceLog,
}

impl NonceFs {
    pub fn over(sim: &SimFs, log: &NonceLog) -> Arc<dyn Fs> {
        Arc::new(NonceFs {
            inner: Arc::new(sim.clone()),
            log: Arc::clone(log),
        })
    }
}

pub fn logged(log: &NonceLog) -> Vec<u64> {
    log.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

impl Fs for NonceFs {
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
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        let n = self.inner.nonce();
        self.log.lock().unwrap_or_else(|e| e.into_inner()).push(n);
        n
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        self.inner.read_all(path)
    }
}

/// An `Fs` that hands out the nonces in `script`, in order, then panics.
#[derive(Debug)]
pub struct ScriptedNonceFs {
    pub inner: SimFs,
    pub script: Mutex<Vec<u64>>,
}

impl Fs for ScriptedNonceFs {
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
        let mut s = self.script.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!s.is_empty(), "ScriptedNonceFs: the script ran out");
        s.remove(0)
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
}

/// The two `u64` halves of a uuid, each little-endian.
pub fn uuid_halves(u: &[u8; 16]) -> (u64, u64) {
    (get_u64(u, 0), get_u64(u, 8))
}

// ---------------------------------------------------------------------------
// The engine

/// Small tables and an inline background, so a few writes make tables and
/// compactions; `max_manifest_bytes` at its 64 KiB minimum so that 1 KiB
/// keys roll the manifest every few dozen flushes.
pub fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 512;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 16 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 0;
    o.background = Background::Inline;
    o.reserve_bytes = Some(0);
    o.max_manifest_bytes = 64 << 10;
    o
}

pub fn read_only(mut o: Options) -> Options {
    o.read_only = true;
    o
}

/// A key of about `len` bytes, unique per `i`.
pub fn key(i: u64, len: usize) -> Vec<u8> {
    let mut k = format!("k{i:08}/").into_bytes();
    k.resize(len.max(10), b'x');
    k
}

/// The panic message of `p`.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Seeds: `GLUON_CRASH_SEED=n` replays one; `GLUON_CRASH_SEEDS` sets the
/// count, `default` otherwise.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(default);
    (0..n).collect()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
pub fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

/// `Err(Corruption)` whose message (lower case) contains one of `words`.
pub fn expect_corruption_naming<T: std::fmt::Debug>(
    r: &gluon_storage::Result<T>,
    words: &[&str],
    ctx: &str,
) {
    match r {
        Err(Error::Corruption(m)) => {
            let low = m.to_lowercase();
            assert!(
                words.iter().any(|w| low.contains(w)),
                "{ctx}: Corruption, but its message does not name the rule (one of {words:?}): {m}"
            );
        }
        other => panic!("{ctx}: expected Corruption naming {words:?}, got {other:?}"),
    }
}
