//! Shared helpers for slice 036 (`the design notes`):
//! rolling the manifest while the store is open.
//!
//! # The seam: `TapFs`
//!
//! The roll needs no engine hook to be observed or cut. [`TapFs`] wraps an
//! [`Fs`] (a [`SimFs`] for the crash tests, `StdFs` for the speed report)
//! and sees every operation the engine makes. The manifest format fixes the
//! names a roll touches (`MANIFEST-*`, `CURRENT.tmp`, `CURRENT`), and at
//! run time only a roll creates a `MANIFEST-*` file, so `TapFs` tells the
//! steps of a roll apart by file and operation:
//!
//! | step              | operation                                            |
//! |-------------------|------------------------------------------------------|
//! | `NewCreate`       | `create` of a `MANIFEST-*` while the store runs      |
//! | `NewAppend`       | the first `append` to it                             |
//! | `NewSync`         | the first `sync` of it                               |
//! | `NewSyncDir`      | the first `sync_dir(dir)` after `NewCreate`, before `TmpCreate` |
//! | `TmpCreate`       | `create` of `CURRENT.tmp`                            |
//! | `TmpAppend`       | the first `append` to `CURRENT.tmp`                  |
//! | `TmpSync`         | the first `sync` of `CURRENT.tmp`                    |
//! | `Rename`          | `rename(CURRENT.tmp, CURRENT)`                       |
//! | `RenameSyncDir`   | the first `sync_dir(dir)` after `Rename`             |
//! | `OldRemove`       | `remove` of the manifest `CURRENT` named at `NewCreate` |
//! | `OldRemoveSyncDir`| a `sync_dir(dir)` right after `OldRemove` (optional) |
//!
//! The classification is exact only when no other thread touches the store
//! directory during the roll: `Background::Inline` (or `Manual`). The step
//! tests use `Inline`; under `Threads` only the size, count and edit checks
//! below are used.
//!
//! A [`Target`] arms one action at the first occurrence of one step of the
//! first roll (of a class) after arming: a power cut during the operation
//! (`SimFs::cut_power_after(0)`, so the operation itself fails, a flush or
//! sync after its hand-over), a power cut right after it
//! (`SimFs::cut_power`), or an injected failure of that very operation
//! (`SimFs::fail_next` on its exact path, armed just before it runs, so the
//! `SimFs` failure semantics apply: a failed sync loses its pending writes,
//! a failed `sync_dir` drops the directory's pending operations).
//!
//! # What `TapFs` checks on every operation (`violations`)
//!
//! - **Bound** (acceptance 1): each edit appended while the store runs
//!   leaves its manifest at most `max(max_manifest_bytes, 2 × S) + E`
//!   bytes, where `E` is the edit's record and `S` is the manifest file's
//!   length right after its creation: its 64-byte header, record 0 (the
//!   snapshot) and the carry record of slice 030 (F1), if any (the slice's
//!   "Rulings on review round 1", 1). `TapFs` takes it as the file's length
//!   at its first sync, which `create_carrying` makes after writing all
//!   three.
//! - **Roll rule** (the same ruling): a roll starts only from a manifest
//!   that is due, at least `max(max_manifest_bytes, 2 × S)` bytes long with
//!   the same `S`. So a large carry cannot make every later edit roll: at
//!   most one roll per doubling. Equality is not flagged (ruling 3 of review
//!   round 1 leaves `>` against `>=` at the edge untested).
//! - **Count**: when the running store creates a `MANIFEST-*`, at most two
//!   exist (the old and the new).
//! - **No lost edit** (acceptance 3): `TapFs` replays every record the
//!   engine acknowledged (appended, then synced) with an independent decoder
//!   ([`Ver`]). An edit is appended only to the manifest `CURRENT` names.
//!   A rolled manifest, when first synced, holds a valid header with its
//!   own number and a snapshot in the pinned order (slice 039: `Identity`
//!   first, then `LogNumber`, `NextFile`, `LastSeq`, then `AddTable2` by
//!   `(level, number)`), and at
//!   most a carried proof after it ([`check_rolled_records`]). The snapshot
//!   equals the acknowledged version: same tables (level and metadata),
//!   `log_number` and `last_seq`, and a `next_file` at least the
//!   acknowledged one and above its own number ("`n` from `next_file`,
//!   which the snapshot records as used").
//! - A manifest `CURRENT` names is never removed.
//!
//! It also counts the bytes read from each file (acceptance 2).

#![allow(dead_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use gluon_storage::db::Background;
use gluon_storage::fs::{
    CrashKind, FileLock, Fs, ReadableFile, SimFs, SimOp, SimRng, WritableFile,
};
use gluon_storage::manifest::{Identity, VersionState};
use gluon_storage::{Db, Error, Options, WriteBatch};

pub const DIR: &str = "/db";
/// The smallest `max_manifest_bytes` an open accepts (slice 036).
pub const MIN_MAX_MANIFEST_BYTES: u64 = 64 << 10;
/// Manifest header length.
pub const HDR: usize = 64;
/// Edit record frame v1.
pub const FRAME: usize = 32;
const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
pub const CURRENT: &str = "CURRENT";
pub const CURRENT_TMP: &str = "CURRENT.tmp";

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

// ---------------------------------------------------------------------------
// Spec decoder (manifest.rs module docs), independent of manifest.rs

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// What a manifest records about one table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Meta {
    pub number: u64,
    pub size: u64,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub min_seq: u64,
    pub max_seq: u64,
    pub entries: u64,
    /// Slice 039 (tag 7): the table's nonce, uuid and shard (zero for a
    /// tag 4 table).
    pub nonce: u64,
    pub store_uuid: [u8; 16],
    pub origin_shard: u32,
}

/// One entry of an edit's tagged list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(u64),
    /// Tag 7 `AddTable2` (slice 039); `size` is `pages * 4096`.
    Add(u8, Meta),
    Remove(u8, u64),
    /// Tag 6 `Identity` (slice 039).
    Ident(Identity),
    /// Tag 4, M0's `AddTable`: replayed as an add, but no snapshot or carry
    /// may hold it (slice 039).
    Add4(u8, Meta),
}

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
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn uuid(&mut self) -> Result<[u8; 16], String> {
        Ok(self.take(16)?.try_into().unwrap())
    }
    fn varint(&mut self) -> Result<u64, String> {
        let mut v = 0u64;
        for i in 0..10 {
            let b = self.u8()?;
            v |= u64::from(b & 0x7F) << (7 * i);
            if b & 0x80 == 0 {
                return Ok(v);
            }
        }
        Err("varint too long".into())
    }
    fn bytes(&mut self) -> Result<Vec<u8>, String> {
        let n = usize::try_from(self.varint()?).map_err(|e| e.to_string())?;
        Ok(self.take(n)?.to_vec())
    }
}

/// Decodes one edit payload.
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
                    Meta {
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
                if r.u32()? != 0 {
                    return Err("Identity reserved field".into());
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
                Tag::Add(
                    level,
                    Meta {
                        number,
                        size: u64::from(pages) * 4096,
                        smallest,
                        largest,
                        min_seq,
                        max_seq,
                        entries,
                        nonce,
                        store_uuid,
                        origin_shard,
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

/// A manifest file, parsed strictly: every record complete and valid.
#[derive(Debug, Clone)]
pub struct ManImage {
    pub number: u64,
    pub nonce: u64,
    pub records: Vec<Rec>,
    pub len: usize,
}

impl ManImage {
    /// The bytes of the header and the snapshot record (record 0).
    pub fn snapshot_bytes(&self) -> usize {
        self.records.first().map_or(self.len, |r| r.end)
    }
    /// `S` of the bound and the roll rule (review round 1, ruling 1): the
    /// file's length right after its creation, that is the header, record 0
    /// and, when record 1 is a carried proof ([`is_carry`]), record 1.
    pub fn created_bytes(&self) -> usize {
        let Some(first) = self.records.first() else {
            return self.len;
        };
        match (self.records.get(1), Ver::from_tags(&first.tags)) {
            (Some(r1), Ok(snap)) if is_carry(&r1.tags, &snap) => r1.end,
            _ => first.end,
        }
    }
    /// The largest record after the snapshot, frame included (0 if none).
    pub fn largest_edit(&self) -> usize {
        self.records
            .iter()
            .skip(1)
            .map(|r| r.end - r.start)
            .max()
            .unwrap_or(0)
    }
}

/// Parses a whole manifest file as the writer left it.
pub fn parse_manifest(b: &[u8]) -> Result<ManImage, String> {
    if b.len() < HDR {
        return Err(format!("{} bytes, shorter than the header", b.len()));
    }
    if &b[..8] != b"GLUONMAN" {
        return Err("header magic".into());
    }
    if get_u32(b, 8) != 1 || get_u32(b, 12) != 0 {
        return Err("header version or flags".into());
    }
    if b[0x20..0x38].iter().any(|&x| x != 0) {
        return Err("header reserved bytes".into());
    }
    if xxh3(&b[..0x38], SEED_FILE) != get_u64(b, 0x38) {
        return Err("header checksum".into());
    }
    let number = get_u64(b, 0x10);
    let nonce = get_u64(b, 0x18);
    let mut records = Vec::new();
    let mut pos = HDR;
    while pos < b.len() {
        let index = records.len() as u64;
        let at = |w: &str| format!("record {index} at {pos}: {w}");
        if pos + FRAME > b.len() {
            return Err(at("frame cut short"));
        }
        if b[pos + 4] != 1 || b[pos + 5..pos + 8] != [0, 0, 0] {
            return Err(at("type or reserved bytes"));
        }
        if get_u64(b, pos + 8) != index {
            return Err(at(&format!("index {}", get_u64(b, pos + 8))));
        }
        let h = xxh3(&b[pos..pos + 16], nonce);
        if h != get_u64(b, pos + 16) {
            return Err(at("hcheck"));
        }
        let len = get_u32(b, pos) as usize;
        let end = pos + FRAME + len;
        if end > b.len() {
            return Err(at("payload cut short"));
        }
        if xxh3(&b[pos + FRAME..end], h) != get_u64(b, pos + 24) {
            return Err(at("pcheck"));
        }
        let tags = decode_payload(&b[pos + FRAME..end]).map_err(|e| at(&e))?;
        records.push(Rec {
            index,
            start: pos,
            end,
            tags,
        });
        pos = end;
    }
    Ok(ManImage {
        number,
        nonce,
        records,
        len: b.len(),
    })
}

/// The number `CURRENT` names, if its bytes are exactly what the format
/// says: `"MANIFEST-{n:016x}\n{h:016x}\n"`.
pub fn current_number(b: &[u8]) -> Option<u64> {
    if b.len() != 9 + 16 + 1 + 16 + 1 || !b.starts_with(b"MANIFEST-") {
        return None;
    }
    let hex = std::str::from_utf8(&b[9..25]).ok()?;
    if !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    let n = u64::from_str_radix(hex, 16).ok()?;
    let line = format!("MANIFEST-{n:016x}\n");
    let want = format!("{line}{:016x}\n", xxh3(line.as_bytes(), SEED_FILE));
    (want.as_bytes() == b).then_some(n)
}

pub fn manifest_name(n: u64) -> String {
    format!("MANIFEST-{n:016x}")
}

pub fn parse_manifest_name(name: &str) -> Option<u64> {
    let hex = name.strip_prefix("MANIFEST-")?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

pub fn parse_table_name(name: &str) -> Option<u64> {
    let hex = name.strip_suffix(".gtb")?;
    (hex.len() == 16)
        .then(|| u64::from_str_radix(hex, 16).ok())
        .flatten()
}

pub fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

/// The pinned order of a snapshot (decision 3, and slice 039): `Identity`,
/// `LogNumber`, `NextFile`, `LastSeq`, then `AddTable2` by strictly rising
/// `(level, number)`.
pub fn check_snapshot_order(tags: &[Tag]) -> Result<(), String> {
    match tags {
        [
            Tag::Ident(_),
            Tag::LogNumber(_),
            Tag::NextFile(_),
            Tag::LastSeq(_),
            rest @ ..,
        ] => {
            let mut prev: Option<(u8, u64)> = None;
            for t in rest {
                let Tag::Add(l, m) = t else {
                    return Err(format!("snapshot holds {t:?} after its header tags"));
                };
                if prev.is_some_and(|p| p >= (*l, m.number)) {
                    return Err(format!(
                        "snapshot AddTable ({l}, {}) not after {prev:?}",
                        m.number
                    ));
                }
                prev = Some((*l, m.number));
            }
            Ok(())
        }
        _ => Err(format!(
            "snapshot does not start Identity, LogNumber, NextFile, LastSeq: {:?}",
            tags.iter().take(4).collect::<Vec<_>>()
        )),
    }
}

/// Whether `tags` is a carried proof (slice 030, F1; the form
/// `ManifestWriter::create_carrying` writes): `AddTable(l, m)` then
/// `RemoveTable(l, m.number)` per table, none of them in `snapshot`.
pub fn is_carry(tags: &[Tag], snapshot: &Ver) -> bool {
    !tags.is_empty()
        && tags.len().is_multiple_of(2)
        && tags.chunks(2).all(|p| match p {
            [Tag::Add(l, m), Tag::Remove(l2, n)] => {
                l == l2 && m.number == *n && !snapshot.tables.contains_key(n)
            }
            _ => false,
        })
}

/// What a rolled manifest may hold before any edit is appended to it: the
/// snapshot, a valid header, and at most a carried proof after it.
///
/// The slice says a roll writes "a new manifest whose only record is a
/// snapshot"; a second record in the carry form of slice 030 (F1) is
/// accepted here too, because acceptance 3 ("no unreferenced table is
/// kept") may need it when compaction inputs still await deletion at the
/// roll. That point is left to the maintainer (see the test report).
pub fn check_rolled_records(img: &ManImage) -> Result<(), String> {
    let Some(first) = img.records.first() else {
        return Err("no snapshot record".into());
    };
    check_snapshot_order(&first.tags)?;
    let snap = Ver::from_tags(&first.tags)?;
    match img.records.len() {
        1 => Ok(()),
        2 if is_carry(&img.records[1].tags, &snap) => Ok(()),
        n => Err(format!(
            "{n} records before any edit; a roll writes the snapshot (and at most a carried \
             proof)"
        )),
    }
}

// ---------------------------------------------------------------------------
// The version model

/// A version as a replay of manifest records builds it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Ver {
    /// Table number to `(level, metadata)`.
    pub tables: BTreeMap<u64, (u8, Meta)>,
    pub log_number: u64,
    pub next_file: u64,
    pub last_seq: u64,
    /// Every table an acknowledged record removed (proven dead).
    pub removed: BTreeSet<u64>,
    /// Slice 039: the store's identity (zero until an `Identity` tag).
    pub identity: Identity,
}

impl Ver {
    /// Applies one record as replay does (decision 5 checks).
    pub fn apply(&mut self, tags: &[Tag]) -> Result<(), String> {
        for t in tags {
            match t {
                Tag::LogNumber(v) => self.log_number = *v,
                Tag::NextFile(v) => self.next_file = *v,
                Tag::LastSeq(v) => {
                    if *v < self.last_seq {
                        return Err(format!("last_seq goes back {} -> {v}", self.last_seq));
                    }
                    self.last_seq = *v;
                }
                Tag::Ident(id) => self.identity = *id,
                Tag::Add(l, m) | Tag::Add4(l, m) => {
                    if self.tables.contains_key(&m.number) {
                        return Err(format!("AddTable of existing table {}", m.number));
                    }
                    self.tables.insert(m.number, (*l, m.clone()));
                }
                Tag::Remove(l, n) => match self.tables.get(n) {
                    Some((at, _)) if at == l => {
                        self.tables.remove(n);
                        self.removed.insert(*n);
                    }
                    other => {
                        return Err(format!(
                            "RemoveTable of table {n} from L{l}, found {:?}",
                            other.map(|(l, _)| l)
                        ));
                    }
                },
            }
        }
        Ok(())
    }

    pub fn from_tags(tags: &[Tag]) -> Result<Ver, String> {
        let mut v = Ver::default();
        v.apply(tags)?;
        Ok(v)
    }

    pub fn from_state(s: &VersionState) -> Ver {
        let mut tables = BTreeMap::new();
        for (l, ts) in s.levels.iter().enumerate() {
            for m in ts {
                tables.insert(
                    m.number,
                    (
                        l as u8,
                        Meta {
                            number: m.number,
                            size: m.size,
                            smallest: m.smallest.clone(),
                            largest: m.largest.clone(),
                            min_seq: m.min_seq,
                            max_seq: m.max_seq,
                            entries: m.entries,
                            nonce: m.nonce,
                            store_uuid: m.store_uuid,
                            origin_shard: m.origin_shard,
                        },
                    ),
                );
            }
        }
        Ver {
            tables,
            log_number: s.log_number,
            next_file: s.next_file,
            last_seq: s.last_seq,
            removed: BTreeSet::new(),
            identity: s.identity,
        }
    }

    /// The table numbers, ascending.
    pub fn numbers(&self) -> BTreeSet<u64> {
        self.tables.keys().copied().collect()
    }

    /// `Ok` when `self` is the same version as `want`: the same tables at
    /// the same levels with the same metadata, the same `log_number` and
    /// `last_seq`, and a `next_file` at least `want`'s.
    pub fn same_as(&self, want: &Ver) -> Result<(), String> {
        let mut d = Vec::new();
        for (n, t) in &want.tables {
            match self.tables.get(n) {
                None => d.push(format!("table {n} (L{}) missing", t.0)),
                Some(g) if g != t => d.push(format!(
                    "table {n} differs: got L{} {:?}, want L{} {:?}",
                    g.0, g.1, t.0, t.1
                )),
                _ => {}
            }
        }
        for n in self.tables.keys() {
            if !want.tables.contains_key(n) {
                d.push(format!("table {n} is extra"));
            }
        }
        if self.log_number != want.log_number {
            d.push(format!(
                "log_number {} != {}",
                self.log_number, want.log_number
            ));
        }
        if self.last_seq != want.last_seq {
            d.push(format!("last_seq {} != {}", self.last_seq, want.last_seq));
        }
        if self.identity != want.identity {
            d.push(format!(
                "identity {:?} != {:?}",
                self.identity, want.identity
            ));
        }
        if self.next_file < want.next_file {
            d.push(format!(
                "next_file {} below {}",
                self.next_file, want.next_file
            ));
        }
        if d.is_empty() {
            Ok(())
        } else {
            Err(d.join("; "))
        }
    }
}

// ---------------------------------------------------------------------------
// TapFs

/// One step of a roll (module docs).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Step {
    NewCreate,
    NewAppend,
    NewSync,
    NewSyncDir,
    TmpCreate,
    TmpAppend,
    TmpSync,
    Rename,
    RenameSyncDir,
    OldRemove,
    OldRemoveSyncDir,
}

/// The steps every roll must run, in this order (the slice's "The order").
pub const REQUIRED_STEPS: [Step; 10] = [
    Step::NewCreate,
    Step::NewAppend,
    Step::NewSync,
    Step::NewSyncDir,
    Step::TmpCreate,
    Step::TmpAppend,
    Step::TmpSync,
    Step::Rename,
    Step::RenameSyncDir,
    Step::OldRemove,
];

/// Every step, the optional last one included.
pub const ALL_STEPS: [Step; 11] = [
    Step::NewCreate,
    Step::NewAppend,
    Step::NewSync,
    Step::NewSyncDir,
    Step::TmpCreate,
    Step::TmpAppend,
    Step::TmpSync,
    Step::Rename,
    Step::RenameSyncDir,
    Step::OldRemove,
    Step::OldRemoveSyncDir,
];

impl Step {
    /// Whether the step is a sync (a writer's `sync` or a `sync_dir`).
    pub fn is_sync(self) -> bool {
        matches!(
            self,
            Step::NewSync
                | Step::NewSyncDir
                | Step::TmpSync
                | Step::RenameSyncDir
                | Step::OldRemoveSyncDir
        )
    }

    pub fn required(self) -> bool {
        self != Step::OldRemoveSyncDir
    }

    fn sim_op(self) -> SimOp {
        match self {
            Step::NewCreate | Step::TmpCreate => SimOp::Create,
            Step::NewAppend | Step::TmpAppend => SimOp::Append,
            Step::NewSync | Step::TmpSync => SimOp::Sync,
            Step::NewSyncDir | Step::RenameSyncDir | Step::OldRemoveSyncDir => SimOp::SyncDir,
            Step::Rename => SimOp::Rename,
            Step::OldRemove => SimOp::Remove,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum When {
    /// The operation itself fails: power is cut as it runs.
    During,
    /// The operation completes, then power is cut.
    After,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Cut(When),
    Fail(io::ErrorKind),
}

/// What made the edit that triggered a roll.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Class {
    /// A flush's edit (no `RemoveTable`).
    Flush,
    /// A compaction's edit (removes tables).
    Compaction,
}

/// Where to act: at `step` of the first roll of `class` (any class if
/// `None`) after [`TapFs::arm`].
#[derive(Debug, Clone, Copy)]
pub struct Target {
    pub class: Option<Class>,
    pub step: Step,
    pub action: Action,
}

/// What [`TapFs`] did when its target fired.
#[derive(Debug, Clone)]
pub struct Fired {
    pub target: Target,
    pub class: Class,
    /// The acknowledged version when the target fired: the triggering edit
    /// was synced before the roll began, so this is the version every
    /// crash image must recover.
    pub acked: Ver,
    pub old: PathBuf,
    pub new: PathBuf,
}

/// One roll as `TapFs` saw it.
#[derive(Debug, Clone)]
pub struct RollRec {
    pub class: Class,
    pub old: PathBuf,
    pub new: PathBuf,
    /// The old manifest's length when the roll began, and its `S` (its
    /// length right after its creation), as this `TapFs` saw them (0 if it
    /// did not see the old manifest created).
    pub old_len: usize,
    pub old_s: usize,
    /// The first occurrence of each step, in the order they ran.
    pub steps: Vec<Step>,
    /// Tables in the acknowledged version when the roll began.
    pub tables: usize,
    /// With timing on: from the sync of the edit that triggered the roll to
    /// the removal of the old manifest.
    pub duration: Option<Duration>,
    t0: Option<Instant>,
}

impl RollRec {
    pub fn done(&self) -> bool {
        self.steps.contains(&Step::OldRemove)
    }

    /// `Ok` when every required step ran, in the required order.
    pub fn check_order(&self) -> Result<(), String> {
        let mut last = None;
        for s in REQUIRED_STEPS {
            let Some(i) = self.steps.iter().position(|&x| x == s) else {
                return Err(format!(
                    "roll never ran {s:?}; steps seen: {:?}",
                    self.steps
                ));
            };
            if last.is_some_and(|l| i < l) {
                return Err(format!("{s:?} ran out of order: {:?}", self.steps));
            }
            last = Some(i);
        }
        Ok(())
    }
}

#[derive(Debug, Default)]
struct File {
    bytes: Vec<u8>,
    synced: usize,
    /// The length at the first sync: header, snapshot and carry record, as
    /// `create_carrying` writes them before syncing (0 before that sync).
    created: usize,
    acked_records: usize,
    /// Created by a roll (not by an open).
    rolled: bool,
}

#[derive(Debug)]
struct St {
    runtime: bool,
    limit: u64,
    files: BTreeMap<PathBuf, File>,
    acked: Option<Ver>,
    max_edit: usize,
    edits: u64,
    last_edit_class: Class,
    rolls: Vec<RollRec>,
    active: Option<usize>,
    target: Option<Target>,
    armed_at: usize,
    fired: Option<Fired>,
    violations: Vec<String>,
    violation_count: u64,
    reads: BTreeMap<PathBuf, u64>,
    max_manifests: usize,
    timing: bool,
    last_edit_synced: Option<Instant>,
}

impl St {
    fn violate(&mut self, v: String) {
        self.violation_count += 1;
        if self.violations.len() < 8 {
            self.violations.push(v);
        }
    }
}

/// What to do around one operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Act {
    CutNow,
    CutAfter,
    Fail(SimOp, io::ErrorKind),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Create,
    Append,
    Sync,
    SyncDir,
    Rename,
    Remove,
}

/// An [`Fs`] that watches rolls; see the module docs.
#[derive(Clone)]
pub struct TapFs {
    inner: Arc<dyn Fs>,
    sim: Option<SimFs>,
    dir: PathBuf,
    st: Arc<Mutex<St>>,
}

impl fmt::Debug for TapFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TapFs").field("dir", &self.dir).finish()
    }
}

impl TapFs {
    /// A `TapFs` over `sim` for the store at `dir`, checking the bound for
    /// `max_manifest_bytes = limit`.
    pub fn over(sim: &SimFs, dir: &Path, limit: u64) -> TapFs {
        TapFs::new(Arc::new(sim.clone()), Some(sim.clone()), dir, limit)
    }

    /// Over any `Fs`; no target can fire without a `SimFs`.
    pub fn over_fs(inner: Arc<dyn Fs>, dir: &Path, limit: u64) -> TapFs {
        TapFs::new(inner, None, dir, limit)
    }

    fn new(inner: Arc<dyn Fs>, sim: Option<SimFs>, dir: &Path, limit: u64) -> TapFs {
        TapFs {
            inner,
            sim,
            dir: dir.to_path_buf(),
            st: Arc::new(Mutex::new(St {
                runtime: false,
                limit,
                files: BTreeMap::new(),
                acked: None,
                max_edit: 0,
                edits: 0,
                last_edit_class: Class::Flush,
                rolls: Vec::new(),
                active: None,
                target: None,
                armed_at: 0,
                fired: None,
                violations: Vec::new(),
                violation_count: 0,
                reads: BTreeMap::new(),
                max_manifests: 0,
                timing: false,
                last_edit_synced: None,
            })),
        }
    }

    pub fn fs(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// Marks the store as running (after its open returned): from now on a
    /// `MANIFEST-*` create is a roll.
    pub fn set_runtime(&self, on: bool) {
        lock(&self.st).runtime = on;
    }

    pub fn set_timing(&self, on: bool) {
        lock(&self.st).timing = on;
    }

    /// Arms `t` for the first matching roll from now on.
    pub fn arm(&self, t: Target) {
        let mut st = lock(&self.st);
        st.target = Some(t);
        st.armed_at = st.rolls.len();
        st.fired = None;
    }

    pub fn fired(&self) -> Option<Fired> {
        lock(&self.st).fired.clone()
    }

    /// The armed target's roll finished (or a later roll began) without
    /// the target's step: the steps that roll ran.
    pub fn target_missed(&self) -> Option<Vec<Step>> {
        let st = lock(&self.st);
        let t = st.target?;
        if st.fired.is_some() {
            return None;
        }
        let rolls = &st.rolls[st.armed_at.min(st.rolls.len())..];
        let i = rolls
            .iter()
            .position(|r| t.class.is_none_or(|c| c == r.class))?;
        let finished = rolls[i].done() || i + 1 < rolls.len();
        finished.then(|| rolls[i].steps.clone())
    }

    pub fn rolls(&self) -> Vec<RollRec> {
        lock(&self.st).rolls.clone()
    }

    pub fn violations(&self) -> Vec<String> {
        let st = lock(&self.st);
        let mut v = st.violations.clone();
        if st.violation_count > v.len() as u64 {
            v.push(format!("... {} violations in all", st.violation_count));
        }
        v
    }

    /// Panics with every violation, if any.
    pub fn assert_clean(&self, ctx: &str) {
        let v = self.violations();
        assert!(v.is_empty(), "{ctx}: {}", v.join("\n  "));
    }

    pub fn acked(&self) -> Option<Ver> {
        lock(&self.st).acked.clone()
    }

    /// The largest edit record appended while the store ran.
    pub fn max_edit(&self) -> usize {
        lock(&self.st).max_edit
    }

    /// Edits appended while the store ran.
    pub fn edits(&self) -> u64 {
        lock(&self.st).edits
    }

    /// The most `MANIFEST-*` files seen at once (at a runtime create).
    pub fn max_manifests(&self) -> usize {
        lock(&self.st).max_manifests
    }

    /// The length of the manifest `CURRENT` names, as this process wrote it.
    pub fn current_len(&self) -> Option<usize> {
        let cur = self.current_path()?;
        lock(&self.st).files.get(&cur).map(|f| f.bytes.len())
    }

    pub fn reset_reads(&self) {
        lock(&self.st).reads.clear();
    }

    /// Bytes read from files whose path `pred` accepts.
    pub fn bytes_read(&self, pred: impl Fn(&Path) -> bool) -> u64 {
        lock(&self.st)
            .reads
            .iter()
            .filter(|(p, _)| pred(p))
            .map(|(_, n)| *n)
            .sum()
    }

    /// The manifest `CURRENT` names, read through the inner fs (not
    /// counted).
    pub fn current_path(&self) -> Option<PathBuf> {
        let b = self.inner.read_all(&self.dir.join(CURRENT)).ok()?;
        current_number(&b).map(|n| self.dir.join(manifest_name(n)))
    }

    fn manifests_in_dir(&self) -> usize {
        self.inner
            .list(&self.dir)
            .unwrap_or_default()
            .iter()
            .filter(|n| parse_manifest_name(n).is_some())
            .count()
    }

    fn is_dir(&self, p: &Path) -> bool {
        p == self.dir
    }

    fn tmp(&self) -> PathBuf {
        self.dir.join(CURRENT_TMP)
    }

    /// Classifies the operation, records its step, and decides the action.
    fn before(&self, op: Op, path: &Path, from: Option<&Path>) -> Option<Act> {
        let mut st = lock(&self.st);
        if !st.runtime {
            return None;
        }
        // A roll ends at the first operation after its old manifest's
        // removal that is not the optional directory sync.
        if let Some(i) = st.active
            && st.rolls[i].done()
            && !(op == Op::SyncDir
                && self.is_dir(path)
                && !st.rolls[i].steps.contains(&Step::OldRemoveSyncDir))
        {
            st.active = None;
        }
        let step = match op {
            Op::Create if is_manifest(path) => {
                if let Some(i) = st.active {
                    let r = &st.rolls[i];
                    let v = format!(
                        "a roll creates {} while the roll to {} has not finished ({:?})",
                        path.display(),
                        r.new.display(),
                        r.steps
                    );
                    st.violate(v);
                }
                let old = self.current_path().unwrap_or_default();
                let tables = st.acked.as_ref().map_or(0, |v| v.tables.len());
                let t0 = st.last_edit_synced;
                let class = st.last_edit_class;
                let (old_len, old_s) = st
                    .files
                    .get(&old)
                    .map_or((0, 0), |f| (f.bytes.len(), f.created));
                let due = st.limit.max(2 * old_s as u64);
                if old_s > 0 && (old_len as u64) < due {
                    let v = format!(
                        "a roll from {} at {old_len} B, below max({}, 2 x S = 2 x {old_s}) = \
                         {due}: the manifest was not due",
                        old.display(),
                        st.limit
                    );
                    st.violate(v);
                }
                st.rolls.push(RollRec {
                    class,
                    old,
                    new: path.to_path_buf(),
                    old_len,
                    old_s,
                    steps: Vec::new(),
                    tables,
                    duration: None,
                    t0,
                });
                st.active = Some(st.rolls.len() - 1);
                Some(Step::NewCreate)
            }
            _ => {
                let i = st.active?;
                let r = &st.rolls[i];
                let has = |s: Step| r.steps.contains(&s);
                match op {
                    Op::Create if path == self.tmp() => Some(Step::TmpCreate),
                    Op::Append if path == r.new => Some(Step::NewAppend),
                    Op::Append if path == self.tmp() => Some(Step::TmpAppend),
                    Op::Sync if path == r.new => Some(Step::NewSync),
                    Op::Sync if path == self.tmp() => Some(Step::TmpSync),
                    Op::Rename
                        if from == Some(self.tmp().as_path()) && path == self.dir.join(CURRENT) =>
                    {
                        Some(Step::Rename)
                    }
                    Op::Remove if path == r.old => Some(Step::OldRemove),
                    Op::SyncDir if self.is_dir(path) => {
                        if has(Step::OldRemove) {
                            Some(Step::OldRemoveSyncDir)
                        } else if has(Step::Rename) {
                            (!has(Step::RenameSyncDir)).then_some(Step::RenameSyncDir)
                        } else if !has(Step::TmpCreate) {
                            (!has(Step::NewSyncDir)).then_some(Step::NewSyncDir)
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            }
        }?;
        let i = st.active?;
        if st.rolls[i].steps.contains(&step) {
            return None;
        }
        st.rolls[i].steps.push(step);
        // The target: the first roll of its class since arming.
        let t = st.target?;
        if st.fired.is_some() {
            return None;
        }
        let first = (st.armed_at..st.rolls.len())
            .find(|&j| t.class.is_none_or(|c| c == st.rolls[j].class))?;
        if first != i || t.step != step {
            return None;
        }
        let r = &st.rolls[i];
        let fired = Fired {
            target: t,
            class: r.class,
            acked: st.acked.clone().unwrap_or_default(),
            old: r.old.clone(),
            new: r.new.clone(),
        };
        st.fired = Some(fired);
        drop(st);
        let act = match t.action {
            Action::Cut(When::During) => Act::CutNow,
            Action::Cut(When::After) => Act::CutAfter,
            Action::Fail(kind) => Act::Fail(step.sim_op(), kind),
        };
        let sim = self.sim.as_ref().expect("a target needs a SimFs");
        match act {
            Act::CutNow => sim.cut_power_after(0),
            Act::CutAfter => {}
            Act::Fail(sop, kind) => {
                let a = path.to_path_buf();
                let b = from.map(Path::to_path_buf);
                sim.fail_next(sop, move |p| p == a || b.as_deref() == Some(p), kind, 1);
            }
        }
        Some(act)
    }

    fn after(&self, act: Option<Act>, ok: bool) {
        if act == Some(Act::CutAfter)
            && ok
            && let Some(sim) = &self.sim
        {
            sim.cut_power();
        }
    }

    fn on_create(&self, path: &Path) {
        if !is_manifest(path) {
            return;
        }
        let runtime = lock(&self.st).runtime;
        let count = if runtime { self.manifests_in_dir() } else { 0 };
        let mut st = lock(&self.st);
        st.files.insert(
            path.to_path_buf(),
            File {
                rolled: runtime,
                ..File::default()
            },
        );
        if runtime {
            st.max_manifests = st.max_manifests.max(count);
            if count > 2 {
                st.violate(format!(
                    "{count} MANIFEST-* files exist after creating {}",
                    path.display()
                ));
            }
        }
    }

    fn on_append(&self, path: &Path, data: &[u8]) {
        if !is_manifest(path) {
            return;
        }
        let current = self.current_path();
        let mut st = lock(&self.st);
        let runtime = st.runtime;
        let limit = st.limit;
        let f = st.files.entry(path.to_path_buf()).or_default();
        let edit = f.synced > 0;
        f.bytes.extend_from_slice(data);
        if !(runtime && edit) {
            return;
        }
        let len = f.bytes.len();
        // S: the length right after creation (module docs). The fallback,
        // header and record 0, is for a file whose first sync this `TapFs`
        // did not see; an edit is only counted after a sync, so it is not
        // used.
        let snap = if f.created > 0 {
            f.created
        } else if len >= HDR + 4 {
            HDR + FRAME + get_u32(&f.bytes, HDR) as usize
        } else {
            len
        };
        let class = match data.get(FRAME..).map(decode_payload) {
            Some(Ok(tags)) if tags.iter().any(|t| matches!(t, Tag::Remove(..))) => {
                Class::Compaction
            }
            _ => Class::Flush,
        };
        st.last_edit_class = class;
        st.edits += 1;
        st.max_edit = st.max_edit.max(data.len());
        let bound = limit.max(2 * snap as u64) + data.len() as u64;
        if len as u64 > bound {
            st.violate(format!(
                "{} is {len} B after an edit of {} B: above max({limit}, 2 x {snap}) + {} = \
                 {bound} (no roll)",
                path.display(),
                data.len(),
                data.len()
            ));
        }
        if current.as_deref() != Some(path) {
            st.violate(format!(
                "an edit was appended to {} while CURRENT names {current:?}",
                path.display()
            ));
        }
    }

    fn on_sync(&self, path: &Path) {
        if !is_manifest(path) {
            return;
        }
        let mut st = lock(&self.st);
        let timing = st.timing;
        let Some(f) = st.files.get_mut(path) else {
            return;
        };
        if f.synced == 0 {
            f.created = f.bytes.len();
        }
        f.synced = f.bytes.len();
        let rolled = f.rolled;
        let first = f.acked_records;
        let parsed = parse_manifest(&f.bytes);
        if let Ok(img) = &parsed {
            f.acked_records = img.records.len();
        }
        let img = match parsed {
            Ok(i) => i,
            Err(e) => {
                st.violate(format!("{}: {e}", path.display()));
                return;
            }
        };
        let name_n = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(parse_manifest_name);
        if first == 0 && name_n != Some(img.number) {
            st.violate(format!(
                "{} has header number {}",
                path.display(),
                img.number
            ));
        }
        let mut new_edit = false;
        for rec in &img.records[first..] {
            if rec.index == 0 {
                if let Err(e) = check_snapshot_order(&rec.tags) {
                    st.violate(format!("{}: {e}", path.display()));
                }
                let snap = match Ver::from_tags(&rec.tags) {
                    Ok(v) => v,
                    Err(e) => {
                        st.violate(format!("{} snapshot: {e}", path.display()));
                        continue;
                    }
                };
                if rolled {
                    if let Err(e) = check_rolled_records(&img) {
                        st.violate(format!("rolled manifest {}: {e}", path.display()));
                    }
                    if snap.next_file <= img.number {
                        st.violate(format!(
                            "rolled manifest {} records next_file {}, not above its own number",
                            path.display(),
                            snap.next_file
                        ));
                    }
                    if snap.tables.contains_key(&img.number) {
                        st.violate(format!(
                            "rolled manifest number {} is a table's number",
                            img.number
                        ));
                    }
                    match &st.acked {
                        Some(acked) => {
                            if let Err(e) = snap.same_as(acked) {
                                st.violate(format!(
                                    "rolled snapshot {} is not the acknowledged version: {e}",
                                    path.display()
                                ));
                            }
                        }
                        None => st.violate("a roll before any acknowledged version".into()),
                    }
                    // The version is unchanged. Its `next_file` stays the
                    // acknowledged one: the snapshot's is higher only by the
                    // roll's own number, and a crash before the switch
                    // recovers the old manifest's.
                    let prev = st.acked.as_ref().map(|a| (a.removed.clone(), a.next_file));
                    let mut v = snap;
                    if let Some((removed, next_file)) = prev {
                        v.removed = removed;
                        v.next_file = next_file;
                    }
                    st.acked = Some(v);
                } else {
                    st.acked = Some(snap);
                }
            } else {
                new_edit = true;
                let r = match st.acked.as_mut() {
                    Some(v) => v.apply(&rec.tags),
                    None => Err("an edit before any snapshot".into()),
                };
                if let Err(e) = r {
                    st.violate(format!("{} record {}: {e}", path.display(), rec.index));
                }
            }
        }
        if timing && new_edit {
            st.last_edit_synced = Some(Instant::now());
        }
    }

    fn on_remove(&self, path: &Path) {
        if !is_manifest(path) {
            return;
        }
        let mut st = lock(&self.st);
        st.files.remove(path);
        if let Some(i) = st.active
            && st.rolls[i].old == path
        {
            let r = &mut st.rolls[i];
            if let Some(t0) = r.t0 {
                r.duration = Some(t0.elapsed());
            }
        }
    }

    fn check_remove(&self, path: &Path) {
        if !is_manifest(path) || !lock(&self.st).runtime {
            return;
        }
        if self.current_path().as_deref() == Some(path) {
            lock(&self.st).violate(format!(
                "the running store removes {}, which CURRENT names",
                path.display()
            ));
        }
    }

    fn count_read(&self, path: &Path, n: usize) {
        *lock(&self.st).reads.entry(path.to_path_buf()).or_default() += n as u64;
    }
}

struct TapWritable {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    tap: TapFs,
}

impl fmt::Debug for TapWritable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TapWritable")
            .field("path", &self.path)
            .finish()
    }
}

impl WritableFile for TapWritable {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let act = self.tap.before(Op::Append, &self.path, None);
        let r = self.inner.append(data);
        self.tap.after(act, r.is_ok());
        r?;
        self.tap.on_append(&self.path, data);
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        let act = self.tap.before(Op::Sync, &self.path, None);
        let r = self.inner.sync();
        self.tap.after(act, r.is_ok());
        r?;
        self.tap.on_sync(&self.path);
        Ok(())
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

struct TapReadable {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    tap: TapFs,
}

impl fmt::Debug for TapReadable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TapReadable")
            .field("path", &self.path)
            .finish()
    }
}

impl ReadableFile for TapReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.tap.count_read(&self.path, buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for TapFs {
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
        let act = self.before(Op::Create, path, None);
        let r = self.inner.create(path);
        self.after(act, r.is_ok());
        let inner = r?;
        self.on_create(path);
        Ok(Box::new(TapWritable {
            inner,
            path: path.to_path_buf(),
            tap: self.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        Ok(Arc::new(TapReadable {
            inner,
            path: path.to_path_buf(),
            tap: self.clone(),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        let act = self.before(Op::Rename, to, Some(from));
        let r = self.inner.rename(from, to);
        self.after(act, r.is_ok());
        r
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.check_remove(path);
        let act = self.before(Op::Remove, path, None);
        let r = self.inner.remove(path);
        self.after(act, r.is_ok());
        r?;
        self.on_remove(path);
        Ok(())
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        let act = self.before(Op::SyncDir, dir, None);
        let r = self.inner.sync_dir(dir);
        self.after(act, r.is_ok());
        r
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

// ---------------------------------------------------------------------------
// Store helpers

/// Small tables and levels so that flushes and compactions are frequent;
/// a memtable large enough that only `Db::flush` flushes; no reserve file.
pub fn roll_opts(background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 512;
    o.table_bytes = 4096;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 16 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 0;
    o.background = background;
    o.reserve_bytes = Some(0);
    o.max_manifest_bytes = MIN_MAX_MANIFEST_BYTES;
    o
}

/// Opens the store at [`DIR`] through a new `TapFs` over `sim`, and marks
/// it running.
pub fn open_tap(sim: &SimFs, opts: &Options) -> gluon_storage::Result<(TapFs, Db)> {
    let tap = TapFs::over(sim, Path::new(DIR), opts.max_manifest_bytes);
    let db = Db::open(tap.fs(), Path::new(DIR), opts.clone())?;
    tap.set_runtime(true);
    Ok((tap, db))
}

pub fn open_plain(sim: &SimFs, opts: &Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(sim.clone()), Path::new(DIR), opts.clone())
}

/// The names in `dir` of `fs` (empty if missing).
pub fn names(fs: &dyn Fs, dir: &Path) -> Vec<String> {
    fs.list(dir).unwrap_or_default()
}

/// The `MANIFEST-*` names in the store directory.
pub fn manifest_names(fs: &dyn Fs) -> Vec<String> {
    names(fs, Path::new(DIR))
        .into_iter()
        .filter(|n| parse_manifest_name(n).is_some())
        .collect()
}

/// The table numbers in the store directory.
pub fn table_numbers(fs: &dyn Fs) -> BTreeSet<u64> {
    names(fs, Path::new(DIR))
        .iter()
        .filter_map(|n| parse_table_name(n))
        .collect()
}

/// The manifest `CURRENT` names on `fs`, parsed.
pub fn current_manifest(fs: &dyn Fs) -> Result<(u64, ManImage), String> {
    let dir = Path::new(DIR);
    let cur = fs
        .read_all(&dir.join(CURRENT))
        .map_err(|e| format!("reading CURRENT: {e}"))?;
    let n = current_number(&cur).ok_or("CURRENT is malformed")?;
    let b = fs
        .read_all(&dir.join(manifest_name(n)))
        .map_err(|e| format!("reading {}: {e}", manifest_name(n)))?;
    Ok((n, parse_manifest(&b)?))
}

/// `Ok` when exactly one `MANIFEST-*` exists and `CURRENT` names it.
pub fn one_manifest(fs: &dyn Fs) -> Result<(), String> {
    let m = manifest_names(fs);
    let (n, _) = current_manifest(fs)?;
    if m != [manifest_name(n)] {
        return Err(format!(
            "manifests {m:?}, CURRENT names {}",
            manifest_name(n)
        ));
    }
    Ok(())
}

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        k.escape_ascii().to_string()
    }
}

pub fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

/// `Ok` when the store holds exactly `m`.
pub fn check_data(db: &Db, m: &Model) -> Result<(), String> {
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    let want = pairs(m);
    if got == want {
        return Ok(());
    }
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        if g != w {
            return Err(format!(
                "pair {i}: got {} ({} B), want {} ({} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            ));
        }
    }
    Err(format!("got {} pairs, want {}", got.len(), want.len()))
}

// ---------------------------------------------------------------------------
// Workload

/// Keys whose size makes a flush's edit large (its `AddTable` carries the
/// table's smallest and largest keys), so a 64 KiB manifest rolls every few
/// dozen flushes: the empty key, `FF` keys up to the 1 KiB maximum, and
/// keys of 1 to 900 bytes.
pub fn big_universe(seed: u64) -> Vec<Vec<u8>> {
    let mut r = SimRng::new(seed ^ 0x3600_0036);
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        vec![0xFF],
        vec![0xFF; 64],
        vec![0xFF; 1024],
        vec![0x00; 600],
    ];
    for i in 0..24 {
        let mut k = format!("key{i:03}-").into_bytes();
        let pad = if r.chance(1, 3) {
            r.below(16)
        } else {
            200 + r.below(700)
        };
        k.resize(k.len() + pad as usize, b'a' + (i % 26) as u8);
        u.push(k);
    }
    u
}

/// Short keys: small edits, many per roll.
pub fn small_universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![b"".to_vec(), vec![0xFF], vec![0xFF; 8], vec![0xFF; 1024]];
    for i in 0..120 {
        u.push(format!("k{i:04}").into_bytes());
    }
    u
}

/// The call of a workload round that failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Call {
    Write,
    Flush,
    Compact,
}

/// A seeded workload: each round writes a batch of 1 to 3 ops, flushes,
/// and every `compact_every` rounds compacts. The model holds every write
/// that returned `Ok`.
pub struct Work {
    pub u: Vec<Vec<u8>>,
    pub model: Model,
    pub rounds: u64,
    /// Sync every write (the crash tests: the model is then exact after any
    /// crash).
    pub sync: bool,
    pub compact_every: u64,
}

impl Work {
    pub fn new(u: Vec<Vec<u8>>, sync: bool) -> Work {
        Work {
            u,
            model: Model::new(),
            rounds: 0,
            sync,
            compact_every: 8,
        }
    }

    fn value(rng: &mut SimRng) -> Vec<u8> {
        let n = match rng.below(12) {
            0 => 0,
            1 => 100 + rng.below(300),
            _ => 1 + rng.below(32),
        };
        (0..n).map(|_| rng.next_u64() as u8).collect()
    }

    /// One batch, applied to the model if the write returns `Ok`.
    pub fn write(&mut self, db: &Db, rng: &mut SimRng) -> gluon_storage::Result<()> {
        let mut b = WriteBatch::new();
        let mut after = self.model.clone();
        for _ in 0..1 + rng.below(3) {
            let k = self.u[rng.below(self.u.len() as u64) as usize].clone();
            if rng.chance(4, 5) {
                let v = Work::value(rng);
                b.put(&k, &v);
                after.insert(k, v);
            } else {
                b.delete(&k);
                after.remove(&k);
            }
        }
        db.write(&b, self.sync)?;
        self.model = after;
        Ok(())
    }

    /// One round: a write, a flush, and every `compact_every` rounds a
    /// compaction.
    pub fn round(&mut self, db: &Db, rng: &mut SimRng) -> Result<(), (Call, Error)> {
        self.rounds += 1;
        self.write(db, rng).map_err(|e| (Call::Write, e))?;
        db.flush().map_err(|e| (Call::Flush, e))?;
        if self.rounds.is_multiple_of(self.compact_every) {
            db.compact().map_err(|e| (Call::Compact, e))?;
        }
        Ok(())
    }
}

/// How a run toward an armed target ended.
#[derive(Debug)]
pub enum Until {
    /// The target fired; the call it fired in returned this.
    Fired(Fired, Result<(), (Call, String)>),
    /// The target's roll finished without its step: the steps it ran.
    Missed(Vec<Step>),
}

/// Runs rounds until `tap`'s target fires or its roll is missed. Panics
/// after `max_rounds` with no roll of the target's class: that is the red
/// state before slice 036 (the manifest only grows).
pub fn run_until(
    db: &Db,
    tap: &TapFs,
    work: &mut Work,
    rng: &mut SimRng,
    max_rounds: u64,
    ctx: &str,
) -> Until {
    for _ in 0..max_rounds {
        let r = work.round(db, rng);
        if let Some(f) = tap.fired() {
            return Until::Fired(f, r.map_err(|(c, e)| (c, e.to_string())));
        }
        if let Err((c, e)) = r {
            panic!(
                "{ctx}: {c:?} failed with no target fired: {e}; violations: {:?}",
                tap.violations()
            );
        }
        if let Some(steps) = tap.target_missed() {
            return Until::Missed(steps);
        }
    }
    panic!(
        "{ctx}: no manifest roll reached the target within {max_rounds} rounds ({} rolls seen, \
         the current manifest is {:?} B, max_manifest_bytes {}, {} edits appended); \
         first violations: {:?}",
        tap.rolls().len(),
        tap.current_len(),
        MIN_MAX_MANIFEST_BYTES,
        tap.edits(),
        tap.violations().iter().take(2).collect::<Vec<_>>()
    );
}

// ---------------------------------------------------------------------------
// Crashes

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    PowerLoss,
    Process,
    ProcessThenPowerLoss,
}

pub const ENDS: [End; 3] = [End::PowerLoss, End::Process, End::ProcessThenPowerLoss];

pub fn crash_image(fs: &SimFs, end: End, rng: &mut SimRng) -> SimFs {
    match end {
        End::PowerLoss => fs.crash(CrashKind::PowerLoss, rng),
        End::Process => fs.crash(CrashKind::Process, rng),
        End::ProcessThenPowerLoss => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}
