//! Manifest and versions (`the design notes` §P4): a durable,
//! replayable record of which tables exist at which level, plus
//! `log_number`, `next_file` and `last_seq`.
//!
//! The items are `pub` (in a `#[doc(hidden)]` module) only so that the
//! integration tests can reach them; they are not part of the public API.
//!
//! `Version` (with `Arc<TableHandle>` per level) is not here: it needs open
//! tables, which belong to the engine slice.
//!
//! # Format
//!
//! ```text
//! HEADER (64 bytes)
//! 0x00 "GLUONMAN"  0x08 u32 version=1  0x0C u32 flags=0
//! 0x10 u64 manifest number (must equal the number CURRENT names)
//! 0x18 zero up to 0x38
//! 0x38 u64 XXH3-64(bytes 0x00..0x38, SEED_FILE)
//!
//! EDIT RECORD
//! 0x00 u32 len (payload bytes)  0x04 u8 type=1  0x05 3 zero bytes
//! 0x08 u64 checksum = XXH3-64(len ‖ type ‖ payload, seed = previous record's
//!      checksum, or the header checksum for the first record)
//! 0x10 payload: (u8 tag, fields)* until the payload ends
//!      1 LogNumber u64 | 2 NextFile u64 | 3 LastSeq u64
//!      4 AddTable u8 level, u64 number, u64 size, bytes smallest,
//!        bytes largest, u64 min_seq, u64 max_seq, u64 entries
//!      5 RemoveTable u8 level, u64 number
//!      (u64 little-endian; bytes = canonical LEB128 length, then the bytes)
//!
//! CURRENT
//! "MANIFEST-{n:016x}\n{h:016x}\n", h = XXH3-64("MANIFEST-{n:016x}\n", SEED_FILE)
//! ```
//!
//! A new manifest holds exactly one record, the snapshot: `LogNumber`,
//! `NextFile`, `LastSeq`, then one `AddTable` per table sorted by (level,
//! number). Later records are the edits, in append order.
//!
//! # Recovery rules
//!
//! - `CURRENT`, the header and every record before the last are exact: any
//!   damage is `Corruption`.
//! - Each record is one append, synced before the next is written, so only
//!   the last record can be torn by a power loss. A damaged record is taken
//!   as the torn tail only if no valid record follows it anywhere in the
//!   file (see [`damaged_before_tail`] for the one case this cannot see);
//!   otherwise it is `Corruption`.
//! - A record whose checksum verifies but whose type, reserved bytes or
//!   payload are invalid is `Corruption`, even at the tail: a torn write
//!   cannot produce a valid checksum.
//! - The snapshot record must be intact: a manifest with no valid record is
//!   `Corruption` (`create` never installs one).
//! - Replay starts from `VersionState::default()` and validates each edit
//!   (see [`Replay::apply`]).
//!
//! Recovery reads only; it never deletes, renames or writes anything.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::coding::{
    Reader, SEED_FILE, get_u32, get_u64, put_bytes, put_u32, put_u64, xxh3, xxh3_parts,
};
use crate::error::{Error, Result};
use crate::fs::{Fs, WritableFile};
use crate::key::Seq;

/// Header magic.
const MAGIC: &[u8; 8] = b"GLUONMAN";
/// Header format version.
const VERSION: u32 = 1;
/// Header length.
const HEADER_LEN: usize = 64;
/// Offset of the header checksum.
const HEADER_CK: usize = 0x38;
/// Edit record frame: `u32 len, u8 type, 3 zero bytes, u64 checksum`.
const FRAME: usize = 16;
/// The only record type.
const RECORD_EDIT: u8 = 1;

const TAG_LOG_NUMBER: u8 = 1;
const TAG_NEXT_FILE: u8 = 2;
const TAG_LAST_SEQ: u8 = 3;
const TAG_ADD_TABLE: u8 = 4;
const TAG_REMOVE_TABLE: u8 = 5;

const CURRENT: &str = "CURRENT";
const CURRENT_TMP: &str = "CURRENT.tmp";
/// `"MANIFEST-" + 16 hex + "\n"`.
const CURRENT_LINE_LEN: usize = 9 + 16 + 1;
/// The line, then 16 hex digits and `"\n"`.
const CURRENT_LEN: usize = CURRENT_LINE_LEN + 16 + 1;

/// What the manifest records about one table file.
///
/// Placeholder until slice 002's `table::TableMeta` merges; the maintainer
/// unifies the two. `smallest` and `largest` are user keys.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableMeta {
    pub number: u64,
    pub size: u64,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub entries: u64,
}

/// The state a manifest records: tables per level (index = level), plus the
/// WAL floor, the file-number counter and the last sequence number.
///
/// [`recover`] returns L0 newest (highest number) first and deeper levels
/// sorted by `(smallest, number)`; it has no empty trailing levels.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct VersionState {
    /// `levels[l]` holds the tables of level `l`.
    pub levels: Vec<Vec<TableMeta>>,
    pub log_number: u64,
    pub next_file: u64,
    pub last_seq: Seq,
}

/// One entry of an edit's tagged list.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(Seq),
    AddTable(u8, TableMeta),
    RemoveTable(u8, u64),
}

/// One manifest edit: a tagged list, encoded in the order the builder
/// methods were called.
#[derive(Debug, Clone, Default)]
pub struct VersionEdit {
    tags: Vec<Tag>,
}

impl VersionEdit {
    /// An empty edit.
    pub fn new() -> Self {
        Self::default()
    }

    /// Tag 1: `LogNumber`.
    pub fn log_number(&mut self, number: u64) -> &mut Self {
        self.tags.push(Tag::LogNumber(number));
        self
    }

    /// Tag 2: `NextFile`.
    pub fn next_file(&mut self, number: u64) -> &mut Self {
        self.tags.push(Tag::NextFile(number));
        self
    }

    /// Tag 3: `LastSeq`.
    pub fn last_seq(&mut self, seq: Seq) -> &mut Self {
        self.tags.push(Tag::LastSeq(seq));
        self
    }

    /// Tag 4: `AddTable`.
    pub fn add_table(&mut self, level: u8, meta: TableMeta) -> &mut Self {
        self.tags.push(Tag::AddTable(level, meta));
        self
    }

    /// Tag 5: `RemoveTable`.
    pub fn remove_table(&mut self, level: u8, number: u64) -> &mut Self {
        self.tags.push(Tag::RemoveTable(level, number));
        self
    }
}

// ---------------------------------------------------------------------------
// Encoding.
// ---------------------------------------------------------------------------

fn encode_payload(tags: &[Tag]) -> Vec<u8> {
    let mut p = Vec::new();
    for t in tags {
        match t {
            Tag::LogNumber(v) => {
                p.push(TAG_LOG_NUMBER);
                put_u64(&mut p, *v);
            }
            Tag::NextFile(v) => {
                p.push(TAG_NEXT_FILE);
                put_u64(&mut p, *v);
            }
            Tag::LastSeq(v) => {
                p.push(TAG_LAST_SEQ);
                put_u64(&mut p, *v);
            }
            Tag::AddTable(level, m) => {
                p.push(TAG_ADD_TABLE);
                p.push(*level);
                put_u64(&mut p, m.number);
                put_u64(&mut p, m.size);
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
            }
            Tag::RemoveTable(level, n) => {
                p.push(TAG_REMOVE_TABLE);
                p.push(*level);
                put_u64(&mut p, *n);
            }
        }
    }
    p
}

fn decode_payload(p: &[u8]) -> Result<Vec<Tag>> {
    let mut r = Reader::new(p);
    let mut tags = Vec::new();
    while !r.is_empty() {
        let t = match r.u8()? {
            TAG_LOG_NUMBER => Tag::LogNumber(r.u64()?),
            TAG_NEXT_FILE => Tag::NextFile(r.u64()?),
            TAG_LAST_SEQ => Tag::LastSeq(r.u64()?),
            TAG_ADD_TABLE => {
                let level = r.u8()?;
                let number = r.u64()?;
                let size = r.u64()?;
                let smallest = r.bytes()?.to_vec();
                let largest = r.bytes()?.to_vec();
                let min_seq = r.u64()?;
                let max_seq = r.u64()?;
                let entries = r.u64()?;
                Tag::AddTable(
                    level,
                    TableMeta {
                        number,
                        size,
                        smallest,
                        largest,
                        min_seq,
                        max_seq,
                        entries,
                    },
                )
            }
            TAG_REMOVE_TABLE => {
                let level = r.u8()?;
                Tag::RemoveTable(level, r.u64()?)
            }
            other => {
                return Err(Error::corruption(format!(
                    "manifest: unknown edit tag {other}"
                )));
            }
        };
        tags.push(t);
    }
    Ok(tags)
}

/// The 64-byte header of manifest `number`.
fn header_bytes(number: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(MAGIC);
    put_u32(&mut h, VERSION);
    put_u32(&mut h, 0);
    put_u64(&mut h, number);
    h.resize(HEADER_CK, 0);
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

/// The checksum of a record with length bytes `len`, `rtype` and `payload`,
/// chained from `prev`.
fn record_checksum(len: &[u8], rtype: u8, payload: &[u8], prev: u64) -> u64 {
    xxh3_parts(&[len, &[rtype], payload], prev)
}

/// Appends one edit record with `payload`, chained from `prev`, to `out`;
/// returns its checksum.
fn encode_record(out: &mut Vec<u8>, payload: &[u8], prev: u64) -> Result<u64> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        Error::InvalidArgument(format!(
            "manifest edit of {} bytes does not fit a record",
            payload.len()
        ))
    })?;
    let len = len.to_le_bytes();
    let ck = record_checksum(&len, RECORD_EDIT, payload, prev);
    out.extend_from_slice(&len);
    out.push(RECORD_EDIT);
    out.extend_from_slice(&[0, 0, 0]);
    put_u64(out, ck);
    out.extend_from_slice(payload);
    Ok(ck)
}

fn current_line(number: u64) -> String {
    format!("MANIFEST-{number:016x}\n")
}

fn current_bytes(number: u64) -> Vec<u8> {
    let line = current_line(number);
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

/// Parses `CURRENT`; anything but the exact bytes `current_bytes` writes is
/// corruption.
fn parse_current(b: &[u8]) -> Result<u64> {
    let bad = || Error::corruption("CURRENT is malformed");
    if b.len() != CURRENT_LEN || !b.starts_with(b"MANIFEST-") {
        return Err(bad());
    }
    let hex = &b[9..25];
    if !hex.iter().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return Err(bad());
    }
    let hex = std::str::from_utf8(hex).map_err(|_| bad())?;
    let number = u64::from_str_radix(hex, 16).map_err(|_| bad())?;
    if b != current_bytes(number).as_slice() {
        return Err(Error::corruption("CURRENT checksum mismatch"));
    }
    Ok(number)
}

// ---------------------------------------------------------------------------
// Replay.
// ---------------------------------------------------------------------------

/// A version being replayed, indexed by table number (numbers are unique
/// across levels).
#[derive(Debug, Clone, Default)]
struct Replay {
    tables: BTreeMap<u64, (u8, TableMeta)>,
    log_number: u64,
    next_file: u64,
    last_seq: Seq,
}

impl Replay {
    /// Applies one edit's tags in order, all or nothing. Errors describe the
    /// invalid edit; the caller decides whether that is corruption (replay)
    /// or an invalid argument (writer).
    ///
    /// Checked (maintainer decision 5, in the form the frozen tests allow):
    /// - `RemoveTable` names a table that is at that level;
    /// - `AddTable` uses a number not present at any level;
    /// - `last_seq` does not go backwards across an edit. An edit is atomic,
    ///   so only its net effect is compared: `LastSeq(150), LastSeq(300)`
    ///   after 200 is valid.
    ///
    /// Not checked, because the frozen tests in `tests/manifest_crash.rs`
    /// write valid-by-them manifests that break them (reported to the
    /// maintainer): `next_file` or `log_number` going backwards, and a
    /// table number at or above `next_file`.
    fn apply(&mut self, tags: &[Tag]) -> std::result::Result<(), String> {
        let mut next = self.clone();
        for t in tags {
            match t {
                Tag::LogNumber(v) => next.log_number = *v,
                Tag::NextFile(v) => next.next_file = *v,
                Tag::LastSeq(v) => next.last_seq = *v,
                Tag::AddTable(level, m) => {
                    if let Some((l, _)) = next.tables.get(&m.number) {
                        return Err(format!(
                            "AddTable of table {} to L{level}, which already exists at L{l}",
                            m.number
                        ));
                    }
                    next.tables.insert(m.number, (*level, m.clone()));
                }
                Tag::RemoveTable(level, n) => match next.tables.get(n) {
                    Some((l, _)) if l == level => {
                        next.tables.remove(n);
                    }
                    Some((l, _)) => {
                        return Err(format!(
                            "RemoveTable of table {n} from L{level}, but it is at L{l}"
                        ));
                    }
                    None => {
                        return Err(format!("RemoveTable of missing table {n} from L{level}"));
                    }
                },
            }
        }
        if next.last_seq < self.last_seq {
            return Err(format!(
                "last_seq goes backwards from {} to {}",
                self.last_seq, next.last_seq
            ));
        }
        *self = next;
        Ok(())
    }

    /// The snapshot tags of a [`VersionState`], in the pinned order:
    /// `LogNumber`, `NextFile`, `LastSeq`, then `AddTable` by (level, number).
    fn snapshot_tags(v: &VersionState) -> Result<Vec<Tag>> {
        let mut tables = Vec::new();
        for (l, ts) in v.levels.iter().enumerate() {
            if ts.is_empty() {
                continue;
            }
            let level = u8::try_from(l).map_err(|_| {
                Error::InvalidArgument(format!("snapshot has tables at level {l}, above 255"))
            })?;
            tables.extend(ts.iter().map(|m| (level, m)));
        }
        tables.sort_by_key(|&(level, m)| (level, m.number));
        let mut tags = vec![
            Tag::LogNumber(v.log_number),
            Tag::NextFile(v.next_file),
            Tag::LastSeq(v.last_seq),
        ];
        tags.extend(tables.into_iter().map(|(l, m)| Tag::AddTable(l, m.clone())));
        Ok(tags)
    }

    fn state(&self) -> VersionState {
        let depth = self
            .tables
            .values()
            .map(|(l, _)| usize::from(*l) + 1)
            .max()
            .unwrap_or(0);
        let mut levels: Vec<Vec<TableMeta>> = vec![Vec::new(); depth];
        for (l, m) in self.tables.values() {
            levels[usize::from(*l)].push(m.clone());
        }
        for (l, ts) in levels.iter_mut().enumerate() {
            if l == 0 {
                // Newest first: L0 tables are flushed with rising numbers.
                ts.sort_by_key(|m| std::cmp::Reverse(m.number));
            } else {
                ts.sort_by(|a, b| a.smallest.cmp(&b.smallest).then(a.number.cmp(&b.number)));
            }
        }
        VersionState {
            levels,
            log_number: self.log_number,
            next_file: self.next_file,
            last_seq: self.last_seq,
        }
    }
}

// ---------------------------------------------------------------------------
// Writer.
// ---------------------------------------------------------------------------

/// Appends edits to one manifest file.
#[derive(Debug)]
pub struct ManifestWriter {
    file: Box<dyn WritableFile>,
    number: u64,
    /// Checksum of the last record written, the seed of the next.
    prev: u64,
    /// The version this manifest describes so far; edits are validated
    /// against it so that the writer never makes a manifest that replay
    /// rejects.
    state: Replay,
    poisoned: bool,
}

impl ManifestWriter {
    /// Writes manifest `number` in `dir` holding a full snapshot of
    /// `snapshot`, syncs it and its directory entry, then installs it through
    /// `CURRENT` (`CURRENT.tmp` written and synced, renamed over `CURRENT`,
    /// directory synced). On `Ok` the new manifest is durable and current.
    ///
    /// A stale `CURRENT.tmp` from a crashed install is removed first.
    /// `number` must be fresh: an existing `MANIFEST-{number}` makes this
    /// fail. A snapshot that lists one table number twice, or has tables
    /// above level 255, is `InvalidArgument` and nothing is written.
    pub fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        snapshot: &VersionState,
    ) -> Result<Self> {
        let tags = Replay::snapshot_tags(snapshot)?;
        let mut state = Replay::default();
        state
            .apply(&tags)
            .map_err(|e| Error::InvalidArgument(format!("manifest snapshot: {e}")))?;
        let header = header_bytes(number);
        let mut bytes = header.clone();
        let prev = encode_record(
            &mut bytes,
            &encode_payload(&tags),
            get_u64(&header, HEADER_CK),
        )?;

        // 1. A stale CURRENT.tmp would make the create below fail.
        let tmp = dir.join(CURRENT_TMP);
        if fs.exists(&tmp) {
            fs.remove(&tmp)?;
        }
        // 2. The new manifest, synced, and its directory entry synced
        //    (D-B5), before CURRENT can name it.
        let mut file = fs.create(&manifest_path(dir, number))?;
        file.append(&bytes)?;
        file.sync()?;
        fs.sync_dir(dir)?;
        // 3. CURRENT.tmp, synced, renamed over CURRENT, directory synced.
        let mut cur = fs.create(&tmp)?;
        cur.append(&current_bytes(number))?;
        cur.sync()?;
        drop(cur);
        fs.rename(&tmp, &dir.join(CURRENT))?;
        fs.sync_dir(dir)?;

        Ok(ManifestWriter {
            file,
            number,
            prev,
            state,
            poisoned: false,
        })
    }

    /// Appends one edit and syncs it. On `Ok` the edit is durable. After a
    /// failure every later call returns `Error::Poisoned`.
    ///
    /// An edit that replay would reject (see [`Replay::apply`]) is
    /// `InvalidArgument`; nothing is written and the writer stays usable.
    pub fn append(&mut self, edit: &VersionEdit) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let mut next = self.state.clone();
        next.apply(&edit.tags)
            .map_err(|e| Error::InvalidArgument(format!("manifest edit: {e}")))?;
        let mut rec = Vec::new();
        let ck = encode_record(&mut rec, &encode_payload(&edit.tags), self.prev)?;
        // One append per record: a power loss can tear only this record.
        let res = self.file.append(&rec).and_then(|()| self.file.sync());
        if let Err(e) = res {
            self.poisoned = true;
            return Err(e.into());
        }
        self.prev = ck;
        self.state = next;
        Ok(())
    }

    /// This manifest's file number.
    pub fn number(&self) -> u64 {
        self.number
    }
}

// ---------------------------------------------------------------------------
// Recovery.
// ---------------------------------------------------------------------------

/// Reads a whole file; a missing file is corruption (the store references
/// it), any other failure is I/O.
fn read_referenced(fs: &Arc<dyn Fs>, path: &Path) -> Result<Vec<u8>> {
    fs.read_all(path).map_err(|e| {
        if e.kind() == io::ErrorKind::NotFound {
            Error::corruption(format!("missing {}", path.display()))
        } else {
            Error::Io(e)
        }
    })
}

/// Checks the header of manifest `number`.
fn check_header(b: &[u8], number: u64) -> Result<u64> {
    if b.len() < HEADER_LEN {
        return Err(Error::corruption("manifest shorter than its header"));
    }
    let h = &b[..HEADER_LEN];
    let ck = get_u64(h, HEADER_CK);
    if xxh3(&h[..HEADER_CK], SEED_FILE) != ck {
        return Err(Error::corruption("manifest header checksum mismatch"));
    }
    if &h[..8] != MAGIC {
        return Err(Error::corruption("manifest header magic"));
    }
    if get_u32(h, 8) != VERSION {
        return Err(Error::corruption("manifest header version"));
    }
    if get_u32(h, 12) != 0 {
        return Err(Error::corruption("manifest header flags"));
    }
    if h[0x18..HEADER_CK].iter().any(|&b| b != 0) {
        return Err(Error::corruption("manifest header reserved bytes"));
    }
    let n = get_u64(h, 0x10);
    if n != number {
        return Err(Error::corruption(format!(
            "manifest header number {n} differs from {number}, which CURRENT names"
        )));
    }
    Ok(ck)
}

/// What reading the record at a position found.
enum Rec<'a> {
    /// A record whose checksum verifies: its payload, checksum and end.
    Valid(&'a [u8], u64, usize),
    /// A record whose checksum verifies but whose type or reserved bytes are
    /// wrong.
    Invalid(String),
    /// Truncated, or the checksum does not verify: a torn tail or damage.
    Damaged,
}

/// Reads the record at `pos` chained from `prev`.
fn read_record(b: &[u8], pos: usize, prev: u64) -> Rec<'_> {
    let Some(end) = record_end(b, pos) else {
        return Rec::Damaged;
    };
    let payload = &b[pos + FRAME..end];
    let ck = get_u64(b, pos + 8);
    if record_checksum(&b[pos..pos + 4], b[pos + 4], payload, prev) != ck {
        return Rec::Damaged;
    }
    if b[pos + 4] != RECORD_EDIT {
        return Rec::Invalid(format!("manifest record type {} at {pos}", b[pos + 4]));
    }
    if b[pos + 5..pos + 8] != [0, 0, 0] {
        return Rec::Invalid(format!("manifest record reserved bytes at {pos}"));
    }
    Rec::Valid(payload, ck, end)
}

/// The end of the record at `pos` as its length field declares it, if the
/// frame and the payload both fit in `b`.
fn record_end(b: &[u8], pos: usize) -> Option<usize> {
    let body = pos.checked_add(FRAME).filter(|&e| e <= b.len())?;
    let len = usize::try_from(get_u32(b, pos)).ok()?;
    body.checked_add(len).filter(|&e| e <= b.len())
}

/// The frame at `q`, if it has type 1, zero reserved bytes and a payload
/// that fits in `b`: its stored checksum and declared end.
fn plausible_frame(b: &[u8], q: usize) -> Option<(u64, usize)> {
    let end = record_end(b, q)?;
    if b[q + 4] != RECORD_EDIT || b[q + 5..q + 8] != [0, 0, 0] {
        return None;
    }
    Some((get_u64(b, q + 8), end))
}

/// Whether the plausible frame at `q` verifies when chained from `seed`.
fn verifies(b: &[u8], q: usize, end: usize, ck: u64, seed: u64) -> bool {
    record_checksum(&b[q..q + 4], RECORD_EDIT, &b[q + FRAME..end], seed) == ck
}

/// Whether, somewhere after `pos`, a record verifies chained from one of
/// `seeds`, or two consecutive records chain to each other (the second
/// verifies from the first's stored checksum).
fn chained_record_after(b: &[u8], pos: usize, seeds: &[u64]) -> bool {
    let Some(last) = b.len().checked_sub(FRAME) else {
        return false;
    };
    (pos + 1..=last).any(|q| {
        let Some((ck, end)) = plausible_frame(b, q) else {
            return false;
        };
        if seeds.iter().any(|&s| verifies(b, q, end, ck, s)) {
            return true;
        }
        end <= last
            && plausible_frame(b, end).is_some_and(|(ck2, end2)| verifies(b, end, end2, ck2, ck))
    })
}

/// Reads `CURRENT` and the manifest it names, and replays every edit.
/// Accepts a torn final edit. Deletes nothing.
pub fn recover(fs: &Arc<dyn Fs>, dir: &Path) -> Result<VersionState> {
    let number = parse_current(&read_referenced(fs, &dir.join(CURRENT))?)?;
    let b = read_referenced(fs, &manifest_path(dir, number))?;
    let mut prev = check_header(&b, number)?;
    let mut pos = HEADER_LEN;
    let mut replay = Replay::default();
    let mut records = 0u64;
    while pos < b.len() {
        match read_record(&b, pos, prev) {
            Rec::Valid(payload, ck, end) => {
                let tags = decode_payload(payload).map_err(|e| {
                    Error::corruption(format!("manifest record {records} at {pos}: {e}"))
                })?;
                replay.apply(&tags).map_err(|e| {
                    Error::corruption(format!("manifest record {records} at {pos}: {e}"))
                })?;
                records += 1;
                prev = ck;
                pos = end;
            }
            Rec::Invalid(msg) => return Err(Error::corruption(msg)),
            Rec::Damaged => {
                if damaged_before_tail(&b, pos, prev) {
                    return Err(Error::corruption(format!(
                        "manifest record {records} at {pos} is damaged and valid records follow it"
                    )));
                }
                // The torn tail: the last edit was never acknowledged.
                break;
            }
        }
    }
    if records == 0 {
        return Err(Error::corruption("manifest has no intact snapshot record"));
    }
    Ok(replay.state())
}

/// Whether the damaged record at `pos` (chained from `prev`) is followed by
/// valid records, which makes it damage rather than a torn tail.
///
/// A torn tail is a prefix of one record whose lost sectors read as zeros,
/// so no valid record follows it. Damage to an earlier record leaves the
/// records after it intact. The next one chains from the damaged record's
/// stored checksum, or from the checksum recomputed over the declared
/// length, type and payload if the stored one is what was damaged. If the
/// whole frame was destroyed, any two later records still chain to each
/// other.
///
/// Not detectable: a destroyed frame (stored checksum and length both lost)
/// directly before the final record. That reads as a torn tail, and the
/// final edit is dropped.
fn damaged_before_tail(b: &[u8], pos: usize, prev: u64) -> bool {
    if pos + FRAME > b.len() {
        return false;
    }
    let mut seeds = vec![get_u64(b, pos + 8)];
    if let Some(end) = record_end(b, pos) {
        seeds.push(record_checksum(
            &b[pos..pos + 4],
            b[pos + 4],
            &b[pos + FRAME..end],
            prev,
        ));
    }
    chained_record_after(b, pos, &seeds)
}

/// `dir/MANIFEST-{number:016x}`.
pub fn manifest_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("MANIFEST-{number:016x}"))
}
