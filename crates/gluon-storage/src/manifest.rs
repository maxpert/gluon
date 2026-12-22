//! Manifest and versions (`the design notes` §P4, with the frame of
//! slice 004 decision 7): a durable, replayable record of which tables exist
//! at which level, plus `log_number`, `next_file` and `last_seq`.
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
//! 0x00 "GLUONMAN"  0x08 u32 version=1
//! 0x0C u32 features a reader must understand (written 0)
//! 0x10 u64 manifest number (must equal the number CURRENT names)
//! 0x18 u64 nonce (from Fs::nonce; binds the records to this file)
//! 0x20 u32 features a reader may ignore (written 0)
//! 0x24 zero up to 0x38
//! 0x38 u64 XXH3-64(bytes 0x00..0x38, SEED_FILE)
//!
//! EDIT RECORD (frame v1, 32 bytes, then the payload)
//! 0x00 u32 len (payload bytes)  0x04 u8 type=1  0x05 3 zero bytes
//! 0x08 u64 index  (ordinal in this file; the snapshot is 0)
//! 0x10 u64 hcheck = XXH3-64(frame[0x00..0x10], seed = nonce)
//! 0x18 u64 pcheck = XXH3-64(payload, seed = hcheck)
//! 0x20 payload: (u8 tag, fields)* until the payload ends
//!      1 LogNumber u64 | 2 NextFile u64 | 3 LastSeq u64
//!      4 AddTable u8 level, u64 number, u64 size, bytes smallest,
//!        bytes largest, u64 min_seq, u64 max_seq, u64 entries
//!      5 RemoveTable u8 level, u64 number
//!      6 Identity (slice 039, design 03 §11.1; 32 bytes) 16 B store_uuid,
//!        u32 origin_shard, u32 0, u64 writer_epoch
//!      7 AddTable2 (slice 039) u8 level, u64 number, u32 pages, u64 nonce,
//!        16 B store_uuid, u32 origin_shard, bytes smallest, bytes largest,
//!        u64 min_seq, u64 max_seq, u64 entries
//!      8 AddTable3 (slice 049a, design 05 §2.4) tag 7's fields, then
//!        u8 bound_flags, u32 rd_fragments, u64 rd_min_seq, u64 rd_max_seq,
//!        u64 rd_covered
//!      (u64 little-endian; bytes = canonical LEB128 length, then the bytes)
//!
//! Slice 049a: a table with range tombstones (`TableMeta::rd` is `Some`)
//! is written as tag 8, in edits and in a roll's snapshot and carry
//! records; every other table is still tag 7, byte for byte. Tag 8's
//! `smallest` and `largest` are the table's extended bounds; `bound_flags`
//! is 0 (`largest` inclusive), 1 (exclusive) or 2 (unbounded, `largest`
//! empty). See [`check_rd`] for its rules.
//!
//! Slice 039 (G3b, design 03 §11.1): `Identity` is the first tag of
//! record 0 and appears nowhere else; a manifest without one (an M0 store)
//! is refused; tag 4 in a manifest with an `Identity` is `Corruption`, so
//! tag 4 is read only to name it in that error and is never written; tables
//! are added with tag 7; `NextFile` never decreases. `pages` is
//! `ceil(size / 4096)`, so a recovered `size` is the written one rounded up
//! to whole pages; a size above `u32::MAX` pages is `InvalidArgument` and
//! nothing is written. Tag 6's `u32` at 0x14 must be zero.
//!
//! CURRENT
//! "MANIFEST-{n:016x}\n{h:016x}\n", h = XXH3-64("MANIFEST-{n:016x}\n", SEED_FILE)
//! ```
//!
//! A new manifest holds one record, the snapshot: `Identity`, `LogNumber`,
//! `NextFile`, `LastSeq`, then one `AddTable2` per table sorted by (level,
//! number).
//! Later records are the edits, in append order. Slice 030 (F1): the
//! manifest an open installs may hold one more record, written with the
//! snapshot, that carries the proof of tables still on disk that an edit of
//! the previous manifest removed: per table, `AddTable2` then `RemoveTable`
//! (see [`ManifestWriter::create_carrying`]). The format is unchanged.
//!
//! # Rolling while open (slice 036, DUR-3)
//!
//! A running store rolls to a new manifest ([`ManifestWriter::roll`]) once
//! an append leaves the current one above `max_manifest_bytes` and above
//! twice `S`, its length right after its creation (the header, the
//! snapshot record and any carry record; see [`ManifestWriter::roll_due`]),
//! so it never exceeds `max(max_manifest_bytes, 2 × S)` plus one edit. The new manifest is written by
//! [`ManifestWriter::create_carrying`]'s install path (new file synced,
//! directory synced, `CURRENT.tmp` synced and renamed, directory synced);
//! only then is the old manifest removed. Its snapshot is the live version,
//! and its carry record holds the tables an acknowledged edit removed whose
//! files may still be on disk ([`ManifestWriter::awaiting_deletion`]), so
//! the next open still knows them dead. Any failure in a roll poisons the
//! writer.
//!
//! # Newer versions (slice FMT-A)
//!
//! What a newer build wrote, in bytes whose checksums verify, is
//! [`Error::UnsupportedVersion`]: another header version, a bit of 0x0C, a
//! record type other than 1, a tag above 8, and a `CURRENT` of another form
//! whose last line is still the hash of everything before it (ruling 2). A
//! bit of 0x20 is no error; [`recover_all`] reports it. The version is
//! judged first, then the features, then every other rule.
//!
//! Where the replay finds damage, the records after it are read for a newer
//! one, so that repair never rebuilds a manifest over edits it cannot read.
//! A torn tail is not damage: nothing after it verifies.
//!
//! The writer's rule: a feature bit is durable in the manifest, by a roll,
//! before the first byte anywhere in the store that uses it, and opening a
//! store never sets one. So a build that does not know the feature refuses
//! the store here, before it reads anything else.
//!
//! # Recovery rules (decision 7)
//!
//! - `CURRENT` and the header are exact: any damage is `Corruption`.
//! - Records are read forward, expecting index 0, 1, 2 and so on. A record
//!   is valid when its `hcheck` verifies, its index is the expected one, it
//!   fits the file, and its `pcheck` verifies.
//! - A frame whose `hcheck` verifies is authentic (power loss cannot forge
//!   one without the nonce), so non-zero reserved bytes or an unexpected
//!   index is `Corruption` anywhere, including the tail, and an unknown type
//!   is a newer build's.
//! - At the first record P that is not valid:
//!   - (a) `hcheck` verifies at P: P is the torn final record when it reaches
//!     the end of the file (`P + 32 + len >= EOF`), and recovery keeps the
//!     records before it; otherwise `Corruption`.
//!   - (b) `hcheck` does not verify at P (or the frame is cut short): every
//!     offset after P is scanned for a frame that verifies with the nonce
//!     and has an index above the expected one (ruling 12: its payload is
//!     not checked). One is `Corruption` (damage before an acknowledged
//!     record); none means P is the torn tail. See [`later_frame_after`].
//! - Accepted limitation (ruling 11): damage that leaves no authentic record
//!   after the first damaged one (a zeroed tail, destroyed frames of the
//!   last records, a cut at a record boundary) reads as a torn tail, and the
//!   edits it destroyed are lost silently. Detection is guaranteed only when
//!   an authentic frame survives after the damage.
//! - The snapshot record must be intact: a manifest with no valid record is
//!   `Corruption` (`create` never installs one).
//! - Replay starts from `VersionState::default()`; each edit is validated
//!   against the current state, then applied in place (see [`validate`]).
//!   Slice 039: record 0 must start with `Identity`; a second `Identity`
//!   (the same, or with another uuid or shard), tag 4, and a `NextFile`
//!   below the one before it are `Corruption` naming the rule.
//!
//! Recovery reads only; it never deletes, renames or writes anything.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::coding::{Reader, SEED_FILE, get_u32, get_u64, put_bytes, put_u32, put_u64, xxh3};
use crate::db::check_number;
use crate::error::{Error, Result, Unknown};
use crate::fs::{Fs, WritableFile};
use crate::key::{MAX_SEQ, Seq};

/// Header magic.
const MAGIC: &[u8; 8] = b"GLUONMAN";
/// Header format version.
const VERSION: u32 = 1;
/// Header length.
const HEADER_LEN: usize = 64;
/// Offset of the header's `number`.
const HEADER_NUMBER: usize = 0x10;
/// Offset of the header's nonce.
const HEADER_NONCE: usize = 0x18;
/// Offset of the features a reader must understand (u32, slice FMT-A).
const HEADER_FEATURES: usize = 0x0C;
/// Offset of the features a reader may ignore (u32, slice FMT-A).
const HEADER_IGNORABLE: usize = 0x20;
/// Start of the header's zero bytes.
const HEADER_ZERO: usize = 0x24;
/// Offset of the header checksum.
const HEADER_CK: usize = 0x38;
/// Record frame length.
const FRAME: usize = 32;
/// Offset of `index` in the frame.
const FRAME_INDEX: usize = 0x08;
/// Offset of `hcheck` in the frame; it covers the bytes before it.
const FRAME_HCHECK: usize = 0x10;
/// Offset of `pcheck` in the frame.
const FRAME_PCHECK: usize = 0x18;
/// The only record type.
const RECORD_EDIT: u8 = 1;

const TAG_LOG_NUMBER: u8 = 1;
const TAG_NEXT_FILE: u8 = 2;
const TAG_LAST_SEQ: u8 = 3;
const TAG_ADD_TABLE: u8 = 4;
const TAG_REMOVE_TABLE: u8 = 5;
const TAG_IDENTITY: u8 = 6;
const TAG_ADD_TABLE2: u8 = 7;
/// Slice 049a: `AddTable3`, a table with range tombstones.
const TAG_ADD_TABLE3: u8 = 8;

/// Tag 7 records a table's size in pages of this many bytes (slice 039).
pub const PAGE_BYTES: u64 = 4096;

/// The pages tag 7 records for a table of `size` bytes: `ceil(size /
/// 4096)`, or `None` above `u32::MAX` pages.
fn size_pages(size: u64) -> Option<u32> {
    u32::try_from(size.div_ceil(PAGE_BYTES)).ok()
}

/// A table's recorded size: its byte length `len` rounded up to whole
/// 4 KiB pages (saturating), as tag 7 records it. The engine sets
/// `TableMeta::size` with this when it creates a table (flush, compaction
/// outputs) as well as on recovery, so a table's size, and the level bytes
/// compaction scores, do not change across a reopen (slice 039 follow-up).
pub(crate) fn page_rounded(len: u64) -> u64 {
    len.div_ceil(PAGE_BYTES).saturating_mul(PAGE_BYTES)
}

/// The smallest `max_manifest_bytes` an open accepts (slice 036).
pub const MIN_MAX_MANIFEST_BYTES: u64 = 64 << 10;

const CURRENT: &str = "CURRENT";
const CURRENT_TMP: &str = "CURRENT.tmp";
/// `"MANIFEST-" + 16 hex + "\n"`.
const CURRENT_LINE_LEN: usize = 9 + 16 + 1;
/// The line, then 16 hex digits and `"\n"`.
const CURRENT_LEN: usize = CURRENT_LINE_LEN + 16 + 1;

/// Slice 039 (design 03 §11.1, tag 6 `Identity`): who the store is. Written
/// as the first tag of record 0 of every manifest, and nowhere else; open
/// and a roll copy it into each new manifest unchanged.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Identity {
    /// Two `Fs::nonce` draws at store creation (see [`Identity::generate`]).
    pub store_uuid: [u8; 16],
    /// The shard this store is; 0 until shards exist.
    pub origin_shard: u32,
    /// Never decreases; always 0 until writer epochs are specified.
    pub writer_epoch: u64,
}

impl Identity {
    /// A new store's identity (slice 039): `store_uuid` is two `fs.nonce()`
    /// draws, the first in bytes 0..8 and the second in bytes 8..16, each
    /// little-endian; `origin_shard` and `writer_epoch` are 0.
    pub fn generate(fs: &dyn Fs) -> Identity {
        let mut store_uuid = [0u8; 16];
        store_uuid[..8].copy_from_slice(&fs.nonce().to_le_bytes());
        store_uuid[8..].copy_from_slice(&fs.nonce().to_le_bytes());
        Identity {
            store_uuid,
            origin_shard: 0,
            writer_epoch: 0,
        }
    }
}

/// What the manifest records about one table file.
///
/// Placeholder until slice 002's `table::TableMeta` merges; the maintainer
/// unifies the two. `smallest` and `largest` are user keys.
///
/// Slice 039 (tag 7 `AddTable2`): `size` is recorded as whole 4 KiB pages
/// (`u32`); the engine's `size` is always the file's length rounded up to
/// whole pages ([`page_rounded`]), for a new table as for a recovered one.
/// The table carries its `nonce` (from `Fs::nonce` when the
/// table was created) and the `store_uuid` and `origin_shard` of the store
/// that wrote it, which seed its pages (design 03 §1.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableMeta {
    pub number: u64,
    pub size: u64,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
    pub min_seq: Seq,
    pub max_seq: Seq,
    pub entries: u64,
    /// Slice 039: the table's nonce.
    pub nonce: u64,
    /// Slice 039: the uuid of the store that wrote the table.
    pub store_uuid: [u8; 16],
    /// Slice 039: the shard of the store that wrote the table.
    pub origin_shard: u32,
    /// Slice 049a (design 05 §2.4): `Some` exactly when the table has
    /// range tombstones and is recorded with tag 8 `AddTable3`; then
    /// `smallest` and `largest` are the extended bounds.
    pub rd: Option<TableRd>,
}

/// Slice 049a: tag 8's five fields after tag 7's (design 05 §2.4).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TableRd {
    /// Bit 0 `largest_exclusive`, bit 1 `largest_unbounded`; at most 2.
    pub bound_flags: u8,
    pub fragments: u32,
    pub min_seq: Seq,
    pub max_seq: Seq,
    /// A scheduling hint (049f): any value is accepted.
    pub covered: u64,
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
    /// Slice 039: the store's identity (tag 6).
    pub identity: Identity,
}

impl VersionState {
    /// Slice 039: the nonce of table `number`, if this version holds it
    /// (for 040's object seeds).
    pub fn table_nonce(&self, number: u64) -> Option<u64> {
        self.levels
            .iter()
            .flatten()
            .find(|m| m.number == number)
            .map(|m| m.nonce)
    }
}

/// One entry of an edit's tagged list.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(Seq),
    /// Written as tag 7 `AddTable2` (slice 039).
    AddTable(u8, TableMeta),
    RemoveTable(u8, u64),
    /// Tag 6 (slice 039).
    Identity(Identity),
    /// Tag 4, M0's `AddTable`, as read: its level and table number. Always
    /// refused (slice 039) and never written.
    AddTableM0(u8, u64),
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

    /// Adds a table: tag 7 `AddTable2` (slice 039), with its size in whole
    /// pages and its nonce, uuid and shard.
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

/// Encodes `tags`. A table whose size does not fit `u32` pages is
/// `InvalidArgument` ([`validate`] refuses it first), and so is tag 4,
/// which is never written.
fn encode_payload(tags: &[Tag]) -> Result<Vec<u8>> {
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
                let pages = size_pages(m.size).ok_or_else(|| {
                    Error::InvalidArgument(format!(
                        "AddTable2 of table {}: size {} is above u32::MAX pages",
                        m.number, m.size
                    ))
                })?;
                p.push(if m.rd.is_some() {
                    TAG_ADD_TABLE3
                } else {
                    TAG_ADD_TABLE2
                });
                p.push(*level);
                put_u64(&mut p, m.number);
                put_u32(&mut p, pages);
                put_u64(&mut p, m.nonce);
                p.extend_from_slice(&m.store_uuid);
                put_u32(&mut p, m.origin_shard);
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
                if let Some(rd) = &m.rd {
                    p.push(rd.bound_flags);
                    put_u32(&mut p, rd.fragments);
                    put_u64(&mut p, rd.min_seq);
                    put_u64(&mut p, rd.max_seq);
                    put_u64(&mut p, rd.covered);
                }
            }
            Tag::RemoveTable(level, n) => {
                p.push(TAG_REMOVE_TABLE);
                p.push(*level);
                put_u64(&mut p, *n);
            }
            Tag::Identity(id) => {
                p.push(TAG_IDENTITY);
                p.extend_from_slice(&id.store_uuid);
                put_u32(&mut p, id.origin_shard);
                put_u32(&mut p, 0);
                put_u64(&mut p, id.writer_epoch);
            }
            Tag::AddTableM0(_, n) => {
                return Err(Error::InvalidArgument(format!(
                    "tag 4 (AddTable) of table {n}: never written since slice 039"
                )));
            }
        }
    }
    Ok(p)
}

/// A 16-byte uuid, bounds-checked.
fn read_uuid(r: &mut Reader<'_>) -> Result<[u8; 16]> {
    let mut u = [0u8; 16];
    u.copy_from_slice(r.take(16)?);
    Ok(u)
}

/// Decodes the fields of one tag, after its tag byte.
fn decode_tag(r: &mut Reader<'_>, tag: u8) -> Result<Tag> {
    Ok(match tag {
        TAG_LOG_NUMBER => Tag::LogNumber(r.u64()?),
        TAG_NEXT_FILE => Tag::NextFile(r.u64()?),
        TAG_LAST_SEQ => Tag::LastSeq(r.u64()?),
        TAG_ADD_TABLE => {
            // Read whole, bounds-checked, only to be refused by name.
            let level = r.u8()?;
            let number = r.u64()?;
            r.u64()?; // size
            r.bytes()?; // smallest
            r.bytes()?; // largest
            r.take(24)?; // min_seq, max_seq, entries
            Tag::AddTableM0(level, number)
        }
        TAG_REMOVE_TABLE => {
            let level = r.u8()?;
            Tag::RemoveTable(level, r.u64()?)
        }
        TAG_IDENTITY => {
            let store_uuid = read_uuid(r)?;
            let origin_shard = r.u32()?;
            let reserved = r.u32()?;
            if reserved != 0 {
                return Err(Error::corruption(format!(
                    "the reserved u32 at 0x14 is {reserved:#x}, not 0"
                )));
            }
            let writer_epoch = r.u64()?;
            Tag::Identity(Identity {
                store_uuid,
                origin_shard,
                writer_epoch,
            })
        }
        TAG_ADD_TABLE2 | TAG_ADD_TABLE3 => {
            let level = r.u8()?;
            let number = r.u64()?;
            let pages = r.u32()?;
            let nonce = r.u64()?;
            let store_uuid = read_uuid(r)?;
            let origin_shard = r.u32()?;
            let smallest = r.bytes()?.to_vec();
            let largest = r.bytes()?.to_vec();
            let min_seq = r.u64()?;
            let max_seq = r.u64()?;
            let entries = r.u64()?;
            let rd = if tag == TAG_ADD_TABLE3 {
                Some(TableRd {
                    bound_flags: r.u8()?,
                    fragments: r.u32()?,
                    min_seq: r.u64()?,
                    max_seq: r.u64()?,
                    covered: r.u64()?,
                })
            } else {
                None
            };
            Tag::AddTable(
                level,
                TableMeta {
                    number,
                    size: u64::from(pages) * PAGE_BYTES,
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
        other => {
            // Slice FMT-A: only an authentic payload is decoded.
            return Err(Unknown {
                what: "manifest edit tag",
                found: u64::from(other),
                supported: u64::from(TAG_ADD_TABLE3),
            }
            .error());
        }
    })
}

/// The name of a known tag, for errors.
fn tag_name(tag: u8) -> Option<&'static str> {
    Some(match tag {
        TAG_LOG_NUMBER => "LogNumber (tag 1)",
        TAG_NEXT_FILE => "NextFile (tag 2)",
        TAG_LAST_SEQ => "LastSeq (tag 3)",
        TAG_ADD_TABLE => "AddTable (tag 4)",
        TAG_REMOVE_TABLE => "RemoveTable (tag 5)",
        TAG_IDENTITY => "Identity (tag 6)",
        TAG_ADD_TABLE2 => "AddTable2 (tag 7)",
        TAG_ADD_TABLE3 => "AddTable3 (tag 8)",
        _ => return None,
    })
}

fn decode_payload(p: &[u8]) -> Result<Vec<Tag>> {
    let mut r = Reader::new(p);
    let mut tags = Vec::new();
    while !r.is_empty() {
        let tag = r.u8()?;
        let t = decode_tag(&mut r, tag).map_err(|e| match (e, tag_name(tag)) {
            (Error::Corruption(m), Some(name)) => Error::corruption(format!("{name}: {m}")),
            (e, _) => e,
        })?;
        tags.push(t);
    }
    Ok(tags)
}

/// The 64-byte header of manifest `number` with `nonce`.
fn header_bytes(number: u64, nonce: u64) -> Vec<u8> {
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(MAGIC);
    put_u32(&mut h, VERSION);
    put_u32(&mut h, 0);
    put_u64(&mut h, number);
    put_u64(&mut h, nonce);
    h.resize(HEADER_CK, 0);
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

/// The `hcheck` of a frame whose first 16 bytes are `head`.
fn hcheck(head: &[u8], nonce: u64) -> u64 {
    xxh3(head, nonce)
}

/// Appends record `index` with `payload`, hashed with `nonce`, to `out`.
/// A payload too large for the `u32` length is `InvalidArgument`.
fn encode_record(out: &mut Vec<u8>, index: u64, payload: &[u8], nonce: u64) -> Result<()> {
    let len = u32::try_from(payload.len()).map_err(|_| {
        Error::InvalidArgument(format!(
            "manifest edit of {} bytes does not fit a record",
            payload.len()
        ))
    })?;
    let start = out.len();
    put_u32(out, len);
    out.extend_from_slice(&[RECORD_EDIT, 0, 0, 0]);
    put_u64(out, index);
    let h = hcheck(&out[start..start + FRAME_HCHECK], nonce);
    put_u64(out, h);
    put_u64(out, xxh3(payload, h));
    out.extend_from_slice(payload);
    Ok(())
}

fn current_line(number: u64) -> String {
    format!("MANIFEST-{number:016x}\n")
}

fn current_bytes(number: u64) -> Vec<u8> {
    let line = current_line(number);
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

/// Slice FMT-A (ruling 2): whether the last line of `CURRENT` is the hash
/// of everything before it.
fn current_authentic(b: &[u8]) -> bool {
    let Some(at) = b.len().checked_sub(CURRENT_LEN - CURRENT_LINE_LEN) else {
        return false;
    };
    let (before, last) = b.split_at(at);
    before.ends_with(b"\n") && last == format!("{:016x}\n", xxh3(before, SEED_FILE)).as_bytes()
}

/// Parses `CURRENT`; anything but the exact bytes `current_bytes` writes is
/// corruption, or, when its hash verifies, a newer build's (slice FMT-A).
/// Slice FMT-D: so is a number at the limit. The manifest's header must hold
/// this same number ([`check_header`]), so it needs no check of its own.
fn parse_current(b: &[u8]) -> Result<u64> {
    let number = parse_current_v1(b).map_err(|e| {
        if !current_authentic(b) {
            return e;
        }
        Unknown {
            what: "CURRENT form (length)",
            found: b.len() as u64,
            supported: CURRENT_LEN as u64,
        }
        .error()
    })?;
    check_number("the manifest number in CURRENT,", number).map_err(Error::corruption)?;
    Ok(number)
}

fn parse_current_v1(b: &[u8]) -> Result<u64> {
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
// Validation and replay.
// ---------------------------------------------------------------------------

/// Checks one edit against a version whose table levels `level_of` reports
/// (by table number; numbers are unique across levels) and whose last
/// sequence number is `last_seq`. Copies nothing of the version: tables the
/// edit touches are tracked in an overlay the size of the edit. The error
/// describes the invalid edit; the caller decides whether that is corruption
/// (replay) or an invalid argument (writer).
///
/// Checked (decision 5 as ruled, and decision 9):
/// - `RemoveTable` names a table that is at that level;
/// - `AddTable` uses a number not present at any level;
/// - `LastSeq`, and each `AddTable`'s `min_seq` and `max_seq`, are at most
///   `MAX_SEQ` (per tag), and `min_seq <= max_seq`;
/// - `last_seq` does not go backwards across an edit. An edit applies as one
///   unit, so only its net value is compared: `LastSeq(150), LastSeq(300)`
///   after 200 is valid.
///
/// Slice 039 (design 03 §11.1), against `marks`:
/// - the first record (`marks.identity` is `None`) starts with `Identity`,
///   and `Identity` appears nowhere else: a second one, the same or with
///   another uuid or shard, is refused;
/// - tag 4 is refused (a manifest with an `Identity` has no tag 4);
/// - each `NextFile` is at least the one before it, across records and
///   within an edit (equal is valid);
/// - each table's size fits `u32` pages.
///
/// Slice FMT-D: every file number is below `NUMBER_LIMIT`, and a table's is
/// not 0. Here rather than in [`decode_tag`], so that a newer build's tag
/// later in the edit is still found first, and so that the writer is held to
/// it. `LogNumber` 0 is "none", and so is `NextFile` 0, which a snapshot
/// without the field also gives.
///
/// Not checked (ruling on decision 5; the engine protects itself at open):
/// `log_number` going backwards, and a table number at or above
/// `next_file`.
fn validate(
    tags: &[Tag],
    level_of: impl Fn(u64) -> Option<u8>,
    marks: &Marks,
) -> std::result::Result<(), String> {
    let last_seq = marks.last_seq;
    if marks.identity.is_none() && !matches!(tags.first(), Some(Tag::Identity(_))) {
        return Err(
            "no Identity as the first tag of the snapshot record: an M0 manifest (no \
             Identity) or a misplaced Identity, refused"
                .to_owned(),
        );
    }
    let mut identity = marks.identity;
    let mut next_file = marks.next_file;
    // Level of each table this edit has touched so far; `None` = removed.
    let mut touched: BTreeMap<u64, Option<u8>> = BTreeMap::new();
    let mut net_last_seq = last_seq;
    for t in tags {
        match t {
            Tag::LogNumber(n) => check_number("LogNumber", *n)?,
            Tag::NextFile(n) => check_number("NextFile", *n)?,
            Tag::AddTable(_, TableMeta { number: n, .. }) | Tag::RemoveTable(_, n) => {
                check_number("table number", *n)?;
                if *n == 0 {
                    return Err("table number 0".to_owned());
                }
            }
            Tag::LastSeq(_) | Tag::Identity(_) | Tag::AddTableM0(..) => {}
        }
        match t {
            Tag::LogNumber(_) => {}
            Tag::NextFile(v) => {
                if *v < next_file {
                    return Err(format!(
                        "NextFile falls from {next_file} to {v}: it never decreases"
                    ));
                }
                next_file = *v;
            }
            Tag::Identity(id) => match identity {
                // Only at `i == 0`: the check above put an `Identity` first.
                None => identity = Some(*id),
                Some(cur)
                    if cur.store_uuid != id.store_uuid || cur.origin_shard != id.origin_shard =>
                {
                    return Err(format!(
                        "a second Identity changes the store uuid or shard (uuid {:02x?} shard \
                         {} after uuid {:02x?} shard {}): Identity appears once",
                        id.store_uuid, id.origin_shard, cur.store_uuid, cur.origin_shard
                    ));
                }
                Some(_) => {
                    return Err(
                        "a second Identity: Identity appears once, as the first tag of the \
                         snapshot record"
                            .to_owned(),
                    );
                }
            },
            Tag::AddTableM0(level, n) => {
                return Err(format!(
                    "tag 4 (AddTable) of table {n} to L{level} in a manifest with an Identity: \
                     tables are added with tag 7 (AddTable2)"
                ));
            }
            Tag::LastSeq(v) => {
                if *v > MAX_SEQ {
                    return Err(format!("LastSeq {v} is above MAX_SEQ"));
                }
                net_last_seq = *v;
            }
            Tag::AddTable(level, m) => {
                if size_pages(m.size).is_none() {
                    return Err(format!(
                        "AddTable2 of table {}: size {} is above u32::MAX pages of {PAGE_BYTES} \
                         bytes",
                        m.number, m.size
                    ));
                }
                if m.max_seq > MAX_SEQ {
                    return Err(format!(
                        "AddTable of table {}: max_seq {} is above MAX_SEQ",
                        m.number, m.max_seq
                    ));
                }
                if m.min_seq > m.max_seq {
                    return Err(format!(
                        "AddTable of table {}: min_seq {} is above max_seq {}",
                        m.number, m.min_seq, m.max_seq
                    ));
                }
                if let Some(rd) = &m.rd {
                    check_rd(m, rd)?;
                }
                let cur = touched
                    .get(&m.number)
                    .copied()
                    .unwrap_or_else(|| level_of(m.number));
                if let Some(l) = cur {
                    return Err(format!(
                        "AddTable of table {} to L{level}, which already exists at L{l}",
                        m.number
                    ));
                }
                touched.insert(m.number, Some(*level));
            }
            Tag::RemoveTable(level, n) => {
                let cur = touched.get(n).copied().unwrap_or_else(|| level_of(*n));
                match cur {
                    Some(l) if l == *level => {
                        touched.insert(*n, None);
                    }
                    Some(l) => {
                        return Err(format!(
                            "RemoveTable of table {n} from L{level}, but it is at L{l}"
                        ));
                    }
                    None => {
                        return Err(format!("RemoveTable of missing table {n} from L{level}"));
                    }
                }
            }
        }
    }
    if net_last_seq < last_seq {
        return Err(format!(
            "last_seq goes backwards from {last_seq} to {net_last_seq}"
        ));
    }
    Ok(())
}

/// Slice 049a: design 05 §2.4's rules of a tag 8 record `m` (whose `rd`
/// is `rd`), each refused: `bound_flags` above 2; `bound_flags` 2 with a
/// non-empty `largest`; `bound_flags` 1 with `smallest >= largest`, or 0
/// with `smallest > largest`; `rd_fragments` 0; `rd_min_seq` 0 or above
/// `rd_max_seq`, or `rd_max_seq` above `MAX_SEQ`; and with `entries` 0, a
/// non-zero `min_seq` or `max_seq`, or `bound_flags` 0. `rd_covered` is a
/// hint: any value is accepted.
fn check_rd(m: &TableMeta, rd: &TableRd) -> std::result::Result<(), String> {
    let n = m.number;
    let bad = |what: String| Err(format!("AddTable3 (tag 8) of table {n}: {what}"));
    match rd.bound_flags {
        0 if m.smallest > m.largest => bad("bound_flags 0 with smallest above largest".into()),
        1 if m.smallest >= m.largest => {
            bad("bound_flags 1 (exclusive) with smallest not below largest".into())
        }
        2 if !m.largest.is_empty() => {
            bad("bound_flags 2 (unbounded) with a non-empty largest".into())
        }
        0..=2 => Ok(()),
        f => bad(format!("bound_flags {f:#x} is above 2")),
    }?;
    if rd.fragments == 0 {
        return bad("rd_fragments is 0".into());
    }
    if rd.min_seq == 0 || rd.min_seq > rd.max_seq || rd.max_seq > MAX_SEQ {
        return bad(format!(
            "rd_min_seq {} and rd_max_seq {} are not 1 <= min <= max <= MAX_SEQ",
            rd.min_seq, rd.max_seq
        ));
    }
    if m.entries == 0 && (m.min_seq != 0 || m.max_seq != 0 || rd.bound_flags == 0) {
        return bad("entries 0 with a non-zero min_seq or max_seq, or with bound_flags 0".into());
    }
    Ok(())
}

/// What [`validate`] checks an edit against besides the table levels: the
/// version's `last_seq`, its `next_file`, and its identity (`None` before
/// the snapshot record).
#[derive(Debug, Clone, Copy, Default)]
struct Marks {
    last_seq: Seq,
    next_file: u64,
    identity: Option<Identity>,
}

/// A version being replayed, indexed by table number.
#[derive(Debug, Default)]
struct Replay {
    tables: BTreeMap<u64, (u8, TableMeta)>,
    log_number: u64,
    next_file: u64,
    last_seq: Seq,
    /// Set by the snapshot record's `Identity` (slice 039).
    identity: Option<Identity>,
    /// Every table a replayed `RemoveTable` named (slice 026), with the
    /// level and metadata it had (slice 030, F1).
    removed: BTreeMap<u64, (u8, TableMeta)>,
}

impl Replay {
    /// Validates one edit (see [`validate`]), then applies it in place. On
    /// `Err` nothing was applied.
    fn apply(&mut self, tags: Vec<Tag>) -> std::result::Result<(), String> {
        let marks = Marks {
            last_seq: self.last_seq,
            next_file: self.next_file,
            identity: self.identity,
        };
        validate(&tags, |n| self.tables.get(&n).map(|(l, _)| *l), &marks)?;
        for t in tags {
            match t {
                Tag::LogNumber(v) => self.log_number = v,
                Tag::NextFile(v) => self.next_file = v,
                Tag::LastSeq(v) => self.last_seq = v,
                Tag::AddTable(level, m) => {
                    self.tables.insert(m.number, (level, m));
                }
                Tag::RemoveTable(_, n) => {
                    if let Some(t) = self.tables.remove(&n) {
                        self.removed.insert(n, t);
                    }
                }
                Tag::Identity(id) => self.identity = Some(id),
                // `validate` refused it.
                Tag::AddTableM0(..) => {}
            }
        }
        Ok(())
    }

    fn into_state(self) -> VersionState {
        let depth = self
            .tables
            .values()
            .map(|(l, _)| usize::from(*l) + 1)
            .max()
            .unwrap_or(0);
        let mut levels: Vec<Vec<TableMeta>> = vec![Vec::new(); depth];
        for (l, m) in self.tables.into_values() {
            levels[usize::from(l)].push(m);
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
            // Replay refuses a manifest whose first record has none.
            identity: self.identity.unwrap_or_default(),
        }
    }
}

/// The snapshot tags of a [`VersionState`], in the pinned order (decision
/// 3, slice 039): `Identity`, `LogNumber`, `NextFile`, `LastSeq`, then
/// `AddTable2` by (level, number). Empty levels are skipped, however deep.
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
        Tag::Identity(v.identity),
        Tag::LogNumber(v.log_number),
        Tag::NextFile(v.next_file),
        Tag::LastSeq(v.last_seq),
    ];
    tags.extend(tables.into_iter().map(|(l, m)| Tag::AddTable(l, m.clone())));
    Ok(tags)
}

// ---------------------------------------------------------------------------
// Writer.
// ---------------------------------------------------------------------------

/// Appends edits to one manifest file.
#[derive(Debug)]
pub struct ManifestWriter {
    file: Box<dyn WritableFile>,
    number: u64,
    /// This file's header nonce, the seed of every `hcheck`.
    nonce: u64,
    /// Index of the next record.
    next_index: u64,
    /// Level of each table in the version this manifest describes so far,
    /// and its `last_seq`: what [`validate`] needs so that the writer never
    /// makes a manifest that replay rejects.
    tables: BTreeMap<u64, u8>,
    last_seq: Seq,
    /// The version's `log_number` so far (slice 036: a roll's snapshot).
    log_number: u64,
    /// The version's `next_file` so far: an edit or roll below it is
    /// refused (slice 039, `NextFile` never decreases).
    next_file: u64,
    /// The identity record 0 holds; a roll copies it (slice 039).
    identity: Identity,
    /// Bytes written to this file: the header and every record.
    len: u64,
    /// The roll rule's `S`: this file's length right after its creation,
    /// that is the header, record 0 (the snapshot) and the carry record if
    /// any (slice 036, review round 1 ruling 1).
    snapshot_len: u64,
    /// Tables an acknowledged edit removed whose files may still be on
    /// disk (slice 036): a roll carries their proof
    /// ([`ManifestWriter::create_carrying`]). The engine adds a
    /// compaction's inputs with its edit and drops them once their removal
    /// is durable.
    awaiting: BTreeMap<u64, (u8, TableMeta)>,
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
    /// fail. A snapshot that [`validate`] rejects (one table number twice, a
    /// sequence number out of bounds) or that has tables above level 255 is
    /// `InvalidArgument`, and nothing is written.
    pub fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        snapshot: &VersionState,
    ) -> Result<Self> {
        Self::create_carrying(fs, dir, number, snapshot, &[])
    }

    /// [`ManifestWriter::create`], with a second record written and synced
    /// with the snapshot when `carry` is not empty (slice 030, F1): for each
    /// `(level, meta)`, `AddTable(level, meta)` then `RemoveTable(level,
    /// meta.number)`. The version it recovers to is the snapshot's; what it
    /// adds is that [`recover_with_removed`] names those tables, so the
    /// proof that they are dead survives an open that dies before it
    /// deletes them. A carried table must not be in the snapshot
    /// (`InvalidArgument`, nothing written).
    pub fn create_carrying(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        snapshot: &VersionState,
        carry: &[(u8, TableMeta)],
    ) -> Result<Self> {
        let tags = snapshot_tags(snapshot)?;
        validate(&tags, |_| None, &Marks::default())
            .map_err(|e| Error::InvalidArgument(format!("manifest snapshot: {e}")))?;
        let payload = encode_payload(&tags)?;
        let nonce = fs.nonce();
        let mut bytes = header_bytes(number, nonce);
        encode_record(&mut bytes, 0, &payload, nonce)?;
        let snapshot_tables: BTreeMap<u64, u8> = tags
            .iter()
            .filter_map(|t| match t {
                Tag::AddTable(l, m) => Some((m.number, *l)),
                _ => None,
            })
            .collect();
        let mut next_index = 1;
        if !carry.is_empty() {
            let mut edit = Vec::with_capacity(2 * carry.len());
            for (level, meta) in carry {
                edit.push(Tag::AddTable(*level, meta.clone()));
                edit.push(Tag::RemoveTable(*level, meta.number));
            }
            let marks = Marks {
                last_seq: snapshot.last_seq,
                next_file: snapshot.next_file,
                identity: Some(snapshot.identity),
            };
            validate(&edit, |n| snapshot_tables.get(&n).copied(), &marks)
                .map_err(|e| Error::InvalidArgument(format!("manifest carried proof: {e}")))?;
            encode_record(&mut bytes, 1, &encode_payload(&edit)?, nonce)?;
            next_index = 2;
        }
        // The roll rule's `S` (slice 036, review round 1 ruling 1): the
        // whole file as created, the carry record included.
        let snapshot_len = bytes.len() as u64;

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
            nonce,
            next_index,
            tables: snapshot_tables,
            last_seq: snapshot.last_seq,
            log_number: snapshot.log_number,
            next_file: snapshot.next_file,
            identity: snapshot.identity,
            len: bytes.len() as u64,
            snapshot_len,
            awaiting: BTreeMap::new(),
            poisoned: false,
        })
    }

    /// Appends one edit and syncs it. On `Ok` the edit is durable. After a
    /// failed append or sync every later call returns `Error::Poisoned`.
    ///
    /// An edit that replay would reject (see [`validate`]) is
    /// `InvalidArgument`; nothing is written and the writer stays usable.
    pub fn append(&mut self, edit: &VersionEdit) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let marks = Marks {
            last_seq: self.last_seq,
            next_file: self.next_file,
            identity: Some(self.identity),
        };
        validate(&edit.tags, |n| self.tables.get(&n).copied(), &marks)
            .map_err(|e| Error::InvalidArgument(format!("manifest edit: {e}")))?;
        let payload = encode_payload(&edit.tags)?;
        let mut rec = Vec::with_capacity(FRAME + payload.len());
        encode_record(&mut rec, self.next_index, &payload, self.nonce)?;
        // One append per record: a power loss can tear only this record.
        let res = self.file.append(&rec).and_then(|()| self.file.sync());
        if let Err(e) = res {
            self.poisoned = true;
            return Err(e.into());
        }
        self.next_index += 1;
        self.len += rec.len() as u64;
        for t in &edit.tags {
            match t {
                Tag::NextFile(v) => self.next_file = *v,
                Tag::LogNumber(v) => self.log_number = *v,
                Tag::LastSeq(v) => self.last_seq = *v,
                Tag::AddTable(l, m) => {
                    self.tables.insert(m.number, *l);
                }
                Tag::RemoveTable(_, n) => {
                    self.tables.remove(n);
                }
                // A `VersionEdit` cannot hold them, and `validate` refuses
                // both after the snapshot.
                Tag::Identity(_) | Tag::AddTableM0(..) => {}
            }
        }
        Ok(())
    }

    /// This manifest's file number.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Slice 039: the store identity this manifest records (tag 6), which
    /// every roll copies unchanged.
    pub fn identity(&self) -> Identity {
        self.identity
    }

    /// The last sequence number of the version this manifest describes: the
    /// newest one its tables hold, once a flush has been recorded.
    pub(crate) fn last_seq(&self) -> Seq {
        self.last_seq
    }

    /// Bytes written to this manifest: its header and every record.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Always false: a manifest holds at least its header.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The roll rule (slice 036): this manifest is above `max_bytes` and
    /// above twice `S`, its length right after its creation (the header,
    /// the snapshot record and the carry record, if any). The second
    /// condition keeps a store whose snapshot, or carry, is itself large
    /// from rolling on every edit: a roll comes at most once per doubling
    /// of the file. Every edit is appended only while this is false, so
    /// the file never exceeds `max(max_bytes, 2 × S)` plus one edit.
    pub fn roll_due(&self, max_bytes: u64) -> bool {
        !self.poisoned && self.len > max_bytes && self.len > self.snapshot_len.saturating_mul(2)
    }

    /// Records tables that an edit this writer appended removed, and whose
    /// files are not yet durably deleted (slice 036): until
    /// [`ManifestWriter::tables_deleted`] names them, every roll carries
    /// their proof, so that the next open deletes them rather than moving
    /// them to `lost/`. A table still in the version is ignored: its proof
    /// would be false.
    pub fn awaiting_deletion(&mut self, tables: impl IntoIterator<Item = (u8, TableMeta)>) {
        for (level, meta) in tables {
            if !self.tables.contains_key(&meta.number) {
                self.awaiting.insert(meta.number, (level, meta));
            }
        }
    }

    /// The removal of these tables is durable (their directory synced):
    /// later rolls no longer carry them.
    pub fn tables_deleted(&mut self, numbers: &[u64]) {
        for n in numbers {
            self.awaiting.remove(n);
        }
    }

    /// Rolls to manifest `number` (slice 036, DUR-3): a snapshot of the
    /// version this manifest describes, with `levels` its tables (the
    /// caller's live copy, checked against this writer's) and `next_file`
    /// the counter after `number` was taken from it, plus the carry record
    /// of the tables [`ManifestWriter::awaiting_deletion`] holds. In order,
    /// each step durable before the next:
    ///
    /// 1. `MANIFEST-{number}` written and synced, then the directory synced;
    /// 2. `CURRENT.tmp` written and synced, renamed over `CURRENT`, then the
    ///    directory synced (1 and 2 are [`ManifestWriter::create_carrying`]);
    /// 3. only then the old manifest removed. Its removal is not synced: an
    ///    old manifest a power loss brings back is not named by `CURRENT`,
    ///    and the next open deletes it unread (the next roll's directory
    ///    sync also makes the removal durable).
    ///
    /// Slice 039: the snapshot starts with this writer's `Identity`,
    /// unchanged, and every table keeps its nonce, uuid and shard (the
    /// carry record too, as tag 7). A `next_file` below the version's is
    /// refused (`NextFile` never decreases, across manifests too).
    ///
    /// On `Ok` this writer appends to the new manifest. Any failure, a
    /// `levels` that is not this writer's version included, poisons it:
    /// every later call returns `Error::Poisoned`. The caller holds the
    /// lock its appends are made under, so no edit lands between the
    /// snapshot and the switch.
    pub fn roll(
        &mut self,
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        next_file: u64,
        levels: Vec<Vec<TableMeta>>,
    ) -> Result<()> {
        if self.poisoned {
            return Err(Error::Poisoned);
        }
        let r = self.roll_inner(fs, dir, number, next_file, levels);
        if r.is_err() {
            self.poisoned = true;
        }
        r
    }

    fn roll_inner(
        &mut self,
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        next_file: u64,
        levels: Vec<Vec<TableMeta>>,
    ) -> Result<()> {
        if number == self.number || next_file <= number {
            return Err(Error::InvalidArgument(format!(
                "manifest roll to {number} (next_file {next_file}) from manifest {}",
                self.number
            )));
        }
        // Slice 039: `NextFile` never decreases, across manifests too.
        if next_file < self.next_file {
            return Err(Error::InvalidArgument(format!(
                "manifest roll to {number}: NextFile {next_file} is below the version's {}",
                self.next_file
            )));
        }
        let mut count = 0usize;
        for (l, ts) in levels.iter().enumerate() {
            for m in ts {
                count += 1;
                if self.tables.get(&m.number).map(|&x| usize::from(x)) != Some(l) {
                    return Err(Error::InvalidArgument(format!(
                        "manifest roll: table {} at L{l} is not in the manifest's version",
                        m.number
                    )));
                }
            }
        }
        if count != self.tables.len() {
            return Err(Error::InvalidArgument(format!(
                "manifest roll: {count} tables given, the manifest's version has {}",
                self.tables.len()
            )));
        }
        let snapshot = VersionState {
            levels,
            log_number: self.log_number,
            next_file,
            last_seq: self.last_seq,
            // Slice 039: the identity is copied unchanged.
            identity: self.identity,
        };
        let carry: Vec<(u8, TableMeta)> = self.awaiting.values().cloned().collect();
        let mut new = Self::create_carrying(fs, dir, number, &snapshot, &carry)?;
        new.awaiting = std::mem::take(&mut self.awaiting);
        let old = std::mem::replace(self, new);
        let old_path = manifest_path(dir, old.number);
        drop(old);
        fs.remove(&old_path)?;
        Ok(())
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
            e.into()
        }
    })
}

/// Checks the header of manifest `number`; returns its nonce and the
/// features it names that a reader may ignore.
fn check_header(b: &[u8], number: u64) -> Result<(u64, u32)> {
    let Some(h) = b.get(..HEADER_LEN) else {
        return Err(Error::corruption("manifest shorter than its header"));
    };
    if xxh3(&h[..HEADER_CK], SEED_FILE) != get_u64(h, HEADER_CK) {
        return Err(Error::corruption("manifest header checksum mismatch"));
    }
    if &h[..8] != MAGIC {
        return Err(Error::corruption("manifest header magic"));
    }
    if get_u32(h, 8) != VERSION {
        return Err(Unknown {
            what: "manifest version",
            found: u64::from(get_u32(h, 8)),
            supported: u64::from(VERSION),
        }
        .error());
    }
    let features = get_u32(h, HEADER_FEATURES);
    if features != 0 {
        return Err(Unknown {
            what: "manifest features",
            found: u64::from(features),
            supported: 0,
        }
        .error());
    }
    if h[HEADER_ZERO..HEADER_CK].iter().any(|&b| b != 0) {
        return Err(Error::corruption("manifest header reserved bytes"));
    }
    let n = get_u64(h, HEADER_NUMBER);
    if n != number {
        return Err(Error::corruption(format!(
            "manifest header number {n} differs from {number}, which CURRENT names"
        )));
    }
    Ok((get_u64(h, HEADER_NONCE), get_u32(h, HEADER_IGNORABLE)))
}

/// Slice FMT-A: `UnsupportedVersion` if a newer build wrote the manifest at
/// `path`: its header, or a record of it. For a manifest no `CURRENT` that
/// reads names, before an open or a repair deletes or moves it; damage, a
/// missing file and an older manifest are not this function's. Returns
/// whether the file was read: one that was not is not known to be garbage,
/// and an open leaves it where it is (slice FMT-W).
pub(crate) fn refuse_newer_file(fs: &Arc<dyn Fs>, path: &Path) -> Result<bool> {
    let Ok(b) = fs.read_all(path) else {
        return Ok(false);
    };
    let Some(h) = b.get(..HEADER_LEN) else {
        return Ok(true);
    };
    match replay_manifest(&b, get_u64(h, HEADER_NUMBER)) {
        Err(e @ Error::UnsupportedVersion { .. }) => Err(e.in_file(|| path.to_path_buf())),
        _ => Ok(true),
    }
}

/// Whether the 32 bytes at `pos` are a frame whose `hcheck` verifies with
/// `nonce`. `pos + FRAME` must be within `b`.
fn authentic(b: &[u8], pos: usize, nonce: u64) -> bool {
    hcheck(&b[pos..pos + FRAME_HCHECK], nonce) == get_u64(b, pos + FRAME_HCHECK)
}

/// The end of the record at `pos` as its frame declares it, if it is within
/// `b`. `pos + FRAME` must be within `b`.
fn declared_end(b: &[u8], pos: usize) -> Option<usize> {
    let len = usize::try_from(get_u32(b, pos)).ok()?;
    (pos + FRAME).checked_add(len).filter(|&e| e <= b.len())
}

/// Whether the record at `pos`, which ends at `end`, has a valid `pcheck`.
fn payload_verifies(b: &[u8], pos: usize, end: usize) -> bool {
    let h = get_u64(b, pos + FRAME_HCHECK);
    xxh3(&b[pos + FRAME..end], h) == get_u64(b, pos + FRAME_PCHECK)
}

/// What reading the record at a position found.
enum Rec<'a> {
    /// The valid record: its payload and end.
    Valid(&'a [u8], usize),
    /// The torn final record: recovery keeps what came before it.
    Torn,
}

/// Slice FMT-A (ruling 5): the type of the authentic frame at `pos`, if it
/// is not one this build knows.
fn unknown_type(b: &[u8], pos: usize) -> Option<Unknown> {
    (b[pos + 4] != RECORD_EDIT).then(|| Unknown {
        what: "manifest record type",
        found: u64::from(b[pos + 4]),
        supported: u64::from(RECORD_EDIT),
    })
}

/// Slice FMT-A: `UnsupportedVersion` if an authentic record at or after
/// `pos` has a type, or a tag in a payload that verifies, that this build
/// does not know. For a manifest whose replay found damage at `pos`.
///
/// Linear: each offset costs one 16-byte hash; a payload is hashed only if
/// its frame verifies and it starts at or past the end of every payload
/// hashed before it in one of two layers, so at most twice the file is
/// hashed (`wal.rs`, `byte_scan`, has the same bound for the same reason).
/// One that verifies is jumped over whole.
fn refuse_newer_after(b: &[u8], mut pos: usize, nonce: u64) -> Result<()> {
    let mut hashed = [0usize; 2];
    while pos.checked_add(FRAME).is_some_and(|e| e <= b.len()) {
        if authentic(b, pos, nonce) {
            if let Some(u) = unknown_type(b, pos) {
                return Err(u.error());
            }
            if let Some(end) = declared_end(b, pos)
                && let Some(layer) = hashed.iter_mut().find(|h| **h <= pos)
            {
                *layer = end;
                if payload_verifies(b, pos, end) {
                    if let Err(e @ Error::UnsupportedVersion { .. }) =
                        decode_payload(&b[pos + FRAME..end])
                    {
                        return Err(e);
                    }
                    pos = end;
                    continue;
                }
            }
        }
        pos += 1;
    }
    Ok(())
}

/// Reads record `index` at `pos` (decision 7).
fn read_record(b: &[u8], pos: usize, index: u64, nonce: u64) -> Result<Rec<'_>> {
    let at = |what: &str| Error::corruption(format!("manifest record {index} at {pos}: {what}"));
    if pos + FRAME > b.len() || !authentic(b, pos, nonce) {
        // Rule (b): the frame is not authentic.
        if later_frame_after(b, pos, index, nonce) {
            return Err(at("damaged, and a later record's frame is intact"));
        }
        return Ok(Rec::Torn);
    }
    // The frame is authentic, so its fields are what the writer wrote.
    if let Some(u) = unknown_type(b, pos) {
        return Err(u.error());
    }
    if b[pos + 5..pos + 8] != [0, 0, 0] {
        return Err(at("non-zero reserved bytes"));
    }
    let found = get_u64(b, pos + FRAME_INDEX);
    if found != index {
        return Err(at(&format!("index {found}, expected {index}")));
    }
    if let Some(end) = declared_end(b, pos)
        && payload_verifies(b, pos, end)
    {
        return Ok(Rec::Valid(&b[pos + FRAME..end], end));
    }
    // Rule (a): an intact frame over a bad or cut-short payload is the torn
    // tail only if the record reaches the end of the file.
    let len = u64::from(get_u32(b, pos));
    if (pos as u64) + (FRAME as u64) + len >= b.len() as u64 {
        Ok(Rec::Torn)
    } else {
        Err(at("payload checksum mismatch, and bytes follow the record"))
    }
}

/// Rule (b) of decision 7, as simplified by ruling 12: whether, at some
/// byte offset after `pos`, there is a frame that verifies with `nonce`
/// (`hcheck`) and has an index above `index`. Its payload is not looked at:
/// the writer syncs record k before it writes record k + 1, so an authentic
/// later frame proves the record at `pos` was acknowledged, even if that
/// later record is itself a torn append. A frame with an index at most
/// `index` does not count.
///
/// Strictly linear: each offset costs one 16-byte hash and nothing else.
fn later_frame_after(b: &[u8], pos: usize, index: u64, nonce: u64) -> bool {
    let Some(last) = b.len().checked_sub(FRAME) else {
        return false;
    };
    (pos + 1..=last).any(|q| authentic(b, q, nonce) && get_u64(b, q + FRAME_INDEX) > index)
}

/// Reads `CURRENT` and the manifest it names, and replays every edit.
/// Accepts a torn final edit. Deletes nothing.
pub fn recover(fs: &Arc<dyn Fs>, dir: &Path) -> Result<VersionState> {
    recover_with_removed(fs, dir).map(|(state, _)| state)
}

/// [`recover`], plus the number of every table a `RemoveTable` edit of the
/// replayed records names (slice 026): the tables the recovered manifest
/// proves dead, which open may delete. Only the manifest `CURRENT` names
/// counts, up to its torn tail.
pub fn recover_with_removed(fs: &Arc<dyn Fs>, dir: &Path) -> Result<(VersionState, BTreeSet<u64>)> {
    recover_with_dead(fs, dir).map(|(state, dead)| (state, dead.into_keys().collect()))
}

/// [`recover_with_removed`], with the level and metadata each removed table
/// had when it was added (slice 030, F1: open carries them into its new
/// manifest, see [`ManifestWriter::create_carrying`]).
#[allow(clippy::type_complexity)]
pub fn recover_with_dead(
    fs: &Arc<dyn Fs>,
    dir: &Path,
) -> Result<(VersionState, BTreeMap<u64, (u8, TableMeta)>)> {
    recover_all(fs, dir).map(|r| (r.state, r.dead))
}

/// What [`recover_all`] read.
#[derive(Debug)]
pub(crate) struct ManifestRead {
    pub state: VersionState,
    /// See [`recover_with_dead`].
    pub dead: BTreeMap<u64, (u8, TableMeta)>,
    /// Slice FMT-A: the features the header names that a reader may ignore
    /// (the u32 at 0x20); this build knows none.
    pub ignorable: u32,
}

/// [`recover_with_dead`], with the features the manifest names that this
/// build may ignore.
pub(crate) fn recover_all(fs: &Arc<dyn Fs>, dir: &Path) -> Result<ManifestRead> {
    let current = dir.join(CURRENT);
    let number =
        parse_current(&read_referenced(fs, &current)?).map_err(|e| e.in_file(|| current))?;
    let path = manifest_path(dir, number);
    let b = read_referenced(fs, &path)?;
    replay_manifest(&b, number).map_err(|e| e.in_file(|| path))
}

/// Replays the bytes `b` of manifest `number`.
fn replay_manifest(b: &[u8], number: u64) -> Result<ManifestRead> {
    let (nonce, ignorable) = check_header(b, number)?;
    let mut pos = HEADER_LEN;
    let mut index = 0u64;
    let mut replay = Replay::default();
    while pos < b.len() {
        match replay_record(b, pos, index, nonce, &mut replay) {
            Ok(Some(end)) => {
                index += 1;
                pos = end;
            }
            // The torn tail: the last edit was never acknowledged.
            Ok(None) => break,
            Err(e) => {
                if matches!(e, Error::Corruption(_)) {
                    refuse_newer_after(b, pos, nonce)?;
                }
                return Err(e);
            }
        }
    }
    if index == 0 {
        return Err(Error::corruption("manifest has no intact snapshot record"));
    }
    let dead = std::mem::take(&mut replay.removed);
    Ok(ManifestRead {
        state: replay.into_state(),
        dead,
        ignorable,
    })
}

/// Replays record `index` at `pos` into `replay`; returns its end, or
/// `None` for the torn tail.
fn replay_record(
    b: &[u8],
    pos: usize,
    index: u64,
    nonce: u64,
    replay: &mut Replay,
) -> Result<Option<usize>> {
    let Rec::Valid(payload, end) = read_record(b, pos, index, nonce)? else {
        return Ok(None);
    };
    let bad = |e: String| Error::corruption(format!("manifest record {index} at {pos}: {e}"));
    let tags = decode_payload(payload).map_err(|e| match e {
        e @ Error::UnsupportedVersion { .. } => e,
        e => bad(e.to_string()),
    })?;
    replay.apply(tags).map_err(bad)?;
    Ok(Some(end))
}

/// `dir/MANIFEST-{number:016x}`.
pub fn manifest_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("MANIFEST-{number:016x}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fs::SimFs;

    fn meta(number: u64, key_len: usize) -> TableMeta {
        TableMeta {
            number,
            size: 4096,
            smallest: vec![b'a'; key_len],
            largest: vec![b'z'; key_len],
            min_seq: 1,
            max_seq: 1,
            entries: 1,
            nonce: number,
            store_uuid: [0; 16],
            origin_shard: 0,
            rd: None,
        }
    }

    fn setup(snapshot: &VersionState) -> (Arc<dyn Fs>, PathBuf, ManifestWriter) {
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = PathBuf::from("/m");
        fs.create_dir_all(&dir).unwrap();
        let w = ManifestWriter::create(&fs, &dir, 1, snapshot).unwrap();
        (fs, dir, w)
    }

    fn manifests(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<String> {
        let mut v: Vec<String> = fs
            .list(dir)
            .unwrap()
            .into_iter()
            .filter(|n| n.starts_with("MANIFEST-"))
            .collect();
        v.sort();
        v
    }

    /// A table's size rounds up to whole pages, and the rounded size is
    /// what tag 7 records and decodes back (slice 039 follow-up).
    #[test]
    fn page_rounded_matches_tag_7() {
        for (len, want) in [
            (0, 0),
            (1, 4096),
            (4095, 4096),
            (4096, 4096),
            (4097, 8192),
            (91_786, 94_208),
            (u64::MAX, u64::MAX),
        ] {
            assert_eq!(page_rounded(len), want, "len {len}");
        }
        for len in [0u64, 1, 4096, 91_786, 1 << 40] {
            let pages = size_pages(len).unwrap();
            assert_eq!(
                u64::from(pages) * PAGE_BYTES,
                page_rounded(len),
                "len {len}"
            );
        }
    }

    /// The roll rule: due only above the bound and above twice the
    /// manifest's length at creation (header and snapshot record).
    #[test]
    fn roll_due_needs_both_conditions() {
        let (_, _, mut w) = setup(&VersionState::default());
        let s = w.snapshot_len;
        assert_eq!(w.len(), s);
        let limit = 4 * s;
        let mut n = 10;
        while w.len() <= limit {
            assert!(!w.roll_due(limit));
            let mut e = VersionEdit::new();
            e.log_number(n);
            w.append(&e).unwrap();
            n += 1;
        }
        assert!(w.roll_due(limit));
        // A large snapshot: above the bound, but not above twice itself.
        let big = VersionState {
            levels: vec![(2..40).map(|n| meta(n, 900)).collect()],
            ..VersionState::default()
        };
        let (_, _, w) = setup(&big);
        assert!(w.snapshot_len > 1024);
        assert!(
            !w.roll_due(1024),
            "{} B, snapshot {}",
            w.len(),
            w.snapshot_len
        );
    }

    /// Review round 1, ruling 1: `S` counts the carry record, so a large
    /// carry does not make every later edit roll again.
    #[test]
    fn carry_counts_in_the_roll_rule() {
        let start = VersionState {
            levels: vec![vec![meta(2, 4)]],
            log_number: 1,
            next_file: 100,
            last_seq: 1,
            identity: Identity::default(),
        };
        let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
        let dir = PathBuf::from("/m");
        fs.create_dir_all(&dir).unwrap();
        let carry: Vec<(u8, TableMeta)> = (10..90).map(|n| (1, meta(n, 1000))).collect();
        let mut w = ManifestWriter::create_carrying(&fs, &dir, 1, &start, &carry).unwrap();
        let created = w.len();
        assert_eq!(w.snapshot_len, created, "S is the file as created");
        assert!(created > 2 * 1024 * 80, "fixture: a large carry");
        // Above a small bound, but not above twice S: not due.
        assert!(!w.roll_due(MIN_MAX_MANIFEST_BYTES));
        let mut n = 2;
        while w.len() <= 2 * created {
            assert!(!w.roll_due(MIN_MAX_MANIFEST_BYTES), "due at {} B", w.len());
            let mut e = VersionEdit::new();
            e.log_number(n);
            w.append(&e).unwrap();
            n += 1;
        }
        assert!(w.roll_due(MIN_MAX_MANIFEST_BYTES));
    }

    /// A roll installs a snapshot of the writer's version with the carry of
    /// the tables awaiting deletion, removes the old manifest, and later
    /// edits go to the new one; recovery gives the same version and still
    /// names the carried tables dead.
    #[test]
    fn roll_switches_with_snapshot_and_carry() {
        let start = VersionState {
            levels: vec![vec![meta(3, 4), meta(2, 4)]],
            log_number: 5,
            next_file: 6,
            last_seq: 7,
            identity: Identity::default(),
        };
        let (fs, dir, mut w) = setup(&start);
        let mut e = VersionEdit::new();
        e.remove_table(0, 2)
            .remove_table(0, 3)
            .add_table(1, meta(6, 4))
            .log_number(8)
            .last_seq(9)
            .next_file(7);
        w.append(&e).unwrap();
        // Table 3 awaits deletion, 2 does not (deleted already); 6 is live
        // and must never be carried.
        w.awaiting_deletion([(0, meta(2, 4)), (0, meta(3, 4)), (1, meta(6, 4))]);
        w.tables_deleted(&[2]);
        let before = recover(&fs, &dir).unwrap();
        w.roll(&fs, &dir, 7, 8, before.levels.clone()).unwrap();
        assert_eq!(w.number(), 7);
        assert_eq!(manifests(&fs, &dir), vec![format!("MANIFEST-{:016x}", 7)]);
        let (after, dead) = recover_with_dead(&fs, &dir).unwrap();
        assert_eq!(after.levels, before.levels);
        assert_eq!(after.log_number, 8);
        assert_eq!(after.last_seq, 9);
        assert_eq!(after.next_file, 8);
        assert_eq!(dead.keys().copied().collect::<Vec<_>>(), vec![3]);
        // The new writer appends to the new manifest, and keeps the carry.
        let mut e = VersionEdit::new();
        e.add_table(0, meta(9, 4));
        w.append(&e).unwrap();
        assert_eq!(recover(&fs, &dir).unwrap().levels[0][0].number, 9);
        assert_eq!(w.awaiting.keys().copied().collect::<Vec<_>>(), vec![3]);
        w.tables_deleted(&[3]);
        assert!(w.awaiting.is_empty());
    }

    /// Levels that are not the writer's version, or a number that is not
    /// below `next_file`, write nothing and poison the writer.
    #[test]
    fn roll_with_a_wrong_version_poisons_and_writes_nothing() {
        let start = VersionState {
            levels: vec![vec![meta(2, 4)]],
            log_number: 1,
            next_file: 3,
            last_seq: 1,
            identity: Identity::default(),
        };
        for (number, next_file, levels) in [
            (3, 4, vec![vec![meta(2, 4)], vec![meta(9, 4)]]),
            (3, 4, vec![Vec::new(), vec![meta(2, 4)]]),
            (3, 4, Vec::new()),
            (3, 3, vec![vec![meta(2, 4)]]),
        ] {
            let (fs, dir, mut w) = setup(&start);
            let r = w.roll(&fs, &dir, number, next_file, levels);
            assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
            assert_eq!(manifests(&fs, &dir), vec![format!("MANIFEST-{:016x}", 1)]);
            assert!(matches!(
                w.append(&VersionEdit::new()),
                Err(Error::Poisoned)
            ));
            assert!(!w.roll_due(0));
        }
    }

    /// Slice 039: a roll whose `next_file` is below the version's would
    /// make `NextFile` fall across manifests: refused, nothing written, the
    /// writer poisoned. An equal one is valid.
    #[test]
    fn roll_refuses_a_falling_next_file() {
        let start = VersionState {
            levels: vec![vec![meta(2, 4)]],
            log_number: 1,
            next_file: 3,
            last_seq: 1,
            identity: Identity {
                store_uuid: [9; 16],
                origin_shard: 0,
                writer_epoch: 0,
            },
        };
        let (fs, dir, mut w) = setup(&start);
        let mut e = VersionEdit::new();
        e.next_file(20);
        w.append(&e).unwrap();
        let levels = recover(&fs, &dir).unwrap().levels;
        let r = w.roll(&fs, &dir, 5, 19, levels.clone());
        assert!(matches!(r, Err(Error::InvalidArgument(_))), "{r:?}");
        assert_eq!(manifests(&fs, &dir), vec![format!("MANIFEST-{:016x}", 1)]);
        assert!(matches!(
            w.append(&VersionEdit::new()),
            Err(Error::Poisoned)
        ));

        let (fs, dir, mut w) = setup(&start);
        w.append(&e).unwrap();
        w.roll(&fs, &dir, 5, 20, levels).unwrap();
        let v = recover(&fs, &dir).unwrap();
        assert_eq!((v.next_file, v.identity), (20, start.identity));
    }
}
