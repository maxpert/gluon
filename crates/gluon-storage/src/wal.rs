//! Write-ahead log: segmented, checksummed and chained (`the design notes`
//! §P1), in the version 2 format of slice 033 (`the design notes`).
//!
//! The items are `pub` (in a `#[doc(hidden)]` module) only so that the
//! integration tests can reach them; they are not part of the public API.
//!
//! # Format (version 2)
//!
//! A segment is the file `wal/{n:016x}.log`: a 64-byte header, then records
//! back to back with no alignment.
//!
//! ```text
//! SEGMENT HEADER (64 bytes)
//! 0x00 "GLUONWAL"  0x08 u32 version=2  0x0C u32 flags=0
//! 0x10 u64 segment number
//! 0x18 u64 prev segment number (0 = none)
//! 0x20 u64 prev_end: byte offset where valid records end in the prev segment
//! 0x28 u64 first_seq expected in this segment
//! 0x30 u64 store key K (slice FMT-W): the first 8 bytes of the store's UUID
//! 0x38 u64 XXH3-64(bytes 0x00..0x38, SEED_WAL)
//!
//! RECORD (32-byte header)
//! 0x00 u32 body_len  0x04 u8 version=2  0x05 u8 kind (1 = batch)  0x06 u16 flags=0
//! 0x08 u64 seq (seq of op 0)
//! 0x10 u32 synced_end: the segment offset through which a completed sync
//!          had made the segment durable when this record was appended
//! 0x14 u32 head_check = low 32 bits of XXH3-64(bytes 0x00..0x14, SEED_WAL_HEAD ^ N ^ K)
//! 0x18 u64 checksum = XXH3-64(bytes 0x00..0x18 ‖ body, SEED_WAL ^ N ^ K)
//! 0x20 body (the WriteBatch body)
//!      u64 link = XXH3-64(checksum bytes, seed = previous link, or the header
//!                 checksum for the first record)
//! ```
//!
//! N is the segment's number, as a u64, taken from its **file name**, never
//! from the header's bytes (slice 033, review round 1 amendment). It binds
//! each record to its segment: a stale or copied record of any other
//! segment (an older inode's bytes read back after a power loss, say) does
//! not verify, and segment numbers are never reused. A damaged segment
//! header still leaves its records verifiable. The seal rewrites a segment
//! under the same number, whole and synced, and nothing is appended to it
//! after, so its old inode's bytes cannot come back inside it.
//!
//! K is the store's key (slice FMT-W, [`StoreKey`]): one random draw per
//! store, which the manifest and every table footer record too. It binds
//! each record to its store: a value that holds a copy of another store's
//! log, or a record made from this file's constants, holds nothing that
//! verifies here. **K is given to the reader, from the manifest; it is
//! never taken from the segment it judges.** A header that verifies and
//! names another K is another store's: that segment is never part of the
//! chain, and records of this store under it are damaged, not foreign. The
//! header's own checksum is not keyed, so that a repair which has neither a
//! manifest nor a table can learn K from it ([`segment_key`]). The
//! functions that take no key read and write a log of no store, K = 0; only
//! tests call them.
//!
//! `synced_end` is [`HEADER_LEN`] for a record appended before the segment's
//! first completed sync, and after each successful [`WalWriter::sync`] the
//! segment's length when that sync started. It never decreases within a
//! segment and is never past the record's own offset, so it is a u32: a
//! segment's records start below `u32::MAX` (the engine refuses a
//! `wal_segment_bytes` above it at open).
//!
//! Limits, enforced by [`WalWriter::append`] (`InvalidArgument`) and at
//! recovery (a bad record): a body of at most [`MAX_BODY_LEN`] bytes, at
//! most [`MAX_OPS`] ops, keys of at most [`MAX_KEY_LEN`] bytes and values of
//! at most [`MAX_VALUE_LEN`].
//!
//! Formats are unfrozen and there is no migration: a segment whose header
//! is a valid version 1 header is refused with `InvalidArgument` naming the
//! WAL version, wherever recovery reads it.
//!
//! # Durability
//!
//! - `create` writes and syncs the header, then syncs the directory.
//! - `rollover` syncs the current segment before creating the next one, and
//!   records go into the next one only after its `create` has returned.
//! - `append` hands each record to the OS (one append, one flush: one
//!   `write(2)`) before it returns, so a process crash keeps every appended
//!   record; a power loss may still lose unsynced ones (slice 014).
//! - `sync` makes every record appended so far durable. Any failed write,
//!   flush or sync poisons the writer: every later call returns
//!   [`Error::Poisoned`]. Only a sync that returned `Ok` moves the
//!   `synced_end` later records carry.
//! - After recovery, [`seal_recovered`] makes the recovered tail durable
//!   before the next segment's header names its end. It rewrites the tail
//!   into a fresh file rather than syncing it: after a process crash the
//!   page cache may hold bytes recovery read that are not on disk, and after
//!   a failed sync those bytes stay readable while no later sync persists
//!   them. It is given the end recovery reported and fails, writing nothing,
//!   if the tail no longer reads to that end. The sealed tail is never
//!   appended to again: its records keep the `synced_end` they were written
//!   with, and the next segment starts again at [`HEADER_LEN`].
//!
//! # Newer versions (slice FMT-A)
//!
//! Bytes whose own checksums verify for this segment and that hold
//! something no build up to this one wrote are a newer build's:
//! [`Error::UnsupportedVersion`], never a tear, garbage or damage, and
//! nothing is written, sealed or deleted. That is a segment version other
//! than 1 and 2, or non-zero segment flags, whatever store key the header
//! names (slice FMT-W, ruling 3); a record's version, kind or flags; and a
//! batch op or keyspace. Bytes that do not verify are judged as they always
//! were, so a torn write is never taken for a newer one.
//!
//! - Where the reading of a segment stops, the record there must verify
//!   with its checksum and its link. A record after that one, or under a
//!   bad header, has no link to check: its checksum, seeded with the
//!   segment's number and the store's key, decides (ruling 3). A record image inside a record
//!   that verifies, or whose header does, is never judged.
//! - The checksum rule of the segment header and of a record, and the
//!   offsets of the magic, version and checksum, are the same in every
//!   later version (ruling 4). The bytes of a record's header that give its
//!   length and `head_check` are too.
//! - The writer's rule: a feature this build must understand is durable in
//!   the manifest, by a roll, before the first byte that uses it, and
//!   opening a store never sets one. So the manifest refuses first; the log
//!   refuses on its own evidence too.
//!
//! # Recovery
//!
//! The newest segment (at or above the floor) with a valid header, one that
//! names this store's key, is the tail. Its `prev` pointers are followed back to the floor; every segment on
//! that chain must have a valid header and must read cleanly up to its
//! successor's `prev_end`, which must fall on a record boundary. The tail
//! reads until its first bad record. Everything else at or above the floor is
//! garbage.
//!
//! A record is good only if its `head_check`, checksum and link verify, its
//! version, kind and flags are as above, its body is a well-formed batch of
//! at least one op within the limits, its seq continues the segment (the
//! first record has the header's `first_seq`, each later one the seq after
//! the previous record's last op, and no op is above `MAX_SEQ`), and its
//! `synced_end` is at least [`HEADER_LEN`], at most its own offset, and at
//! least the previous record's. A successor's `first_seq` is the seq after
//! its predecessor's last record before `prev_end`. A recovered segment is
//! never appended to: the engine opens a new segment whose `prev_end` is the
//! recovered end, so bytes past a tear are never read again.
//!
//! ## Damage, by proof (slice 033)
//!
//! Slice 030 reports, without changing what is recovered, damage that the
//! log itself proves was done to synced bytes, so that the engine can
//! refuse it or keep the evidence: a tail whose first bad record D is
//! proven synced ([`ChainEnd::damaged`]), and a segment newer than the tail
//! (or, for the engine, below it and off the chain) whose header is bad
//! although a record in it proves it synced ([`Chain::damaged`],
//! [`holds_record`]).
//!
//! The proof is a later record V of the same segment, at an offset greater
//! than D's, whose `head_check` verifies, whose `synced_end` is above D's
//! offset and at most V's own offset, whose seq is at least the one D
//! should have had, and whose checksum verifies (both under the segment's
//! seeds). V's `synced_end` says a sync covering D's bytes had completed
//! before V was written, so D's bytes were durable, and a crash cannot have
//! torn them. When D's own header verifies, its extent is known, and only a
//! V at or past D's end counts: inside it, V may be the image of a record
//! in D's own value. From D's end the scan walks framed records (review
//! round 1, M2): each record whose `head_check` and checksum verify is
//! tested as V and jumped over whole, so the images in its value are never
//! candidates; a byte scan takes over only where framing fails. Otherwise D
//! is a tear and the prefix before it is what the log holds. A segment's
//! header is synced before any record is appended to it, so any record of
//! the segment that passes these checks proves a bad header damaged.
//!
//! The scan is linear: each offset gets at most one `head_check` (20 bytes
//! hashed, after cheaper byte checks), plus at most one repeat at the
//! offset where the framed walk hands off to the byte scan (re-review
//! note: framing failed there before any checksum, and the byte scan starts
//! at that offset), and a body is checksummed only for a
//! framed record of the walk or for a candidate whose header passes, in one
//! of two layers of disjoint extents (see `byte_scan`), so the bytes
//! checksummed are at most twice the segment's length (three times with
//! crafted or misplaced records that verify but prove nothing).
//!
//! Remaining limits, all towards "torn" (the prefix is recovered, as for a
//! crash) or towards a refusal that a `paranoid_checks = false` open
//! recovers from, never towards replaying a wrong record:
//!
//! - damage after the last proven sync reads as a tear, because no later
//!   record proves those bytes were synced. That includes bytes that were
//!   synced and acknowledged but that no later record covers (the last
//!   record of a segment is the common case): if they rot, the open
//!   recovers the prefix before them, as for a tear, as v1 did;
//! - a value that embeds a record image carrying this segment's seeds (a
//!   valid record header and body, with a `synced_end` past the bad record)
//!   can make a tear read as damage, or as a newer build's record, when the
//!   image lies in a torn record or past one (a tear in its own record's
//!   header hides that record's extent, and a byte scan then reaches the
//!   image). That is a false refusal, never a loss: the image is never
//!   replayed, as replay follows the link chain. The seeds name the segment
//!   and the store (slice FMT-W), so images of any other log, such as a
//!   backup of another store's, and images made from the format's constants
//!   never verify. What is left is a copy of this same store's segment of
//!   the same number, written into that segment while it is live and torn
//!   there, or an image made by someone who has read the store's UUID;
//! - a record that starts inside the extents of two candidates checksummed
//!   before it (each failing) is not seen as a proof; only crafted bytes
//!   with many overlapping candidates that pass the header checks reach
//!   this.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::batch::{unknown_op, validate_body};
use crate::budget::Ledger;
use crate::coding::{
    SEED_WAL, SEED_WAL_HEAD, get_u16, get_u32, get_u64, put_u16, put_u32, put_u64, xxh3, xxh3_parts,
};
use crate::db::{check_number, parse_log_name};
use crate::error::{Error, Result, Unknown};
use crate::fs::{Fs, ReadableFile, WritableFile};
use crate::key::{MAX_SEQ, Seq};

/// Directory of the segments, under the store directory.
const WAL_DIR: &str = "wal";
const MAGIC: &[u8; 8] = b"GLUONWAL";
/// The segment header's version: 2 since slice 033.
const SEGMENT_VERSION: u32 = 2;
/// The version slice 033 replaced, refused with `InvalidArgument`.
const SEGMENT_VERSION_V1: u32 = 1;
/// Segment header length; also the offset where an empty segment ends, and
/// the least `synced_end` a record carries.
pub(crate) const HEADER_LEN: usize = 64;
/// Bytes of the header covered by its checksum.
const HEADER_CHECKED: usize = 0x38;
/// Record header: `body_len`, version, kind, flags, seq, `synced_end`,
/// `head_check`, checksum.
const RECORD_HEADER_LEN: usize = 32;
/// Offset of the record header's `synced_end` (u32).
const SYNCED_END_AT: usize = 0x10;
/// Offset of the record header's `head_check` (u32); also the bytes it
/// covers.
const HEAD_CHECK_AT: usize = 0x14;
/// Offset of the record checksum (u64); also the bytes of the record header
/// it covers, with the body (`head_check` included).
const CHECKSUM_AT: usize = 0x18;
/// The trailing link.
const LINK_LEN: usize = 8;
/// The record header's version: 2 since slice 033.
const RECORD_VERSION: u8 = 2;
const KIND_BATCH: u8 = 1;
/// The largest record body a writer emits: [`WalWriter::append`] refuses
/// longer ones, and the engine's batches are capped at it
/// (`max_batch_bytes`, slice 005). A stored `body_len` above it is a bad
/// record (slice 033 limits).
pub const MAX_BODY_LEN: usize = crate::db::MAX_BATCH_BYTES;
/// The longest key of an op in a record: the engine-wide limit
/// ([`crate::key::MAX_KEY_LEN`], 1 KiB).
pub const MAX_KEY_LEN: usize = crate::key::MAX_KEY_LEN;
/// The longest value of an op in a record ([`crate::key::MAX_VALUE_LEN`],
/// 64 MiB).
pub const MAX_VALUE_LEN: usize = crate::key::MAX_VALUE_LEN;
/// The most ops in one record (2^20).
pub const MAX_OPS: u32 = 1 << 20;

// A body length is a u32 field, and a body's extent fits any usize.
const _: () = assert!(MAX_BODY_LEN <= u32::MAX as usize);

/// Slice FMT-W: the store key K, which seeds every record checksum of a
/// store's log: the first 8 bytes of the store's UUID, little-endian. An
/// engine path makes one from a UUID only; it goes next to the segment
/// number wherever a log is read or written.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StoreKey(u64);

impl StoreKey {
    /// The key of a log of no store: what the functions that take no key
    /// use. Private to this module, so that no engine path can name it.
    const NONE: StoreKey = StoreKey(0);

    /// The key of the store with this UUID.
    pub(crate) fn of(store_uuid: &[u8; 16]) -> StoreKey {
        StoreKey(get_u64(store_uuid, 0))
    }

    /// The first half of the store's UUID (ruling 1).
    pub(crate) fn uuid_half(self) -> [u8; 8] {
        self.0.to_le_bytes()
    }
}

/// The seeds of one segment's records, computed once per segment from its
/// number (from its **file name**, never from its header's bytes; review
/// round 1 amendment) and its store's key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Seeds {
    /// `SEED_WAL_HEAD ^ N ^ K`, of the `head_check`.
    head: u64,
    /// `SEED_WAL ^ N ^ K`, of the checksum.
    record: u64,
}

impl Seeds {
    fn new(number: u64, key: StoreKey) -> Seeds {
        Seeds {
            head: SEED_WAL_HEAD ^ number ^ key.0,
            record: SEED_WAL ^ number ^ key.0,
        }
    }
}

/// The fields of a valid segment header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SegmentHeader {
    /// The seeds of its records, from its file name's number and the key
    /// it was judged with; [`decode_header`] checks that the stored number
    /// and key equal those.
    seeds: Seeds,
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
    /// The stored header checksum: the link seed of the first record.
    checksum: u64,
}

fn encode_header(
    number: u64,
    key: StoreKey,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
) -> (Vec<u8>, u64) {
    let mut h = Vec::with_capacity(HEADER_LEN);
    h.extend_from_slice(MAGIC);
    put_u32(&mut h, SEGMENT_VERSION);
    put_u32(&mut h, 0); // flags
    put_u64(&mut h, number);
    put_u64(&mut h, prev);
    put_u64(&mut h, prev_end);
    put_u64(&mut h, first_seq);
    put_u64(&mut h, key.0);
    let checksum = xxh3(&h, SEED_WAL);
    put_u64(&mut h, checksum);
    debug_assert_eq!(h.len(), HEADER_LEN);
    (h, checksum)
}

/// Whether a header may carry `first_seq`: the seq of a first op, or the one
/// after `MAX_SEQ` for a segment that can hold no record.
fn first_seq_in_range(first_seq: Seq) -> bool {
    (1..=MAX_SEQ + 1).contains(&first_seq)
}

/// Slice FMT-W: the store key the header at the start of `seg` names.
/// `None` if the header is short or its checksum, magic, version or flags
/// fail: then nothing says whose the segment is.
fn header_key(seg: &[u8]) -> Option<StoreKey> {
    let h = seg.get(..HEADER_LEN)?;
    if xxh3(&h[..HEADER_CHECKED], SEED_WAL) != get_u64(h, HEADER_CHECKED)
        || &h[..8] != MAGIC
        || get_u32(h, 0x08) != SEGMENT_VERSION
        || get_u32(h, 0x0C) != 0
    {
        return None;
    }
    Some(StoreKey(get_u64(h, 0x30)))
}

/// Whether the header at the start of `seg` verifies and names a store
/// other than the one with `key`.
fn names_another_store(seg: &[u8], key: StoreKey) -> bool {
    header_key(seg).is_some_and(|k| k != key)
}

/// Decodes the header at the start of `seg`, which was read from the file of
/// segment `number` of the store with `key`. `None` if it is short or fails
/// any check: checksum, magic, version, non-zero flags, another store's key,
/// a number other than the file name's, the number 0 (which `prev` uses for
/// "none"), a `prev` at the limit of file numbers, a non-zero `prev_end`
/// without a `prev`, or a `first_seq` out of range.
fn decode_header(seg: &[u8], number: u64, key: StoreKey) -> Option<SegmentHeader> {
    if header_key(seg)? != key {
        return None;
    }
    let h = seg.get(..HEADER_LEN)?;
    let checksum = get_u64(h, HEADER_CHECKED);
    let header = SegmentHeader {
        seeds: Seeds::new(number, key),
        number: get_u64(h, 0x10),
        prev: get_u64(h, 0x18),
        prev_end: get_u64(h, 0x20),
        first_seq: get_u64(h, 0x28),
        checksum,
    };
    let valid = header.number == number
        && number != 0
        && check_number("", header.prev).is_ok()
        && (header.prev != 0 || header.prev_end == 0)
        && first_seq_in_range(header.first_seq);
    valid.then_some(header)
}

/// Slice FMT-D: `Corruption` if the header at the start of `seg`, which was
/// read from segment `number`, verifies with `key` and names a `prev` at the
/// limit of file numbers. No tear leaves one, so the segment is not garbage,
/// wherever it is. A stored `number` at the limit needs no such check: it is
/// not the file name's, which is below the limit, so [`decode_header`]
/// refuses it as it does any other wrong number.
fn refuse_prev(seg: &[u8], number: u64, key: StoreKey) -> Result<()> {
    if header_key(seg) != Some(key) {
        return Ok(());
    }
    check_number(
        &format!("WAL segment {number}: the segment before it,"),
        get_u64(seg, 0x18),
    )
    .map_err(Error::corruption)
}

/// Slice 033: `InvalidArgument` naming the WAL version if `seg` (read from
/// segment `number`) starts with a WAL version 1 header: its magic, its
/// version 1 and its checksum verify. There is no migration (formats are
/// unfrozen), and such a segment is refused wherever recovery reads it,
/// never taken for garbage or damage.
fn refuse_v1(seg: &[u8], number: u64) -> Result<()> {
    let Some(h) = seg.get(..HEADER_LEN) else {
        return Ok(());
    };
    if &h[..8] == MAGIC
        && get_u32(h, 0x08) == SEGMENT_VERSION_V1
        && xxh3(&h[..HEADER_CHECKED], SEED_WAL) == get_u64(h, HEADER_CHECKED)
    {
        return Err(Error::InvalidArgument(format!(
            "WAL segment {number} is WAL version {SEGMENT_VERSION_V1}, but this build reads WAL \
             version {SEGMENT_VERSION} only, and there is no migration"
        )));
    }
    Ok(())
}

/// Slice FMT-A: what a newer build wrote in the segment header at the start
/// of `seg`, whose magic and checksum verify: a version no build up to this
/// one wrote, or, under version 2, a non-zero flag, whatever store key it
/// names (slice FMT-W, ruling 3). The
/// checksum rule and the offsets of the magic, the version and the checksum
/// are frozen for every later version (ruling 4). `None` for a header that
/// does not verify, a version 1 one ([`refuse_v1`]), and any other rule a
/// version 2 header breaks.
fn newer_header(seg: &[u8]) -> Option<Unknown> {
    let h = seg.get(..HEADER_LEN)?;
    if &h[..8] != MAGIC || xxh3(&h[..HEADER_CHECKED], SEED_WAL) != get_u64(h, HEADER_CHECKED) {
        return None;
    }
    let unknown = |what, found, supported| {
        Some(Unknown {
            what,
            found,
            supported,
        })
    };
    let (version, flags) = (get_u32(h, 0x08), get_u32(h, 0x0C));
    if version == SEGMENT_VERSION_V1 {
        None
    } else if version != SEGMENT_VERSION {
        let supported = u64::from(SEGMENT_VERSION);
        unknown("WAL segment version", u64::from(version), supported)
    } else if flags != 0 {
        unknown("WAL segment flags", u64::from(flags), 0)
    } else {
        None
    }
}

/// Slice FMT-A: what a newer build wrote in a record's header `h` (at least
/// 8 bytes): its version, kind or flags. Only for a record that verifies.
fn unknown_header(h: &[u8]) -> Option<Unknown> {
    let (version, kind, flags) = (h[4], h[5], get_u16(h, 6));
    let (what, found, supported) = if version != RECORD_VERSION {
        ("WAL record version", version.into(), RECORD_VERSION.into())
    } else if kind != KIND_BATCH {
        ("WAL record kind", kind.into(), KIND_BATCH.into())
    } else if flags != 0 {
        ("WAL record flags", flags.into(), 0)
    } else {
        return None;
    };
    Some(Unknown {
        what,
        found,
        supported,
    })
}

/// Path of the `wal/` directory under the store directory `dir`.
fn wal_dir(dir: &Path) -> PathBuf {
    dir.join(WAL_DIR)
}

/// Creates segment `number` of the store with `key`: file, header, header sync, directory sync.
/// Returns the file and the header checksum.
fn create_segment(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    number: u64,
    key: StoreKey,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
) -> Result<(Box<dyn WritableFile>, u64)> {
    if number == 0 {
        return Err(Error::InvalidArgument("WAL segment number 0".into()));
    }
    let prev_ok = if prev == 0 {
        prev_end == 0
    } else {
        prev < number && prev_end >= HEADER_LEN as u64
    };
    if !prev_ok {
        return Err(Error::InvalidArgument(format!(
            "WAL segment {number}: bad predecessor {prev} ending at {prev_end}"
        )));
    }
    if !first_seq_in_range(first_seq) {
        return Err(Error::InvalidArgument(format!(
            "WAL segment {number}: first_seq {first_seq} out of range"
        )));
    }
    let (header, checksum) = encode_header(number, key, prev, prev_end, first_seq);
    let mut file = fs.create(&segment_path(dir, number))?;
    file.append(&header)?;
    file.sync()?;
    fs.sync_dir(&wal_dir(dir))?;
    Ok((file, checksum))
}

/// Slice MEM-2: the most a writer's record buffer holds between records: a
/// longer one is freed once its record is written.
const KEPT_BUFFER: usize = 1 << 20;

/// Records up to this long are not charged: a write of small values does
/// not touch the ledger for its record. [`KEPT_BUFFER`] bounds what they
/// leave uncounted.
const UNCHARGED_RECORD: usize = 64 << 10;

/// Slice MEM-2: the record buffer's charge to the memtables share, for one
/// [`WalWriter::append`]; released on drop.
///
/// It can neither fail nor stall a write, whatever it takes the share to:
/// what decides on a write (`Core::write`: `memtables_over`,
/// `wait_for_memtables`) reads the count under the writer mutex, which the
/// caller of `append` holds, so it never sees this. For the same reason no
/// writer waits for its release, which wakes no one.
///
/// It is released before the batch's point entries are charged, and is less
/// than their charge (a record adds fewer bytes to an op than a memtable
/// does), so a batch of them that fits the share still does while its
/// record is written, and a compaction's carry, which reads the count too,
/// finds no less room than right after the write.
struct BufferCharge<'a> {
    ledger: &'a Ledger,
    bytes: u64,
}

impl<'a> BufferCharge<'a> {
    fn of(ledger: Option<&'a Ledger>, record: usize) -> Option<BufferCharge<'a>> {
        let ledger = ledger.filter(|_| record > UNCHARGED_RECORD)?;
        let bytes = record as u64;
        ledger.charge_memtable(bytes);
        Some(BufferCharge { ledger, bytes })
    }
}

impl Drop for BufferCharge<'_> {
    fn drop(&mut self) {
        self.ledger.release_unwaited(self.bytes);
    }
}

/// Writes records into one segment at a time.
pub struct WalWriter {
    fs: Arc<dyn Fs>,
    /// The store directory.
    dir: PathBuf,
    file: Box<dyn WritableFile>,
    number: u64,
    /// The store's key, which every segment it creates carries.
    key: StoreKey,
    /// The seeds of the current segment's records.
    seeds: Seeds,
    /// Bytes written to the current segment, header included.
    len: u64,
    /// Link of the last record written, or the header checksum.
    link: u64,
    /// The seq the next record must have.
    next_seq: Seq,
    /// Slice 033: the offset through which a completed sync made the
    /// current segment durable (`HEADER_LEN` before its first one), which
    /// each record carries as its `synced_end`.
    synced_end: u64,
    /// Reused for every record, so that each one is a single `append`.
    /// Between records it holds at most [`KEPT_BUFFER`] bytes.
    buf: Vec<u8>,
    /// Slice MEM-2: the store's ledger, for [`BufferCharge`].
    ledger: Option<Arc<Ledger>>,
    poisoned: bool,
}

impl fmt::Debug for WalWriter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("WalWriter")
            .field("dir", &self.dir)
            .field("number", &self.number)
            .field("len", &self.len)
            .field("next_seq", &self.next_seq)
            .field("synced_end", &self.synced_end)
            .field("poisoned", &self.poisoned)
            .finish_non_exhaustive()
    }
}

#[allow(clippy::len_without_is_empty)]
impl WalWriter {
    /// [`WalWriter::create_keyed`] for a log of no store (K = 0): for the
    /// tests of the format, never for a store's log.
    pub fn create(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        prev: u64,
        prev_end: u64,
        first_seq: Seq,
    ) -> Result<Self> {
        WalWriter::create_keyed(fs, dir, number, StoreKey::NONE, prev, prev_end, first_seq)
    }

    /// Creates segment `number` of the store with `key` in `dir`; every
    /// segment [`WalWriter::rollover`] creates later carries the same key.
    /// Returns after the header is written
    /// and synced and the directory is synced.
    ///
    /// `dir` is the store directory; its `wal/` subdirectory must exist. If
    /// this fails, the file may exist (empty or with a partial header), so
    /// the caller must not reuse `number`.
    pub(crate) fn create_keyed(
        fs: &Arc<dyn Fs>,
        dir: &Path,
        number: u64,
        key: StoreKey,
        prev: u64,
        prev_end: u64,
        first_seq: Seq,
    ) -> Result<Self> {
        let (file, checksum) = create_segment(fs, dir, number, key, prev, prev_end, first_seq)?;
        Ok(WalWriter {
            fs: Arc::clone(fs),
            dir: dir.to_path_buf(),
            file,
            number,
            key,
            seeds: Seeds::new(number, key),
            len: HEADER_LEN as u64,
            link: checksum,
            next_seq: first_seq,
            synced_end: HEADER_LEN as u64,
            buf: Vec::new(),
            ledger: None,
            poisoned: false,
        })
    }

    /// Slice MEM-2: charges the record buffer to `ledger`'s memtables share
    /// while a record is in it ([`BufferCharge`]).
    pub(crate) fn charged(mut self, ledger: Arc<Ledger>) -> Self {
        self.ledger = Some(ledger);
        self
    }

    /// Appends one record and hands it to the OS in one write before
    /// returning, so a process crash keeps it (slice 014). Not durable until
    /// [`WalWriter::sync`] returns: a power loss may still lose it.
    ///
    /// `body` must be a well-formed batch body with at least one op within
    /// the limits (see the module docs), `seq` must be the seq after the
    /// previous record's last op (the segment's `first_seq` for its first
    /// record), the last op's seq must not exceed [`MAX_SEQ`], and the
    /// segment must not be past `u32::MAX` bytes (where a record's offset,
    /// and so its `synced_end`, would no longer fit the header); otherwise
    /// this is `InvalidArgument`, nothing is written and the writer stays
    /// usable.
    pub fn append(&mut self, seq: Seq, body: &[u8]) -> Result<()> {
        self.check_poisoned()?;
        let (body_len, last_seq) = check_record(seq, self.next_seq, body)?;
        let synced_end = u32::try_from(self.synced_end)
            .ok()
            .filter(|_| self.len <= u64::from(u32::MAX))
            .ok_or_else(|| {
                Error::InvalidArgument(format!(
                    "WAL segment {} is {} bytes, past the offsets a record header names \
                     (u32); roll over first",
                    self.number, self.len
                ))
            })?;

        let record = RECORD_HEADER_LEN + body.len() + LINK_LEN;
        let charge = BufferCharge::of(self.ledger.as_deref(), record);
        let buf = &mut self.buf;
        buf.clear();
        buf.reserve(record);
        put_u32(buf, body_len);
        buf.push(RECORD_VERSION);
        buf.push(KIND_BATCH);
        put_u16(buf, 0); // flags
        put_u64(buf, seq);
        put_u32(buf, synced_end);
        // Bound to this segment by its number (review round 1 amendment) and
        // to this store by its key (slice FMT-W).
        let head = head_check(buf, self.seeds);
        put_u32(buf, head);
        let checksum = record_checksum(&buf[..CHECKSUM_AT], body, self.seeds);
        put_u64(buf, checksum);
        buf.extend_from_slice(body);
        let link = next_link(checksum, self.link);
        put_u64(buf, link);

        // One append and one flush: the record reaches the OS in one write
        // before this returns, so a process crash keeps it (slice 014).
        let r = self.file.append(buf).and_then(|()| self.file.flush());
        let written = buf.len() as u64;
        if buf.capacity() > KEPT_BUFFER {
            *buf = Vec::new();
        }
        drop(charge);
        if let Err(e) = r {
            self.poisoned = true;
            return Err(e.into());
        }
        self.len += written;
        self.link = link;
        self.next_seq = last_seq + 1;
        Ok(())
    }

    /// Makes every record appended so far durable. On success, records
    /// appended from now on carry the segment's length when this sync
    /// started as their `synced_end`; a failed sync changes nothing but
    /// poisons the writer.
    pub fn sync(&mut self) -> Result<()> {
        self.check_poisoned()?;
        let started = self.len;
        match self.file.sync() {
            Ok(()) => {
                self.synced_end = started;
                Ok(())
            }
            Err(e) => {
                self.poisoned = true;
                Err(e.into())
            }
        }
    }

    /// Rolls over to segment `number`: syncs the current segment, then
    /// creates the next one (as [`WalWriter::create`], with `prev` = the
    /// current number and `prev_end` = the current length) and writes into it
    /// from then on. On success every record appended before it is durable,
    /// as after [`WalWriter::sync`], and the new segment's records start
    /// again from a `synced_end` of [`HEADER_LEN`]: the sync of the old
    /// segment covers none of the new one's bytes.
    ///
    /// `number` must be greater than the current number and `first_seq` must
    /// be the seq the next record would have had; otherwise this is
    /// `InvalidArgument` and nothing happens. Any other failure poisons the
    /// writer.
    pub fn rollover(&mut self, number: u64, first_seq: Seq) -> Result<()> {
        self.check_poisoned()?;
        if number <= self.number {
            return Err(Error::InvalidArgument(format!(
                "WAL rollover from segment {} to {number}",
                self.number
            )));
        }
        if first_seq != self.next_seq {
            return Err(Error::InvalidArgument(format!(
                "WAL rollover to first_seq {first_seq}, but the next seq is {}",
                self.next_seq
            )));
        }
        // Segment N is durable before N+1 exists (P1 rollover rule).
        if let Err(e) = self.file.sync() {
            self.poisoned = true;
            return Err(e.into());
        }
        match create_segment(
            &self.fs,
            &self.dir,
            number,
            self.key,
            self.number,
            self.len,
            first_seq,
        ) {
            Ok((file, checksum)) => {
                self.file = file;
                self.number = number;
                self.seeds = Seeds::new(number, self.key);
                self.len = HEADER_LEN as u64;
                self.link = checksum;
                self.synced_end = HEADER_LEN as u64;
                Ok(())
            }
            Err(e) => {
                self.poisoned = true;
                Err(e)
            }
        }
    }

    /// Number of the segment being written.
    pub fn number(&self) -> u64 {
        self.number
    }

    /// Length in bytes of the segment being written, header included: the
    /// byte offset where its records end, i.e. the successor's `prev_end`.
    pub fn len(&self) -> u64 {
        self.len
    }

    /// Slice 059: the offset through which a completed sync made the
    /// current segment durable ([`HEADER_LEN`] before its first one): the
    /// synced end `Db::verify` reads the segment up to.
    pub fn synced_end(&self) -> u64 {
        self.synced_end
    }

    /// Whether a failed write, flush or sync poisoned the writer (slice
    /// 030, F5: `close` and `sync_wal` still sync a healthy WAL on a store
    /// that a background step poisoned).
    pub fn is_poisoned(&self) -> bool {
        self.poisoned
    }

    fn check_poisoned(&self) -> Result<()> {
        if self.poisoned {
            Err(Error::Poisoned)
        } else {
            Ok(())
        }
    }
}

/// Checks what `append` is given against what recovery accepts; returns
/// `body_len` and the seq of the last op.
fn check_record(seq: Seq, next_seq: Seq, body: &[u8]) -> Result<(u32, Seq)> {
    if body.len() > MAX_BODY_LEN {
        return Err(Error::InvalidArgument(format!(
            "WAL record body of {} bytes above {MAX_BODY_LEN}",
            body.len()
        )));
    }
    let body_len = u32::try_from(body.len())
        .map_err(|_| Error::InvalidArgument("WAL record body over 4 GiB".into()))?;
    let count =
        validate_body(body).map_err(|e| Error::InvalidArgument(format!("WAL record body: {e}")))?;
    if count == 0 {
        return Err(Error::InvalidArgument("WAL batch with no ops".into()));
    }
    if seq != next_seq {
        return Err(Error::InvalidArgument(format!(
            "WAL record seq {seq}, but the next seq is {next_seq}"
        )));
    }
    let last = last_seq(seq, count).ok_or_else(|| {
        Error::InvalidArgument(format!(
            "WAL record seq {seq} with {count} ops is out of range"
        ))
    })?;
    Ok((body_len, last))
}

/// The seq of the last op of a record at `seq` with `count` ops, if every op
/// is in `1..=MAX_SEQ`.
fn last_seq(seq: Seq, count: u32) -> Option<Seq> {
    if seq == 0 || count == 0 {
        return None;
    }
    seq.checked_add(u64::from(count) - 1)
        .filter(|&l| l <= MAX_SEQ)
}

/// The `head_check` of a record header (at least its first 20 bytes) of the
/// segment with `seeds`: the low 32 bits of XXH3-64 of bytes `0x00..0x14`
/// with [`Seeds::head`].
fn head_check(h: &[u8], seeds: Seeds) -> u32 {
    // The low 32 bits, by definition of the field.
    xxh3(&h[..HEAD_CHECK_AT], seeds.head) as u32
}

/// Whether the record header `h` (at least 24 bytes) of the segment with
/// `seeds` has a `head_check` that verifies.
fn head_ok(h: &[u8], seeds: Seeds) -> bool {
    head_check(h, seeds) == get_u32(h, HEAD_CHECK_AT)
}

/// The checksum of a record of the segment with `seeds`, over its first 24
/// bytes and its body, which are not contiguous in the record: XXH3-64 with
/// [`Seeds::record`].
fn record_checksum(header: &[u8], body: &[u8], seeds: Seeds) -> u64 {
    #[cfg(test)]
    scan_meter::add((header.len() + body.len()) as u64);
    xxh3_parts(&[header, body], seeds.record)
}

/// Slice 031 (red test 5), test builds only: the bytes [`record_checksum`]
/// has hashed on this thread, and a cap past which it panics, so that a
/// test can bound a scan's cost without waiting for a quadratic one to
/// finish.
#[cfg(test)]
pub(crate) mod scan_meter {
    use std::cell::Cell;

    thread_local! {
        static BYTES: Cell<u64> = const { Cell::new(0) };
        static CAP: Cell<u64> = const { Cell::new(u64::MAX) };
    }

    /// Counts `n` bytes hashed; panics once the count passes the cap.
    pub(crate) fn add(n: u64) {
        let b = BYTES.with(|c| {
            let b = c.get().saturating_add(n);
            c.set(b);
            b
        });
        let cap = CAP.with(Cell::get);
        assert!(b <= cap, "checksummed {b} B, past the cap of {cap} B");
    }

    /// Zeroes the count and sets the cap.
    pub(crate) fn reset(cap: u64) {
        BYTES.with(|c| c.set(0));
        CAP.with(|c| c.set(cap));
    }

    /// The bytes counted since the last [`reset`].
    pub(crate) fn bytes() -> u64 {
        BYTES.with(Cell::get)
    }
}

fn next_link(checksum: u64, prev_link: u64) -> u64 {
    xxh3(&checksum.to_le_bytes(), prev_link)
}

/// What [`recover`] found.
#[derive(Debug)]
pub struct Recovered {
    /// Every record on the chain, oldest first, as `(seq of op 0, body)`.
    pub records: Vec<(Seq, Vec<u8>)>,
    /// The tail segment and the byte offset where its valid records end.
    pub tail: Option<(u64, u64)>,
    /// Segment numbers on the chain from the floor to the tail, ascending.
    pub chain: Vec<u64>,
    /// Segments at or above the floor with an invalid header or off the
    /// chain, ascending.
    pub garbage: Vec<u64>,
    /// Largest sequence number recovered: the last op seq of every record,
    /// and the tail header's `first_seq - 1`; 0 without a tail.
    pub max_seq: Seq,
}

/// A segment on the chain: its header and its whole file.
struct Segment {
    header: SegmentHeader,
    bytes: Vec<u8>,
}

/// One valid record, located in its segment.
struct RecordAt {
    seq: Seq,
    /// Seq of its last op.
    last_seq: Seq,
    body_start: usize,
    body_end: usize,
    /// Offset just past its link.
    end: usize,
    link: u64,
    /// Its `synced_end`.
    synced_end: usize,
}

/// Why the record where reading stopped is bad.
#[derive(Debug, Clone, Copy)]
struct Bad {
    why: &'static str,
    /// Its checksum verifies: it is a record of this segment, whole, and
    /// something else about it is wrong.
    sound: bool,
    /// Slice FMT-A: its checksum and its link verify, and it holds
    /// something this build does not know: a newer build wrote it.
    newer: Option<Unknown>,
}

impl From<&'static str> for Bad {
    fn from(why: &'static str) -> Bad {
        Bad {
            why,
            sound: false,
            newer: None,
        }
    }
}

/// Parses the record at `at`, which must end within `seg`. `link` is the
/// previous link, `expected` the seq it must have, and `synced` the
/// previous record's `synced_end` ([`HEADER_LEN`] for the first record).
/// `Err` says why the record is bad.
///
/// `seg` holds the segment's bytes from offset `base` on (0 for a whole
/// segment; slice 059's verify passes a window of it): `at` and the
/// offsets returned are the segment's, as the `synced_end` rule needs.
///
/// The `head_check` is checked before anything else, so that a header that
/// fails it costs no checksum (slice 033, rule 4): its stored length is not
/// trusted.
fn parse_record(
    seg: &[u8],
    base: usize,
    seeds: Seeds,
    at: usize,
    link: u64,
    expected: Seq,
    synced: usize,
) -> std::result::Result<RecordAt, Bad> {
    let rel = at.checked_sub(base).ok_or("record before the bytes read")?;
    let body_start = rel
        .checked_add(RECORD_HEADER_LEN)
        .filter(|&e| e <= seg.len())
        .ok_or("truncated record header")?;
    let h = &seg[rel..body_start];
    if !head_ok(h, seeds) {
        return Err("record head_check mismatch".into());
    }
    let body_len = get_u32(h, 0) as usize;
    if body_len > MAX_BODY_LEN && unknown_header(h).is_none() {
        return Err("record body above the limit".into());
    }
    let body_end = body_start
        .checked_add(body_len)
        .ok_or("record length overflow")?;
    let end = body_end
        .checked_add(LINK_LEN)
        .filter(|&e| e <= seg.len())
        .ok_or("truncated record")?;
    let checksum = get_u64(h, CHECKSUM_AT);
    let body = &seg[body_start..body_end];
    if record_checksum(&h[..CHECKSUM_AT], body, seeds) != checksum {
        return Err("record checksum mismatch".into());
    }
    let next = next_link(checksum, link);
    if get_u64(seg, body_end) != next {
        return Err(Bad {
            sound: true,
            ..Bad::from("record link mismatch")
        });
    }
    // The record is authentic from here on. What it holds that this build
    // does not know is judged before any other rule it breaks.
    if let Some(u) = unknown_header(h) {
        return Err(Bad {
            why: u.what,
            sound: true,
            newer: Some(u),
        });
    }
    let bad = |why| Bad {
        why,
        sound: true,
        newer: unknown_op(body),
    };
    let seq = get_u64(h, 0x08);
    if seq != expected {
        return Err(bad("record seq does not continue the segment"));
    }
    let synced_end = get_u32(h, SYNCED_END_AT) as usize;
    if synced_end < HEADER_LEN || synced_end > at || synced_end < synced {
        return Err(bad("record synced_end out of order"));
    }
    let count = validate_body(body).map_err(|_| bad("malformed batch body"))?;
    if count == 0 {
        return Err(bad("batch with no ops"));
    }
    let last_seq = last_seq(seq, count).ok_or_else(|| bad("record seq out of range"))?;
    // `base + seg.len()` is an offset in the segment: no overflow.
    Ok(RecordAt {
        seq,
        last_seq,
        body_start: base + body_start,
        body_end: base + body_end,
        end: base + end,
        link: next,
        synced_end,
    })
}

/// Where reading a segment stopped.
struct ReadEnd {
    /// Offset where the valid records end.
    at: usize,
    /// The seq after the last valid record (`first_seq` if there is none).
    next_seq: Seq,
    /// The link of the last valid record (the header checksum if there is
    /// none): the link seed of the record at `at`.
    link: u64,
    /// Why reading stopped before the limit, if it did.
    why: Option<&'static str>,
    /// The checksum of the record at `at` verifies (see [`Bad::sound`]).
    sound: bool,
    /// Slice FMT-A: the record at `at` was written by a newer build (see
    /// [`Bad::newer`]).
    newer: Option<Unknown>,
}

/// Reads the records of `seg` up to `limit`, passing each good one's seq of
/// op 0 and body to `on_record`. An error from `on_record` ends the read
/// and is returned.
fn read_records(
    seg: &Segment,
    limit: usize,
    mut on_record: impl FnMut(Seq, &[u8]) -> Result<()>,
) -> Result<ReadEnd> {
    let bytes = &seg.bytes[..limit];
    let mut at = HEADER_LEN;
    let mut link = seg.header.checksum;
    let mut next_seq = seg.header.first_seq;
    let mut synced = HEADER_LEN;
    while at < limit {
        match parse_record(bytes, 0, seg.header.seeds, at, link, next_seq, synced) {
            Ok(r) => {
                on_record(r.seq, &bytes[r.body_start..r.body_end])?;
                link = r.link;
                at = r.end;
                next_seq = r.last_seq + 1;
                synced = r.synced_end;
            }
            Err(bad) => {
                return Ok(ReadEnd {
                    at,
                    next_seq,
                    link,
                    why: Some(bad.why),
                    sound: bad.sound,
                    newer: bad.newer,
                });
            }
        }
    }
    Ok(ReadEnd {
        at,
        next_seq,
        link,
        why: None,
        sound: false,
        newer: None,
    })
}

/// What the bytes past a bad record, or past a bad header, hold.
#[derive(Debug, Clone, Copy, Default)]
struct Scan {
    /// Slice 033: a record that proves the bytes at `covers` synced.
    proven: bool,
    /// Slice FMT-A (ruling 3): the first record a newer build wrote. Its
    /// `head_check` and checksum verify under this segment's seeds; its
    /// link cannot be checked past the damage. It says more than `proven`:
    /// the segment is a newer build's, whatever happened to its bytes.
    newer: Option<Unknown>,
}

impl Scan {
    /// Takes in the record at `p`, whose checksum verifies and which ends
    /// at `end`.
    fn judge(&mut self, seg: &[u8], p: usize, end: usize) {
        let h = &seg[p..p + RECORD_HEADER_LEN];
        self.newer =
            unknown_header(h).or_else(|| unknown_op(&seg[p + RECORD_HEADER_LEN..end - LINK_LEN]));
    }
}

/// Slice 033 (rules 2 and 3): what follows the bad record D (`end`) where
/// the reading of `seg`, the segment with `seeds`, stopped. `proven`: `seg` holds proof that the byte at `covers` had been
/// synced; with D's offset there, D was damaged after it was written rather
/// than torn by a crash.
///
/// The proof is a later record V as the module docs say: V's `synced_end`
/// is above D's offset. If D's own header verifies (its `head_check`, and
/// a length within the limit), D's extent is known and only a V at or past
/// D's end counts: inside it, V may be the image of a record in D's own
/// value. From D's end the scan walks framed records (review round 1, M2):
/// a record whose `head_check` and checksum verify is tested as V and then
/// jumped over whole, so the record images in its value are never
/// candidates. From the first offset where framing fails, and from D's
/// first byte on when D's own header does not verify, it falls back to the
/// byte scan of [`byte_scan`].
///
/// Slice FMT-A: a record met on the way that a newer build wrote ends the
/// scan (`newer`), by the same rule for what is a candidate. D itself is
/// not judged here: the strict read did, with its link.
///
/// Cost: the framed records walked are checksummed once each and are
/// disjoint, and they end where the byte scan starts; the record where
/// framing failed, if it was checksummed, joins the byte scan's first
/// layer. So the bytes checksummed stay at most twice the segment's length
/// (and see [`byte_scan`]), D's own checksum (in the strict read, before
/// `d`'s end) included.
fn scan_after(seg: &[u8], seeds: Seeds, end: &ReadEnd, covers: usize) -> Scan {
    let d = end.at;
    let min_seq = end.next_seq;
    let mut out = Scan::default();
    let Some(mut p) = framed_end(seg, seeds, d) else {
        return byte_scan(seg, seeds, d + 1, [d + 1, d + 1], covers, min_seq, out);
    };
    // The framed walk from D's end.
    while p
        .checked_add(RECORD_HEADER_LEN + LINK_LEN)
        .is_some_and(|e| e <= seg.len())
    {
        let Some(e) = framed_end(seg, seeds, p).filter(|&e| e <= seg.len()) else {
            // Framing fails at `p` before any checksum.
            return byte_scan(seg, seeds, p, [p, p], covers, min_seq, out);
        };
        let c = Candidate { end: e };
        if !candidate_verifies(seg, seeds, p, c) {
            // Framing fails at `p`; its claimed extent was checksummed, so
            // it is the first layer's first member.
            return byte_scan(seg, seeds, p + 1, [e, p + 1], covers, min_seq, out);
        }
        out.proven |= proves(seg, p, covers, min_seq);
        out.judge(seg, p, e);
        if out.newer.is_some() {
            return out;
        }
        p = e;
    }
    out
}

/// Slice FMT-A: reads what stopped the reading of a segment (`end`), up
/// to the end of `seg`: `UnsupportedVersion` naming `path` if a newer build
/// wrote the record there or one after it, else whether D's bytes are
/// proven synced ([`scan_after`]).
fn refuse_newer_end(
    seg: &[u8],
    seeds: Seeds,
    end: &ReadEnd,
    path: impl FnOnce() -> PathBuf,
) -> Result<bool> {
    if end.why.is_none() {
        return Ok(false);
    }
    let (proven, newer) = match end.newer {
        Some(u) => (false, Some(u)),
        None => {
            let s = scan_after(seg, seeds, end, end.at);
            (s.proven, s.newer)
        }
    };
    match newer {
        Some(u) => Err(u.at(path())),
        None => Ok(proven),
    }
}

/// Where the record at `p` of the segment with `seeds` ends by its stored length, if its
/// header lies in `seg`, its `head_check` verifies and the length is within
/// the limit (this build's limit is not a newer record's); the end may lie
/// past `seg`.
fn framed_end(seg: &[u8], seeds: Seeds, p: usize) -> Option<usize> {
    let h = seg.get(p..p.checked_add(RECORD_HEADER_LEN)?)?;
    if !head_ok(h, seeds) {
        return None;
    }
    let body_len = get_u32(h, 0) as usize;
    if body_len > MAX_BODY_LEN && unknown_header(h).is_none() {
        return None;
    }
    (p + RECORD_HEADER_LEN + LINK_LEN).checked_add(body_len)
}

/// A record at `p` that may prove bytes before `covers` synced (see
/// [`candidate_at`]): where its claimed bytes end.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    end: usize,
}

/// Whether the record header at `p` (which lies in `seg`) passes the
/// checks of a proof that the byte at `covers` had been synced, but for
/// its `head_check` and checksum: its version, kind and flags are right,
/// its `synced_end` is above `covers`, at least [`HEADER_LEN`] and at most
/// `p`, and its seq is at least `min_seq` (and 1) and at most [`MAX_SEQ`].
fn proves(seg: &[u8], p: usize, covers: usize, min_seq: Seq) -> bool {
    let h = &seg[p..p + RECORD_HEADER_LEN];
    if h[4] != RECORD_VERSION || h[5] != KIND_BATCH || get_u16(h, 6) != 0 {
        return false;
    }
    let synced_end = get_u32(h, SYNCED_END_AT) as usize;
    if synced_end <= covers || synced_end < HEADER_LEN || synced_end > p {
        return false;
    }
    let seq = get_u64(h, 0x08);
    seq >= min_seq.max(1) && seq <= MAX_SEQ
}

/// The candidate record at `p` of the segment with `seeds`: `None`, with nothing
/// checksummed, unless the record its length claims ends inside `seg` and
/// its `head_check` verifies under the segment's seed (one 20-byte hash,
/// after the length check).
fn candidate_at(seg: &[u8], seeds: Seeds, p: usize) -> Option<Candidate> {
    let left = seg.len().checked_sub(p)?;
    let room = left.checked_sub(RECORD_HEADER_LEN + LINK_LEN)?;
    if get_u32(seg, p) as usize > room {
        return None;
    }
    let end = framed_end(seg, seeds, p)?;
    (end <= seg.len()).then_some(Candidate { end })
}

/// Whether the candidate at `p` of the segment with `seeds` (see [`candidate_at`]) is a
/// record whose checksum verifies under the segment's seed: the 64-bit
/// checksum decides, the 32-bit `head_check` only filters.
fn candidate_verifies(seg: &[u8], seeds: Seeds, p: usize, c: Candidate) -> bool {
    let h = &seg[p..p + RECORD_HEADER_LEN];
    let body = &seg[p + RECORD_HEADER_LEN..c.end - LINK_LEN];
    record_checksum(&h[..CHECKSUM_AT], body, seeds) == get_u64(h, CHECKSUM_AT)
}

/// Slice 033 (rules 2 and 4): the records at or after `from` in `seg`,
/// the segment with `seeds`, found without framing: whether one proves the byte at
/// `covers` synced ([`proves`]; `min_seq` is the seq the first bad record
/// should have had) and, slice FMT-A, the first one a newer build wrote.
/// Either is a candidate ([`candidate_at`]) whose checksum verifies under
/// the segment's seed. Its link is not checked: the damage may span the
/// records between. A record of another segment (a stale or copied one)
/// or of another store never verifies (review round 1, M1; slice FMT-W). `out` is what the caller found
/// before `from`; a newer record ends the scan, a proof does not.
///
/// A record that starts inside one that verified is an image in its value:
/// it is never judged newer.
///
/// Cost: linear in the segment's length. One pass over the offsets from
/// `from` on, with a `head_check` at most once per offset; a candidate that
/// may prove is checksummed only if its offset lies at or past the end of
/// every candidate checksummed before it in one of two layers (`frontier`,
/// where each layer's checksummed bytes end so far), and then joins that
/// layer. The candidates of a layer are disjoint, so the bytes checksummed
/// from `from` on are at most twice the segment's length. The scan jumps
/// over offsets inside every frontier.
///
/// Two layers rather than one so that one long failing candidate (a
/// misdirected sector, or a damaged length in a forged header) does not
/// hide the real records inside its claimed extent: the first of them that
/// verifies goes to the second layer and is the proof (review L4 of slice
/// 031). A record hidden under two failing candidates is not seen.
///
/// Slice FMT-A: a candidate that cannot prove (a newer version, a seq or a
/// `synced_end` that proves nothing) goes to a third layer of its own, so
/// it never hides a proof; it adds at most the segment's length once more.
fn byte_scan(
    seg: &[u8],
    seeds: Seeds,
    from: usize,
    mut frontier: [usize; 2],
    covers: usize,
    min_seq: Seq,
    mut out: Scan,
) -> Scan {
    let mut p = from;
    // Where the third layer's checksummed bytes end, and the last record
    // that verified.
    let mut other = from;
    let mut verified = from;
    while p
        .checked_add(RECORD_HEADER_LEN + LINK_LEN)
        .is_some_and(|e| e <= seg.len())
    {
        let free = frontier[0].min(frontier[1]).min(other);
        if p < free {
            p = free;
            continue;
        }
        if let Some(c) = candidate_at(seg, seeds, p) {
            let proof = proves(seg, p, covers, min_seq);
            let free = if proof {
                let layer = usize::from(p < frontier[0]);
                let free = p >= frontier[layer];
                if free {
                    frontier[layer] = c.end;
                }
                free
            } else {
                let free = p >= other;
                if free {
                    other = c.end;
                }
                free
            };
            if free && candidate_verifies(seg, seeds, p, c) {
                if p >= verified {
                    out.judge(seg, p, c.end);
                    if out.newer.is_some() {
                        return out;
                    }
                    verified = c.end;
                }
                if proof || out.proven {
                    // Nothing inside it can tell more.
                    out.proven = true;
                    p = c.end;
                    continue;
                }
            }
        }
        p += 1;
    }
    out
}

/// Slice 030 (ruling 7 and F2), slice 033: whether the segment `seg` (a
/// whole file, read from segment `number`) holds a record that proves it
/// synced: a record of this segment (see [`byte_scan`]; seeded with
/// `number`, from the file name, and the store's `key`) at any offset after the header, with a
/// seq of at least the header's `first_seq` if the header is valid. Its
/// link is not checked, and the first record need not be the one: the
/// damage that broke the header may reach into the records after it.
///
/// A segment's header is synced before any record is appended to it, and
/// segments are never reused, so a crash leaves at most a header and never
/// a record behind a bad one: a record there proves the header was damaged
/// after it was synced (every record's `synced_end` is at least the
/// header's length). Likewise a first open that never completed wrote no
/// record (F2). The seeds are the file name's number and the store's key,
/// never the header's bytes, so a damaged header leaves its records
/// provable, another store's header over them included.
///
/// Slice FMT-A: `newer` is the header a newer build wrote, or its first
/// record. Under a valid header the records are read by their links first,
/// so that the one where the reading stops is judged with its link, as
/// recovery judges it.
///
/// Cost: as [`byte_scan`]'s, at most twice the segment's length
/// checksummed (a record that verifies but proves nothing aside).
fn scan_segment(seg: Vec<u8>, number: u64, key: StoreKey) -> Result<Scan> {
    let mut out = Scan {
        proven: false,
        newer: newer_header(&seg),
    };
    if out.newer.is_some() {
        return Ok(out);
    }
    let Some(header) = decode_header(&seg, number, key) else {
        let from = HEADER_LEN;
        let seeds = Seeds::new(number, key);
        return Ok(byte_scan(&seg, seeds, from, [from, from], 0, 1, out));
    };
    let seg = Segment { header, bytes: seg };
    let end = read_records(&seg, seg.bytes.len(), |_, _| Ok(()))?;
    out.proven =
        end.at > HEADER_LEN || (end.sound && proves(&seg.bytes, end.at, 0, header.first_seq));
    if end.newer.is_some() {
        out.newer = end.newer;
    } else if end.why.is_some() {
        let after = scan_after(&seg.bytes, header.seeds, &end, 0);
        out.proven |= after.proven;
        out.newer = after.newer;
    }
    Ok(out)
}

/// Slice 030 (F2, ruling 1): whether WAL segment `n` of the store in `dir`
/// holds at least one record (see [`scan_segment`]). Reads the
/// whole file, and tells `held` the bytes it holds while it does (then 0),
/// so that the caller can charge them as it charges the replay's segment
/// (review round 1); a read error is returned, and a WAL version 1 header
/// is `InvalidArgument` (slice 033). A segment whose header, or a record in
/// it, a newer build wrote is `UnsupportedVersion` (slice FMT-A).
///
/// For a log of no store (K = 0); the engine calls [`holds_record_keyed`].
pub fn holds_record(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    n: u64,
    held: &mut dyn FnMut(u64),
) -> Result<bool> {
    holds_record_keyed(fs, &segment_path(dir, n), n, StoreKey::NONE, held)
}

/// [`holds_record`] for segment `n` of the store with `key`, stored at
/// `path`: slice 059c (repair, re-review 2 M1) reads a segment a failed
/// repair set aside in `lost/`, where its name may carry a `.{k}` suffix.
pub(crate) fn holds_record_keyed(
    fs: &Arc<dyn Fs>,
    path: &Path,
    n: u64,
    key: StoreKey,
    held: &mut dyn FnMut(u64),
) -> Result<bool> {
    let scan = |bytes| scan_whole(bytes, path, n, key);
    Ok(read_charged(fs, path, held, scan)?.unwrap_or(false))
}

/// Slice FMT-W: whether segment `n`, stored at `path`, is another store's:
/// its header verifies and names a key other than `key`, and it holds no
/// record of the store with `key` (one that does is this store's, damaged:
/// ruling 9). Errors as [`holds_record`]'s.
pub(crate) fn is_another_stores(
    fs: &Arc<dyn Fs>,
    path: &Path,
    n: u64,
    key: StoreKey,
    held: &mut dyn FnMut(u64),
) -> Result<bool> {
    let scan = |bytes: Vec<u8>| {
        let another = names_another_store(&bytes, key);
        Ok(!scan_whole(bytes, path, n, key)? && another)
    };
    Ok(read_charged(fs, path, held, scan)?.unwrap_or(false))
}

/// Slice FMT-W, for a repair that knows no key: the key the header of
/// segment `n`, stored at `path`, names, and whether the segment holds a
/// record under it. `None` if its header does not verify as segment `n`'s.
/// What a newer build wrote is not refused here.
pub(crate) fn segment_key(
    fs: &Arc<dyn Fs>,
    path: &Path,
    n: u64,
) -> Result<Option<(StoreKey, bool)>> {
    let scan = |bytes: Vec<u8>| {
        let Some(key) = header_key(&bytes).filter(|&k| decode_header(&bytes, n, k).is_some())
        else {
            return Ok(None);
        };
        let s = scan_segment(bytes, n, key)?;
        Ok(Some((key, s.proven || s.newer.is_some())))
    };
    Ok(read_charged(fs, path, &mut |_| {}, scan)?.flatten())
}

/// Slice FMT-W (ruling 2), for a store without `CURRENT`, so without a key:
/// whether segment `n` is longer than its header. A record is written only
/// after the first `CURRENT` is durable, so such a segment is a store's
/// that lost it, whatever its bytes still prove. What a newer build wrote,
/// judged with the key the header names, is `UnsupportedVersion`, and a WAL
/// version 1 header `InvalidArgument`.
pub(crate) fn outgrew_its_header(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    n: u64,
    held: &mut dyn FnMut(u64),
) -> Result<bool> {
    let path = segment_path(dir, n);
    let scan = |bytes: Vec<u8>| {
        let longer = bytes.len() > HEADER_LEN;
        refuse_v1(&bytes, n)?;
        if let Some(u) = newer_header(&bytes) {
            return Err(u.at(path.clone()));
        }
        // Without a header that verifies no key is known, and no record can
        // be judged.
        if let Some(key) = header_key(&bytes) {
            let prev = refuse_prev(&bytes, n, key);
            scan_whole(bytes, &path, n, key)?;
            prev?;
        }
        Ok(longer)
    };
    Ok(read_charged(fs, &path, held, scan)?.unwrap_or(false))
}

/// Reads the segment file at `path` whole and passes its bytes to `f`,
/// telling `held` how many it holds meanwhile; `None` for one shorter than
/// a header.
fn read_charged<T>(
    fs: &Arc<dyn Fs>,
    path: &Path,
    held: &mut dyn FnMut(u64),
    f: impl FnOnce(Vec<u8>) -> Result<T>,
) -> Result<Option<T>> {
    let file = fs.open(path)?;
    let len = file.len();
    if len < HEADER_LEN as u64 {
        return Ok(None);
    }
    held(len);
    let r = read_whole(&*file).and_then(f);
    held(0);
    r.map(Some)
}

/// Whether `bytes`, the whole of segment `n` of the store with `key`, hold
/// a record of it, with the refusals of [`holds_record`].
fn scan_whole(bytes: Vec<u8>, path: &Path, n: u64, key: StoreKey) -> Result<bool> {
    refuse_v1(&bytes, n)?;
    let s = scan_segment(bytes, n, key)?;
    match s.newer {
        Some(u) => Err(u.at(path.to_path_buf())),
        None => Ok(s.proven),
    }
}

/// Slice FMT-A: `UnsupportedVersion` if a newer build wrote WAL segment `n`
/// (see [`holds_record`]). Anything else about it, a failed read included,
/// is left to the caller's own reading.
pub(crate) fn refuse_newer_segment(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    n: u64,
    key: StoreKey,
    held: &mut dyn FnMut(u64),
) -> Result<()> {
    match holds_record_keyed(fs, &segment_path(dir, n), n, key, held) {
        Err(e @ Error::UnsupportedVersion { .. }) => Err(e),
        _ => Ok(()),
    }
}

/// Slice 032 follow-up (ruling 7 below the tail): whether WAL segment `n`
/// of the store in `dir` has a valid header. Reads the header only; a read
/// error is returned, and a WAL version 1 header is `InvalidArgument`
/// (slice 033). For a log of no store (K = 0); the engine calls
/// [`header_valid_keyed`].
pub fn header_valid(fs: &Arc<dyn Fs>, dir: &Path, n: u64) -> Result<bool> {
    header_valid_keyed(fs, dir, n, StoreKey::NONE)
}

/// [`header_valid`] for the store with `key`: another store's header is not
/// valid.
pub(crate) fn header_valid_keyed(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    n: u64,
    key: StoreKey,
) -> Result<bool> {
    Ok(read_header(fs, dir, n, key, false)?.header.is_some())
}

/// What [`read_header`] read.
struct HeadRead {
    /// The header, if it is valid.
    header: Option<SegmentHeader>,
    /// It is not valid only because it names another store's key.
    another: bool,
    /// The whole file, if asked for.
    bytes: Option<Vec<u8>>,
}

impl HeadRead {
    /// The refusal of segment `n` (`place`: what the chain needs it for),
    /// whose header is not valid.
    fn refusal(&self, place: &str, n: u64, on: &str) -> Error {
        Error::corruption(if self.another {
            format!("{place} {n}{on} has the header of another store's log")
        } else {
            format!("{place} {n}{on} has a bad header")
        })
    }
}

/// Reads segment `n`'s header: none if the file is shorter than a header or
/// the header is invalid (one that names a key other than `key` included), `InvalidArgument` if it is a WAL
/// version 1 header (slice 033), and `UnsupportedVersion` if a newer build
/// wrote it (slice FMT-A), or, with a `prev` at the limit of file numbers,
/// a record in it; without one that is `Corruption` ([`refuse_prev`]; the
/// refusal reads the segment whole, uncharged). With `whole`, reads the whole file and
/// returns its bytes too. The file is closed on return: recovery holds no
/// file open per segment (slice 028 review, F1).
fn read_header(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    n: u64,
    key: StoreKey,
    whole: bool,
) -> Result<HeadRead> {
    let path = segment_path(dir, n);
    let f = fs.open(&path)?;
    let refuse = |seg: &[u8]| {
        refuse_v1(seg, n)?;
        match newer_header(seg) {
            Some(u) => Err(u.at(path.clone())),
            None => refuse_prev(seg, n, key).or_else(|e| {
                refuse_newer_segment(fs, dir, n, key, &mut |_| {})?;
                Err(e)
            }),
        }
    };
    if whole {
        let bytes = read_whole(&*f)?;
        refuse(&bytes)?;
        return Ok(HeadRead {
            header: decode_header(&bytes, n, key),
            another: names_another_store(&bytes, key),
            bytes: Some(bytes),
        });
    }
    if f.len() < HEADER_LEN as u64 {
        return Ok(HeadRead {
            header: None,
            another: false,
            bytes: None,
        });
    }
    let mut h = [0u8; HEADER_LEN];
    f.read_exact_at(0, &mut h)?;
    refuse(&h)?;
    Ok(HeadRead {
        header: decode_header(&h, n, key),
        another: names_another_store(&h, key),
        bytes: None,
    })
}

/// The whole of an open segment file.
fn read_whole(f: &dyn ReadableFile) -> Result<Vec<u8>> {
    let len = usize::try_from(f.len())
        .map_err(|_| Error::corruption("WAL segment larger than memory"))?;
    let mut buf = vec![0u8; len];
    f.read_exact_at(0, &mut buf)?;
    Ok(buf)
}

/// What [`Chain::replay`] passes its callback, in log order (slice 028).
#[derive(Debug)]
pub enum ReplayEvent<'a> {
    /// A good record: the seq of its op 0 and its batch body.
    Record(Seq, &'a [u8]),
    /// Every record of a segment that has a successor on the chain was
    /// read: `next` is the successor's number, and `last_seq` the seq of
    /// the last op before it (the successor's `first_seq - 1`). Every
    /// record in a segment below `next` has a seq at or below `last_seq`.
    SegmentEnd { next: u64, last_seq: Seq },
    /// The replay now holds a segment's raw bytes, this many (0: none),
    /// for its caller to charge to a memory budget. Sent after a segment
    /// is read, before its records, and with 0 once it is let go.
    Held(u64),
}

/// The WAL chain recovery found, before any record is read (slice 028):
/// [`find_chain`] reads only the segments' headers, and [`Chain::replay`]
/// then reads one segment at a time, so recovery holds one segment's bytes
/// rather than the whole log (DUR-7).
pub struct Chain {
    fs: Arc<dyn Fs>,
    dir: PathBuf,
    /// The key of the store whose chain it is.
    key: StoreKey,
    /// The chain's headers from the floor to the tail, each with the
    /// segment's bytes if [`recover`] read them whole already; otherwise
    /// [`Chain::replay`] reopens the segment.
    headers: Vec<(SegmentHeader, Option<Vec<u8>>)>,
    /// Segment numbers on the chain from the floor to the tail, ascending.
    pub chain: Vec<u64>,
    /// Segments at or above the floor with an invalid header or off the
    /// chain, ascending.
    pub garbage: Vec<u64>,
    /// Slice 030 (ruling 7): the segments of `garbage` newer than the tail
    /// (all of them without a tail) whose header is invalid but which hold
    /// a record (see [`holds_record`]): damaged after their header
    /// was synced, not torn by a crash. Ascending.
    pub damaged: Vec<u64>,
    /// Slice 059c (§23): where [`Chain::replay`]'s `Corruption` came from,
    /// once it has returned one; see [`Chain::replay_stop`].
    stop: Option<ReplayStop>,
}

/// Where a [`Chain::replay`] that returned `Corruption` stopped (slice
/// 059c §23, the replay-boundary rule of offline repair).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReplayStop {
    /// A record inside a segment, before its successor's `prev_end`, did
    /// not read: every record before it was read and is sound.
    Record,
    /// The link between two segments did not hold: the successor's
    /// `prev_end` lies outside the segment, or its `first_seq` is not the
    /// seq after the segment's records up to that `prev_end`; or a header
    /// changed after [`find_chain`] read it. The records already passed on
    /// came from a chain whose continuity is broken.
    Boundary,
}

/// What [`Chain::replay`] found at the end of the chain.
#[derive(Debug, Clone, Copy)]
pub struct ChainEnd {
    /// The tail segment and the byte offset where its valid records end.
    pub tail: Option<(u64, u64)>,
    /// Largest sequence number recovered: the last op seq of every record,
    /// and the tail header's `first_seq - 1`; 0 without a tail.
    pub max_seq: Seq,
    /// Slice 030 (F3), slice 033: the tail's reading stopped at a record D
    /// that a later record proves synced (its `synced_end` lies past D's
    /// offset; see `scan_after`), so D is damaged rather than torn.
    /// Recovery still stops there.
    pub damaged: bool,
}

/// Finds the chain of the log in `dir` from segment `floor` (the
/// manifest's `log_number`) onwards, reading headers only. See
/// [`recover`]. For a log of no store (K = 0); the engine calls
/// [`find_chain_keyed`].
pub fn find_chain(fs: &Arc<dyn Fs>, dir: &Path, floor: u64) -> Result<Chain> {
    find_chain_keyed(fs, dir, floor, StoreKey::NONE, &mut |_| {})
}

/// [`find_chain`], telling `held` the bytes it holds while it reads a
/// segment with a bad header whole (see [`holds_record`]).
pub fn find_chain_charged(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    floor: u64,
    held: &mut dyn FnMut(u64),
) -> Result<Chain> {
    find_chain_keyed(fs, dir, floor, StoreKey::NONE, held)
}

/// [`find_chain_charged`] for the log of the store with `key` (slice FMT-W):
/// a segment whose header names another key is never on the chain. Where
/// the chain needs it, that is `Corruption` that says so.
pub(crate) fn find_chain_keyed(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    floor: u64,
    key: StoreKey,
    held: &mut dyn FnMut(u64),
) -> Result<Chain> {
    find_chain_inner(fs, dir, floor, key, false, held)
}

/// [`find_chain_keyed`]; with `whole`, each segment read is read whole and its
/// bytes kept, so that [`recover`] opens each file once.
fn find_chain_inner(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    floor: u64,
    key: StoreKey,
    whole: bool,
    held: &mut dyn FnMut(u64),
) -> Result<Chain> {
    let mut numbers: Vec<u64> = fs
        .list(&wal_dir(dir))?
        .iter()
        .filter_map(|name| parse_log_name(name))
        .filter(|&n| n >= floor)
        .collect();
    numbers.sort_unstable();
    numbers.dedup();

    // The tail: the newest segment with a valid header. Newer ones are
    // garbage, but the floor segment itself must be valid (decision 11).
    // Slice 030 (ruling 7): a newer one that holds a record was damaged.
    let mut tail = None;
    let mut damaged = Vec::new();
    for &n in numbers.iter().rev() {
        let head = read_header(fs, dir, n, key, whole)?;
        if let Some(header) = head.header {
            tail = Some((header, head.bytes));
            break;
        }
        if floor > 0 && n == floor {
            refuse_newer_segment(fs, dir, n, key, held)?;
            return Err(head.refusal("WAL floor segment", n, ""));
        }
        if holds_record_keyed(fs, &segment_path(dir, n), n, key, held)? {
            damaged.push(n);
        }
    }
    damaged.reverse();
    let Some(tail) = tail else {
        return Ok(Chain {
            fs: Arc::clone(fs),
            dir: dir.to_path_buf(),
            key,
            headers: Vec::new(),
            chain: Vec::new(),
            garbage: numbers,
            damaged,
            stop: None,
        });
    };

    // Follow `prev` back to the floor (or to `prev = 0` when the floor is 0).
    let mut headers = vec![tail];
    loop {
        let cur = &headers[headers.len() - 1].0;
        if floor > 0 && cur.number == floor {
            break;
        }
        let prev = cur.prev;
        if prev == 0 {
            if floor > 0 {
                return Err(Error::corruption(format!(
                    "WAL segment {} has no predecessor but the floor is {floor}",
                    cur.number
                )));
            }
            break;
        }
        if prev >= cur.number || prev < floor {
            return Err(Error::corruption(format!(
                "WAL segment {} points at segment {prev}, off the chain to floor {floor}",
                cur.number
            )));
        }
        if numbers.binary_search(&prev).is_err() {
            return Err(Error::corruption(format!(
                "WAL segment {prev} is missing from the chain",
            )));
        }
        let head = read_header(fs, dir, prev, key, whole)?;
        let Some(header) = head.header else {
            // A newer build's records under it are refused as such.
            refuse_newer_segment(fs, dir, prev, key, held)?;
            return Err(head.refusal("WAL segment", prev, " on the chain"));
        };
        headers.push((header, head.bytes));
    }
    headers.reverse();

    let chain: Vec<u64> = headers.iter().map(|h| h.0.number).collect();
    let garbage: Vec<u64> = numbers
        .iter()
        .copied()
        .filter(|n| chain.binary_search(n).is_err())
        .collect();
    Ok(Chain {
        fs: Arc::clone(fs),
        dir: dir.to_path_buf(),
        key,
        headers,
        chain,
        garbage,
        damaged,
        stop: None,
    })
}

impl fmt::Debug for Chain {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Chain")
            .field("chain", &self.chain)
            .field("garbage", &self.garbage)
            .field("damaged", &self.damaged)
            .finish()
    }
}

impl Chain {
    /// The tail segment's number, if the chain has one.
    pub fn tail(&self) -> Option<u64> {
        self.headers.last().map(|h| h.0.number)
    }

    /// Slice 059c (§23): after [`Chain::replay`] returned `Corruption` of
    /// its own (not one from its callback, nor an I/O error), whether it
    /// stopped at a damaged record inside a segment or at a segment
    /// boundary; `None` otherwise. Read-side only: recovery ignores it.
    pub(crate) fn replay_stop(&self) -> Option<ReplayStop> {
        self.stop
    }

    /// Slice 030 (F3): reads the tail, as [`Chain::replay`] will, and
    /// returns whether its reading stops at a damaged record (see
    /// [`ChainEnd::damaged`]). For a caller that must refuse a damaged
    /// tail before the replay of the segments below it writes anything.
    /// `held` is told the bytes it holds, as [`ReplayEvent::Held`] is, and
    /// 0 when it lets them go. A tail that holds a record a newer build
    /// wrote is `UnsupportedVersion` (slice FMT-A).
    pub fn tail_damaged(&self, mut held: impl FnMut(u64)) -> Result<bool> {
        let Some((header, kept)) = self.headers.last() else {
            return Ok(false);
        };
        let header = *header;
        // Charged before the read, as the bytes come in (review round 2).
        let r = match kept {
            Some(b) => {
                held(b.len() as u64);
                self.check_segment(header, b.clone(), None)
            }
            None => {
                let f = self.fs.open(&segment_path(&self.dir, header.number))?;
                held(f.len());
                read_whole(&*f).and_then(|bytes| self.check_segment(header, bytes, None))
            }
        };
        held(0);
        r
    }

    /// Slice FMT-A: `UnsupportedVersion` if a segment below the tail holds
    /// a record a newer build wrote, before its successor's `prev_end`
    /// (the bytes past it are not part of the log). For a caller whose
    /// replay may write before it reaches that record; with
    /// [`Chain::tail_damaged`] it covers the chain. Damage is left to the
    /// replay to report. Reads each segment whole, one at a time, and tells
    /// `held` its bytes as [`Chain::tail_damaged`] does.
    pub fn refuse_newer(&self, mut held: impl FnMut(u64)) -> Result<()> {
        for pair in self.headers.windows(2) {
            let [(header, kept), (next, _)] = pair else {
                continue;
            };
            let limit = Some(next.prev_end);
            let r = match kept {
                Some(b) => {
                    held(b.len() as u64);
                    self.check_segment(*header, b.clone(), limit)
                }
                None => {
                    let f = self.fs.open(&segment_path(&self.dir, header.number))?;
                    held(f.len());
                    read_whole(&*f).and_then(|bytes| self.check_segment(*header, bytes, limit))
                }
            };
            held(0);
            r?;
        }
        Ok(())
    }

    /// Reads one segment up to `limit` (its end if `None`): whether its
    /// reading stops at a record proven synced, `UnsupportedVersion` if at
    /// or after that record one is a newer build's.
    fn check_segment(
        &self,
        header: SegmentHeader,
        bytes: Vec<u8>,
        limit: Option<u64>,
    ) -> Result<bool> {
        if decode_header(&bytes, header.number, self.key) != Some(header) {
            return Err(Error::corruption(format!(
                "WAL segment {}: its header changed during recovery",
                header.number
            )));
        }
        let limit = limit
            .and_then(|l| usize::try_from(l).ok())
            .map_or(bytes.len(), |l| l.clamp(HEADER_LEN, bytes.len()));
        let seg = Segment { header, bytes };
        let end = read_records(&seg, limit, |_, _| Ok(()))?;
        self.refuse_newer_at(&seg, limit, &end)
    }

    /// [`refuse_newer_end`] for a segment of this chain, up to `limit`.
    fn refuse_newer_at(&self, seg: &Segment, limit: usize, end: &ReadEnd) -> Result<bool> {
        let SegmentHeader { number, seeds, .. } = seg.header;
        let path = || segment_path(&self.dir, number);
        refuse_newer_end(&seg.bytes[..limit], seeds, end, path)
    }

    /// Reads the chain's records, oldest first, one segment at a time,
    /// passing each to `on` and then, for each segment with a successor,
    /// a [`ReplayEvent::SegmentEnd`]. A segment with a successor reads
    /// exactly up to the successor's `prev_end` and never past it; damage
    /// before that is `Corruption`. The tail reads until its first bad
    /// record. An error from `on` ends the replay and is returned.
    ///
    /// Slice FMT-A: where the reading stops at a bad record, that record or
    /// a later one of the segment that a newer build wrote is
    /// `UnsupportedVersion`, neither a tear nor damage.
    ///
    /// Each segment is opened again, read whole, and closed before the
    /// next (slice 028 review, F1): its header must equal the one
    /// [`find_chain`] read, or the segment changed during recovery
    /// (`Corruption`). The replay holds one segment's bytes at a time and
    /// reports them with [`ReplayEvent::Held`].
    pub fn replay(
        &mut self,
        mut on: impl FnMut(ReplayEvent<'_>) -> Result<()>,
    ) -> Result<ChainEnd> {
        let Some((tail, _)) = self.headers.last() else {
            return Ok(ChainEnd {
                tail: None,
                max_seq: 0,
                damaged: false,
            });
        };
        // Seqs are continuous along the chain, so the largest one is the
        // one before where the tail stops (its `first_seq - 1` if it has
        // no record).
        let tail = *tail;
        let mut tail_end = (HEADER_LEN, tail.first_seq);
        let mut damaged = false;
        self.stop = None;
        for i in 0..self.headers.len() {
            let header = self.headers[i].0;
            let number = header.number;
            let bytes = match self.headers[i].1.take() {
                Some(bytes) => bytes,
                None => read_whole(&*self.fs.open(&segment_path(&self.dir, number))?)?,
            };
            if decode_header(&bytes, number, self.key) != Some(header) {
                self.stop = Some(ReplayStop::Boundary);
                return Err(Error::corruption(format!(
                    "WAL segment {number}: its header changed during recovery"
                )));
            }
            let seg = Segment { header, bytes };
            on(ReplayEvent::Held(seg.bytes.len() as u64))?;
            let mut record = |seq, body: &[u8]| on(ReplayEvent::Record(seq, body));
            match self.headers.get(i + 1).map(|h| h.0) {
                Some(next) => {
                    let prev_end = next.prev_end;
                    let Some(limit) = usize::try_from(prev_end)
                        .ok()
                        .filter(|&e| e >= HEADER_LEN && e <= seg.bytes.len())
                    else {
                        self.stop = Some(ReplayStop::Boundary);
                        return Err(Error::corruption(format!(
                            "WAL segment {number} is {} bytes but segment {} says it ends at {prev_end}",
                            seg.bytes.len(),
                            next.number
                        )));
                    };
                    let end = read_records(&seg, limit, &mut record)?;
                    if let Some(why) = end.why {
                        self.refuse_newer_at(&seg, limit, &end)?;
                        self.stop = Some(ReplayStop::Record);
                        return Err(Error::corruption(format!(
                            "WAL segment {number}: {why} at offset {}, before its successor's \
                             prev_end {prev_end}",
                            end.at
                        )));
                    }
                    if next.first_seq != end.next_seq {
                        self.stop = Some(ReplayStop::Boundary);
                        return Err(Error::corruption(format!(
                            "WAL segment {} starts at seq {}, but segment {number} continues \
                             at {} by its prev_end {prev_end}",
                            next.number, next.first_seq, end.next_seq
                        )));
                    }
                    on(ReplayEvent::SegmentEnd {
                        next: next.number,
                        last_seq: end.next_seq - 1,
                    })?;
                }
                None => {
                    let len = seg.bytes.len();
                    let end = read_records(&seg, len, &mut record)?;
                    tail_end = (end.at, end.next_seq);
                    damaged = self.refuse_newer_at(&seg, len, &end)?;
                }
            }
            drop(seg);
            on(ReplayEvent::Held(0))?;
        }
        Ok(ChainEnd {
            tail: Some((tail.number, tail_end.0 as u64)),
            max_seq: tail_end.1 - 1,
            damaged,
        })
    }
}

/// Recovers the log in `dir` from segment `floor` (the manifest's
/// `log_number`) onwards, collecting every record.
///
/// `dir` is the store directory. Segments below `floor` are neither read nor
/// reported. Damage on the chain before the tail is `Error::Corruption`; a
/// bad record in the tail ends the log there. The engine streams instead
/// ([`find_chain_keyed`], [`Chain::replay`]); this is their composition, for
/// a log of no store (K = 0).
pub fn recover(fs: &Arc<dyn Fs>, dir: &Path, floor: u64) -> Result<Recovered> {
    let mut chain = find_chain_inner(fs, dir, floor, StoreKey::NONE, true, &mut |_| {})?;
    let mut records = Vec::new();
    let end = chain.replay(|ev| {
        if let ReplayEvent::Record(seq, body) = ev {
            records.push((seq, body.to_vec()));
        }
        Ok(())
    })?;
    Ok(Recovered {
        records,
        tail: end.tail,
        chain: chain.chain,
        garbage: chain.garbage,
        max_seq: end.max_seq,
    })
}

/// What [`verify_chain`] read.
#[derive(Debug, Default, Clone)]
pub(crate) struct ChainCheck {
    /// Segments whose header was read.
    pub segments: u64,
    /// Records that verified.
    pub records: u64,
    /// Bytes read from the segments.
    pub bytes: u64,
    /// Slice FMT-A: segments whose header, or the record where their
    /// reading stopped, a newer build wrote, with that record's offset.
    /// They are not problems of the bytes, and not in `problem`.
    pub newer: Vec<(u64, u64, Unknown)>,
}

/// Slice 059 (`Db::verify`): reads the live chain `segs` (ascending) of the
/// store with `key` as recovery does, without changing a byte: each segment's header, its link
/// to the segment before, and its records ([`parse_record`], in order, with
/// the links and seqs [`read_records`] checks) up to its successor's
/// `prev_end`, the last one up to `tail_end` (the synced end when the
/// verify started); a successor's `first_seq` continues the seqs. Each
/// problem goes to `problem` as `(segment, offset, why)`, and the walk
/// goes on with the next segment. A segment that cannot be opened is
/// skipped silently if `live` says the chain no longer holds it (a flush
/// deleted it).
///
/// Memory (slice 059 review 1, M1): only `[0, limit)` of a segment is
/// read, and only through a window of at most `scratch` bytes, which the
/// caller has charged. A record longer than the window is read alone:
/// `held` is told its length before it is allocated, and 0 once it is let
/// go. So the walk holds at most `scratch` plus the longest record (at
/// most [`MAX_BODY_LEN`] plus its framing, unless a newer build wrote it),
/// whatever the segments' sizes;
/// a tail with nothing synced costs one header read.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_chain(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    segs: &[u64],
    key: StoreKey,
    tail_end: u64,
    scratch: usize,
    held: &mut dyn FnMut(u64),
    live: &dyn Fn(u64) -> bool,
    problem: &mut dyn FnMut(u64, Option<u64>, String),
) -> ChainCheck {
    let mut out = ChainCheck::default();
    let mut win = Window {
        buf: Vec::new(),
        base: 0,
        filled: 0,
        scratch: scratch.max(RECORD_HEADER_LEN + LINK_LEN),
        alone: false,
        bytes: 0,
    };
    for (i, &n) in segs.iter().enumerate() {
        win.reset(held);
        let path = segment_path(dir, n);
        let f = match fs.open(&path) {
            Ok(f) => f,
            Err(e) => {
                if live(n) {
                    problem(n, None, format!("cannot open a live segment: {e}"));
                }
                continue;
            }
        };
        let len = f.len();
        let mut h = [0u8; HEADER_LEN];
        if len >= HEADER_LEN as u64 {
            if let Err(e) = f.read_exact_at(0, &mut h) {
                problem(n, None, format!("cannot read the segment: {e}"));
                continue;
            }
            win.bytes += HEADER_LEN as u64;
        }
        out.segments += 1;
        if let Some(u) = newer_header(&h) {
            out.newer.push((n, 0, u));
            continue;
        }
        let header = match decode_header(&h, n, key) {
            Some(header) if len >= HEADER_LEN as u64 => header,
            _ => {
                let why = if names_another_store(&h, key) {
                    "the segment has the header of another store's log"
                } else {
                    "the segment header does not verify"
                };
                problem(n, Some(0), why.into());
                continue;
            }
        };
        if let Some(&p) = i.checked_sub(1).and_then(|j| segs.get(j))
            && header.prev != p
        {
            problem(
                n,
                Some(0),
                format!(
                    "the header names segment {} before it, not {p}",
                    header.prev
                ),
            );
        }
        // The successor's header: where this segment ends, and its first seq.
        let next = match segs.get(i + 1) {
            Some(&m) => match read_header(fs, dir, m, key, false) {
                Ok(HeadRead {
                    header: Some(h), ..
                }) => {
                    win.bytes += HEADER_LEN as u64;
                    Some(h)
                }
                // The successor's own read reports it.
                _ => None,
            },
            None => None,
        };
        let (limit, why_short) = match (segs.get(i + 1), &next) {
            (Some(_), Some(h)) => (h.prev_end, "its successor's prev_end"),
            (Some(_), None) => (len, "its length"),
            (None, _) => (tail_end, "the synced end"),
        };
        let file_len = usize::try_from(len).unwrap_or(usize::MAX);
        let limit = match usize::try_from(limit)
            .ok()
            .filter(|&l| l >= HEADER_LEN && l <= file_len)
        {
            Some(l) => l,
            None => {
                problem(
                    n,
                    None,
                    format!("the segment is {len} bytes, {why_short} is {limit}"),
                );
                // The header verified, so the segment holds at least it.
                usize::try_from(limit)
                    .unwrap_or(usize::MAX)
                    .max(HEADER_LEN)
                    .min(file_len)
            }
        };
        match stream_records(&*f, &header, limit, &mut win, held, &mut out.records) {
            Ok(end) => {
                if let Some(u) = end.newer {
                    out.newer.push((n, end.at as u64, u));
                } else if let Some(why) = end.why {
                    problem(
                        n,
                        Some(end.at as u64),
                        format!("{why} at offset {}, before the synced end {limit}", end.at),
                    );
                } else if let Some(h) = &next
                    && h.first_seq != end.next_seq
                {
                    problem(
                        n,
                        None,
                        format!(
                            "segment {} starts at seq {}, this one continues at {}",
                            h.number, h.first_seq, end.next_seq
                        ),
                    );
                }
            }
            Err((at, e)) => problem(n, Some(at as u64), format!("cannot read the segment: {e}")),
        }
    }
    win.reset(held);
    out.bytes = win.bytes;
    out
}

/// [`verify_chain`]'s window on one segment: segment bytes
/// `base..base + filled` in `buf`.
struct Window {
    buf: Vec<u8>,
    base: usize,
    filled: usize,
    /// The most a window read holds (the caller's charged scratch).
    scratch: usize,
    /// `buf` holds one record longer than `scratch`, read alone and told
    /// to `held`.
    alone: bool,
    /// Bytes read.
    bytes: u64,
}

impl Window {
    /// Forgets what the window holds, and lets go of a record read alone.
    fn reset(&mut self, held: &mut dyn FnMut(u64)) {
        self.filled = 0;
        self.base = 0;
        if self.alone {
            self.buf = Vec::new();
            self.alone = false;
            held(0);
        }
    }

    /// Segment bytes `at..at + need`, if the window holds them.
    fn get(&self, at: usize, need: usize) -> Option<&[u8]> {
        let rel = at.checked_sub(self.base)?;
        let end = rel.checked_add(need).filter(|&e| e <= self.filled)?;
        self.buf.get(rel..end)
    }

    /// The bytes held: segment bytes from `base` on.
    fn held(&self) -> &[u8] {
        self.buf.get(..self.filled).unwrap_or_default()
    }

    /// Makes segment bytes `at..at + need` resident (`at + need <= limit`):
    /// a window read of up to `scratch` bytes from `at`, never past `limit`,
    /// or, when `need` is above `scratch`, the `need` bytes alone.
    fn ensure(
        &mut self,
        f: &dyn ReadableFile,
        at: usize,
        need: usize,
        limit: usize,
        held: &mut dyn FnMut(u64),
    ) -> std::io::Result<()> {
        if self.get(at, need).is_some() {
            return Ok(());
        }
        let n = if need <= self.scratch {
            self.reset(held);
            let n = limit.saturating_sub(at).min(self.scratch).max(need);
            if self.buf.len() < n {
                self.buf.resize(n, 0);
            }
            n
        } else {
            self.reset(held);
            // Charged before it is allocated.
            held(need as u64);
            self.alone = true;
            self.buf = vec![0u8; need];
            need
        };
        let buf = self
            .buf
            .get_mut(..n)
            .ok_or_else(|| std::io::Error::other("verify: a WAL window larger than its buffer"))?;
        f.read_exact_at(at as u64, buf)?;
        self.base = at;
        self.filled = n;
        self.bytes += n as u64;
        Ok(())
    }
}

/// [`read_records`] for [`verify_chain`]: the records of segment `header`
/// up to `limit`, through `win`; counts each good one in `records`. `Err`
/// is a failed read, with the offset it was at.
fn stream_records(
    f: &dyn ReadableFile,
    header: &SegmentHeader,
    limit: usize,
    win: &mut Window,
    held: &mut dyn FnMut(u64),
    records: &mut u64,
) -> std::result::Result<ReadEnd, (usize, std::io::Error)> {
    let mut at = HEADER_LEN;
    let mut link = header.checksum;
    let mut next_seq = header.first_seq;
    let mut synced = HEADER_LEN;
    while at < limit {
        let avail = limit - at;
        // The record header first; then, when its `head_check` verifies (its
        // length is trusted only then, as in `parse_record`), all of it.
        let mut need = avail.min(RECORD_HEADER_LEN);
        win.ensure(f, at, need, limit, held).map_err(|e| (at, e))?;
        if let Some(h) = win.get(at, RECORD_HEADER_LEN)
            && head_ok(h, header.seeds)
        {
            let body_len = get_u32(h, 0) as usize;
            if body_len <= MAX_BODY_LEN || unknown_header(h).is_some() {
                need = body_len
                    .saturating_add(RECORD_HEADER_LEN + LINK_LEN)
                    .min(avail);
            }
        }
        win.ensure(f, at, need, limit, held).map_err(|e| (at, e))?;
        match parse_record(
            win.held(),
            win.base,
            header.seeds,
            at,
            link,
            next_seq,
            synced,
        ) {
            Ok(r) => {
                *records += 1;
                link = r.link;
                at = r.end;
                next_seq = r.last_seq + 1;
                synced = r.synced_end;
            }
            Err(bad) => {
                return Ok(ReadEnd {
                    at,
                    next_seq,
                    link,
                    why: Some(bad.why),
                    sound: bad.sound,
                    newer: bad.newer,
                });
            }
        }
    }
    Ok(ReadEnd {
        at,
        next_seq,
        link,
        why: None,
        sound: false,
        newer: None,
    })
}

/// Path of segment `n`: `wal/{n:016x}.log` under the store directory `dir`.
pub fn segment_path(dir: &Path, n: u64) -> PathBuf {
    wal_dir(dir).join(format!("{n:016x}.log"))
}

/// Path of the file `seal_recovered` builds for segment `n`:
/// `wal/{n:016x}.seal`. Recovery ignores it; the engine deletes strays.
fn seal_path(dir: &Path, n: u64) -> PathBuf {
    wal_dir(dir).join(format!("{n:016x}.seal"))
}

/// The tail [`seal_recovered`] seals: a segment number, and where [`recover`]
/// said its records end.
///
/// The engine passes [`Recovered::tail`] as it is, `(number, end)`, so that
/// the seal can refuse a tail that no longer reads as recovery read it
/// (decision 16). A bare number is accepted for callers that use the end the
/// seal returns instead of recovery's; such a caller must check that the two
/// agree before building on either.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SealTarget {
    /// The tail segment.
    pub number: u64,
    /// The end [`recover`] reported for it, if the caller kept it.
    pub end: Option<u64>,
}

/// `(number, end)`, as in [`Recovered::tail`].
impl From<(u64, u64)> for SealTarget {
    fn from((number, end): (u64, u64)) -> Self {
        SealTarget {
            number,
            end: Some(end),
        }
    }
}

/// A bare segment number: the seal finds the end itself and returns it.
impl From<u64> for SealTarget {
    fn from(number: u64) -> Self {
        SealTarget { number, end: None }
    }
}

/// Makes the recovered tail segment durable, exactly as [`recover`] read it,
/// and returns where its records end (the successor's `prev_end`). Call it
/// after `recover`, with [`Recovered::tail`], and before creating the
/// segment whose `prev` is the tail.
///
/// Syncing the tail is not enough. After a process crash the page cache may
/// hold bytes of the tail that recovery read but that are not on disk, and
/// after a failed sync such bytes stay readable while a later sync returns
/// `Ok` without persisting them. A successor's `prev_end` past them would
/// break the chain behind acknowledged records at the next power loss. So
/// the seal rewrites the tail (decision 14):
///
/// 1. copy `[0, end)` of the tail, where `end` is where recovery stops in
///    it, into a fresh `wal/{n:016x}.seal` (replacing a stray one);
/// 2. sync that file;
/// 3. rename it over `wal/{n:016x}.log`;
/// 4. sync `wal/`.
///
/// The seal re-reads the tail, and those pages may no longer be the ones
/// recovery read: pages a failed sync lost can be evicted in between, and
/// then read back shorter. If the end the seal finds differs from the end
/// recovery reported, it fails before writing anything (decision 16). The
/// engine must not go on: it has replayed records that are not durable.
/// Reopening recovers what is durable and seals that.
///
/// A crash before step 4 leaves either file in place; nothing has been built
/// on the tail yet, so recovering it again is safe. The cost is one rewrite
/// of one segment per open.
///
/// For a log of no store (K = 0); the engine calls [`seal_recovered_keyed`].
pub fn seal_recovered(fs: &Arc<dyn Fs>, dir: &Path, tail: impl Into<SealTarget>) -> Result<u64> {
    seal_recovered_charged(fs, dir, tail, &mut |_| {})
}

/// [`seal_recovered`], telling `held` the bytes of the tail it reads whole
/// before it reads them, and 0 once it lets them go (slice 030 review
/// round 2), so that the caller can charge them as it charges the
/// replay's segment.
pub fn seal_recovered_charged(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    tail: impl Into<SealTarget>,
    held: &mut dyn FnMut(u64),
) -> Result<u64> {
    seal_recovered_keyed(fs, dir, tail, StoreKey::NONE, held)
}

/// [`seal_recovered_charged`] for the log of the store with `key`: reads
/// the tail with it, and copies the header as it is, key included (slice
/// FMT-W, ruling 8).
pub(crate) fn seal_recovered_keyed(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    tail: impl Into<SealTarget>,
    key: StoreKey,
    held: &mut dyn FnMut(u64),
) -> Result<u64> {
    let tail = tail.into();
    let f = fs.open(&segment_path(dir, tail.number))?;
    held(f.len());
    let r = read_whole(&*f).and_then(|bytes| seal_bytes(fs, dir, tail, key, bytes));
    held(0);
    r
}

/// The rest of [`seal_recovered`], on the tail's `bytes` as read.
fn seal_bytes(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    tail: SealTarget,
    key: StoreKey,
    bytes: Vec<u8>,
) -> Result<u64> {
    let SealTarget {
        number: tail,
        end: expected,
    } = tail;
    let log = segment_path(dir, tail);
    let header = decode_header(&bytes, tail, key)
        .ok_or_else(|| Error::corruption(format!("WAL tail segment {tail} has a bad header")))?;
    // Where recovery stops in a tail depends on its bytes alone.
    let seg = Segment { header, bytes };
    let end = read_records(&seg, seg.bytes.len(), |_, _| Ok(()))?;
    // The rewrite below keeps only `[0, end)`: never of a newer tail.
    refuse_newer_end(&seg.bytes, header.seeds, &end, || log.clone())?;
    let end = end.at;
    // A segment's bytes at an offset are written once, so a tail that still
    // reads as a valid chain of records to the same end holds the same
    // records recovery returned.
    if let Some(expected) = expected
        && expected != end as u64
    {
        return Err(Error::Io(std::io::Error::other(format!(
            "WAL tail segment {tail}: recovery read records up to offset {expected}, but \
             they now end at {end}; what recovery read was not durable, so reopen the store"
        ))));
    }

    let seal = seal_path(dir, tail);
    if fs.exists(&seal) {
        fs.remove(&seal)?;
    }
    let mut file = fs.create(&seal)?;
    file.append(&seg.bytes[..end])?;
    file.sync()?;
    drop(file);
    fs.rename(&seal, &log)?;
    fs.sync_dir(&wal_dir(dir))?;
    Ok(end as u64)
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::Mutex;

    use super::*;
    use crate::batch::WriteBatch;
    use crate::fs::{FileLock, SimFs};

    // Slice FMT-W: the tests below read and write a log of no store.

    fn encode_header(n: u64, prev: u64, prev_end: u64, first_seq: Seq) -> (Vec<u8>, u64) {
        super::encode_header(n, StoreKey::NONE, prev, prev_end, first_seq)
    }

    fn decode_header(seg: &[u8], n: u64) -> Option<SegmentHeader> {
        super::decode_header(seg, n, StoreKey::NONE)
    }

    fn framed_end(seg: &[u8], n: u64, p: usize) -> Option<usize> {
        super::framed_end(seg, Seeds::new(n, StoreKey::NONE), p)
    }

    /// The engine reads and writes a store's log through the functions that
    /// take its key: none of its code names one that takes none.
    #[test]
    fn the_engine_names_no_unkeyed_function() {
        let sources = [
            ("db.rs", include_str!("db.rs")),
            ("repair.rs", include_str!("repair.rs")),
            ("verify.rs", include_str!("verify.rs")),
        ];
        let unkeyed = [
            "WalWriter::create(",
            "wal::find_chain(",
            "wal::find_chain_charged(",
            "wal::recover(",
            "wal::holds_record(",
            "wal::header_valid(",
            "wal::seal_recovered(",
            "wal::seal_recovered_charged(",
        ];
        for (file, text) in sources {
            let code = text.split("\nmod tests {").next().unwrap_or(text);
            assert!(code.contains("wal::"), "{file}: test bug: no log code");
            for (i, line) in code.lines().enumerate() {
                let line = line.trim_start();
                let hit = unkeyed.iter().find(|u| line.contains(**u));
                assert!(
                    line.starts_with("//") || hit.is_none(),
                    "{file}:{}: {line}",
                    i + 1
                );
            }
        }
    }

    /// A file served from memory.
    #[derive(Debug)]
    struct Mem(Vec<u8>);

    impl ReadableFile for Mem {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            let at = usize::try_from(offset).map_err(io::Error::other)?;
            let src = self
                .0
                .get(at..at + buf.len())
                .ok_or_else(|| io::Error::from(io::ErrorKind::UnexpectedEof))?;
            buf.copy_from_slice(src);
            Ok(())
        }
        fn len(&self) -> u64 {
            self.0.len() as u64
        }
    }

    /// Serves `path` as it is on its first open, and as `later` after.
    #[derive(Debug)]
    struct SwapFs {
        inner: SimFs,
        path: PathBuf,
        later: Vec<u8>,
        opens: Mutex<u32>,
    }

    impl Fs for SwapFs {
        fn create_dir_all(&self, path: &Path) -> io::Result<()> {
            self.inner.create_dir_all(path)
        }
        fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
            self.inner.create(path)
        }
        fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
            if path == self.path {
                let mut n = self.opens.lock().unwrap();
                *n += 1;
                if *n > 1 {
                    return Ok(Arc::new(Mem(self.later.clone())));
                }
            }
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
            self.inner.nonce()
        }
        fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
            self.inner.lock(path)
        }
    }

    type EvLog = Arc<Mutex<Vec<String>>>;

    /// A file whose reads are logged.
    #[derive(Debug)]
    struct LogFile {
        inner: Arc<dyn ReadableFile>,
        log: EvLog,
    }

    impl ReadableFile for LogFile {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            self.log.lock().unwrap().push("read".into());
            self.inner.read_exact_at(offset, buf)
        }
        fn len(&self) -> u64 {
            self.inner.len()
        }
    }

    /// A `SimFs` whose files log their reads.
    #[derive(Debug)]
    struct LogFs {
        inner: SimFs,
        log: EvLog,
    }

    impl Fs for LogFs {
        fn create_dir_all(&self, path: &Path) -> io::Result<()> {
            self.inner.create_dir_all(path)
        }
        fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
            self.inner.create(path)
        }
        fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
            Ok(Arc::new(LogFile {
                inner: self.inner.open(path)?,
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
        fn nonce(&self) -> u64 {
            self.inner.nonce()
        }
        fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
            self.inner.lock(path)
        }
    }

    /// Slice 030 review round 4, 3: `append` refuses a body over
    /// `MAX_BODY_LEN`, the cap damage detection trusts, writing nothing and
    /// staying usable. (The zeroed body is never touched: the length is
    /// checked first.)
    #[test]
    fn append_refuses_a_body_over_the_cap() {
        let sim = SimFs::new();
        let dir = Path::new("/db");
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        fs.create_dir_all(&wal_dir(dir)).unwrap();
        let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
        let len = w.len();
        let big = vec![0u8; MAX_BODY_LEN + 1];
        match w.append(1, &big) {
            Err(Error::InvalidArgument(m)) => {
                assert!(m.contains(&format!("above {MAX_BODY_LEN}")), "{m}");
            }
            r => panic!("a body of {} bytes: {r:?}", big.len()),
        }
        drop(big);
        assert_eq!(w.len(), len, "nothing written");
        let mut b = WriteBatch::new();
        b.put(b"k", b"v");
        w.append(1, b.body()).unwrap();
    }

    /// Slice 030 review round 3, L3: the seal and `Chain::tail_damaged`
    /// (its unkept branch) charge the tail's whole length before they read
    /// it, and release it after.
    #[test]
    fn whole_tail_reads_are_charged_before_they_happen() {
        let sim = SimFs::new();
        let dir = Path::new("/db");
        let log: EvLog = Arc::new(Mutex::new(Vec::new()));
        let fs: Arc<dyn Fs> = Arc::new(LogFs {
            inner: sim.clone(),
            log: Arc::clone(&log),
        });
        fs.create_dir_all(&wal_dir(dir)).unwrap();
        let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
        for i in 0..20u64 {
            let mut b = WriteBatch::new();
            b.put(format!("k{i}").as_bytes(), &[b'v'; 100]);
            w.append(i + 1, b.body()).unwrap();
        }
        w.sync().unwrap();
        drop(w);
        let len = sim.read_all(&segment_path(dir, 1)).unwrap().len() as u64;
        let held = |log: &EvLog| {
            let log = Arc::clone(log);
            move |n: u64| log.lock().unwrap().push(format!("held {n}"))
        };
        let check = |what: &str| {
            let got = std::mem::take(&mut *log.lock().unwrap());
            let first_read = got.iter().position(|e| e == "read");
            let charge = got.iter().position(|e| *e == format!("held {len}"));
            assert!(
                charge.is_some() && first_read.is_some() && charge < first_read,
                "{what}: the charge of {len} bytes must come before the read: {got:?}"
            );
            assert_eq!(
                got.last().map(String::as_str),
                Some("held 0"),
                "{what}: {got:?}"
            );
        };

        let chain = find_chain(&fs, dir, 0).unwrap();
        log.lock().unwrap().clear();
        assert!(!chain.tail_damaged(held(&log)).unwrap());
        check("tail_damaged");

        let mut h = held(&log);
        seal_recovered_charged(&fs, dir, 1, &mut h).unwrap();
        check("seal_recovered_charged");
    }

    /// Slice 059c (§23): [`Chain::replay_stop`] tells a damaged record
    /// inside a segment from a broken link between two segments: a
    /// successor's `first_seq` that does not continue the records, or its
    /// `prev_end` past the segment's end, is `Boundary`; a bad record before
    /// `prev_end` is `Record`; a clean replay is `None`.
    #[test]
    fn replay_stop_tells_a_record_from_a_boundary() {
        // Segment 1 with three records (seqs 1..=3), then segment 2 after
        // it with the given `prev_end` and `first_seq`; `flip` damages a
        // byte of segment 1's second record.
        let run = |prev_end: Option<u64>, first_seq: Seq, flip: bool| -> Option<ReplayStop> {
            let sim = SimFs::new();
            let dir = Path::new("/db");
            let fs: Arc<dyn Fs> = Arc::new(sim.clone());
            fs.create_dir_all(&wal_dir(dir)).unwrap();
            let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
            let mut ends = Vec::new();
            for i in 0..3u64 {
                let mut b = WriteBatch::new();
                b.put(format!("k{i}").as_bytes(), &[b'v'; 40]);
                w.append(i + 1, b.body()).unwrap();
                ends.push(w.len());
            }
            w.sync().unwrap();
            let len = w.len();
            drop(w);
            if flip {
                let path = segment_path(dir, 1);
                let mut bytes = sim.read_all(&path).unwrap();
                let at = usize::try_from((ends[0] + ends[1]) / 2).unwrap();
                bytes[at] ^= 0x10;
                fs.remove(&path).unwrap();
                let mut f = fs.create(&path).unwrap();
                f.append(&bytes).unwrap();
                f.sync().unwrap();
            }
            drop(WalWriter::create(&fs, dir, 2, 1, prev_end.unwrap_or(len), first_seq).unwrap());
            let mut chain = find_chain(&fs, dir, 1).unwrap();
            assert_eq!(chain.chain, vec![1, 2]);
            let res = chain.replay(|_| Ok(()));
            match chain.replay_stop() {
                None => assert!(res.is_ok(), "no stop, but {res:?}"),
                Some(_) => assert!(matches!(res, Err(Error::Corruption(_))), "{res:?}"),
            }
            chain.replay_stop()
        };
        assert_eq!(run(None, 4, false), None, "a clean link");
        assert_eq!(
            run(None, 10, false),
            Some(ReplayStop::Boundary),
            "first_seq does not continue the records"
        );
        assert_eq!(
            run(None, 3, false),
            Some(ReplayStop::Boundary),
            "first_seq below the records' next seq"
        );
        // One byte past the segment's end: the link repair names after a
        // chain stop (re-review 7).
        let len_plus_one = {
            let sim = SimFs::new();
            let dir = Path::new("/db");
            let fs: Arc<dyn Fs> = Arc::new(sim.clone());
            fs.create_dir_all(&wal_dir(dir)).unwrap();
            let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
            for i in 0..3u64 {
                let mut b = WriteBatch::new();
                b.put(format!("k{i}").as_bytes(), &[b'v'; 40]);
                w.append(i + 1, b.body()).unwrap();
            }
            w.len() + 1
        };
        assert_eq!(
            run(Some(len_plus_one), 4, false),
            Some(ReplayStop::Boundary),
            "prev_end past the segment's end"
        );
        assert_eq!(
            run(None, 4, true),
            Some(ReplayStop::Record),
            "a damaged record before prev_end"
        );
    }

    /// Review round 2, L1: a segment whose header, when replay reopens it,
    /// is valid but not the one `find_chain` read (here: another
    /// `first_seq`) is `Corruption`. A check of validity alone would read
    /// the tail with the wrong link seed, stop at its first record, and
    /// silently drop the segment's records.
    #[test]
    fn a_segment_whose_header_changes_before_replay_is_corruption() {
        let sim = SimFs::new();
        let dir = Path::new("/db");
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        fs.create_dir_all(&wal_dir(dir)).unwrap();
        let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
        let mut b = WriteBatch::new();
        b.put(b"k", b"v");
        w.append(1, b.body()).unwrap();
        w.sync().unwrap();
        drop(w);
        let path = segment_path(dir, 1);
        let bytes = sim.read_all(&path).unwrap();
        let (header, _) = encode_header(1, 0, 0, 7);
        let mut later = header;
        later.extend_from_slice(&bytes[HEADER_LEN..]);
        assert!(
            decode_header(&later, 1).is_some(),
            "fixture: a valid header"
        );

        // Unchanged, the segment replays its record.
        let mut chain = find_chain(&fs, dir, 0).unwrap();
        let mut n = 0;
        chain
            .replay(|ev| {
                n += usize::from(matches!(ev, ReplayEvent::Record(..)));
                Ok(())
            })
            .unwrap();
        assert_eq!(n, 1);

        let swap: Arc<dyn Fs> = Arc::new(SwapFs {
            inner: sim,
            path,
            later,
            opens: Mutex::new(0),
        });
        let mut chain = find_chain(&swap, dir, 0).unwrap();
        match chain.replay(|_| Ok(())) {
            Err(Error::Corruption(msg)) => assert!(msg.contains("header changed"), "{msg}"),
            other => panic!("a changed header was not corruption: {other:?}"),
        }
    }

    // -----------------------------------------------------------------------
    // Slice 033 (WAL v2), red test 7: cost. The v1 crafted-segment tests of
    // slice 031 (`scan_after`, `scan_segment` and the meter
    // over v1 records) are rewritten here for the v2 layout. They reach the
    // scan only through the public entry points (`find_chain` and
    // `Chain::tail_damaged`, `holds_record`, `recover`), so that they do not
    // depend on the scan's internal functions. The segments are built by a
    // reference encoder written from the slice file's layout, not by
    // `WalWriter`.
    // -----------------------------------------------------------------------

    /// `SEED_WAL` and the `head_check` seed, as the slice file and the
    /// golden vectors fix them (literals, so that a changed constant in
    /// `coding.rs` fails here). Review round 1 amendment: a record of
    /// segment N (the number of its file) is seeded with `T_SEED_HEAD ^ N`
    /// and `T_SEED_WAL ^ N`.
    const T_SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");
    const T_SEED_HEAD: u64 = u64::from_le_bytes(*b"GLN-WALH");
    /// The v2 record header and the trailing link.
    const V2_HEAD: usize = 32;
    const V2_LINK: usize = 8;

    fn t_xxh3(b: &[u8], seed: u64) -> u64 {
        xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
    }

    /// A v2 segment header: "GLUONWAL", version 2, flags 0, number, prev,
    /// `prev_end`, `first_seq`, reserved 0, XXH3 of bytes 0x00..0x38.
    fn v2_segment_header(number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> Vec<u8> {
        let mut h = b"GLUONWAL".to_vec();
        h.extend_from_slice(&2u32.to_le_bytes());
        h.extend_from_slice(&0u32.to_le_bytes());
        for v in [number, prev, prev_end, first_seq, 0] {
            h.extend_from_slice(&v.to_le_bytes());
        }
        let c = t_xxh3(&h, T_SEED_WAL);
        h.extend_from_slice(&c.to_le_bytes());
        h
    }

    /// The first 24 bytes of a v2 record header (kind 1, flags 0) of the
    /// segment `seg_n` (its file's number): `body_len`, version, kind,
    /// flags, seq, `synced_end` (u32) and the `head_check` (the low 32 bits
    /// of XXH3-64 of the 20 bytes before it, seeded with
    /// `T_SEED_HEAD ^ seg_n`).
    fn v2_fields(seg_n: u64, body_len: u32, seq: Seq, synced_end: u64) -> Vec<u8> {
        let mut h = body_len.to_le_bytes().to_vec();
        h.extend_from_slice(&[2, 1, 0, 0]);
        h.extend_from_slice(&seq.to_le_bytes());
        h.extend_from_slice(&u32::try_from(synced_end).unwrap().to_le_bytes());
        let hc = t_xxh3(&h, T_SEED_HEAD ^ seg_n) as u32;
        h.extend_from_slice(&hc.to_le_bytes());
        h
    }

    /// A v2 record header with the given `checksum` (right or wrong) and a
    /// `head_check` that verifies.
    fn v2_head(seg_n: u64, body_len: u32, seq: Seq, synced_end: u64, checksum: u64) -> Vec<u8> {
        let mut h = v2_fields(seg_n, body_len, seq, synced_end);
        h.extend_from_slice(&checksum.to_le_bytes());
        h
    }

    /// A valid v2 record of segment `seg_n` (its file's number),
    /// chained to `prev_link`; returns it and its link.
    fn v2_record(
        seg_n: u64,
        seq: Seq,
        synced_end: u64,
        body: &[u8],
        prev_link: u64,
    ) -> (Vec<u8>, u64) {
        let fields = v2_fields(seg_n, u32::try_from(body.len()).unwrap(), seq, synced_end);
        let mut covered = fields.clone();
        covered.extend_from_slice(body);
        let checksum = t_xxh3(&covered, T_SEED_WAL ^ seg_n);
        let mut r = v2_head(
            seg_n,
            u32::try_from(body.len()).unwrap(),
            seq,
            synced_end,
            checksum,
        );
        r.extend_from_slice(body);
        let link = t_xxh3(&checksum.to_le_bytes(), prev_link);
        r.extend_from_slice(&link.to_le_bytes());
        (r, link)
    }

    /// A one-put batch body.
    fn one_put(key: &[u8], value: &[u8]) -> Vec<u8> {
        let mut b = WriteBatch::new();
        b.put(key, value);
        b.body().to_vec()
    }

    /// A store at `/db` on a fresh `SimFs` whose only WAL segment, number
    /// 1, holds `seg`, durably.
    fn planted(seg: &[u8]) -> (Arc<dyn Fs>, &'static Path) {
        let sim = SimFs::new();
        let dir = Path::new("/db");
        let fs: Arc<dyn Fs> = Arc::new(sim);
        fs.create_dir_all(&wal_dir(dir)).unwrap();
        let mut f = fs.create(&segment_path(dir, 1)).unwrap();
        f.append(seg).unwrap();
        f.sync().unwrap();
        drop(f);
        fs.sync_dir(&wal_dir(dir)).unwrap();
        (fs, dir)
    }

    /// Fills `seg` from `from` on with v2 record headers every 32 bytes,
    /// back to back: each one's `head_check` verifies, its seq rises from 1
    /// (above any last good seq of a segment whose `first_seq` is 1), its
    /// `synced_end` is its own offset (above any earlier bad record's, never
    /// past its own), and it claims a body that runs to the segment's end;
    /// its checksum is wrong. A scan that checksummed every one of them
    /// would hash about `len² / 64` bytes. Each is seeded with `seg_n`,
    /// the number of the file `seg` is planted as.
    fn craft_candidates(seg: &mut [u8], seg_n: u64, from: usize) {
        let len = seg.len();
        let mut p = from;
        let mut seq = 1;
        while p + V2_HEAD + V2_LINK <= len {
            let body = u32::try_from(len - p - V2_HEAD - V2_LINK).unwrap();
            let h = v2_head(seg_n, body, seq, p as u64, 0x0BAD_0BAD_0BAD_0BAD);
            seg[p..p + V2_HEAD].copy_from_slice(&h);
            seq += 1;
            p += V2_HEAD;
        }
    }

    /// The crafted segments' size: the size a segment reaches at the
    /// default options (`wal_segment_bytes`, 64 MiB) in release, 4 MiB in
    /// debug (maintainer ruling 10 on slice 033). The 2x bound is the
    /// same property at either size; the smaller one keeps debug fast.
    fn default_segment_len() -> usize {
        let full = usize::try_from(crate::db::Options::default().wal_segment_bytes).unwrap();
        assert_eq!(full, 64 << 20, "fixture: the default segment size");
        if cfg!(debug_assertions) {
            4 << 20
        } else {
            full
        }
    }

    /// Runs `f` with the meter capped at `cap` bytes; returns its result
    /// and the bytes checksummed.
    fn metered<T>(cap: u64, f: impl FnOnce() -> T) -> (T, u64) {
        scan_meter::reset(cap);
        let r = f();
        let hashed = scan_meter::bytes();
        scan_meter::reset(u64::MAX);
        (r, hashed)
    }

    /// Red test 7: the tail's first record D (at 64) has a header that
    /// fails its `head_check` (zeros), so its extent is unknown; every 32
    /// bytes after it a crafted candidate passes the header, `synced_end`
    /// and seq checks and claims the rest of the 64 MiB segment. Reading
    /// the tail and deciding damage checksum at most twice the segment's
    /// length (the meter panics as soon as they pass that). No candidate's
    /// checksum verifies, so nothing proves damage.
    #[test]
    fn v2_damage_scan_checksums_at_most_twice_the_segment_after_a_bad_header() {
        let len = default_segment_len();
        let mut seg = vec![0u8; len];
        seg[..HEADER_LEN].copy_from_slice(&v2_segment_header(1, 0, 0, 1));
        let d = HEADER_LEN;
        assert_ne!(
            t_xxh3(&seg[d..d + 0x14], T_SEED_HEAD ^ 1) as u32,
            0,
            "fixture: D's zero header fails its head_check"
        );
        craft_candidates(&mut seg, 1, d + V2_HEAD);
        let (fs, dir) = planted(&seg);
        drop(seg);
        let bound = 2 * len as u64;
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        assert_eq!(chain.tail(), Some(1), "fixture: a v2 tail");
        let (damaged, hashed) = metered(bound, || chain.tail_damaged(|_| {}));
        assert!(
            hashed <= bound,
            "checksummed {hashed} B of a {len} B segment"
        );
        assert!(
            !damaged.expect("tail_damaged"),
            "no record of the crafted segment verifies"
        );
    }

    /// Red test 7: the same with D's header intact (its `head_check`
    /// verifies, a 10-byte body, a wrong checksum), so its extent is known
    /// and the crafted candidates start at its end, where a proof would
    /// count.
    #[test]
    fn v2_damage_scan_checksums_at_most_twice_the_segment_after_a_framed_record() {
        let len = default_segment_len();
        let mut seg = vec![0u8; len];
        seg[..HEADER_LEN].copy_from_slice(&v2_segment_header(1, 0, 0, 1));
        let d = HEADER_LEN;
        let h = v2_head(1, 10, 1, d as u64, 0x0BAD);
        seg[d..d + V2_HEAD].copy_from_slice(&h);
        let d_end = d + V2_HEAD + 10 + V2_LINK;
        craft_candidates(&mut seg, 1, d_end);
        let (fs, dir) = planted(&seg);
        drop(seg);
        let bound = 2 * len as u64;
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        assert_eq!(chain.tail(), Some(1), "fixture: a v2 tail");
        let (damaged, hashed) = metered(bound, || chain.tail_damaged(|_| {}));
        assert!(
            hashed <= bound,
            "checksummed {hashed} B of a {len} B segment"
        );
        assert!(
            !damaged.expect("tail_damaged"),
            "no record of the crafted segment verifies"
        );
    }

    /// Red test 7 (ruling 7's scan): a segment whose header is bad (zeros)
    /// and whose bytes from 64 on are crafted candidates. `holds_record`
    /// checksums at most twice its length, and finds no record that proves
    /// synced bytes.
    #[test]
    fn v2_holds_record_checksums_at_most_twice_the_segment() {
        let len = default_segment_len();
        let mut seg = vec![0u8; len];
        craft_candidates(&mut seg, 1, HEADER_LEN);
        let (fs, dir) = planted(&seg);
        drop(seg);
        let bound = 2 * len as u64;
        let (holds, hashed) = metered(bound, || holds_record(&fs, dir, 1, &mut |_| {}));
        assert!(
            hashed <= bound,
            "checksummed {hashed} B of a {len} B segment"
        );
        assert!(
            !holds.expect("holds_record"),
            "no record of the crafted segment verifies"
        );
    }

    /// The meter itself, over v2 records: recovering a clean v2 segment
    /// checksums each record once, its header's first 0x18 bytes and its
    /// body.
    #[test]
    fn scan_meter_counts_v2_checksummed_bytes() {
        let mut seg = v2_segment_header(1, 0, 0, 1);
        let seg_n = 1; // planted as segment 1
        let mut link = get_u64(&seg, HEADER_CHECKED);
        let bodies = [
            one_put(b"a", b"1"),
            one_put(b"bb", &[7u8; 700]),
            one_put(b"", b""),
        ];
        let mut want = 0u64;
        for (i, body) in bodies.iter().enumerate() {
            let at = seg.len() as u64;
            let (r, l) = v2_record(seg_n, 1 + i as u64, at, body, link);
            seg.extend_from_slice(&r);
            link = l;
            want += (0x18 + body.len()) as u64;
        }
        let (fs, dir) = planted(&seg);
        let (r, hashed) = metered(u64::MAX, || recover(&fs, dir, 0));
        let r = r.expect("recover");
        assert_eq!(r.records.len(), 3, "fixture: three v2 records recovered");
        assert_eq!(hashed, want, "bytes checksummed by recovery");
    }

    /// Slice 031's frontier exception, rewritten for v2 (red tests 6 and
    /// 7): a forged v2 record header in a damaged record D's value (its
    /// `head_check` verifies, its seq and `synced_end` pass, and it claims
    /// a body that reaches past D's successor V to 16 bytes before the
    /// segment's end; its checksum is wrong) does not hide V. D's own
    /// header verifies, so D's extent is known and V, at D's end, with a
    /// `synced_end` past D, proves the damage. The scan stays within twice
    /// the segment's length.
    #[test]
    fn a_forged_header_in_a_damaged_value_does_not_hide_its_successor() {
        let mut seg = v2_segment_header(1, 0, 0, 1);
        let seg_n = 1; // planted as segment 1
        let mut link = get_u64(&seg, HEADER_CHECKED);
        let mut starts = Vec::new();
        for i in 0..4u64 {
            let at = seg.len();
            starts.push(at);
            // Each record appended after a sync of everything before it.
            let body = one_put(format!("k{i}").as_bytes(), &[b'v'; 3000]);
            let (r, l) = v2_record(seg_n, i + 1, at as u64, &body, link);
            seg.extend_from_slice(&r);
            link = l;
        }
        let (d, v) = (starts[1], starts[2]);

        // The baseline: a flipped bit in D's value is damage.
        let mut flipped = seg.clone();
        flipped[d + V2_HEAD + 100] ^= 1;
        let (fs, dir) = planted(&flipped);
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        assert!(
            chain.tail_damaged(|_| {}).expect("tail_damaged"),
            "fixture: a flipped bit in a covered record is damage"
        );

        // The forged header, 1000 bytes into D's body, with this
        // segment's seed.
        let mut forged = seg.clone();
        let f = d + V2_HEAD + 1000;
        let claim = forged.len() - 16 - f - V2_HEAD - V2_LINK;
        let h = v2_head(seg_n, u32::try_from(claim).unwrap(), 2, f as u64, 0x0BAD);
        forged[f..f + V2_HEAD].copy_from_slice(&h);
        assert!(f + V2_HEAD < v, "fixture: the forged header lies in D");
        assert!(f + V2_HEAD + claim > v, "fixture: its claim covers V");
        let (fs, dir) = planted(&forged);
        let bound = 2 * forged.len() as u64;
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        let (damaged, hashed) = metered(bound, || chain.tail_damaged(|_| {}));
        assert!(
            damaged.expect("tail_damaged"),
            "V, at D's end, with synced_end past D, proves the damage"
        );
        assert!(hashed <= bound, "checksummed {hashed} B");
    }

    /// Slice 031 review, finding L4 (slice 033, red tests 6 and 7): a
    /// misdirected write. Segment N's sector 0 holds segment M's sector 0:
    /// M's segment header (so N's header is bad: it names M) and the start
    /// of M's first record, whose header verifies and whose length claims
    /// an extent that, in N, covers every one of N's real records that
    /// starts after sector 0 (`claim_end` at or just before N's end). N's
    /// real records each carry a `synced_end` at their own offset (each
    /// was appended after a sync of everything before it), so N holds
    /// records that prove synced bytes: it is damaged, not garbage. The
    /// failing candidate's long extent must not hide them, and the scan
    /// still checksums at most twice N's length.
    ///
    /// (Both can hold here: the one failing candidate costs about N's
    /// length, and the first real record after it, which verifies, ends the
    /// scan. Only crafted input with many overlapping long candidates forces
    /// a choice between the bound and finding a hidden record; red test 7
    /// pins the bound for that input, which holds no valid record.)
    #[test]
    fn a_misdirected_sector_0_does_not_hide_the_segments_records() {
        let len = default_segment_len();
        // N (number 2): real records of about 4 KiB each, filling `len`.
        let mut n_seg = v2_segment_header(2, 1, 4096, 1);
        let mut link = get_u64(&n_seg, HEADER_CHECKED);
        let mut starts = Vec::new();
        let mut i = 0u64;
        loop {
            let body = one_put(format!("n{i:06}").as_bytes(), &[b'n'; 4000]);
            if n_seg.len() + V2_HEAD + body.len() + V2_LINK > len {
                break;
            }
            let at = n_seg.len();
            starts.push(at);
            let (r, l) = v2_record(2, i + 1, at as u64, &body, link);
            n_seg.extend_from_slice(&r);
            link = l;
            i += 1;
        }
        let n_len = n_seg.len();
        assert!(starts.len() > 1000, "fixture: many records in N");

        for claim_end in [n_len, n_len - 8, n_len - 4000] {
            // M (number 1): its header and its first record's header, which
            // claims a body ending at `claim_end` (its checksum is M's, so
            // over N's bytes it fails).
            let mut sector = v2_segment_header(1, 0, 0, 1);
            let body_len = claim_end - HEADER_LEN - V2_HEAD - V2_LINK;
            sector.extend_from_slice(&v2_head(
                1, // M's record, seeded with M's number
                u32::try_from(body_len).unwrap(),
                1,
                HEADER_LEN as u64,
                0x4D4D_4D4D_4D4D_4D4D,
            ));
            sector.resize(512, b'm');
            let mut damaged = n_seg.clone();
            damaged[..512].copy_from_slice(&sector);
            let hidden = starts
                .iter()
                .filter(|&&s| s >= 512 && s < claim_end)
                .count();
            let after = starts.iter().filter(|&&s| s >= claim_end).count();
            assert!(
                hidden > 1000 && after <= 1,
                "fixture: claim end {claim_end}: {hidden} records inside the extent, {after} after"
            );
            assert!(
                decode_header(&damaged, 2).is_none(),
                "fixture: N's header is bad"
            );

            let sim = SimFs::new();
            let dir = Path::new("/db");
            let fs: Arc<dyn Fs> = Arc::new(sim);
            fs.create_dir_all(&wal_dir(dir)).unwrap();
            let mut f = fs.create(&segment_path(dir, 2)).unwrap();
            f.append(&damaged).unwrap();
            f.sync().unwrap();
            drop(f);
            drop(damaged);
            let bound = 2 * n_len as u64;
            let (holds, hashed) = metered(bound, || holds_record(&fs, dir, 2, &mut |_| {}));
            assert!(
                hashed <= bound,
                "claim end {claim_end}: checksummed {hashed} B of a {n_len} B segment"
            );
            assert!(
                holds.expect("holds_record"),
                "claim end {claim_end}: N's records past sector 0 prove it is damaged, not garbage"
            );
        }
    }

    /// Review round 1, M2 (added by the implementer): the framed walk's
    /// checksums count toward the 2x bound. D (at 64) has an intact header
    /// and a wrong checksum; from its end, valid records of this segment
    /// fill half of it, each with a `synced_end` of 64 (not past D: no
    /// proof), so the walk checksums each once and jumps it; then crafted
    /// candidates, every 32 bytes to the end, each claiming the rest. The
    /// strict read, the walk and the byte scan together checksum at most
    /// twice the segment's length, and nothing proves D synced.
    #[test]
    fn v2_framed_walk_and_byte_scan_checksum_at_most_twice_the_segment() {
        let len = default_segment_len();
        let mut seg = v2_segment_header(1, 0, 0, 1);
        let d = HEADER_LEN;
        seg.extend_from_slice(&v2_head(1, 10, 1, d as u64, 0x0BAD));
        seg.extend_from_slice(&[0u8; 10 + V2_LINK]);
        let mut walked = 0usize;
        let mut seq = 2;
        while seg.len() < len / 2 {
            let body = one_put(b"w", &[b'w'; 4000]);
            let (r, _) = v2_record(1, seq, d as u64, &body, 0);
            seg.extend_from_slice(&r);
            seq += 1;
            walked += 1;
        }
        let from = seg.len();
        seg.resize(len, 0);
        craft_candidates(&mut seg, 1, from);
        let (fs, dir) = planted(&seg);
        drop(seg);
        assert!(walked > 100, "fixture: {walked} framed records to walk");
        let bound = 2 * len as u64;
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        let (damaged, hashed) = metered(bound, || chain.tail_damaged(|_| {}));
        assert!(
            hashed <= bound,
            "checksummed {hashed} B of a {len} B segment"
        );
        assert!(
            hashed > (len / 2) as u64,
            "the walk checksummed the framed records: {hashed} B"
        );
        assert!(!damaged.expect("tail_damaged"), "no record proves D synced");
    }

    /// Slice 033 re-review, low finding 1: a power loss cuts the segment
    /// inside the record R3 that follows the damaged record D, and the
    /// framed walk from D's end meets R3, whose header verifies but whose
    /// stored length reaches past the file's end. R1 was synced; D and R3
    /// (4000-byte values) were appended after it, unsynced, so both carry
    /// `synced_end` = D's offset and nothing proves D synced. 512 bytes of
    /// D's body are zeroed and the file ends 1000 bytes into R3. The walk
    /// must treat R3 as a framing failure (its extent is not in the file)
    /// and fall back to the byte scan: a tear, not damage, and no panic
    /// (without the extent check, checksumming R3 sliced past the end).
    #[test]
    fn a_framed_record_cut_by_the_files_end_is_a_tear_not_a_panic() {
        let mut seg = v2_segment_header(1, 0, 0, 1);
        let seg_n = 1; // planted as segment 1
        let link = get_u64(&seg, HEADER_CHECKED);
        // R1, appended after the segment header's sync, then synced.
        let (r1, link) = v2_record(seg_n, 1, HEADER_LEN as u64, &one_put(b"r1", b"v"), link);
        seg.extend_from_slice(&r1);
        let d = seg.len();
        // D and R3, appended after R1's sync and never synced.
        let (rd, link) = v2_record(seg_n, 2, d as u64, &one_put(b"d", &[b'v'; 4000]), link);
        seg.extend_from_slice(&rd);
        let r3 = seg.len();
        let (rr3, _) = v2_record(seg_n, 3, d as u64, &one_put(b"r3", &[b'w'; 4000]), link);
        seg.extend_from_slice(&rr3);

        let body = d + V2_HEAD + 1000;
        seg[body..body + 512].fill(0);
        seg.truncate(r3 + 1000);
        assert!(r3 + rr3.len() > seg.len(), "fixture: R3 is cut");
        assert!(
            r3 + V2_HEAD + V2_LINK <= seg.len(),
            "fixture: R3's header is whole"
        );
        assert!(
            framed_end(&seg, seg_n, d) == Some(r3),
            "fixture: D's header verifies"
        );
        assert!(
            framed_end(&seg, seg_n, r3).is_some_and(|e| e > seg.len()),
            "fixture: R3's header verifies and claims bytes past the end"
        );

        let (fs, dir) = planted(&seg);
        let chain = find_chain(&fs, dir, 0).expect("find_chain");
        let damaged = chain.tail_damaged(|_| {}).expect("tail_damaged");
        assert!(!damaged, "nothing proves D synced: a tear, not damage");
    }

    /// Slice 059 review 1, M1: [`verify_chain`] reads a segment through a
    /// window of `scratch` bytes (a record longer than it alone, told to
    /// `held` and let go), and finds what [`read_records`] over the whole
    /// segment finds: the same records and the same first bad record, for
    /// the clean segment and for one flipped bit at each of a spread of
    /// offsets, whatever the window's size.
    #[test]
    fn verify_chain_window_matches_whole_segment_read() {
        let sim = SimFs::new();
        let dir = Path::new("/db");
        let fs: Arc<dyn Fs> = Arc::new(sim);
        fs.create_dir_all(&wal_dir(dir)).unwrap();
        let mut w = WalWriter::create(&fs, dir, 1, 0, 0, 1).unwrap();
        let lens = [10usize, 200, 3, 900, 50, 2000, 7, 120, 120, 120];
        let mut longest = 0u64;
        for (i, len) in lens.iter().enumerate() {
            let body = one_put(format!("k{i}").as_bytes(), &vec![i as u8; *len]);
            longest = longest.max((RECORD_HEADER_LEN + body.len() + LINK_LEN) as u64);
            w.append(i as u64 + 1, &body).unwrap();
        }
        w.sync().unwrap();
        let end = w.synced_end();
        drop(w);
        let path = segment_path(dir, 1);
        let clean = read_whole(&*fs.open(&path).unwrap()).unwrap();
        assert_eq!(end, clean.len() as u64, "test bug: every record synced");
        let mut flips: Vec<Option<usize>> = vec![None];
        flips.extend((HEADER_LEN..clean.len()).step_by(37).map(Some));
        for flip in flips {
            let mut bytes = clean.clone();
            if let Some(p) = flip {
                bytes[p] ^= 0x10;
            }
            fs.remove(&path).unwrap();
            fs.create(&path).unwrap().append(&bytes).unwrap();
            // The oracle: the whole segment, as recovery reads it.
            let header = decode_header(&bytes, 1).expect("the header is never flipped");
            let seg = Segment {
                header,
                bytes: bytes.clone(),
            };
            let mut want_records = 0u64;
            let want = read_records(&seg, end as usize, |_, _| {
                want_records += 1;
                Ok(())
            })
            .unwrap();
            let want_problems: Vec<(u64, Option<u64>, String)> = want
                .why
                .map(|why| {
                    let at = want.at;
                    (
                        1,
                        Some(at as u64),
                        format!("{why} at offset {at}, before the synced end {end}"),
                    )
                })
                .into_iter()
                .collect();
            if flip.is_none() {
                assert_eq!(want_records, lens.len() as u64);
            }
            for scratch in [64usize, 256, 1 << 20] {
                let (mut now, mut most) = (0u64, 0u64);
                let mut problems = Vec::new();
                let c = verify_chain(
                    &fs,
                    dir,
                    &[1],
                    StoreKey::NONE,
                    end,
                    scratch,
                    &mut |b| {
                        now = b;
                        most = most.max(b);
                    },
                    &|_| true,
                    &mut |n, at, why| problems.push((n, at, why)),
                );
                let what = format!("flip {flip:?}, scratch {scratch}");
                assert_eq!(c.segments, 1, "{what}");
                assert_eq!(c.records, want_records, "{what}");
                assert_eq!(problems, want_problems, "{what}");
                assert_eq!(now, 0, "{what}: a record read alone is let go");
                assert!(most <= longest, "{what}: held {most} B alone");
                if scratch >= clean.len() {
                    assert_eq!(most, 0, "{what}: nothing read alone");
                    assert_eq!(c.bytes, end, "{what}: the segment read once");
                }
            }
        }
    }
}
