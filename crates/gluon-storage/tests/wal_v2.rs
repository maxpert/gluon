//! Slice 033 (`the design notes`): WAL v2, red tests 1, 2
//! and 6. (Red test 3 is in `durability_g14_torn.rs` and
//! `durability_g4_stale.rs`, 4 in the wired crash suites and `audit_util`,
//! 5 in `durability_audit_f3.rs` and `durability_audit_rulings.rs`, 7 in
//! the unit tests of `src/wal.rs`.)
//!
//! - **Golden bytes** (red test 1): byte-exact hex of a v2 segment header,
//!   of one record per kind and flag combination (kind 1, flags 0 is the
//!   only one the slice defines), of `synced_end` across create, append,
//!   sync and rollover, and of a sealed tail. Each vector is computed by
//!   the reference encoder below, written from the slice file's layout and
//!   not from `src/wal.rs`; a test first checks the encoder against the
//!   hex, then the engine against both, and parses the fields at their
//!   offsets on their own.
//! - **Refusals** (red test 2): a v1 segment is refused with
//!   `InvalidArgument` naming the WAL version; a record one past each limit
//!   (key, value, body, ops) is refused at write and is a bad record at
//!   recovery. maintainer rulings on the slice: a v1 segment header is
//!   refused anywhere, including newer than the v2 chain (ruling 6); a
//!   record whose `synced_end` is past its own offset, or lower than the
//!   previous record's in the segment, is a bad record (ruling 7).
//! - **Forgery** (red test 6): a value that embeds a valid v2 record image,
//!   with any `synced_end`, never makes a synced damaged record read as a
//!   tear and is never replayed; a tear in the embedding record's own
//!   header may refuse, and then a non-paranoid open recovers the prefix.
//!
//! The record layout (version 2, 32-byte header, little-endian; the
//! maintainer's 32-byte ruling on the slice):
//!
//! ```text
//! 0x00 u32 body_len  0x04 u8 version = 2  0x05 u8 kind  0x06 u16 flags
//! 0x08 u64 seq
//! 0x10 u32 synced_end  segment offset
//! 0x14 u32 head_check  low 32 bits of XXH3-64(header[0x00..0x14], SEED_WAL_HEAD ^ N)
//! 0x18 u64 checksum    XXH3-64(header[0x00..0x18] ‖ body, SEED_WAL ^ N)
//! 0x20 body, then u64 link = XXH3-64(checksum bytes, seed = previous link,
//!      or the segment header's checksum for the first record)
//! ```
//!
//! `N` is the segment's number, parsed from its file name (u64): the
//! review round 1 amendment of the slice binds each record to its segment
//! by seed. Every golden vector below was regenerated from this encoder,
//! never from the engine.
//!
//! Decision the slice file leaves open, taken here (see the slice report):
//! `SEED_WAL_HEAD` is `u64::from_le_bytes(*b"GLN-WALH")`, in the style of
//! the other seeds of `src/coding.rs`. Every golden vector depends on it.

mod audit_util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{names, tree, wal_records, wal_synced_end};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::wal::{WalWriter, find_chain, recover, seal_recovered, segment_path};
use gluon_storage::{Db, Error, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Reference encoder (slice 033 layout), independent of `src/wal.rs`.
// ---------------------------------------------------------------------------

const SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");
const SEED_WAL_HEAD: u64 = u64::from_le_bytes(*b"GLN-WALH");
const HDR: usize = 64;
const RHDR: usize = 32;
const LINK: usize = 8;

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

#[derive(Clone)]
enum Op {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    /// Slice 049a: op 3 (design 05 §2.1), `[start, end)`; `None` is no
    /// upper bound (`end_len = 0`).
    Range(Vec<u8>, Option<Vec<u8>>),
}

fn put(k: &[u8], v: &[u8]) -> Op {
    Op::Put(k.to_vec(), v.to_vec())
}

fn del(k: &[u8]) -> Op {
    Op::Del(k.to_vec())
}

/// A `WriteBatch` body (`src/batch.rs`): `u32 count`, then per op `u8 op,
/// varint keyspace = 0, varint key_len, [varint value_len], key, [value]`.
fn batch(ops: &[Op]) -> Vec<u8> {
    let mut b = (ops.len() as u32).to_le_bytes().to_vec();
    for op in ops {
        match op {
            Op::Put(k, v) => {
                b.push(1);
                put_varint(&mut b, 0);
                put_varint(&mut b, k.len() as u64);
                put_varint(&mut b, v.len() as u64);
                b.extend_from_slice(k);
                b.extend_from_slice(v);
            }
            Op::Del(k) => {
                b.push(2);
                put_varint(&mut b, 0);
                put_varint(&mut b, k.len() as u64);
                b.extend_from_slice(k);
            }
            Op::Range(s, e) => {
                b.push(3);
                put_varint(&mut b, 0);
                put_varint(&mut b, s.len() as u64);
                put_varint(&mut b, e.as_ref().map_or(0, |e| e.len() as u64));
                b.extend_from_slice(s);
                if let Some(e) = e {
                    b.extend_from_slice(e);
                }
            }
        }
    }
    b
}

fn op_count(body: &[u8]) -> u64 {
    u64::from(u32::from_le_bytes(body[..4].try_into().unwrap()))
}

/// A segment header of `version` (2, or 1 for the refusal tests).
fn seg_header(version: u32, number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> Vec<u8> {
    let mut h = b"GLUONWAL".to_vec();
    h.extend_from_slice(&version.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes());
    for v in [number, prev, prev_end, first_seq, 0] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    let c = xxh3(&h, SEED_WAL);
    h.extend_from_slice(&c.to_le_bytes());
    assert_eq!(h.len(), HDR);
    h
}

fn header_checksum(seg: &[u8]) -> u64 {
    u64::from_le_bytes(seg[0x38..0x40].try_into().unwrap())
}

/// The seeds of the records of segment `n` (its number, from its file
/// name; review round 1 amendment): `(SEED_WAL_HEAD ^ n, SEED_WAL ^ n)`.
fn seeds_of(n: u64) -> (u64, u64) {
    (SEED_WAL_HEAD ^ n, SEED_WAL ^ n)
}

/// The number of the segment file at `path`: its name, `{n:016x}.log`.
fn seg_number(path: &Path) -> u64 {
    let name = path.file_name().unwrap().to_str().unwrap();
    assert!(
        name.len() == 20 && name.ends_with(".log"),
        "segment name {name}"
    );
    u64::from_str_radix(&name[..16], 16).unwrap()
}

/// The seeds of the 3bc7f69 encoding, before the amendment: the plain
/// `SEED_WAL_HEAD` and `SEED_WAL`, bound to no segment (they equal the
/// seeds of number 0, which no segment has). A record image with these
/// seeds is one no segment's writer produces any more; tests use it as a
/// foreign image (one that today's engine still accepts, so that they fail
/// before the amendment is implemented).
const UNBOUND: (u64, u64) = (SEED_WAL_HEAD, SEED_WAL);

/// Appends a v2 record to `out`, seeded with `seeds` (`(head_check seed,
/// checksum seed)`); returns its link. The checksum is streamed, so that a
/// large body is not copied for it.
fn push_record_seeded(
    out: &mut Vec<u8>,
    seeds: (u64, u64),
    seq: Seq,
    synced_end: u64,
    body: &[u8],
    prev_link: u64,
) -> u64 {
    let mut h = (body.len() as u32).to_le_bytes().to_vec();
    h.push(2); // version
    h.push(1); // kind: batch
    h.extend_from_slice(&0u16.to_le_bytes()); // flags
    h.extend_from_slice(&seq.to_le_bytes());
    h.extend_from_slice(&u32::try_from(synced_end).unwrap().to_le_bytes());
    let head_check = xxh3(&h, seeds.0) as u32;
    h.extend_from_slice(&head_check.to_le_bytes());
    let mut x = xxhash_rust::xxh3::Xxh3::with_seed(seeds.1);
    x.update(&h);
    x.update(body);
    let checksum = x.digest();
    h.extend_from_slice(&checksum.to_le_bytes());
    assert_eq!(h.len(), RHDR);
    out.reserve(RHDR + body.len() + LINK);
    out.extend_from_slice(&h);
    out.extend_from_slice(body);
    let link = xxh3(&checksum.to_le_bytes(), prev_link);
    out.extend_from_slice(&link.to_le_bytes());
    link
}

/// Appends a v2 record of segment `seg_n` to `out`; returns its link.
fn push_record_v2(
    out: &mut Vec<u8>,
    seg_n: u64,
    seq: Seq,
    synced_end: u64,
    body: &[u8],
    prev_link: u64,
) -> u64 {
    push_record_seeded(out, seeds_of(seg_n), seq, synced_end, body, prev_link)
}

/// A v2 record image with `seeds`: returns its bytes and its link.
fn record_seeded(
    seeds: (u64, u64),
    seq: Seq,
    synced_end: u64,
    body: &[u8],
    prev_link: u64,
) -> (Vec<u8>, u64) {
    let mut r = Vec::new();
    let link = push_record_seeded(&mut r, seeds, seq, synced_end, body, prev_link);
    (r, link)
}

/// A v1 record (m0-plan §P1): 24-byte header, no `synced_end` or
/// `head_check`.
fn record_v1(seq: Seq, body: &[u8], prev_link: u64) -> (Vec<u8>, u64) {
    let mut h = (body.len() as u32).to_le_bytes().to_vec();
    h.extend_from_slice(&[1, 1, 0, 0]);
    h.extend_from_slice(&seq.to_le_bytes());
    let mut covered = h.clone();
    covered.extend_from_slice(body);
    let checksum = xxh3(&covered, SEED_WAL);
    h.extend_from_slice(&checksum.to_le_bytes());
    h.extend_from_slice(body);
    let link = xxh3(&checksum.to_le_bytes(), prev_link);
    h.extend_from_slice(&link.to_le_bytes());
    (h, link)
}

/// A v2 segment of `recs` (`(seq, synced_end, body)`).
fn segment_v2(
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
    recs: &[(Seq, u64, Vec<u8>)],
) -> Vec<u8> {
    let mut seg = seg_header(2, number, prev, prev_end, first_seq);
    let mut link = header_checksum(&seg);
    for (seq, se, body) in recs {
        link = push_record_v2(&mut seg, number, *seq, *se, body, link);
    }
    seg
}

/// A v1 segment of `recs` (`(seq, body)`).
fn segment_v1(
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
    recs: &[(Seq, Vec<u8>)],
) -> Vec<u8> {
    let mut seg = seg_header(1, number, prev, prev_end, first_seq);
    let mut link = header_checksum(&seg);
    for (seq, body) in recs {
        let (r, l) = record_v1(*seq, body, link);
        seg.extend_from_slice(&r);
        link = l;
    }
    seg
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    let s: String = s.split_whitespace().collect();
    assert!(s.len().is_multiple_of(2), "odd hex");
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

/// Checks that the reference encoder gives `golden`, then that the engine
/// wrote it, naming the first differing byte.
fn check_golden(what: &str, golden: &str, encoder: &[u8], engine: &[u8]) {
    let want = unhex(golden);
    assert!(
        encoder == want.as_slice(),
        "{what}: the reference encoder drifted from the golden vector: {}",
        hex(encoder)
    );
    if let Some(i) = (0..engine.len().max(want.len())).find(|&i| engine.get(i) != want.get(i)) {
        panic!(
            "{what}: first differing byte at offset {i:#x} (of {} written, {} golden): \
             wrote {:?}, golden {:?}",
            engine.len(),
            want.len(),
            engine.get(i),
            want.get(i)
        );
    }
}

/// The fields of the v2 record header at `at`, parsed at their offsets.
#[derive(Debug, PartialEq, Eq)]
struct Fields {
    body_len: u32,
    version: u8,
    kind: u8,
    flags: u16,
    seq: u64,
    synced_end: u64,
}

fn fields(seg: &[u8], at: usize) -> Fields {
    let u64_at = |o: usize| u64::from_le_bytes(seg[at + o..at + o + 8].try_into().unwrap());
    let u32_at = |o: usize| u32::from_le_bytes(seg[at + o..at + o + 4].try_into().unwrap());
    Fields {
        body_len: u32_at(0x00),
        version: seg[at + 4],
        kind: seg[at + 5],
        flags: u16::from_le_bytes(seg[at + 6..at + 8].try_into().unwrap()),
        seq: u64_at(0x08),
        synced_end: u64::from(u32_at(0x10)),
    }
}

/// Checks, at their offsets and without the encoder, that the record at
/// `at` of segment `n` (previous link `prev_link`) has a valid checksum,
/// `head_check` and link; returns its end and link.
fn check_record_at(what: &str, seg: &[u8], n: u64, at: usize, prev_link: u64) -> (usize, u64) {
    let u64_at = |o: usize| u64::from_le_bytes(seg[o..o + 8].try_into().unwrap());
    let (seed_head, seed_sum) = seeds_of(n);
    let body_len = u32::from_le_bytes(seg[at..at + 4].try_into().unwrap()) as usize;
    let body = &seg[at + RHDR..at + RHDR + body_len];
    let mut covered = seg[at..at + 0x18].to_vec();
    covered.extend_from_slice(body);
    let checksum = u64_at(at + 0x18);
    assert_eq!(checksum, xxh3(&covered, seed_sum), "{what}: checksum");
    assert_eq!(
        u32::from_le_bytes(seg[at + 0x14..at + 0x18].try_into().unwrap()),
        xxh3(&seg[at..at + 0x14], seed_head) as u32,
        "{what}: head_check"
    );
    let end = at + RHDR + body_len + LINK;
    let link = xxh3(&checksum.to_le_bytes(), prev_link);
    assert_eq!(u64_at(end - LINK), link, "{what}: link");
    (end, link)
}

// ---------------------------------------------------------------------------
// File system helpers.
// ---------------------------------------------------------------------------

fn store() -> &'static Path {
    Path::new("/db")
}

fn wal_dir() -> PathBuf {
    segment_path(store(), 1).parent().unwrap().to_path_buf()
}

fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&wal_dir()).unwrap();
    let mut d = wal_dir();
    while d.pop() {
        fs.sync_dir(&d).unwrap();
    }
    fs
}

/// A file system holding `segs` (number, bytes), all durable.
fn build(segs: &[(u64, Vec<u8>)]) -> SimFs {
    let fs = new_fs();
    for (n, bytes) in segs {
        let mut f = fs.create(&segment_path(store(), *n)).unwrap();
        if !bytes.is_empty() {
            f.append(bytes).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(&wal_dir()).unwrap();
    fs
}

/// Rewrites `path` on `fs` with `bytes`, durably.
fn rewrite(fs: &SimFs, path: &Path, bytes: &[u8]) {
    fs.remove(path).unwrap();
    let mut f = fs.create(path).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    fs.sync_dir(path.parent().unwrap()).unwrap();
}

fn create(fs: &SimFs, number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> WalWriter {
    WalWriter::create(&dynfs(fs), store(), number, prev, prev_end, first_seq)
        .unwrap_or_else(|e| panic!("create segment {number}: {e}"))
}

fn invalid_argument<T: std::fmt::Debug>(r: gluon_storage::Result<T>, ctx: &str) -> String {
    match r {
        Err(Error::InvalidArgument(m)) => m,
        other => panic!("{ctx}: expected InvalidArgument, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Red test 1: golden bytes.
// ---------------------------------------------------------------------------

/// The segment header of `WalWriter::create(0x0123456789abcdef,
/// 0x0123456789abcdee, 0xfedcba98, 0x00abcdef01234567)`.
const GOLDEN_HEADER: &str = "\
    474c554f4e57414c0200000000000000efcdab8967452301eecdab8967452301\
    98badcfe0000000067452301efcdab00000000000000000067156897616acd6d";

/// Segment 7 (prev 6, `prev_end` 0x1234, `first_seq` 100) with one record
/// of kind 1 and flags 0 (the only combination the slice defines) per body
/// shape: an empty put, a put of an `FF` key and a delete, a delete of an
/// `FF` key, and a put of a 60-byte value; all appended before the one
/// sync, so every `synced_end` is 64.
const GOLDEN_RECORDS: &str = "\
    474c554f4e57414c020000000000000007000000000000000600000000000000\
    3412000000000000640000000000000000000000000000009a601a85f6f3f463\
    08000000020100006400000000000000400000004bf30c2668386e3e2c3744dd\
    010000000100000051507b39c49887cb19000000020100006500000000000000\
    40000000025131f0de297b10209e635a0200000001000805ffffffffffffffff\
    76616c75650200016b3a5de75ab22d100a0a0000000201000067000000000000\
    0040000000156974f337b799e0244959ff01000000020003ffffffacf2d2a958\
    9e89454800000002010000680000000000000040000000d45d0cfdfb6eca5372\
    98be12010000000100043c77696465a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7\
    a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7a7\
    a7a7a7a7a7a7a7a7a7a7a7e761e1d9253945b0";

/// Segment 1 of the `synced_end` script (see the test).
const GOLDEN_SYNCED_END_1: &str = "\
    474c554f4e57414c020000000000000001000000000000000000000000000000\
    000000000000000001000000000000000000000000000000504d5df35e0f73af\
    0c00000002010000010000000000000040000000e8d65ae20667a28b6206b818\
    0100000001000103610000008fc3616d2b7d8b90160000000201000002000000\
    00000000400000000fb647f7fcf3280535ef3dfa010000000100010d62010101\
    01010101010101010101fcbc906ca3d35ec12000000002010000030000000000\
    0000b2000000f22f0b72c563f0f24447bdbe0100000001000117630202020202\
    020202020202020202020202020202020202633302481d33ebfc2a0000000201\
    00000400000000000000fa000000b18e09468ef5a85594cbce8e010000000100\
    0121640303030303030303030303030303030303030303030303030303030303\
    03030303a8d253de7d985798";
/// Segment 2 of the `synced_end` script.
const GOLDEN_SYNCED_END_2: &str = "\
    474c554f4e57414c020000000000000002000000000000000100000000000000\
    4c010000000000000500000000000000000000000000000096bdbd179b991bb2\
    34000000020100000500000000000000400000008a2b592f264abfe0802deebe\
    010000000100012b650404040404040404040404040404040404040404040404\
    0404040404040404040404040404040404040404d974f192e2aec8433e000000\
    0201000006000000000000009c000000c1c9d17b2b2ca1a8f19f6f4701000000\
    0100013566050505050505050505050505050505050505050505050505050505\
    05050505050505050505050505050505050505050505050505053b27807b16e2\
    3c14";

/// The sealed tail of the seal test.
const GOLDEN_SEALED: &str = "\
    474c554f4e57414c020000000000000003000000000000000000000000000000\
    000000000000000009000000000000000000000000000000e9471717b1f3d0d0\
    0d00000002010000090000000000000040000000a5241d8f0d35142a1fd493c8\
    010000000100020373616f6e65773229948e0705eb2d000000020100000a0000\
    000000000040000000c9f7667ac32f9929a5043f77020000000100021e73625a\
    5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a5a020002\
    736185c88d66f79b25ba";

/// Red test 1: the v2 segment header, byte for byte. Version 2 at 0x08;
/// the field at 0x30 stays reserved and 0.
#[test]
fn golden_v2_segment_header() {
    let (n, prev, prev_end, first) = (
        0x0123_4567_89AB_CDEF,
        0x0123_4567_89AB_CDEE,
        0xFEDC_BA98,
        0x00AB_CDEF_0123_4567,
    );
    let fs = new_fs();
    let w = create(&fs, n, prev, prev_end, first);
    assert_eq!(w.len(), HDR as u64);
    let file = fs.read_all(&segment_path(store(), n)).unwrap();
    let expected = seg_header(2, n, prev, prev_end, first);
    check_golden("segment header", GOLDEN_HEADER, &expected, &file);
    assert_eq!(&file[..8], b"GLUONWAL", "magic");
    assert_eq!(file[0x08..0x0C], 2u32.to_le_bytes(), "version 2");
    assert_eq!(file[0x0C..0x10], 0u32.to_le_bytes(), "flags");
    assert_eq!(file[0x30..0x38], 0u64.to_le_bytes(), "reserved");
    assert_eq!(
        file[0x38..0x40],
        xxh3(&file[..0x38], SEED_WAL).to_le_bytes(),
        "header checksum"
    );
}

/// The records of [`GOLDEN_RECORDS`].
fn golden_records() -> Vec<(Seq, Vec<u8>)> {
    vec![
        (100, batch(&[put(b"", b"")])),
        (101, batch(&[put(&[0xFF; 8], b"value"), del(b"k")])),
        (103, batch(&[del(&[0xFF; 3])])),
        (104, batch(&[put(b"wide", &[0xA7; 60])])),
    ]
}

/// Red test 1: one record per kind and flag combination, byte for byte,
/// and each field at its offset.
#[test]
fn golden_v2_records() {
    let recs = golden_records();
    let with_se: Vec<(Seq, u64, Vec<u8>)> = recs
        .iter()
        .map(|(s, b)| (*s, HDR as u64, b.clone()))
        .collect();
    let expected = segment_v2(7, 6, 0x1234, 100, &with_se);

    let fs = new_fs();
    let mut w = create(&fs, 7, 6, 0x1234, 100);
    for (seq, body) in &recs {
        w.append(*seq, body).unwrap();
    }
    w.sync().unwrap();
    let file = fs.read_all(&segment_path(store(), 7)).unwrap();
    assert_eq!(w.len(), file.len() as u64, "len()");
    check_golden("records", GOLDEN_RECORDS, &expected, &file);

    let mut at = HDR;
    let mut link = header_checksum(&file);
    for (i, (seq, body)) in recs.iter().enumerate() {
        let what = format!("record {i}");
        assert_eq!(
            fields(&file, at),
            Fields {
                body_len: body.len() as u32,
                version: 2,
                kind: 1,
                flags: 0,
                seq: *seq,
                synced_end: HDR as u64,
            },
            "{what}"
        );
        assert_eq!(
            &file[at + RHDR..at + RHDR + body.len()],
            &body[..],
            "{what}: body"
        );
        (at, link) = check_record_at(&what, &file, 7, at, link);
    }
    assert_eq!(at, file.len());
}

/// Red test 1: `synced_end` across create, append, sync and rollover. The
/// script: segment 1 created; A and B appended (64: right after create);
/// a sync; C appended (B's end: the length when the sync started); two
/// syncs with nothing between them; D appended (C's end); a rollover to
/// segment 2 (its sync of segment 1 does not reach segment 2); E appended
/// (64); a sync; F appended (E's end); a sync. Each value never decreases
/// within a segment and is never past the record's own offset.
#[test]
fn golden_v2_synced_end_across_create_append_sync_and_rollover() {
    let bodies: Vec<Vec<u8>> = (0..6u8)
        .map(|i| batch(&[put(&[b'a' + i], &vec![i; 10 * usize::from(i) + 3])]))
        .collect();
    // Each record's end by the layout, not by the engine: A to D in
    // segment 1, E and F in segment 2.
    let h = HDR as u64;
    let rec_len = |i: usize| (RHDR + bodies[i].len() + LINK) as u64;
    let ends: Vec<u64> = vec![
        h + rec_len(0),
        h + rec_len(0) + rec_len(1),
        h + rec_len(0) + rec_len(1) + rec_len(2),
        h + rec_len(0) + rec_len(1) + rec_len(2) + rec_len(3),
        h + rec_len(4),
        h + rec_len(4) + rec_len(5),
    ];
    let end1 = ends[3];
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let app = |w: &mut WalWriter, i: usize| {
        w.append(1 + i as u64, &bodies[i]).unwrap();
    };
    app(&mut w, 0); // A
    app(&mut w, 1); // B
    w.sync().unwrap();
    app(&mut w, 2); // C
    w.sync().unwrap();
    w.sync().unwrap();
    app(&mut w, 3); // D
    w.rollover(2, 5).unwrap();
    app(&mut w, 4); // E
    w.sync().unwrap();
    app(&mut w, 5); // F
    w.sync().unwrap();

    // (seq, synced_end, body) for each segment, from the script.
    let seg1: Vec<(Seq, u64, Vec<u8>)> = vec![
        (1, h, bodies[0].clone()),
        (2, h, bodies[1].clone()),
        (3, ends[1], bodies[2].clone()),
        (4, ends[2], bodies[3].clone()),
    ];
    let seg2: Vec<(Seq, u64, Vec<u8>)> =
        vec![(5, h, bodies[4].clone()), (6, ends[4], bodies[5].clone())];
    let exp1 = segment_v2(1, 0, 0, 1, &seg1);
    let exp2 = segment_v2(2, 1, end1, 5, &seg2);
    let file1 = fs.read_all(&segment_path(store(), 1)).unwrap();
    let file2 = fs.read_all(&segment_path(store(), 2)).unwrap();
    // Both encoder checks first, so that a drift in either shows.
    check_golden("segment 1", GOLDEN_SYNCED_END_1, &exp1, &exp1);
    check_golden("segment 2", GOLDEN_SYNCED_END_2, &exp2, &exp2);
    check_golden("segment 1", GOLDEN_SYNCED_END_1, &exp1, &file1);
    check_golden("segment 2", GOLDEN_SYNCED_END_2, &exp2, &file2);

    for (what, file, want) in [("segment 1", &file1, &seg1), ("segment 2", &file2, &seg2)] {
        let mut at = HDR;
        let mut prev = 0;
        for (i, (_, se, body)) in want.iter().enumerate() {
            let got = fields(file, at).synced_end;
            assert_eq!(got, *se, "{what} record {i}: synced_end");
            assert!(got >= prev, "{what} record {i}: synced_end decreased");
            assert!(
                got <= at as u64,
                "{what} record {i}: synced_end past its offset"
            );
            prev = got;
            at += RHDR + body.len() + LINK;
        }
    }
}

/// Red test 1: `seal_recovered`. A and B are synced, C is appended, and a
/// tear cuts C (its last byte is lost). Recovery ends at B; the seal
/// rewrites `[0, B's end)` byte for byte, with every field as written.
#[test]
fn golden_v2_seal_recovered() {
    let bodies = [
        batch(&[put(b"sa", b"one")]),
        batch(&[put(b"sb", &[0x5A; 30]), del(b"sa")]),
        batch(&[put(b"sc", b"three")]),
    ];
    let fs = new_fs();
    let mut w = create(&fs, 3, 0, 0, 9);
    w.append(9, &bodies[0]).unwrap();
    w.append(10, &bodies[1]).unwrap();
    w.sync().unwrap();
    let end_b = w.len();
    w.append(12, &bodies[2]).unwrap();
    drop(w);
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    let path = segment_path(store(), 3);
    let full = img.read_all(&path).unwrap();
    rewrite(&img, &path, &full[..full.len() - 1]);

    let r = recover(&dynfs(&img), store(), 0).unwrap_or_else(|e| panic!("recover: {e}"));
    assert_eq!(r.tail, Some((3, end_b)), "recovery ends at B");
    let end = seal_recovered(&dynfs(&img), store(), (3, end_b)).unwrap();
    assert_eq!(end, end_b);
    let sealed = img.read_all(&path).unwrap();
    let h = HDR as u64;
    let exp = segment_v2(
        3,
        0,
        0,
        9,
        &[(9, h, bodies[0].clone()), (10, h, bodies[1].clone())],
    );
    check_golden("sealed tail", GOLDEN_SEALED, &exp, &sealed);
    // The segment after it starts again at 64.
    let mut w = create(&img, 4, 3, end, 12);
    w.append(12, &bodies[2]).unwrap();
    let next = img.read_all(&segment_path(store(), 4)).unwrap();
    assert_eq!(
        fields(&next, HDR).synced_end,
        h,
        "the next segment's first record"
    );
}

// ---------------------------------------------------------------------------
// Red test 2: refusals.
// ---------------------------------------------------------------------------

/// Whether `m` names the WAL version.
fn names_version(m: &str) -> bool {
    m.to_lowercase().contains("version")
}

/// Red test 2: a v1 segment is refused with `InvalidArgument` naming the
/// WAL version: alone with records, alone with none, and below a v2
/// segment on the chain. Formats are unfrozen: there is no migration.
#[test]
fn a_v1_segment_is_refused_with_invalid_argument() {
    let a = (1, batch(&[put(b"k", b"v")]));
    let b = (2, batch(&[del(b"k")]));
    let v1 = segment_v1(1, 0, 0, 1, &[a.clone(), b.clone()]);
    let v1_empty = segment_v1(1, 0, 0, 1, &[]);
    let v2_after = segment_v2(
        2,
        1,
        v1.len() as u64,
        3,
        &[(3, HDR as u64, batch(&[put(b"x", b"y")]))],
    );
    type Segs = Vec<(u64, Vec<u8>)>;
    let cases: Vec<(&str, Segs, u64)> = vec![
        ("a v1 segment with records", vec![(1, v1.clone())], 0),
        (
            "a v1 segment with records, floor 1",
            vec![(1, v1.clone())],
            1,
        ),
        ("a v1 segment without records", vec![(1, v1_empty)], 1),
        (
            "a v1 segment below a v2 one",
            vec![(1, v1), (2, v2_after)],
            1,
        ),
    ];
    for (what, segs, floor) in cases {
        let fs = build(&segs);
        let m = invalid_argument(recover(&dynfs(&fs), store(), floor), what);
        assert!(
            names_version(&m),
            "{what}: the error must name the WAL version: {m}"
        );
    }
}

/// Red test 2, through `Db::open`: a store whose WAL segments are all v1
/// (each header rewritten as version 1, its records dropped) is refused
/// with `InvalidArgument` naming the WAL version, with `paranoid_checks`
/// on and off.
#[test]
fn a_store_with_a_v1_wal_is_refused_by_open() {
    let fs = SimFs::new();
    let db = Db::open(Arc::new(fs.clone()), store(), Options::legacy_runs()).unwrap();
    let mut b = WriteBatch::new();
    b.put(b"k", b"v");
    db.write(&b, true).unwrap();
    drop(db);
    let logs: Vec<String> = names(&fs, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert!(!logs.is_empty(), "fixture: WAL segments");
    for name in &logs {
        let p = wal_dir().join(name);
        let h = fs.read_all(&p).unwrap();
        let u64_at = |o: usize| u64::from_le_bytes(h[o..o + 8].try_into().unwrap());
        let v1 = seg_header(1, u64_at(0x10), u64_at(0x18), u64_at(0x20), u64_at(0x28));
        rewrite(&fs, &p, &v1);
    }
    for paranoid in [true, false] {
        let mut o = Options::legacy_runs();
        o.paranoid_checks = paranoid;
        let what = format!("paranoid {paranoid}");
        let m = invalid_argument(Db::open(Arc::new(fs.fork()), store(), o), &what);
        assert!(
            names_version(&m),
            "{what}: the error must name the WAL version: {m}"
        );
    }
}

/// maintainer ruling 6 (slice 033): a v1 segment header is refused with
/// `InvalidArgument` wherever it is, including as a segment newer than the
/// v2 chain that would otherwise be garbage: off the chain (`prev_end`
/// does not match), past a gap, on the chain as the tail, with and without
/// records, and with the floor at the v2 segment.
#[test]
fn a_v1_segment_newer_than_the_v2_chain_is_refused() {
    let v2 = segment_v2(1, 0, 0, 1, &[(1, HDR as u64, batch(&[put(b"k", b"v")]))]);
    let len = v2.len() as u64;
    let rec = vec![(2, batch(&[put(b"x", b"y")]))];
    type Segs = Vec<(u64, Vec<u8>)>;
    let cases: Vec<(&str, Segs)> = vec![
        (
            "v1 segment 2 off the chain (prev_end 0), no records",
            vec![(1, v2.clone()), (2, segment_v1(2, 1, 0, 2, &[]))],
        ),
        (
            "v1 segment 2 off the chain (prev_end 0), with a record",
            vec![(1, v2.clone()), (2, segment_v1(2, 1, 0, 2, &rec))],
        ),
        (
            "v1 segment 3 past a gap",
            vec![(1, v2.clone()), (3, segment_v1(3, 2, len, 2, &rec))],
        ),
        (
            "v1 segment 2 on the chain as the tail",
            vec![(1, v2.clone()), (2, segment_v1(2, 1, len, 2, &rec))],
        ),
    ];
    for (what, segs) in cases {
        for floor in [0, 1] {
            let fs = build(&segs);
            let ctx = format!("{what}, floor {floor}");
            let m = invalid_argument(recover(&dynfs(&fs), store(), floor), &ctx);
            assert!(
                names_version(&m),
                "{ctx}: the error must name the WAL version: {m}"
            );
        }
    }
}

/// Ruling 6 through `Db::open`: a store with v2 segments and one more,
/// newer segment with a v1 header (off the chain: `prev_end` 0) is refused
/// with `InvalidArgument` naming the WAL version, with `paranoid_checks`
/// on and off, and the open changes no file.
#[test]
fn a_store_with_a_newer_v1_segment_is_refused_by_open() {
    let fs = SimFs::new();
    let db = Db::open(Arc::new(fs.clone()), store(), Options::legacy_runs()).unwrap();
    let mut b = WriteBatch::new();
    b.put(b"k", b"v");
    db.write(&b, true).unwrap();
    drop(db);
    let newest = names(&fs, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .map(|n| u64::from_str_radix(&n[..16], 16).unwrap())
        .max()
        .expect("fixture: WAL segments");
    let n = newest + 1;
    let p = segment_path(store(), n);
    let mut f = fs.create(&p).unwrap();
    f.append(&segment_v1(
        n,
        newest,
        0,
        2,
        &[(2, batch(&[put(b"x", b"y")]))],
    ))
    .unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(&wal_dir()).unwrap();
    let before = tree(&fs, store());
    for paranoid in [true, false] {
        let mut o = Options::legacy_runs();
        o.paranoid_checks = paranoid;
        let what = format!("paranoid {paranoid}");
        let probe = fs.fork();
        let m = invalid_argument(Db::open(Arc::new(probe.clone()), store(), o), &what);
        assert!(
            names_version(&m),
            "{what}: the error must name the WAL version: {m}"
        );
        assert!(
            tree(&probe, store()) == before,
            "{what}: a refused open changes no file"
        );
    }
}

/// the maintainer's 32-byte-header ruling: `synced_end` is a u32 segment
/// offset, so `wal_segment_bytes` above `u32::MAX` is refused at open with
/// `InvalidArgument` (one past, 2^33, and `u64::MAX`), on a new store and
/// on an existing one, and the refused open creates or changes no file;
/// `u32::MAX` itself is accepted.
#[test]
fn wal_segment_bytes_above_u32_max_is_refused_at_open() {
    let over = [u64::from(u32::MAX) + 1, 1 << 33, u64::MAX];
    let with = |bytes: u64| {
        let mut o = Options::legacy_runs();
        o.wal_segment_bytes = bytes;
        o
    };
    for &bytes in &over {
        let fs = SimFs::new();
        let what = format!("new store, wal_segment_bytes {bytes}");
        invalid_argument(Db::open(Arc::new(fs.clone()), store(), with(bytes)), &what);
        assert!(
            tree(&fs, Path::new("/")).is_empty(),
            "{what}: a refused open creates no file"
        );
    }
    let fs = SimFs::new();
    let db = Db::open(Arc::new(fs.clone()), store(), Options::legacy_runs()).unwrap();
    db.put(b"k", b"v").unwrap();
    drop(db);
    let before = tree(&fs, store());
    for &bytes in &over {
        let what = format!("existing store, wal_segment_bytes {bytes}");
        invalid_argument(Db::open(Arc::new(fs.clone()), store(), with(bytes)), &what);
        assert!(
            tree(&fs, store()) == before,
            "{what}: a refused open changes no file"
        );
    }
    let db = Db::open(Arc::new(fs.clone()), store(), with(u64::from(u32::MAX)))
        .unwrap_or_else(|e| panic!("wal_segment_bytes u32::MAX: {e}"));
    assert_eq!(db.get(b"k").unwrap(), Some(b"v".to_vec()));
}

/// maintainer ruling 7 (slice 033): a record whose `synced_end` is bad is
/// a bad record, though its checksum, `head_check` and link verify. Bad
/// means past the record's own offset, or lower than the `synced_end` of
/// the record before it in the same segment. In the tail, the tail ends
/// before it; on the chain (before a successor's `prev_end`) it is
/// `Corruption`. Equal to its own offset, and equal to the previous
/// record's, are valid (the fixture without the bad record round-trips).
fn bad_synced_end(what: &str, recs: &[(Seq, u64, Vec<u8>)], bad: usize) {
    // `recs` is valid but for record `bad`; the guard: with record `bad`
    // and those after it dropped, every record and the tail end recover.
    let good = segment_v2(1, 0, 0, 1, &recs[..bad]);
    let fs = build(&[(1, good.clone())]);
    let r = recover(&dynfs(&fs), store(), 0)
        .unwrap_or_else(|e| panic!("{what}: fixture without the bad record: {e}"));
    let want: Vec<(Seq, Vec<u8>)> = recs[..bad]
        .iter()
        .map(|(s, _, b)| (*s, b.clone()))
        .collect();
    assert!(r.records == want, "{what}: fixture without the bad record");
    let end_good = good.len() as u64;

    let seg1 = segment_v2(1, 0, 0, 1, recs);
    let fs = build(&[(1, seg1.clone())]);
    let r = recover(&dynfs(&fs), store(), 0).unwrap_or_else(|e| panic!("{what}: tail: {e}"));
    assert!(
        r.records == want,
        "{what}: the tail ends before the bad record: {} records recovered, want {}",
        r.records.len(),
        want.len()
    );
    assert_eq!(r.tail, Some((1, end_good)), "{what}: tail end");

    let next_seq = recs.last().map(|(s, _, b)| s + op_count(b)).unwrap();
    let seg2 = segment_v2(2, 1, seg1.len() as u64, next_seq, &[]);
    let fs = build(&[(1, seg1), (2, seg2)]);
    match recover(&dynfs(&fs), store(), 0) {
        Err(Error::Corruption(_)) => {}
        other => panic!(
            "{what}: on the chain: expected Corruption, got {:?}",
            other.map(|r| r.records.len())
        ),
    }
}

/// Ruling 7: `synced_end` one past the record's own offset is a bad record.
#[test]
fn a_synced_end_past_the_records_own_offset_is_a_bad_record() {
    let a = batch(&[put(b"a", b"1")]);
    let b = batch(&[put(b"b", b"2")]);
    let c = batch(&[put(b"c", b"3")]);
    let at_b = (HDR + RHDR + a.len() + LINK) as u64;
    let at_c = at_b + (RHDR + b.len() + LINK) as u64;
    // A at 64 (its own offset), B one past its own offset, C at its own.
    let recs = vec![(1, HDR as u64, a), (2, at_b + 1, b), (3, at_c, c)];
    bad_synced_end("synced_end one past its own offset", &recs, 1);
    // The first record of a segment, one past 64.
    let a = batch(&[put(b"a", b"1")]);
    let recs = vec![(1, HDR as u64 + 1, a)];
    bad_synced_end("first record, synced_end 65", &recs, 0);
}

/// maintainer ruling (slice 033, open item 2): a `synced_end` below the
/// segment header's length (64) is a bad record: on the first record (63
/// and 0) and on a later one (0, also lower than the previous record's).
#[test]
fn a_synced_end_below_the_segment_header_is_a_bad_record() {
    for low in [HDR as u64 - 1, 0] {
        let a = batch(&[put(b"a", b"1")]);
        let b = batch(&[put(b"b", b"2")]);
        let at_b = (HDR + RHDR + a.len() + LINK) as u64;
        let recs = vec![(1, low, a), (2, at_b, b)];
        bad_synced_end(&format!("first record, synced_end {low}"), &recs, 0);
    }
    let a = batch(&[put(b"a", b"1")]);
    let b = batch(&[put(b"b", b"2")]);
    let c = batch(&[put(b"c", b"3")]);
    let recs = vec![(1, HDR as u64, a), (2, 0, b), (3, HDR as u64, c)];
    bad_synced_end("second record, synced_end 0", &recs, 1);
}

/// Ruling 7: `synced_end` lower than the previous record's in the same
/// segment is a bad record (one lower, and back to 64).
#[test]
fn a_synced_end_lower_than_the_previous_records_is_a_bad_record() {
    let a = batch(&[put(b"a", b"1")]);
    let b = batch(&[put(b"b", b"2")]);
    let c = batch(&[put(b"c", b"3")]);
    let d = batch(&[put(b"d", b"4")]);
    let at_b = (HDR + RHDR + a.len() + LINK) as u64;
    for (what, low) in [("one lower", at_b - 1), ("back to 64", HDR as u64)] {
        // A 64; B its own offset; C equal to B's (valid); D lower: bad.
        let recs = vec![
            (1, HDR as u64, a.clone()),
            (2, at_b, b.clone()),
            (3, at_b, c.clone()),
            (4, low, d.clone()),
        ];
        bad_synced_end(&format!("synced_end {what}"), &recs, 3);
    }
}

/// A one-put body with a key of `k` bytes and a value of `v` bytes.
fn put_sized(k: usize, v: usize) -> Vec<u8> {
    batch(&[put(&vec![0xFF; k], &vec![0x11; v])])
}

/// A body of `n` deletes of the empty key (3 bytes each).
fn deletes(n: u32) -> Vec<u8> {
    let mut b = n.to_le_bytes().to_vec();
    b.reserve(3 * n as usize);
    for _ in 0..n {
        b.extend_from_slice(&[2, 0, 0]);
    }
    b
}

/// A well-formed body above 256 MiB: five puts of 51.5 MiB values (each
/// under the value limit), zero-filled in place.
fn body_over_256_mib() -> Vec<u8> {
    let vlen: usize = 51 * (1 << 20) + (1 << 19) + 1;
    let mut b = 5u32.to_le_bytes().to_vec();
    for i in 0..5u8 {
        b.extend_from_slice(&[1, 0, 1]);
        put_varint(&mut b, vlen as u64);
        b.push(i);
        b.resize(b.len() + vlen, 0);
    }
    assert!(b.len() > 256 << 20, "fixture: {} bytes", b.len());
    b
}

/// Red test 2, at write: a record one past each limit is refused with
/// `InvalidArgument`, writes nothing and leaves the writer usable; one at
/// the limit is accepted. Key ≤ 1,024 bytes, value ≤ 64 MiB, at most 2²⁰
/// ops; body ≤ 256 MiB (one past only: a body at the limit needs 256 MiB
/// in the file system).
#[test]
fn append_refuses_a_record_one_past_each_limit() {
    assert_eq!(gluon_storage::wal::MAX_KEY_LEN, 1024);
    assert_eq!(gluon_storage::wal::MAX_VALUE_LEN, 64 << 20);
    assert_eq!(gluon_storage::wal::MAX_BODY_LEN, 256 << 20);
    assert_eq!(gluon_storage::wal::MAX_OPS, 1 << 20);

    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let mut seq = 1;
    let over: Vec<(&str, Vec<u8>)> = vec![
        ("key of 1025 bytes", put_sized(1025, 1)),
        ("value of 64 MiB + 1", put_sized(1, (64 << 20) + 1)),
        ("2^20 + 1 ops", deletes((1 << 20) + 1)),
        ("body above 256 MiB", body_over_256_mib()),
    ];
    for (what, body) in over {
        let len = w.len();
        invalid_argument(w.append(seq, &body), what);
        assert_eq!(w.len(), len, "{what}: nothing written");
    }
    let at: Vec<(&str, Vec<u8>)> = vec![
        ("key of 1024 bytes", put_sized(1024, 1)),
        ("value of 64 MiB", put_sized(1, 64 << 20)),
        ("2^20 ops", deletes(1 << 20)),
    ];
    let mut want = Vec::new();
    for (what, body) in at {
        w.append(seq, &body)
            .unwrap_or_else(|e| panic!("{what}: at the limit: {e}"));
        let n = op_count(&body);
        want.push((seq, body));
        seq += n;
    }
    w.sync().unwrap();
    drop(w);
    let r = recover(&dynfs(&fs), store(), 0).unwrap();
    assert!(r.records == want, "the records at the limits round-trip");
}

/// Red test 2, at recovery: a record one past a limit, with valid
/// checksums, `head_check` and link, is a bad record. In the tail, the
/// tail ends before it; on the chain (before a successor's `prev_end`), it
/// is `Corruption`.
fn bad_at_recovery(what: &str, bad: Vec<u8>, chain_too: bool) {
    let a = batch(&[put(b"a", b"1")]);
    let c = batch(&[put(b"c", b"3")]);
    let h = HDR as u64;
    let end_a = (HDR + RHDR + a.len() + LINK) as u64;
    let n_bad = op_count(&bad);
    let end_bad = end_a + (RHDR + bad.len() + LINK) as u64;
    // Built in place, the large body copied once.
    let mut seg1 = seg_header(2, 1, 0, 0, 1);
    let mut link = header_checksum(&seg1);
    link = push_record_v2(&mut seg1, 1, 1, h, &a, link);
    link = push_record_v2(&mut seg1, 1, 2, end_a, &bad, link);
    drop(bad);
    push_record_v2(&mut seg1, 1, 2 + n_bad, end_bad, &c, link);
    let len1 = seg1.len() as u64;

    let tail = if chain_too {
        seg1.clone()
    } else {
        std::mem::take(&mut seg1)
    };
    let fs = build(&[(1, tail)]);
    let r = recover(&dynfs(&fs), store(), 0).unwrap_or_else(|e| panic!("{what}: tail: {e}"));
    assert_eq!(
        r.records,
        vec![(1, a.clone())],
        "{what}: the tail ends before it"
    );
    assert_eq!(r.tail, Some((1, end_a)), "{what}: tail end");
    drop(fs);

    if chain_too {
        let seg2 = segment_v2(2, 1, len1, 3 + n_bad, &[]);
        let fs = build(&[(1, seg1), (2, seg2)]);
        match recover(&dynfs(&fs), store(), 0) {
            Err(Error::Corruption(_)) => {}
            other => panic!(
                "{what}: on the chain: expected Corruption, got {:?}",
                other.map(|r| r.records.len())
            ),
        }
    }
}

#[test]
fn a_key_one_past_the_limit_is_a_bad_record() {
    bad_at_recovery("key of 1025 bytes", put_sized(1025, 1), true);
}

#[test]
fn a_value_one_past_the_limit_is_a_bad_record() {
    bad_at_recovery("value of 64 MiB + 1", put_sized(1, (64 << 20) + 1), true);
}

#[test]
fn ops_one_past_the_limit_are_a_bad_record() {
    bad_at_recovery("2^20 + 1 ops", deletes((1 << 20) + 1), true);
}

/// The body limit at recovery: the tail case only, to bound memory (the
/// record is above 256 MiB).
#[test]
fn a_body_past_the_limit_is_a_bad_record() {
    bad_at_recovery("body above 256 MiB", body_over_256_mib(), false);
}

// ---------------------------------------------------------------------------
// Red test 6: forgery.
// ---------------------------------------------------------------------------

const DIR: &str = "/db";

fn opts(paranoid: bool) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.paranoid_checks = paranoid;
    o
}

fn open(fs: &SimFs, paranoid: bool) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts(paranoid))
}

fn db_put(db: &Db, k: &[u8], v: &[u8], sync: bool) {
    let mut b = WriteBatch::new();
    b.put(k, v);
    db.write(&b, sync).unwrap();
}

/// The forged key: present only if the image were replayed.
const FORGED: &[u8] = b"forged";

/// Whose seeds a record image carries (review round 1 amendment).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageSeeds {
    /// The seeds of the segment it is written into: a forgery made by
    /// someone who knows the segment, or a record's own bytes.
    Own,
    /// The seeds of another segment (its number one more): an image
    /// copied from another segment, such as a backup of WAL bytes. It
    /// must never verify.
    Other,
    /// The unbound seeds of 3bc7f69 (see [`UNBOUND`]): it must never
    /// verify either; today's engine still accepts it.
    Unbound,
}

/// The seeds `which` names, for an image written into segment `n`.
fn image_seeds(which: ImageSeeds, n: u64) -> (u64, u64) {
    match which {
        ImageSeeds::Own => seeds_of(n),
        ImageSeeds::Other => seeds_of(n + 1),
        ImageSeeds::Unbound => UNBOUND,
    }
}

/// The newest WAL segment of the store at [`DIR`] on `fs`.
fn newest_log(fs: &SimFs) -> PathBuf {
    let wal = Path::new(DIR).join("wal");
    let mut logs: Vec<String> = names(fs, &wal)
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    logs.sort();
    wal.join(logs.last().expect("fixture: a segment"))
}

/// A value that embeds a valid v2 record image with `seeds`: seq 2 (the
/// seq D, the record that holds the value, has, so that a replay would
/// accept it), a put of [`FORGED`], the given `synced_end`, a link chained
/// to 0.
fn value_with_image(seeds: (u64, u64), synced_end: u64) -> (Vec<u8>, Vec<u8>) {
    let (image, _) = record_seeded(seeds, 2, synced_end, &batch(&[put(FORGED, b"x")]), 0);
    let mut v = vec![b'a'; 100];
    v.extend_from_slice(&image);
    v.extend_from_slice(&[b'b'; 1500]);
    (v, image)
}

/// A store with `k0` (seq 1, sync-acked), then D = `big` (seq 2) whose
/// value embeds a record image with `synced_end` and the seeds `which`
/// names, then `k2` (seq 3). `synced` says whether D and `k2` are
/// sync-acked (else handed to the OS only). Returns a process-crash image
/// (every byte kept), the segment, D's range and the image's offset.
fn store_with_image(
    synced_end: u64,
    synced: bool,
    which: ImageSeeds,
) -> (SimFs, PathBuf, (usize, usize), usize) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    db_put(&db, b"k0", b"v0", true);
    // The segment D goes into exists now: its number gives the seeds.
    let path = newest_log(&fs);
    let head = fs.read_all(&path).unwrap();
    let (v, image) = value_with_image(image_seeds(which, seg_number(&path)), synced_end);
    db_put(&db, b"big", &v, synced);
    db_put(&db, b"k2", b"v2", synced);
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(3));
    drop(db);
    let seg = newest_log(&img);
    let b = img.read_all(&seg).unwrap();
    assert_eq!(seg, path, "fixture: D is in that segment");
    assert_eq!(b[..HDR], head[..HDR], "fixture: D is in that segment");
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 3, "fixture: k0, D and k2 in the tail");
    let d = recs[1];
    let at = b
        .windows(image.len())
        .position(|w| w == &image[..])
        .expect("fixture: the image is in the segment");
    assert!(
        at > d.0 && at + image.len() < d.1,
        "fixture: the image is inside D"
    );
    (img, seg, d, at)
}

/// The `synced_end` values a forged image is tried with: 0, 64, around D's
/// offset, the image's own offset and one past it, the segment's end and
/// beyond, and `u64::MAX`. Needs D's and the image's offsets, which do not
/// depend on the value's bytes; found with a first store.
fn forged_synced_ends() -> Vec<u64> {
    let (fs, seg, d, at) = store_with_image(0, true, ImageSeeds::Own);
    let len = fs.read_all(&seg).unwrap().len() as u64;
    let (d, at) = (d.0 as u64, at as u64);
    vec![
        0,
        64,
        d - 1,
        d,
        d + 1,
        at - 1,
        at,
        at + 1,
        len,
        len + 4096,
        u64::from(u32::MAX),
    ]
}

/// What an open of `fs` served: `Ok(keys present)` or the error.
fn served(fs: &SimFs, paranoid: bool) -> Result<Vec<&'static str>, Error> {
    let db = open(fs, paranoid)?;
    let mut got = Vec::new();
    for k in ["k0", "big", "k2", "forged"] {
        if db.get(k.as_bytes()).unwrap().is_some() {
            got.push(k);
        }
    }
    Ok(got)
}

/// Red test 6: a synced D, damaged in its body outside the image, in its
/// header, or in its link, is never read as a tear, whatever the image's
/// `synced_end`: the paranoid open refuses with `Corruption`, and the
/// non-paranoid one recovers `k0` alone (never the image's key) and keeps
/// the segment in `lost/`. The image carries this segment's seeds: a
/// forgery by someone who knows the segment (review round 1, item 5).
#[test]
fn a_forged_image_never_turns_synced_damage_into_a_tear() {
    let mut failures = Vec::new();
    for se in forged_synced_ends() {
        let (base, seg, d, at) = store_with_image(se, true, ImageSeeds::Own);
        let b = base.read_all(&seg).unwrap();
        assert!(
            wal_synced_end(&b, wal_records(&b)[2].0) > d.0 as u64,
            "fixture: k2's synced_end covers D"
        );
        let damages: Vec<(&str, usize, u8)> = vec![
            ("D's body, after the image", d.1 - 100, 0x01),
            ("D's body, before the image", at - 50, 0x01),
            ("D's seq", d.0 + 8, 0x01),
            ("D's synced_end", d.0 + 0x10, 0x01),
            ("D's length", d.0 + 1, 0x01),
            ("D's head_check", d.0 + 0x14, 0x01),
            ("D's checksum", d.0 + 0x18, 0x01),
            ("D's link", d.1 - 4, 0x01),
        ];
        for (what, off, x) in damages {
            let ctx = format!("image synced_end {se}, rot in {what}");
            let fs = base.fork();
            let mut c = b.clone();
            c[off] ^= x;
            rewrite(&fs, &seg, &c);
            match served(&fs.fork(), true) {
                Err(Error::Corruption(_)) => {}
                other => failures.push(format!("{ctx}: paranoid: {other:?}")),
            }
            match served(&fs, false) {
                Ok(got) if got == ["k0"] => {
                    let kept = tree(&fs, &Path::new(DIR).join("lost"))
                        .values()
                        .any(|x| *x == c);
                    if !kept {
                        failures.push(format!("{ctx}: not paranoid: the segment is not in lost/"));
                    }
                }
                other => failures.push(format!("{ctx}: not paranoid: {other:?}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// Red test 6: D and `k2` are unsynced, and a crash tears D. A tear in D's
/// own header (zeroed whole, or bytes 4..8 only) may refuse; then a
/// non-paranoid open recovers `k0` alone. A tear in D's body (a sector
/// after the image dropped, or D cut short), with D's header intact, never
/// refuses. No open ever serves the image's key. The image carries this
/// segment's seeds (review round 1, item 5).
#[test]
fn a_forged_image_in_a_torn_record() {
    let mut failures = Vec::new();
    for se in forged_synced_ends() {
        let (base, seg, d, at) = store_with_image(se, false, ImageSeeds::Own);
        let b = base.read_all(&seg).unwrap();
        let sector = (at + 200).div_ceil(512) * 512;
        assert!(
            sector + 512 <= d.1,
            "fixture: a whole sector of D after the image"
        );
        let mut torn: Vec<(&str, Vec<u8>, bool)> = Vec::new();
        let mut c = b.clone();
        c[d.0..d.0 + RHDR].fill(0);
        torn.push(("D's header zeroed", c, true));
        let mut c = b.clone();
        c[d.0 + 4..d.0 + 8].fill(0);
        torn.push(("D's header bytes 4..8 zeroed", c, true));
        let mut c = b.clone();
        c[sector..sector + 512].fill(0);
        torn.push(("a sector of D after the image zeroed", c, false));
        torn.push(("D cut after the image", b[..at + 200].to_vec(), false));
        for (what, c, may_refuse) in torn {
            let ctx = format!("image synced_end {se}, {what}");
            let fs = base.fork();
            rewrite(&fs, &seg, &c);
            match served(&fs.fork(), true) {
                Ok(got) if got == ["k0"] => {}
                Err(Error::Corruption(_)) if may_refuse => match served(&fs, false) {
                    Ok(got) if got == ["k0"] => {}
                    other => failures.push(format!("{ctx}: refused, then not paranoid: {other:?}")),
                },
                other => failures.push(format!("{ctx}: paranoid: {other:?}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// Review round 1, item 5 (the amendment's remaining limits): "Images
/// copied from other segments, such as backups of WAL bytes, never
/// verify." D and `k2` are unsynced and a crash tears D, as in
/// [`a_forged_image_in_a_torn_record`], but the image in D's value carries
/// another segment's seeds ([`ImageSeeds::Other`]: another segment
/// number) or the unbound seeds of 3bc7f69
/// ([`ImageSeeds::Unbound`]). Such an image is no record of this segment,
/// so even a tear in D's own header, which hides D's extent, never
/// refuses: every paranoid open serves `k0` alone.
#[test]
fn an_image_copied_from_another_segment_never_verifies() {
    let mut failures = Vec::new();
    for which in [ImageSeeds::Other, ImageSeeds::Unbound] {
        for se in forged_synced_ends() {
            let (base, seg, d, at) = store_with_image(se, false, which);
            let b = base.read_all(&seg).unwrap();
            let sector = (at + 200).div_ceil(512) * 512;
            let mut torn: Vec<(&str, Vec<u8>)> = Vec::new();
            let mut c = b.clone();
            c[d.0..d.0 + RHDR].fill(0);
            torn.push(("D's header zeroed", c));
            let mut c = b.clone();
            c[d.0 + 4..d.0 + 8].fill(0);
            torn.push(("D's header bytes 4..8 zeroed", c));
            let mut c = b.clone();
            c[sector..sector + 512].fill(0);
            torn.push(("a sector of D after the image zeroed", c));
            torn.push(("D cut after the image", b[..at + 200].to_vec()));
            for (what, c) in torn {
                let ctx = format!("{which:?} image, synced_end {se}, {what}");
                let fs = base.fork();
                rewrite(&fs, &seg, &c);
                match served(&fs, true) {
                    Ok(got) if got == ["k0"] => {}
                    other => failures.push(format!("{ctx}: paranoid: {other:?}")),
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

// ---------------------------------------------------------------------------
// Review round 1 (slice file, "Review round 1 amendment" and recovery rule
// 3): records bound to their segment by seed, and the framed walk from D's
// end.
// ---------------------------------------------------------------------------

/// The seq the image of M2 carries: far above any seq of the store.
const M2_IMAGE_SEQ: Seq = 1000;

/// The fixture of M2: a crash image, the segment, its three records'
/// ranges and the image's range.
type R3Store = (SimFs, PathBuf, Vec<(usize, usize)>, (usize, usize));

/// A store with `k0` (sync-acked: R1), then `big` (R2, 300 bytes) and
/// `k2` (R3) handed to the OS only; R3's value embeds a record image with
/// the seeds `which` names, seq [`M2_IMAGE_SEQ`], a put of [`FORGED`], and
/// a `synced_end` equal to the image's own offset in the segment. Returns
/// a process-crash image (every byte kept), the segment, the three
/// records' ranges and the image's range.
fn store_with_image_in_r3(which: ImageSeeds) -> R3Store {
    let n = record_seeded(UNBOUND, M2_IMAGE_SEQ, 0, &batch(&[put(FORGED, b"x")]), 0)
        .0
        .len();
    let value = |image: &[u8]| {
        let mut v = vec![b'p'; 100];
        v.extend_from_slice(image);
        v.extend_from_slice(&[b'q'; 200]);
        v
    };
    let history = |image: &[u8]| {
        let fs = SimFs::new();
        let db = open(&fs, true).unwrap();
        db_put(&db, b"k0", b"v0", true);
        let path = newest_log(&fs);
        let head = (fs.read_all(&path).unwrap()[..HDR].to_vec(), path);
        db_put(&db, b"big", &[b'd'; 300], false);
        db_put(&db, b"k2", &value(image), false);
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(5));
        drop(db);
        (img, head)
    };
    // A first history with a placeholder of the image's length finds the
    // image's offset and the segment (its header and path); the second, the same
    // history with the image, puts it there.
    let placeholder = vec![0xEE; n];
    let (img, head) = history(&placeholder);
    let b = img.read_all(&newest_log(&img)).unwrap();
    let at = b
        .windows(n)
        .position(|w| w == &placeholder[..])
        .expect("fixture: the placeholder is in the segment");
    let (image, _) = record_seeded(
        image_seeds(which, seg_number(&head.1)),
        M2_IMAGE_SEQ,
        at as u64,
        &batch(&[put(FORGED, b"x")]),
        0,
    );
    assert_eq!(image.len(), n);
    let (img, head2) = history(&image);
    assert_eq!(head, head2, "fixture: the same segment header");
    let seg = newest_log(&img);
    let b = img.read_all(&seg).unwrap();
    assert_eq!(&b[at..at + n], &image[..], "fixture: the image at {at}");
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 3, "fixture: R1, R2 and R3 in the tail");
    assert!(
        recs[2].0 < at && at + n < recs[2].1,
        "fixture: the image is inside R3"
    );
    assert!(
        wal_synced_end(&b, recs[1].0) <= recs[1].0 as u64
            && wal_synced_end(&b, recs[2].0) <= recs[1].0 as u64,
        "fixture: R2 and R3 were appended unsynced (their synced_end is R1's end)"
    );
    (img, seg, recs, (at, at + n))
}

/// `Chain::tail_damaged` of the store at `dir` on `fs`.
fn tail_damaged_at(fs: &SimFs, dir: &Path) -> bool {
    let chain = find_chain(&dynfs(fs), dir, 0).unwrap_or_else(|e| panic!("find_chain: {e}"));
    chain
        .tail_damaged(|_| {})
        .unwrap_or_else(|e| panic!("tail_damaged: {e}"))
}

/// Review round 1, M2 (recovery rule 3): R1 is synced; R2 (D) and R3 are
/// unsynced, and a crash tears D's body (its header intact). R3's value
/// holds a record image with `synced_end` at its own offset (past D) and
/// seq 1000. From D's end the scan walks framed records: R3's `head_check`
/// and checksum verify, so R3 is jumped over whole and the image inside
/// its value is never a candidate. Nothing proves D synced: a tear, so
/// `tail_damaged` is false and the paranoid open recovers `k0` alone.
///
/// The image carries this segment's seeds (the M2 case: a forgery by
/// someone who knows the segment), and, so that this fails before the
/// amendment is implemented, the unbound seeds of 3bc7f69 (which the
/// current byte scan into R3's value accepts).
#[test]
fn m2_an_image_in_a_later_records_value_is_jumped_over() {
    let mut failures = Vec::new();
    for which in [ImageSeeds::Own, ImageSeeds::Unbound] {
        let (base, seg, recs, _) = store_with_image_in_r3(which);
        let mut b = base.read_all(&seg).unwrap();
        let d = recs[1];
        // D's body torn: 100 bytes of its value zeroed, its header intact.
        b[d.0 + RHDR + 50..d.0 + RHDR + 150].fill(0);
        let fs = base.fork();
        rewrite(&fs, &seg, &b);
        if tail_damaged_at(&fs, Path::new(DIR)) {
            failures.push(format!(
                "{which:?} image in R3's value: tail_damaged is true, a torn D read as damage"
            ));
        }
        match served(&fs, true) {
            Ok(got) if got == ["k0"] => {}
            other => failures.push(format!(
                "{which:?} image in R3's value: paranoid: {other:?}"
            )),
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// Review round 1, M2 control (the remaining limit "a value that embeds a
/// forged record image, carrying this segment's seed, can make a tear read
/// as damage when the image lies in a torn record or past one"): R3 itself
/// is torn in its header, so its extent is unknown and the image in its
/// value may count. A refusal is the documented limit; then a
/// non-paranoid open recovers the prefix, `k0` and `big`, and never the
/// image's key. Without a refusal, the paranoid open recovers the same.
#[test]
fn m2_control_an_image_in_a_torn_record_may_refuse_then_the_prefix_recovers() {
    let mut failures = Vec::new();
    for which in [ImageSeeds::Own, ImageSeeds::Unbound] {
        let (base, seg, recs, _) = store_with_image_in_r3(which);
        let b = base.read_all(&seg).unwrap();
        let r3 = recs[2];
        let mut tears: Vec<(&str, Vec<u8>)> = Vec::new();
        let mut c = b.clone();
        c[r3.0..r3.0 + RHDR].fill(0);
        tears.push(("R3's header zeroed", c));
        let mut c = b.clone();
        c[r3.0 + 0x14..r3.0 + 0x18].fill(0);
        tears.push(("R3's head_check zeroed", c));
        for (what, c) in tears {
            let ctx = format!("{which:?} image, {what}");
            let fs = base.fork();
            rewrite(&fs, &seg, &c);
            match served(&fs.fork(), true) {
                Ok(got) if got == ["k0", "big"] => {}
                Err(Error::Corruption(_)) => match served(&fs, false) {
                    Ok(got) if got == ["k0", "big"] => {}
                    other => failures.push(format!("{ctx}: refused, then not paranoid: {other:?}")),
                },
                other => failures.push(format!("{ctx}: paranoid: {other:?}")),
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// Segment 1 written by the engine: R1 (seq 1) synced, then D (seq 2,
/// three ops) appended unsynced (its `synced_end` is R1's end, D's
/// offset). Returns the segment's bytes and D's range.
fn r1_then_unsynced_d() -> (Vec<u8>, (usize, usize)) {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    w.append(1, &batch(&[put(b"r1", &[1; 40])])).unwrap();
    w.sync().unwrap();
    let d = w.len() as usize;
    w.append(
        2,
        &batch(&[put(b"d", &[2; 200]), del(b"x"), put(b"y", b"z")]),
    )
    .unwrap();
    let end = w.len() as usize;
    drop(w);
    let b = fs.read_all(&segment_path(store(), 1)).unwrap();
    assert_eq!(b.len(), end, "fixture: every byte handed to the OS");
    (b, (d, end))
}

/// Review round 1, item 3 (rule 2, "its seq is greater than the last good
/// seq"; `candidate_at`'s `seq < min_seq.max(1)`): R1 (seq 1) is synced,
/// D (seq 2) is torn, and after D lies a record V whose `head_check` and
/// checksum verify, whose `synced_end` is its own offset (past D), but
/// whose seq is not greater than the last good seq (1, or 0). V is no
/// proof: D is a tear. D is torn in its body (its header intact: the scan
/// starts at D's end) or in its header (zeroed: the scan starts after D's
/// first byte).
///
/// V carries this segment's seeds, and the unbound seeds of 3bc7f69, which
/// the current engine verifies: so a mutant that drops the seq check fails
/// here today, and, once the amendment is implemented, through the bound
/// V. The control, last: the same V with seq 2 (the seq D should have
/// had) and this segment's seeds is a proof (it fails until the seeding
/// is implemented).
#[test]
fn a_record_whose_seq_is_not_above_the_last_good_one_is_no_proof() {
    let (base, d) = r1_then_unsynced_d();
    let body_v = batch(&[put(b"v", &[7; 64])]);
    let with_v = |which: ImageSeeds, seq: Seq, header_torn: bool| -> Vec<u8> {
        let mut b = base.clone();
        if header_torn {
            b[d.0..d.0 + RHDR].fill(0);
        } else {
            b[d.0 + RHDR + 20..d.0 + RHDR + 120].fill(0);
        }
        let at = b.len() as u64;
        let (v, _) = record_seeded(image_seeds(which, 1), seq, at, &body_v, 0);
        b.extend_from_slice(&v);
        b
    };
    let mut failures = Vec::new();
    for which in [ImageSeeds::Own, ImageSeeds::Unbound] {
        for seq in [1, 0] {
            for header_torn in [false, true] {
                let fs = build(&[(1, with_v(which, seq, header_torn))]);
                if tail_damaged_at(&fs, store()) {
                    failures.push(format!(
                        "{which:?} V with seq {seq}, D's header torn {header_torn}: \
                         read as proof of damage"
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
    // The control: seq 2 is the seq D should have had.
    for header_torn in [false, true] {
        let fs = build(&[(1, with_v(ImageSeeds::Own, 2, header_torn))]);
        assert!(
            tail_damaged_at(&fs, store()),
            "control: V with seq 2 and this segment's seeds, D's header torn {header_torn}, \
             proves D synced"
        );
    }
}

/// Review round 1, item 4 (the amendment): a valid record copied byte for
/// byte from segment N (number 7) into segment M (number 8), as the next
/// record after M's last one, does not verify in M. Both segments are
/// written by the engine with the same first two records, so the copy
/// lands at the offset it had in N, with the seq M expects next and a
/// `synced_end` (its own offset) that M accepts. Only the seeds (numbers
/// 7 and 8) tell them apart: the copy keeps N's link, or (so that the link
/// does not decide) gets M's.
///
/// - As M's next record: recovery stops before it (M's two records).
/// - As a proof: in a segment 8 whose second record D is unsynced and
///   torn, the copy (with a `synced_end` past D and a seq above the last
///   good one) does not prove D synced.
#[test]
fn a_record_copied_from_another_segment_does_not_verify() {
    let a = batch(&[put(b"a", &[0xA; 50])]);
    let b = batch(&[put(b"b", &[0xB; 70])]);
    let c = batch(&[put(b"c", &[0xC; 90])]);
    // N: a, b, a sync, c (synced_end = b's end), a sync.
    let fs_n = new_fs();
    let mut w = create(&fs_n, 7, 0, 0, 1);
    w.append(1, &a).unwrap();
    w.append(2, &b).unwrap();
    w.sync().unwrap();
    let c_at = w.len() as usize;
    w.append(3, &c).unwrap();
    w.sync().unwrap();
    drop(w);
    let n = fs_n.read_all(&segment_path(store(), 7)).unwrap();
    let copy = n[c_at..].to_vec();
    assert_eq!(
        wal_synced_end(&n, c_at),
        c_at as u64,
        "fixture: the copy's synced_end is its own offset"
    );

    // M: a and b, synced.
    let fs_m = new_fs();
    let mut w = create(&fs_m, 8, 0, 0, 1);
    w.append(1, &a).unwrap();
    w.append(2, &b).unwrap();
    w.sync().unwrap();
    assert_eq!(
        w.len() as usize,
        c_at,
        "fixture: the copy lands at its offset"
    );
    drop(w);
    let m = fs_m.read_all(&segment_path(store(), 8)).unwrap();
    let mut failures = Vec::new();
    for relink in [false, true] {
        let mut seg = m.clone();
        seg.extend_from_slice(&copy);
        if relink {
            // The link M would chain: XXH3-64 of the copy's checksum,
            // seeded with M's last link.
            let prev = u64::from_le_bytes(m[m.len() - LINK..].try_into().unwrap());
            let l = xxh3(&copy[0x18..0x20], prev);
            let e = seg.len();
            seg[e - LINK..].copy_from_slice(&l.to_le_bytes());
        }
        let fs = build(&[(8, seg)]);
        let ctx = format!("as M's next record, relinked {relink}");
        match recover(&dynfs(&fs), store(), 0) {
            Ok(r) if r.records == vec![(1, a.clone()), (2, b.clone())] => {
                if r.tail != Some((8, m.len() as u64)) {
                    failures.push(format!("{ctx}: tail {:?}", r.tail));
                }
            }
            Ok(r) => failures.push(format!(
                "{ctx}: recovered seqs {:?}",
                r.records.iter().map(|x| x.0).collect::<Vec<_>>()
            )),
            Err(e) => failures.push(format!("{ctx}: {e}")),
        }
    }

    // Segment 8 again: a synced, then b (D) unsynced and torn, then the copy.
    let fs_d = new_fs();
    let mut w = create(&fs_d, 8, 0, 0, 1);
    w.append(1, &a).unwrap();
    w.sync().unwrap();
    let d = w.len() as usize;
    w.append(2, &b).unwrap();
    drop(w);
    let mut seg = fs_d.read_all(&segment_path(store(), 8)).unwrap();
    assert_eq!(seg.len(), c_at, "fixture: the copy lands at its offset");
    seg[d + RHDR + 20..d + RHDR + 40].fill(0);
    seg.extend_from_slice(&copy);
    let fs = build(&[(8, seg)]);
    if tail_damaged_at(&fs, store()) {
        failures.push("as a proof after a torn D: read as damage".to_string());
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// The variants of a header whose stored checksum H (bytes 0x38..0x40)
/// is damaged: each of its 8 bytes flipped (XOR 0xFF) alone, and all 8.
fn h_flips(seg: &[u8]) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for at in 0x38..0x40 {
        let mut c = seg.to_vec();
        c[at] ^= 0xFF;
        out.push((format!("header byte {at:#x} flipped"), c));
    }
    let mut c = seg.to_vec();
    for x in &mut c[0x38..0x40] {
        *x ^= 0xFF;
    }
    out.push(("header bytes 0x38..0x40 flipped".to_string(), c));
    out
}

/// Review round 1, the ruling on the seed (main 2357551): records are
/// seeded with the segment number from the file name, not with the
/// header's stored checksum H, so that a damaged header leaves its records
/// provable. The newest segment holds the sync-acked `k1` and `k2`; any
/// byte of its H flipped (and all 8 of them) makes its header bad, and its
/// records still prove it synced: the paranoid open fails with
/// `Corruption` and changes no file, never a silent loss of `k1` and `k2`;
/// the non-paranoid open serves `k0`, keeps the segment in `lost/` byte
/// for byte and reports it (ruling 7, as `r7_damaged_header_*` expect).
#[test]
fn a_damaged_header_checksum_leaves_the_segments_records_provable() {
    let base = SimFs::new();
    let db = open(&base, true).unwrap();
    db_put(&db, b"k0", b"v0", true);
    db.close().unwrap();
    let db = open(&base, true).unwrap();
    db_put(&db, b"k1", b"v1", true);
    db_put(&db, b"k2", b"v2", true);
    drop(db);
    let base = base.crash(CrashKind::PowerLoss, &mut SimRng::new(5));
    let seg = newest_log(&base);
    let bytes = base.read_all(&seg).unwrap();
    assert_eq!(
        wal_records(&bytes).len(),
        2,
        "fixture: k1 and k2 in {seg:?}"
    );
    let mut failures = Vec::new();
    for (what, c) in h_flips(&bytes) {
        let fs = base.fork();
        rewrite(&fs, &seg, &c);
        let before = tree(&fs, Path::new(DIR));
        let paranoid = fs.fork();
        match open(&paranoid, true) {
            Err(Error::Corruption(_)) => {
                if let Some(d) = audit_util::tree_diff(&before, &tree(&paranoid, Path::new(DIR))) {
                    failures.push(format!("{what}: a refused open changed {d}"));
                }
            }
            Ok(db) => failures.push(format!(
                "{what}: paranoid open succeeded: k1 = {:?}",
                db.get(b"k1").map(|v| v.is_some())
            )),
            Err(e) => failures.push(format!("{what}: paranoid: {e}")),
        }
        match open(&fs, false) {
            Ok(db) => {
                if db.get(b"k0").unwrap().as_deref() != Some(&b"v0"[..]) {
                    failures.push(format!("{what}: not paranoid: k0 is not served"));
                }
                let kept: Vec<String> = tree(&fs, &Path::new(DIR).join("lost"))
                    .into_iter()
                    .filter(|(_, b)| *b == c)
                    .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
                    .collect();
                if kept.len() != 1 || db.recovery_report().damaged_wal != kept {
                    failures.push(format!(
                        "{what}: not paranoid: kept in lost/ {kept:?}, reported {:?}",
                        db.recovery_report().damaged_wal
                    ));
                }
            }
            Err(e) => failures.push(format!("{what}: not paranoid: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

/// The same at the WAL API, over a segment built by the reference encoder:
/// segment 2 (the newest, `prev` 1) holds three records, each appended
/// after a sync of everything before it (so each one's `synced_end` is its
/// own offset), seeded with N = 2. With any byte of its H flipped, its
/// header is bad: `holds_record` finds a record that proves it synced, and
/// `find_chain` reports it as damaged, not as plain garbage.
#[test]
fn a_damaged_header_checksum_leaves_the_records_provable_at_the_wal_api() {
    let s1 = segment_v2(1, 0, 0, 1, &[(1, HDR as u64, batch(&[put(b"k0", b"v0")]))]);
    let mut recs = Vec::new();
    let mut at = HDR as u64;
    for i in 0..3u64 {
        let body = batch(&[put(format!("k{}", i + 1).as_bytes(), &[b'v'; 100])]);
        let len = (RHDR + body.len() + LINK) as u64;
        recs.push((2 + i, at, body));
        at += len;
    }
    let s2 = segment_v2(2, 1, s1.len() as u64, 2, &recs);
    let mut failures = Vec::new();
    for (what, c) in h_flips(&s2) {
        let fs = build(&[(1, s1.clone()), (2, c)]);
        match gluon_storage::wal::holds_record(&dynfs(&fs), store(), 2, &mut |_| {}) {
            Ok(true) => {}
            other => failures.push(format!("{what}: holds_record: {other:?}")),
        }
        match find_chain(&dynfs(&fs), store(), 0) {
            Ok(chain) if chain.damaged == [2] => {}
            Ok(chain) => failures.push(format!("{what}: find_chain: {chain:?}")),
            Err(e) => failures.push(format!("{what}: find_chain: {e}")),
        }
    }
    assert!(
        failures.is_empty(),
        "{} failures: {failures:#?}",
        failures.len()
    );
}

// ---------------------------------------------------------------------------
// Slice 031 review, finding L4: a misdirected write.
// ---------------------------------------------------------------------------

/// Review finding L4, through `Db::open`: the newest segment N's sector 0
/// is overwritten by segment M's sector 0 (a misdirected write). M's first
/// record claims more bytes than precede N's last record, so, read in N,
/// its extent covers the start of every one of N's records; its checksum
/// fails there. N's header now names M, so it is bad; N's records past
/// sector 0, each sync-acked, carry a `synced_end` that proves synced
/// bytes: N is damaged, not garbage (ruling 7). The paranoid open refuses
/// with `Corruption` and changes nothing; the non-paranoid one recovers
/// what M holds and keeps N in `lost/`, reported. (The cost bound for the
/// same shape is pinned in `src/wal.rs`,
/// `a_misdirected_sector_0_does_not_hide_the_segments_records`.)
///
/// The store: `wal_segment_bytes` 32 KiB, so M's one 33,000-byte record
/// rolls the WAL; N then takes 30 records of 1,000 bytes (below the
/// threshold) and one of 8,000 (past M's claimed end), all sync-acked,
/// with no flush, so M stays the floor.
#[test]
fn a_misdirected_sector_0_on_the_newest_segment_is_damage() {
    let mut o = opts(true);
    o.wal_segment_bytes = 32 << 10;
    o.background = gluon_storage::db::Background::Manual;
    let logs = |fs: &SimFs| -> Vec<PathBuf> {
        let wal = Path::new(DIR).join("wal");
        let mut l: Vec<String> = names(fs, &wal)
            .into_iter()
            .filter(|n| n.ends_with(".log"))
            .collect();
        l.sort();
        l.into_iter().map(|n| wal.join(n)).collect()
    };
    let fs = SimFs::new();
    let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), o.clone()).unwrap();
    db_put(&db, b"m", &[b'M'; 33_000], true);
    let m_path = logs(&fs).pop().expect("fixture: segment M");
    let m_bytes = fs.read_all(&m_path).unwrap();
    for i in 0..31 {
        let v = vec![b'n'; if i < 30 { 1000 } else { 8000 }];
        db_put(&db, format!("n{i:02}").as_bytes(), &v, true);
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(4));
    let all = logs(&img);
    let n_path = all.last().unwrap().clone();
    assert_ne!(n_path, m_path, "fixture: N is newer than M");
    assert!(all.contains(&m_path), "fixture: M is still there");
    let n_bytes = img.read_all(&n_path).unwrap();
    let recs = wal_records(&n_bytes);
    assert_eq!(recs.len(), 31, "fixture: 31 records in N");
    let m_body = u32::from_le_bytes(m_bytes[HDR..HDR + 4].try_into().unwrap()) as usize;
    let claim_end = HDR + RHDR + m_body + LINK;
    assert!(
        recs.iter().all(|&(s, _)| s < claim_end) && claim_end <= n_bytes.len(),
        "fixture: M's first record, read in N, covers the start of every record of N \
         (claim end {claim_end}, N {} B, records {recs:?})",
        n_bytes.len()
    );
    assert!(
        wal_synced_end(&n_bytes, recs[30].0) > 512,
        "fixture: N's last record proves synced bytes past sector 0"
    );
    let mut damaged = n_bytes.clone();
    damaged[..512].copy_from_slice(&m_bytes[..512]);
    rewrite(&img, &n_path, &damaged);

    let before = tree(&img, Path::new(DIR));
    let r = Db::open(Arc::new(img.clone()), Path::new(DIR), o.clone());
    let what = match &r {
        Ok(db) => format!(
            "open succeeded; n00 = {:?}",
            db.get(b"n00").map(|v| v.is_some())
        ),
        Err(e) => format!("open failed: {e}"),
    };
    assert!(matches!(r, Err(Error::Corruption(_))), "paranoid: {what}");
    drop(r);
    if let Some(d) = audit_util::tree_diff(&before, &tree(&img, Path::new(DIR))) {
        panic!("a refused open changed files: {d}");
    }

    let mut lax = o;
    lax.paranoid_checks = false;
    let db = Db::open(Arc::new(img.clone()), Path::new(DIR), lax)
        .unwrap_or_else(|e| panic!("non-paranoid open: {e}"));
    assert_eq!(
        db.get(b"m").unwrap().map(|v| v.len()),
        Some(33_000),
        "M's record"
    );
    let kept: Vec<String> = tree(&img, &Path::new(DIR).join("lost"))
        .into_iter()
        .filter(|(_, b)| *b == damaged)
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(kept.len(), 1, "N is kept in lost/ byte for byte");
    assert_eq!(db.recovery_report().damaged_wal, kept, "and reported");
}

// ---------------------------------------------------------------------------
// Slice 049a: batch op 3 in the WAL (design 05 §2.1). No `RECORD_VERSION`
// bump: a record holding op 3 is framed as any record; `validate_body`
// accepts it at append and at recovery.
// ---------------------------------------------------------------------------

fn range(s: &[u8], e: Option<&[u8]>) -> Op {
    Op::Range(s.to_vec(), e.map(<[u8]>::to_vec))
}

/// Segment 7 (prev 6, `prev_end` 0x1234, `first_seq` 200) with one record
/// at seq 200 whose batch is `put(p, v)`, `delete_range(a, Some(c))` and
/// `delete_range(x, None)`; `synced_end` 64. Pinned at the red commit from
/// the reference encoder above (slice 049a §4.6).
const GOLDEN_RANGE_RECORDS: &str = "\
    474c554f4e57414c020000000000000007000000000000000600000000000000\
    3412000000000000c8000000000000000000000000000000d29df7eed41c7f22\
    1500000002010000c8000000000000004000000016ec42afa66c56e9ea73874c\
    0300000001000101707603000101616303000100780b5f4f41df524d92";

/// The batch of [`GOLDEN_RANGE_RECORDS`].
fn golden_range_batch() -> Vec<u8> {
    batch(&[put(b"p", b"v"), range(b"a", Some(b"c")), range(b"x", None)])
}

/// Slice 049a §4.6: one record holding op 3, byte for byte, through
/// `WalWriter`, and each field at its offset; the record's body is the
/// reference batch, its three ops one sequence each.
#[test]
fn golden_v2_range_records() {
    let body = golden_range_batch();
    assert_eq!(
        body,
        [
            &3u32.to_le_bytes()[..],
            &[1, 0, 1, 1, b'p', b'v'],
            &[3, 0, 1, 1, b'a', b'c'],
            &[3, 0, 1, 0, b'x'],
        ]
        .concat(),
        "the reference encoding of op 3 (design 05 §2.1)"
    );
    let expected = segment_v2(7, 6, 0x1234, 200, &[(200, HDR as u64, body.clone())]);
    // The reference encoder against the pinned vector first (no engine).
    assert!(
        expected == unhex(GOLDEN_RANGE_RECORDS),
        "range records: the reference encoder drifted from the golden vector: {}",
        hex(&expected)
    );
    let fs = new_fs();
    let mut w = create(&fs, 7, 6, 0x1234, 200);
    w.append(200, &body)
        .unwrap_or_else(|e| panic!("append a record holding op 3: {e}"));
    w.sync().unwrap();
    let file = fs.read_all(&segment_path(store(), 7)).unwrap();
    check_golden("range records", GOLDEN_RANGE_RECORDS, &expected, &file);
    assert_eq!(
        fields(&file, HDR),
        Fields {
            body_len: body.len() as u32,
            version: 2,
            kind: 1,
            flags: 0,
            seq: 200,
            synced_end: HDR as u64,
        }
    );
    let (end, _) = check_record_at("range record", &file, 7, HDR, header_checksum(&file));
    assert_eq!(end, file.len());
    // From floor 7: the segment is the chain's first.
    let r = recover(&dynfs(&fs), store(), 7).unwrap();
    assert_eq!(r.records, vec![(200, body)], "recovered intact");
    assert_eq!(r.max_seq, 202, "op 3 takes one sequence per op");
}

/// Slice 049a §4.1: `wal::recover` returns records holding op 3 intact:
/// bounded, unbounded, `delete_range("", None)`, 1,024-byte bounds, beside
/// puts and deletes, across a rollover.
#[test]
fn records_holding_op3_recover_intact() {
    let k1024 = vec![0xFF; 1024];
    let mut lo = vec![0xFF; 1023];
    lo.push(0x00);
    let bodies = [
        batch(&[range(b"", None)]),
        batch(&[put(b"k", b"v"), range(b"a", Some(b"b")), del(b"k")]),
        batch(&[range(&lo, Some(&k1024))]),
        batch(&[range(&k1024, None), range(b"", Some(b"\x00"))]),
        batch(&[del(&k1024), range(b"m", Some(b"n")), put(b"", b"")]),
    ];
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let mut seq = 1;
    let mut want = Vec::new();
    for (i, b) in bodies.iter().enumerate() {
        if i == 3 {
            w.rollover(2, seq).unwrap();
        }
        w.append(seq, b)
            .unwrap_or_else(|e| panic!("append body {i} holding op 3: {e}"));
        want.push((seq, b.clone()));
        seq += op_count(b);
    }
    w.sync().unwrap();
    let r = recover(&dynfs(&fs), store(), 0).unwrap();
    assert_eq!(
        r.records, want,
        "every record holding op 3, intact and in order"
    );
    assert_eq!(r.max_seq, seq - 1);
}

/// Slice 049a §4.1 and §4.5 ("Batch"): `WalWriter::append` refuses a body
/// that breaks op 3's limits or is malformed (`InvalidArgument`, nothing
/// written), and recovery treats such a record, with valid checksums, as a
/// bad record by today's rules (the tail ends before it; on the chain it is
/// `Corruption`). The control appends.
#[test]
fn malformed_or_oversized_op3_is_refused_and_a_bad_record() {
    let one = |op: &[u8]| {
        let mut b = 1u32.to_le_bytes().to_vec();
        b.extend_from_slice(op);
        b
    };
    let k1025 = vec![0x61; 1025];
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("start = end", batch(&[range(b"k", Some(b"k"))])),
        ("start > end", batch(&[range(b"z", Some(b"a"))])),
        ("1,025-byte start", batch(&[range(&k1025, None)])),
        ("1,025-byte end", batch(&[range(b"a", Some(&k1025))])),
        ("op 4", one(&[4, 0, 1, 1, b'a', b'b'])),
        (
            "non-canonical start_len",
            one(&[3, 0, 0x81, 0x00, 1, b'a', b'b']),
        ),
        (
            "non-canonical end_len",
            one(&[3, 0, 1, 0x81, 0x00, b'a', b'b']),
        ),
        (
            "non-canonical keyspace",
            one(&[3, 0x80, 0x00, 1, 1, b'a', b'b']),
        ),
        ("keyspace 1", one(&[3, 1, 1, 1, b'a', b'b'])),
        ("cut inside op 3", one(&[3, 0, 2, 1, b'a'])),
    ];
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    for (what, body) in &cases {
        let before = w.len();
        let m = invalid_argument(w.append(1, body), what);
        assert!(!m.is_empty(), "{what}");
        assert_eq!(w.len(), before, "{what}: nothing written");
    }
    w.append(1, &batch(&[range(b"a", Some(b"b"))]))
        .unwrap_or_else(|e| panic!("control: a well-formed op 3: {e}"));
    // Slice FMT-A: an unknown op or (ruling 5) a keyspace other than 0 in an
    // authentic record is another build's, not a bad record
    // (`wal_decisions.rs`, "unknown op" and "keyspace 1").
    let newer = ["op 4", "keyspace 1"];
    for (what, body) in cases.into_iter().filter(|(what, _)| !newer.contains(what)) {
        bad_at_recovery(what, body, true);
    }
}

/// Slice 049a §4.1: a torn record holding op 3 (the tail cut at every
/// offset of it) recovers the records before it, and a flipped byte in it
/// ends the tail before it, by today's rules.
#[test]
fn torn_or_damaged_op3_record_follows_todays_rules() {
    let a = batch(&[put(b"a", b"1")]);
    let r3 = batch(&[put(b"p", b"v"), range(b"a", Some(b"c")), range(b"x", None)]);
    let end_a = (HDR + RHDR + a.len() + LINK) as u64;
    let seg = segment_v2(
        1,
        0,
        0,
        1,
        &[(1, HDR as u64, a.clone()), (2, HDR as u64, r3.clone())],
    );
    let fs = build(&[(1, seg.clone())]);
    let r = recover(&dynfs(&fs), store(), 0).unwrap();
    assert_eq!(
        r.records,
        vec![(1, a.clone()), (2, r3.clone())],
        "control: intact"
    );
    for cut in end_a as usize..seg.len() {
        let fs = build(&[(1, seg[..cut].to_vec())]);
        let r = recover(&dynfs(&fs), store(), 0).unwrap_or_else(|e| panic!("cut {cut}: {e}"));
        assert_eq!(r.records, vec![(1, a.clone())], "cut at {cut}");
        assert_eq!(r.tail, Some((1, end_a)), "cut at {cut}");
    }
    for i in end_a as usize..seg.len() {
        let mut b = seg.clone();
        b[i] ^= 0x10;
        let fs = build(&[(1, b)]);
        let r = recover(&dynfs(&fs), store(), 0).unwrap_or_else(|e| panic!("flip {i}: {e}"));
        assert_eq!(r.records, vec![(1, a.clone())], "byte {i} flipped");
    }
}
