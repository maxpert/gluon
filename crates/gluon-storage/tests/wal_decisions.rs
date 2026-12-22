//! Slice 001 (WAL): tests for the maintainer decisions that
//! `tests/wal_crash.rs` leaves untested (decisions 2 to 5, and 7 to 12 from
//! review round 1, in `the design notes`), plus the
//! implementer's own decisions about the writer's arguments, poisoning and
//! file names.
//!
//! Segments are built with a small encoder written from P1 here, so that a
//! header or record can carry fields a correct writer never produces (non-zero
//! flags, a wrong number, a broken seq) under a valid checksum and link.
//!
//! Slice 033 (WAL v2): the encoder writes the v2 layout (segment header
//! version 2; a 32-byte record header with a u32 `synced_end`, 64 here,
//! and a u32 `head_check` that verifies). Version 2 is the valid version; version 1
//! (a v1 segment) is refused with `InvalidArgument` (`tests/wal_v2.rs`),
//! so the bad-version cases here use 0, 3 and upper bits. The key limit at
//! the edges is v2's, 1,024 bytes.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::{MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq};
use gluon_storage::wal::{Recovered, WalWriter, recover, seal_recovered, segment_path};

const HDR: u64 = 64;
const SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");
/// The v2 `head_check` seed (`src/coding.rs`, slice 033).
const SEED_WAL_HEAD: u64 = u64::from_le_bytes(*b"GLN-WALH");
/// Record framing: the v2 32-byte header and the 8-byte link.
const FRAME: u64 = 40;
/// The v2 key limit (slice 033).
const WAL_MAX_KEY_LEN: usize = 1024;

// ---------------------------------------------------------------------------
// Encoder (P1).
// ---------------------------------------------------------------------------

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

/// Header fields, including the ones a valid header has at fixed values.
#[derive(Clone, Copy)]
struct Hdr {
    magic: [u8; 8],
    version: u32,
    flags: u32,
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
    reserved: u64,
}

fn hdr(number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> Hdr {
    Hdr {
        magic: *b"GLUONWAL",
        version: 2,
        flags: 0,
        number,
        prev,
        prev_end,
        first_seq,
        reserved: 0,
    }
}

fn encode_header(h: &Hdr) -> Vec<u8> {
    let mut b = h.magic.to_vec();
    b.extend_from_slice(&h.version.to_le_bytes());
    b.extend_from_slice(&h.flags.to_le_bytes());
    for v in [h.number, h.prev, h.prev_end, h.first_seq, h.reserved] {
        b.extend_from_slice(&v.to_le_bytes());
    }
    let c = xxh3(&b, SEED_WAL);
    b.extend_from_slice(&c.to_le_bytes());
    b
}

/// A record as the encoder writes it.
#[derive(Clone)]
struct Rec {
    seq: Seq,
    body: Vec<u8>,
    version: u8,
    kind: u8,
    flags: u16,
}

/// A batch body of `ops` puts (the op count says `ops`; 0 gives an empty batch).
fn body(ops: u32, tag: u8) -> Vec<u8> {
    let mut b = ops.to_le_bytes().to_vec();
    for i in 0..ops {
        b.extend_from_slice(&[1, 0, 1, 1, tag, i as u8]);
    }
    b
}

/// A one-op batch whose value is `n` bytes.
fn bulky(tag: u8, n: usize) -> Vec<u8> {
    let mut b = 1u32.to_le_bytes().to_vec();
    b.extend_from_slice(&[1, 0, 1]);
    let mut v = n as u64;
    while v >= 0x80 {
        b.push((v as u8) | 0x80);
        v >>= 7;
    }
    b.push(v as u8);
    b.push(tag);
    b.resize(b.len() + n, tag);
    b
}

fn raw(seq: Seq, body: Vec<u8>) -> Rec {
    Rec {
        seq,
        body,
        version: 2,
        kind: 1,
        flags: 0,
    }
}

fn rec(seq: Seq, ops: u32) -> Rec {
    raw(seq, body(ops, seq as u8))
}

fn op_count(r: &Rec) -> u64 {
    u64::from(u32::from_le_bytes(r.body[..4].try_into().unwrap()))
}

/// The seq after `recs`, or `first` if there are none.
fn next_seq(recs: &[Rec], first: Seq) -> Seq {
    recs.last().map(|r| r.seq + op_count(r)).unwrap_or(first)
}

/// A segment whose file is named for `h.number`: header, then the records
/// chained from the header checksum.
fn segment(h: &Hdr, recs: &[Rec]) -> Vec<u8> {
    segment_in(h.number, h, recs)
}

/// A segment for the file of segment `n`: header `h` (whose number may
/// differ), then the records chained from the header checksum and seeded
/// with `n` (slice 033, review round 1 amendment: `SEED_WAL_HEAD ^ n` and
/// `SEED_WAL ^ n`, the number from the file name).
fn segment_in(n: u64, h: &Hdr, recs: &[Rec]) -> Vec<u8> {
    let mut seg = encode_header(h);
    let mut link = u64::from_le_bytes(seg[56..64].try_into().unwrap());
    for r in recs {
        let mut head = (r.body.len() as u32).to_le_bytes().to_vec();
        head.extend_from_slice(&[r.version, r.kind]);
        head.extend_from_slice(&r.flags.to_le_bytes());
        head.extend_from_slice(&r.seq.to_le_bytes());
        head.extend_from_slice(&(HDR as u32).to_le_bytes()); // synced_end
        let head_check = xxh3(&head, SEED_WAL_HEAD ^ n) as u32;
        head.extend_from_slice(&head_check.to_le_bytes());
        let mut covered = head.clone();
        covered.extend_from_slice(&r.body);
        let checksum = xxh3(&covered, SEED_WAL ^ n);
        head.extend_from_slice(&checksum.to_le_bytes());
        seg.extend_from_slice(&head);
        seg.extend_from_slice(&r.body);
        link = xxh3(&checksum.to_le_bytes(), link);
        seg.extend_from_slice(&link.to_le_bytes());
    }
    seg
}

/// End offset of each record of a segment holding `recs`.
fn ends(recs: &[Rec]) -> Vec<u64> {
    let mut at = HDR;
    recs.iter()
        .map(|r| {
            at += FRAME + r.body.len() as u64;
            at
        })
        .collect()
}

fn len_of(recs: &[Rec]) -> u64 {
    ends(recs).last().copied().unwrap_or(HDR)
}

// ---------------------------------------------------------------------------
// File system.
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

/// A file system with the store and `wal/` directories durable.
fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&wal_dir()).unwrap();
    let mut d = wal_dir();
    while d.pop() {
        fs.sync_dir(&d).unwrap();
    }
    fs
}

/// A file system holding `files` (path, bytes), all durable.
fn build_files(files: &[(PathBuf, Vec<u8>)]) -> SimFs {
    let fs = new_fs();
    for (p, bytes) in files {
        let mut f = fs.create(p).unwrap();
        if !bytes.is_empty() {
            f.append(bytes).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(&wal_dir()).unwrap();
    fs
}

fn build(segs: &[(u64, Vec<u8>)]) -> SimFs {
    let files: Vec<(PathBuf, Vec<u8>)> = segs
        .iter()
        .map(|(n, b)| (segment_path(store(), *n), b.clone()))
        .collect();
    build_files(&files)
}

fn recover_segs(segs: &[(u64, Vec<u8>)], floor: u64) -> gluon_storage::Result<Recovered> {
    recover(&dynfs(&build(segs)), store(), floor)
}

fn ok(r: gluon_storage::Result<Recovered>, ctx: &str) -> Recovered {
    r.unwrap_or_else(|e| panic!("{ctx}: recover failed: {e}"))
}

/// Slice FMT-A: authentic bytes of a newer build are refused as such.
fn expect_unsupported(r: gluon_storage::Result<Recovered>, n: u64, ctx: &str) {
    match r {
        Err(Error::UnsupportedVersion { path, .. }) => {
            let name = format!("{n:016x}.log");
            assert!(path.ends_with(&name), "{ctx}: names {}", path.display());
        }
        Err(e) => panic!("{ctx}: expected Error::UnsupportedVersion, got {e}"),
        Ok(r) => panic!(
            "{ctx}: expected Error::UnsupportedVersion, got Ok, tail {:?}",
            r.tail
        ),
    }
}

/// Slice FMT-A: the variants of [`bad_headers`] and [`bad_records`] that are
/// another build's: an unknown version, kind, flag or op and, by ruling 5, a
/// keyspace other than 0.
fn unsupported(what: &str) -> bool {
    ["flags", "record flags", "version", "unknown op", "keyspace"]
        .iter()
        .any(|p| what.starts_with(p))
}

fn expect_corruption(r: gluon_storage::Result<Recovered>, ctx: &str) {
    match r {
        Err(Error::Corruption(_)) => {}
        Err(e) => panic!("{ctx}: expected Error::Corruption, got {e}"),
        Ok(r) => panic!(
            "{ctx}: expected Error::Corruption, got Ok with tail {:?}, chain {:?}",
            r.tail, r.chain
        ),
    }
}

fn seqs(r: &Recovered) -> Vec<Seq> {
    r.records.iter().map(|r| r.0).collect()
}

fn bodies(recs: &[Rec]) -> Vec<(Seq, Vec<u8>)> {
    recs.iter().map(|r| (r.seq, r.body.clone())).collect()
}

/// Segment 1 with `a` (first_seq 1), and segment 2 after it with `b`.
fn two_segments(a: &[Rec], b: &[Rec]) -> Vec<(u64, Vec<u8>)> {
    vec![
        (1, segment(&hdr(1, 0, 0, 1), a)),
        (2, segment(&hdr(2, 1, len_of(a), next_seq(a, 1)), b)),
    ]
}

fn create(fs: &SimFs, number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> WalWriter {
    WalWriter::create(&dynfs(fs), store(), number, prev, prev_end, first_seq)
        .unwrap_or_else(|e| panic!("create segment {number}: {e}"))
}

fn invalid_argument<T: std::fmt::Debug>(r: gluon_storage::Result<T>, ctx: &str) {
    match r {
        Err(Error::InvalidArgument(_)) => {}
        other => panic!("{ctx}: expected InvalidArgument, got {other:?}"),
    }
}

fn poisoned<T: std::fmt::Debug>(r: gluon_storage::Result<T>, ctx: &str) {
    match r {
        Err(Error::Poisoned) => {}
        other => panic!("{ctx}: expected Poisoned, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Decision 2: max_seq.
// ---------------------------------------------------------------------------

/// `max_seq` counts every op of a record: `seq + op_count - 1`.
#[test]
fn max_seq_is_the_last_op_of_the_last_record() {
    let a = vec![rec(10, 3), rec(13, 1), rec(14, 4)];
    let r = ok(
        recover_segs(&[(1, segment(&hdr(1, 0, 0, 10), &a))], 1),
        "multi-op",
    );
    assert_eq!(r.records, bodies(&a));
    assert_eq!(r.max_seq, 17);
}

/// The tail header's `first_seq - 1` counts even with no record recovered.
#[test]
fn max_seq_includes_the_tail_header() {
    // The floor segment is the tail and is empty; its predecessor is below
    // the floor and not read.
    let segs = vec![(2, segment(&hdr(2, 1, 5000, 50), &[]))];
    let r = ok(recover_segs(&segs, 2), "empty tail at the floor");
    assert_eq!(r.tail, Some((2, HDR)));
    assert!(r.records.is_empty());
    assert_eq!(r.max_seq, 49);

    let a = vec![rec(1, 2), rec(3, 1)];
    let r = ok(recover_segs(&two_segments(&a, &[]), 1), "empty tail");
    assert_eq!(r.tail, Some((2, HDR)));
    assert_eq!(r.max_seq, 3);

    let r = ok(recover_segs(&two_segments(&a, &[rec(4, 2)]), 1), "records");
    assert_eq!(r.max_seq, 5);
}

/// `max_seq` is 0 with no segment, and with no valid one at or above the floor.
#[test]
fn max_seq_is_zero_without_a_tail() {
    let empty = ok(recover(&dynfs(&new_fs()), store(), 0), "no segments");
    assert_eq!((empty.tail, empty.max_seq), (None, 0));

    let a = vec![rec(1, 1), rec(2, 1)];
    let segs = vec![(1, segment(&hdr(1, 0, 0, 1), &a))];
    let r = ok(recover_segs(&segs, 2), "all below the floor");
    assert_eq!((r.tail, r.max_seq), (None, 0));

    let mut bad = segment(&hdr(1, 0, 0, 1), &a);
    bad[0] ^= 1;
    let r = ok(
        recover_segs(&[(1, bad)], 0),
        "only an invalid header, floor 0",
    );
    assert_eq!((r.tail, r.max_seq), (None, 0));
    assert_eq!(r.garbage, vec![1]);
}

/// The writer's records round-trip to the same `max_seq`.
#[test]
fn max_seq_after_writing() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 5);
    w.append(5, &body(3, 1)).unwrap();
    w.append(8, &body(2, 2)).unwrap();
    w.rollover(2, 10).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "written");
    assert_eq!(seqs(&r), vec![5, 8]);
    assert_eq!(r.max_seq, 9);
}

// ---------------------------------------------------------------------------
// Decisions 3, 7 and 10: strict headers.
// ---------------------------------------------------------------------------

/// Header variants with a valid checksum that decisions 3, 7 and 10 make
/// invalid. The upper bits of `flags` and of the store key are included, so
/// a reader that checks a narrower field fails. A log read without a store
/// has the key 0, so a header with another one is another store's (slice
/// FMT-W): no part of this log, and not a newer build's.
fn bad_headers(h: Hdr) -> Vec<(&'static str, Hdr)> {
    vec![
        ("flags 1", Hdr { flags: 1, ..h }),
        (
            "flags 1 << 16",
            Hdr {
                flags: 1 << 16,
                ..h
            },
        ),
        (
            "flags 1 << 31",
            Hdr {
                flags: 1 << 31,
                ..h
            },
        ),
        ("another store's key 1", Hdr { reserved: 1, ..h }),
        (
            "another store's key 1 << 32",
            Hdr {
                reserved: 1 << 32,
                ..h
            },
        ),
        (
            "another store's key 1 << 63",
            Hdr {
                reserved: 1 << 63,
                ..h
            },
        ),
        ("version 0", Hdr { version: 0, ..h }),
        ("version 3", Hdr { version: 3, ..h }),
        (
            "version 2 | 1 << 16",
            Hdr {
                version: 2 | 1 << 16,
                ..h
            },
        ),
        (
            "magic",
            Hdr {
                magic: *b"gluonwal",
                ..h
            },
        ),
        (
            "number differs from the file name",
            Hdr {
                number: h.number + 7,
                ..h
            },
        ),
        ("first_seq 0", Hdr { first_seq: 0, ..h }),
        (
            "first_seq MAX_SEQ + 2",
            Hdr {
                first_seq: MAX_SEQ + 2,
                ..h
            },
        ),
        (
            "first_seq u64::MAX",
            Hdr {
                first_seq: u64::MAX,
                ..h
            },
        ),
        (
            "prev 0 with prev_end 64",
            Hdr {
                prev: 0,
                prev_end: HDR,
                ..h
            },
        ),
        (
            "prev 0 with prev_end 1",
            Hdr {
                prev: 0,
                prev_end: 1,
                ..h
            },
        ),
    ]
}

/// An invalid header on the newest segment makes it garbage; another
/// build's is refused (slice FMT-A).
#[test]
fn strict_header_on_the_tail_is_garbage() {
    let a = vec![rec(1, 1), rec(2, 2)];
    let b = vec![rec(4, 1)];
    for (what, h) in bad_headers(hdr(2, 1, len_of(&a), 4)) {
        let segs = vec![
            (1, segment(&hdr(1, 0, 0, 1), &a)),
            (2, segment_in(2, &h, &b)),
        ];
        if unsupported(what) {
            expect_unsupported(recover_segs(&segs, 1), 2, what);
            continue;
        }
        let r = ok(recover_segs(&segs, 1), what);
        assert_eq!(r.records, bodies(&a), "{what}");
        assert_eq!(r.tail, Some((1, len_of(&a))), "{what}");
        assert_eq!(r.chain, vec![1], "{what}");
        assert_eq!(r.garbage, vec![2], "{what}");
    }
}

/// An invalid header on the chain is corruption; another build's is
/// unsupported (slice FMT-A).
#[test]
fn strict_header_on_the_chain_is_corruption() {
    let a = vec![rec(1, 1), rec(2, 2)];
    for (what, h) in bad_headers(hdr(1, 0, 0, 1)) {
        let segs = vec![
            (1, segment_in(1, &h, &a)),
            (2, segment(&hdr(2, 1, len_of(&a), 4), &[])),
        ];
        if unsupported(what) {
            expect_unsupported(recover_segs(&segs, 1), 1, what);
            expect_unsupported(recover_segs(&segs, 0), 1, what);
            continue;
        }
        expect_corruption(recover_segs(&segs, 1), what);
        // With floor 0 the chain is followed to segment 1 as well.
        expect_corruption(recover_segs(&segs, 0), what);
    }
}

/// Decision 7: the edges of the `first_seq` range are valid.
#[test]
fn header_first_seq_range_edges_are_valid() {
    for first in [1, MAX_SEQ, MAX_SEQ + 1] {
        let r = ok(
            recover_segs(&[(1, segment(&hdr(1, 0, 0, first), &[]))], 1),
            &format!("first_seq {first}"),
        );
        assert_eq!(r.tail, Some((1, HDR)));
        assert_eq!(r.max_seq, first - 1);
    }
}

// ---------------------------------------------------------------------------
// Decisions 3, 7 and 8: strict records.
// ---------------------------------------------------------------------------

/// Record variants at `seq` (the seq the segment expects next) with a valid
/// checksum and link that decisions 3 and 8 make bad.
fn bad_records(seq: Seq) -> Vec<(&'static str, Rec)> {
    let one_put = body(1, 7);
    let mut count_two = one_put.clone();
    count_two[0] = 2;
    let mut trailing = one_put.clone();
    trailing.push(0);
    let mut count_max = one_put.clone();
    count_max[..4].copy_from_slice(&u32::MAX.to_le_bytes());
    let mut big_key = 1u32.to_le_bytes().to_vec();
    big_key.extend_from_slice(&[2, 0, 0x81, 0x80, 0x04]); // delete, key_len 65537
    big_key.resize(big_key.len() + MAX_KEY_LEN + 1, 0xAB);
    vec![
        (
            "record flags 1",
            Rec {
                flags: 1,
                ..rec(seq, 1)
            },
        ),
        (
            "record flags 1 << 8",
            Rec {
                flags: 1 << 8,
                ..rec(seq, 1)
            },
        ),
        (
            "record flags 1 << 15",
            Rec {
                flags: 1 << 15,
                ..rec(seq, 1)
            },
        ),
        (
            "version 2, kind 2",
            Rec {
                kind: 2,
                ..rec(seq, 1)
            },
        ),
        (
            "version 2, kind 0",
            Rec {
                kind: 0,
                ..rec(seq, 1)
            },
        ),
        (
            "version 1, kind 1",
            Rec {
                version: 1,
                ..rec(seq, 1)
            },
        ),
        (
            "version 0, kind 1",
            Rec {
                version: 0,
                ..rec(seq, 1)
            },
        ),
        ("op count 0", rec(seq, 0)),
        ("body without an op count", raw(seq, vec![1, 0])),
        ("empty body", raw(seq, Vec::new())),
        ("op count above the ops", raw(seq, count_two)),
        ("trailing byte after the ops", raw(seq, trailing)),
        ("op count u32::MAX with one op", raw(seq, count_max)),
        ("keyspace 1", raw(seq, vec![1, 0, 0, 0, 2, 1, 0])),
        ("unknown op", raw(seq, vec![1, 0, 0, 0, 9, 0, 0])),
        (
            "non-canonical key length",
            raw(seq, vec![1, 0, 0, 0, 2, 0, 0x81, 0x00, b'k']),
        ),
        ("key over MAX_KEY_LEN", raw(seq, big_key)),
        ("seq one below the expected", rec(seq - 1, 1)),
        ("seq one above the expected", rec(seq + 1, 1)),
        ("seq 0", rec(0, 1)),
    ]
}

/// A bad record ends the tail before it; another build's is refused (slice
/// FMT-A).
#[test]
fn strict_record_in_the_tail_ends_it() {
    let a = vec![rec(1, 1)];
    for (what, bad) in bad_records(3) {
        let b = vec![rec(2, 1), bad, rec(4, 1)];
        if unsupported(what) {
            expect_unsupported(recover_segs(&two_segments(&a, &b), 1), 2, what);
            continue;
        }
        let r = ok(recover_segs(&two_segments(&a, &b), 1), what);
        assert_eq!(seqs(&r), vec![1, 2], "{what}");
        assert_eq!(r.tail, Some((2, ends(&b)[0])), "{what}");
        assert_eq!(r.max_seq, 2, "{what}");
    }
}

/// A bad record before the successor's prev_end is corruption; another
/// build's is unsupported (slice FMT-A).
#[test]
fn strict_record_on_the_chain_is_corruption() {
    for (what, bad) in bad_records(2) {
        let a = vec![rec(1, 1), bad, rec(3, 1)];
        let segs = vec![
            (1, segment(&hdr(1, 0, 0, 1), &a)),
            (2, segment(&hdr(2, 1, len_of(&a), 4), &[])),
        ];
        if unsupported(what) {
            expect_unsupported(recover_segs(&segs, 1), 1, what);
        } else {
            expect_corruption(recover_segs(&segs, 1), what);
        }
    }
}

/// Decision 7: a record whose last op is above `MAX_SEQ` is bad, even when
/// it continues the sequence.
#[test]
fn record_past_max_seq_is_bad() {
    let a = vec![rec(MAX_SEQ - 1, 1)];
    let over = rec(MAX_SEQ, 2);
    let tail = vec![(
        1,
        segment(&hdr(1, 0, 0, MAX_SEQ - 1), &[a[0].clone(), over.clone()]),
    )];
    let r = ok(recover_segs(&tail, 1), "tail");
    assert_eq!(seqs(&r), vec![MAX_SEQ - 1]);
    assert_eq!(r.tail, Some((1, len_of(&a))));

    let chain = vec![
        (
            1,
            segment(&hdr(1, 0, 0, MAX_SEQ), std::slice::from_ref(&over)),
        ),
        (2, segment(&hdr(2, 1, len_of(&[over]), MAX_SEQ + 1), &[])),
    ];
    expect_corruption(recover_segs(&chain, 1), "chain");

    // The last valid seq is MAX_SEQ.
    let last = rec(MAX_SEQ - 1, 2);
    let segs = vec![(
        1,
        segment(&hdr(1, 0, 0, MAX_SEQ - 1), std::slice::from_ref(&last)),
    )];
    assert_eq!(ok(recover_segs(&segs, 1), "at MAX_SEQ").max_seq, MAX_SEQ);
}

// ---------------------------------------------------------------------------
// Decision 9: sequence continuity.
// ---------------------------------------------------------------------------

/// Sequence breaks inside a segment: the tail ends before the break, the
/// chain is corrupt.
#[test]
fn seq_break_within_a_segment() {
    let a = vec![rec(1, 2)]; // seqs 1 and 2; segment 2 starts at 3
    let cases: Vec<(&str, Vec<Rec>, usize)> = vec![
        ("first record below first_seq", vec![rec(2, 1)], 0),
        ("first record above first_seq", vec![rec(4, 1)], 0),
        ("gap after a multi-op record", vec![rec(3, 2), rec(6, 1)], 1),
        (
            "overlap with a multi-op record",
            vec![rec(3, 2), rec(4, 1)],
            1,
        ),
        ("repeated seq", vec![rec(3, 1), rec(3, 1)], 1),
    ];
    for (what, b, good) in cases {
        let r = ok(recover_segs(&two_segments(&a, &b), 1), what);
        let mut want = vec![1];
        want.extend(b[..good].iter().map(|r| r.seq));
        assert_eq!(seqs(&r), want, "{what}");
        let end = if good == 0 { HDR } else { ends(&b)[good - 1] };
        assert_eq!(r.tail, Some((2, end)), "{what}");

        // The same records in a segment with a successor.
        let segs = vec![
            (1, segment(&hdr(1, 0, 0, 1), &a)),
            (2, segment(&hdr(2, 1, len_of(&a), 3), &b)),
            (3, segment(&hdr(3, 2, len_of(&b), 99), &[])),
        ];
        expect_corruption(recover_segs(&segs, 1), what);
    }
}

/// A successor's `first_seq` continues its predecessor at `prev_end`, or
/// repeats the predecessor's `first_seq` when it has no records.
#[test]
fn seq_break_between_segments_is_corruption() {
    let a = vec![rec(1, 2), rec(3, 1)]; // next is 4
    for first in [3, 5, 1, 100] {
        let segs = vec![
            (1, segment(&hdr(1, 0, 0, 1), &a)),
            (2, segment(&hdr(2, 1, len_of(&a), first), &[])),
        ];
        expect_corruption(recover_segs(&segs, 1), &format!("first_seq {first}"));
    }
    // At an earlier record boundary the next seq is earlier.
    let segs = vec![
        (1, segment(&hdr(1, 0, 0, 1), &a)),
        (2, segment(&hdr(2, 1, ends(&a)[0], 3), &[rec(3, 1)])),
    ];
    assert_eq!(
        seqs(&ok(recover_segs(&segs, 1), "prev_end mid-segment")),
        vec![1, 3]
    );

    // An empty predecessor: the successor repeats its first_seq.
    for (first, good) in [(5, true), (4, false), (6, false)] {
        let segs = vec![
            (1, segment(&hdr(1, 0, 0, 5), &[])),
            (2, segment(&hdr(2, 1, HDR, first), &[rec(first, 1)])),
        ];
        let ctx = format!("empty predecessor, first_seq {first}");
        if good {
            assert_eq!(seqs(&ok(recover_segs(&segs, 1), &ctx)), vec![5]);
        } else {
            expect_corruption(recover_segs(&segs, 1), &ctx);
        }
    }
}

/// The writer refuses an `append` or `rollover` that would break the
/// sequence, without poisoning itself.
#[test]
fn writer_enforces_seq_continuity() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 10);
    invalid_argument(w.append(11, &body(1, 0)), "first append above first_seq");
    invalid_argument(w.append(9, &body(1, 0)), "first append below first_seq");
    w.append(10, &body(3, 0)).unwrap();
    invalid_argument(w.append(12, &body(1, 0)), "inside the last batch");
    invalid_argument(w.append(14, &body(1, 0)), "gap");
    invalid_argument(w.rollover(2, 12), "rollover first_seq too low");
    invalid_argument(w.rollover(2, 14), "rollover first_seq too high");
    w.append(13, &body(1, 0)).unwrap();
    w.rollover(2, 14).unwrap();
    w.append(14, &body(1, 0)).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "after refusals");
    assert_eq!(seqs(&r), vec![10, 13, 14]);
}

// ---------------------------------------------------------------------------
// Decisions 4 and 11: ordering and floors.
// ---------------------------------------------------------------------------

/// Chain and garbage come back ascending; segments below the floor are not
/// reported at all.
#[test]
fn chain_and_garbage_are_ascending_and_skip_below_the_floor() {
    let a = vec![rec(1, 1)];
    let c = vec![rec(2, 1)];
    let segs = vec![
        (1, b"below the floor".to_vec()),
        (2, segment(&hdr(2, 0, 0, 1), &a)),
        (3, segment(&hdr(3, 2, len_of(&a), 2), &[rec(2, 5)])), // off the chain
        (4, segment(&hdr(4, 2, len_of(&a), 2), &[])),
        (5, b"junk".to_vec()),
        (6, segment(&hdr(6, 4, HDR, 2), &c)),
        (7, Vec::new()),
        (
            8,
            b"more junk, longer than a header, more junk, more junk, more junk".to_vec(),
        ),
    ];
    let r = ok(recover_segs(&segs, 2), "floor 2");
    assert_eq!(r.chain, vec![2, 4, 6]);
    assert_eq!(r.garbage, vec![3, 5, 7, 8]);
    assert_eq!(seqs(&r), vec![1, 2]);
    assert_eq!(r.tail, Some((6, len_of(&c))));

    // Floor 0 reads from prev = 0: segment 1 is now an off-chain file.
    let r = ok(recover_segs(&segs, 0), "floor 0");
    assert_eq!(r.chain, vec![2, 4, 6]);
    assert_eq!(r.garbage, vec![1, 3, 5, 7, 8]);
}

/// No segment at or above the floor: recovery is empty, and segments below
/// the floor are not reported.
#[test]
fn nothing_at_or_above_the_floor_is_empty() {
    let a = vec![rec(1, 1)];
    let segs = vec![
        (1, segment(&hdr(1, 0, 0, 1), &a)),
        (2, segment(&hdr(2, 1, len_of(&a), 2), &[rec(2, 1)])),
    ];
    let r = ok(recover_segs(&segs, 3), "floor 3");
    assert!(r.records.is_empty());
    assert_eq!(r.tail, None);
    assert!(r.chain.is_empty());
    assert!(r.garbage.is_empty());
    assert_eq!(r.max_seq, 0);
}

/// With floor > 0, the walk must land on the floor segment exactly.
#[test]
fn chain_must_reach_the_floor_exactly() {
    let a = vec![rec(1, 1)];
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    let s2 = segment(&hdr(2, 1, len_of(&a), 2), &[]);
    // Segment 3 jumps from 3 to 1, over the floor segment 2.
    let s3 = segment(&hdr(3, 1, len_of(&a), 2), &[rec(2, 1)]);
    let segs = vec![(1, s1.clone()), (2, s2.clone()), (3, s3.clone())];
    expect_corruption(recover_segs(&segs, 2), "jumps over floor 2");
    // Same when the floor segment does not exist.
    expect_corruption(
        recover_segs(&[(1, s1.clone()), (3, s3.clone())], 2),
        "jumps over a missing floor 2",
    );
    // A chain that starts (prev = 0) above the floor.
    let s4 = segment(&hdr(4, 0, 0, 2), &[]);
    expect_corruption(
        recover_segs(&[(2, s2.clone()), (4, s4.clone())], 2),
        "chain starts above floor 2",
    );
    expect_corruption(
        recover_segs(&[(2, s2.clone()), (4, s4)], 1),
        "chain starts above floor 1",
    );
    // A prev pointer that does not go down is never a valid link.
    let loop5 = segment(&hdr(5, 5, HDR, 2), &[]);
    expect_corruption(recover_segs(&[(5, loop5)], 1), "prev points at itself");
    let up = segment(&hdr(5, 6, HDR, 2), &[]);
    expect_corruption(recover_segs(&[(5, up)], 1), "prev points up");

    // Control: the same segments are fine when the chain does reach it.
    let r = ok(recover_segs(&segs, 1), "floor 1");
    assert_eq!(r.chain, vec![1, 3]);
    assert_eq!(r.garbage, vec![2]);
    let r = ok(recover_segs(&segs, 3), "floor 3");
    assert_eq!(r.chain, vec![3]);
    assert!(r.garbage.is_empty());
}

/// A `SimFs` that fails every `open` after the first `left`: recovery that
/// keeps reading ends in an I/O error instead of running forever.
#[derive(Debug)]
struct OpenBudget {
    inner: SimFs,
    left: Mutex<u64>,
}

impl Fs for OpenBudget {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let mut left = self.left.lock().unwrap();
        if *left == 0 {
            return Err(io::Error::other(
                "open budget spent: recovery read a file twice",
            ));
        }
        *left -= 1;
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
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// Recovers `segs`, allowing one `open` per file: recovery reads each
/// segment at most once.
fn recover_once_each(segs: &[(u64, Vec<u8>)], floor: u64) -> gluon_storage::Result<Recovered> {
    let fs: Arc<dyn Fs> = Arc::new(OpenBudget {
        inner: build(segs),
        left: Mutex::new(segs.len() as u64),
    });
    recover(&fs, store(), floor)
}

/// Review round 3: a `prev` that does not go down is `Corruption`, found in
/// bounded time. Without the `prev >= number` check the walk would follow
/// the loop forever; here it reads a segment twice and fails with an I/O
/// error instead, so the test fails rather than hangs.
#[test]
fn a_prev_loop_is_corruption_in_bounded_time() {
    let loop5 = segment(&hdr(5, 5, HDR, 2), &[]);
    expect_corruption(recover_once_each(&[(5, loop5)], 1), "prev points at itself");
    let up5 = segment(&hdr(5, 6, HDR, 2), &[]);
    let down6 = segment(&hdr(6, 5, HDR, 2), &[]);
    expect_corruption(
        recover_once_each(&[(5, up5), (6, down6)], 1),
        "5 and 6 point at each other",
    );
    // Control: a valid chain reads each segment once.
    let a = vec![rec(1, 1)];
    let r = ok(
        recover_once_each(&two_segments(&a, &[rec(2, 1)]), 1),
        "control",
    );
    assert_eq!(seqs(&r), vec![1, 2]);
}

/// Decision 11: with floor > 0, an invalid header on the floor segment is
/// corruption even when no newer segment is valid.
#[test]
fn invalid_floor_segment_is_corruption() {
    let a = vec![rec(1, 1)];
    let mut bad1 = segment(&hdr(1, 0, 0, 1), &a);
    bad1[0x30] ^= 1;
    expect_corruption(recover_segs(&[(1, bad1.clone())], 1), "only the floor");
    expect_corruption(
        recover_segs(&[(1, bad1.clone()), (2, b"junk".to_vec())], 1),
        "floor and junk above it",
    );
    expect_corruption(recover_segs(&[(1, Vec::new())], 1), "empty floor file");
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    let mut bad2 = segment(&hdr(2, 1, len_of(&a), 2), &[]);
    bad2[3] ^= 0x10;
    expect_corruption(
        recover_segs(&[(1, s1.clone()), (2, bad2.clone())], 2),
        "floor 2 invalid, segment 1 below it valid",
    );
    // With floor 0 there is no floor segment: the same files are garbage.
    let r = ok(recover_segs(&[(1, bad1)], 0), "floor 0");
    assert_eq!((r.tail, r.garbage), (None, vec![1]));
    // And an invalid newest segment above a valid floor is still garbage.
    let r = ok(
        recover_segs(&[(1, s1), (2, bad2)], 1),
        "invalid above floor",
    );
    assert_eq!((r.tail, r.garbage), (Some((1, len_of(&a))), vec![2]));
}

// ---------------------------------------------------------------------------
// Decision 5: prev_end on a record boundary.
// ---------------------------------------------------------------------------

/// prev_end must be the header end or a record end of the predecessor.
#[test]
fn prev_end_must_be_a_record_boundary() {
    let a = vec![rec(1, 1), rec(2, 3), rec(5, 1)];
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    let len1 = s1.len() as u64;
    let mut boundaries = vec![HDR];
    boundaries.extend(ends(&a));
    for prev_end in 0..=len1 + 40 {
        let k = boundaries.iter().position(|&b| b == prev_end);
        // The first_seq that continues the predecessor at a boundary; any
        // value elsewhere.
        let first = k.map(|k| next_seq(&a[..k], 1)).unwrap_or(2);
        let s2 = segment(&hdr(2, 1, prev_end, first), &[rec(first, 1)]);
        let segs = vec![(1, s1.clone()), (2, s2)];
        let ctx = format!("prev_end {prev_end}");
        match k {
            Some(k) => {
                let r = ok(recover_segs(&segs, 1), &ctx);
                let mut want: Vec<Seq> = a[..k].iter().map(|r| r.seq).collect();
                want.push(first);
                assert_eq!(seqs(&r), want, "{ctx}");
            }
            None => expect_corruption(recover_segs(&segs, 1), &ctx),
        }
    }
}

/// Review round 3, L3: the lower bound of decision 5 on its own. A
/// successor with a valid header, `prev != 0` and `prev_end` inside the
/// predecessor's header, whose `first_seq` is the one an empty predecessor
/// would continue at, so that no other check stops it. Without the bound,
/// recovery would skip the predecessor's records and return `Ok`.
#[test]
fn prev_end_inside_the_header_is_corruption() {
    let a = vec![rec(1, 1), rec(2, 3)];
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    for prev_end in 0..HDR {
        let s2 = segment(&hdr(2, 1, prev_end, 1), &[rec(1, 1)]);
        let segs = vec![(1, s1.clone()), (2, s2)];
        expect_corruption(recover_segs(&segs, 1), &format!("prev_end {prev_end}"));
    }
    // The same successor at prev_end = HDR is a valid chain over an empty
    // segment 1 (control: the header and seq are right).
    let s1_empty = segment(&hdr(1, 0, 0, 1), &[]);
    let s2 = segment(&hdr(2, 1, HDR, 1), &[rec(1, 1)]);
    let r = ok(recover_segs(&[(1, s1_empty), (2, s2)], 1), "control");
    assert_eq!(seqs(&r), vec![1]);
}

// ---------------------------------------------------------------------------
// Decision 12: sealing the recovered tail.
// ---------------------------------------------------------------------------

/// The crash between two lives, given the file system as the process left
/// it: either the live one (the kernel keeps the page cache, so nothing is
/// lost yet) or a `SimFs` process-crash image (decision 13a).
fn after_process_crash(fs: &SimFs, via_image: bool, seed: u64) -> SimFs {
    if via_image {
        fs.crash(CrashKind::Process, &mut SimRng::new(seed))
    } else {
        fs.clone()
    }
}

/// Review round 1, HIGH (ported from the reviewer's counterexample): after a
/// process crash, recovery sees unsynced bytes of the tail. Sealing it before
/// the next segment names it keeps the acknowledged record after it
/// reachable through a later power loss.
#[test]
fn process_crash_then_power_loss() {
    for via_image in [false, true] {
        for seed in 0..200u64 {
            let ctx = format!("seed {seed}, via image {via_image}");
            let fs = new_fs();
            let mut w = create(&fs, 1, 0, 0, 1);
            w.append(1, &bulky(1, 100)).unwrap();
            w.sync().unwrap();
            w.append(2, &bulky(2, 2000)).unwrap(); // not synced
            drop(w);
            let fs = after_process_crash(&fs, via_image, seed);

            let r1 = ok(recover(&dynfs(&fs), store(), 1), &ctx);
            assert_eq!(seqs(&r1), vec![1, 2], "{ctx}: the page cache is readable");
            let (tn, tend) = r1.tail.unwrap();
            seal_recovered(&dynfs(&fs), store(), (tn, tend)).unwrap();
            let mut w2 = create(&fs, 2, tn, tend, 3);
            w2.append(3, &bulky(3, 50)).unwrap();
            w2.sync().unwrap(); // seq 3 acknowledged

            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let r2 = ok(recover(&dynfs(&img), store(), 1), &ctx);
            assert_eq!(seqs(&r2), vec![1, 2, 3], "{ctx}");
        }
    }
}

/// Review round 1, HIGH (ported): the process died inside a rollover's
/// `create`, after the header append and before its sync. Recovery picks the
/// new segment as the tail; sealing makes its header and entry durable
/// before the next segment points at it.
#[test]
fn process_crash_inside_create_then_power_loss() {
    let hdr2 = segment(&hdr(2, 1, HDR, 1), &[]);
    for via_image in [false, true] {
        for seed in 0..200u64 {
            let ctx = format!("seed {seed}, via image {via_image}");
            let fs = new_fs();
            drop(create(&fs, 1, 0, 0, 1));
            // rollover(2, 1) got as far as create + header append.
            let mut f = fs.create(&segment_path(store(), 2)).unwrap();
            f.append(&hdr2).unwrap();
            drop(f);
            let fs = after_process_crash(&fs, via_image, seed);

            let r1 = ok(recover(&dynfs(&fs), store(), 1), &ctx);
            assert_eq!(r1.tail, Some((2, HDR)), "{ctx}");
            seal_recovered(&dynfs(&fs), store(), (2, HDR)).unwrap();
            let mut w3 = create(&fs, 3, 2, HDR, 1);
            w3.append(1, &bulky(9, 10)).unwrap();
            w3.sync().unwrap(); // seq 1 acknowledged

            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let r2 = ok(recover(&dynfs(&img), store(), 1), &ctx);
            assert_eq!(seqs(&r2), vec![1], "{ctx}");
            assert_eq!(r2.chain, vec![1, 2, 3], "{ctx}");
        }
    }
}

/// The model check behind decision 12: without the seal, the same sequence
/// does lose the chain under some power loss. If this stops failing, the
/// tests above no longer exercise the seal.
#[test]
fn without_the_seal_a_power_loss_breaks_the_chain() {
    let mut broken = 0;
    for seed in 0..200u64 {
        let fs = new_fs();
        let mut w = create(&fs, 1, 0, 0, 1);
        w.append(1, &bulky(1, 100)).unwrap();
        w.sync().unwrap();
        w.append(2, &bulky(2, 2000)).unwrap();
        drop(w);
        let fs = after_process_crash(&fs, true, seed);
        let (tn, tend) = recover(&dynfs(&fs), store(), 1).unwrap().tail.unwrap();
        let mut w2 = create(&fs, 2, tn, tend, 3);
        w2.append(3, &bulky(3, 50)).unwrap();
        w2.sync().unwrap();
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
        if !matches!(recover(&dynfs(&img), store(), 1), Ok(r) if seqs(&r) == [1, 2, 3]) {
            broken += 1;
        }
    }
    assert!(
        broken > 0,
        "the model never loses unsynced page-cache bytes"
    );
}

/// `seal_recovered` reports failures, and a missing tail is an error.
#[test]
fn seal_recovered_errors() {
    let fs = new_fs();
    drop(create(&fs, 1, 0, 0, 1));
    seal_recovered(&dynfs(&fs), store(), (1, HDR)).unwrap();
    assert!(
        seal_recovered(&dynfs(&fs), store(), (2, HDR)).is_err(),
        "missing tail"
    );
    fs.set_fail_syncs(true);
    assert!(
        seal_recovered(&dynfs(&fs), store(), (1, HDR)).is_err(),
        "failed sync"
    );
}

/// Decision 16: the seal refuses any end but the one the tail reads to,
/// writes nothing when it does, and returns the end it sealed.
#[test]
fn seal_refuses_an_end_recovery_did_not_report() {
    let a = vec![rec(1, 1), rec(2, 3), rec(5, 1)];
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    let len = s1.len() as u64;
    let fs = build(&[(1, s1.clone())]);
    let names = fs.list(&wal_dir()).unwrap();
    let mut wrong = vec![0, 1, HDR - 1, len - 1, len + 1, u64::MAX];
    wrong.push(HDR);
    wrong.extend(&ends(&a)[..a.len() - 1]);
    for end in wrong {
        assert!(
            seal_recovered(&dynfs(&fs), store(), (1, end)).is_err(),
            "end {end} of {len}"
        );
        assert_eq!(
            fs.list(&wal_dir()).unwrap(),
            names,
            "end {end}: wrote a file"
        );
        assert_eq!(fs.read_all(&segment_path(store(), 1)).unwrap(), s1);
    }
    assert_eq!(seal_recovered(&dynfs(&fs), store(), (1, len)).unwrap(), len);
    assert_eq!(seal_recovered(&dynfs(&fs), store(), 1).unwrap(), len);
    assert_eq!(fs.read_all(&segment_path(store(), 1)).unwrap(), s1);
}

// ---------------------------------------------------------------------------
// Implementer decisions: writer arguments, poisoning, file names.
// ---------------------------------------------------------------------------

/// `append` refuses records that recovery would call bad, writes nothing, and
/// leaves the writer usable.
#[test]
fn append_rejects_records_recovery_would_reject() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, MAX_SEQ - 1);
    for (what, bad) in bad_records(MAX_SEQ - 1) {
        // Version, kind and flags are not the caller's to choose.
        if bad.version != 2 || bad.kind != 1 || bad.flags != 0 {
            continue;
        }
        invalid_argument(w.append(bad.seq, &bad.body), what);
    }
    let mut big_value = 1u32.to_le_bytes().to_vec();
    big_value.extend_from_slice(&[1, 0, 0, 0x81, 0x80, 0x80, 0x20]); // value_len 64 MiB + 1
    big_value.resize(big_value.len() + MAX_VALUE_LEN + 1, 0);
    invalid_argument(
        w.append(MAX_SEQ - 1, &big_value),
        "value over MAX_VALUE_LEN",
    );
    invalid_argument(w.append(MAX_SEQ - 1, &body(3, 0)), "last op past MAX_SEQ");
    invalid_argument(w.append(0, &body(1, 0)), "seq 0");
    assert_eq!(w.len(), HDR);
    w.append(MAX_SEQ - 1, &body(2, 0)).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "after rejects");
    assert_eq!(seqs(&r), vec![MAX_SEQ - 1]);
    assert_eq!(r.max_seq, MAX_SEQ);
}

/// A batch body at the key and value limits is accepted and recovered.
/// Slice 033: the key limit is v2's, 1,024 bytes (key_len varint 0x80 0x08).
#[test]
fn bodies_at_the_limits_round_trip() {
    let mut b = 1u32.to_le_bytes().to_vec();
    b.extend_from_slice(&[1, 0, 0x80, 0x08, 0x80, 0x80, 0x80, 0x20]);
    b.resize(b.len() + WAL_MAX_KEY_LEN + MAX_VALUE_LEN, 0x5A);
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    w.append(1, &b).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "limits");
    assert_eq!(r.records, vec![(1, b)]);
}

/// `create` and `rollover` refuse arguments that would make an invalid
/// header or a broken chain.
#[test]
fn create_and_rollover_reject_bad_arguments() {
    let fs = new_fs();
    let f = dynfs(&fs);
    invalid_argument(WalWriter::create(&f, store(), 0, 0, 0, 1), "number 0");
    invalid_argument(
        WalWriter::create(&f, store(), 3, 3, HDR, 1),
        "prev = number",
    );
    invalid_argument(
        WalWriter::create(&f, store(), 3, 4, HDR, 1),
        "prev > number",
    );
    invalid_argument(WalWriter::create(&f, store(), 3, 2, 10, 1), "prev_end < 64");
    invalid_argument(
        WalWriter::create(&f, store(), 3, 0, HDR, 1),
        "prev 0, prev_end 64",
    );
    invalid_argument(
        WalWriter::create(&f, store(), 3, 0, 1, 1),
        "prev 0, prev_end 1",
    );
    invalid_argument(WalWriter::create(&f, store(), 3, 2, HDR, 0), "first_seq 0");
    invalid_argument(
        WalWriter::create(&f, store(), 3, 2, HDR, MAX_SEQ + 2),
        "first_seq MAX_SEQ + 2",
    );
    assert!(
        fs.list(&wal_dir()).unwrap().is_empty(),
        "a refused create left a file"
    );
    let mut w = WalWriter::create(&f, store(), 3, 2, HDR, MAX_SEQ + 1).unwrap();
    invalid_argument(w.rollover(3, MAX_SEQ + 1), "rollover to the same number");
    invalid_argument(w.rollover(2, MAX_SEQ + 1), "rollover backwards");
    w.rollover(4, MAX_SEQ + 1).unwrap();
    assert_eq!(w.number(), 4);
}

/// A failed sync poisons the writer: every later call is `Poisoned`.
#[test]
fn failed_sync_poisons_the_writer() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    w.append(1, &body(1, 0)).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.sync().is_err());
    fs.set_fail_syncs(false);
    poisoned(w.append(2, &body(1, 0)), "append");
    poisoned(w.sync(), "sync");
    poisoned(w.rollover(2, 2), "rollover");
}

/// A failed append or a failed rollover sync poisons the writer too.
#[test]
fn failed_append_or_rollover_poisons_the_writer() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    fs.cut_power_after(0);
    assert!(w.append(1, &body(1, 0)).is_err());
    poisoned(w.sync(), "sync after a failed append");

    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    w.append(1, &body(1, 0)).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.rollover(2, 2).is_err());
    assert_eq!(w.number(), 1);
    fs.set_fail_syncs(false);
    poisoned(w.append(2, &body(1, 0)), "append after a failed rollover");
}

/// Review round 1, MEDIUM: a rollover whose `create` fails without a power
/// cut (the name is taken by a leftover file) poisons the writer.
#[test]
fn rollover_create_failure_poisons_the_writer() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    w.append(1, &body(1, 0)).unwrap();
    drop(fs.create(&segment_path(store(), 2)).unwrap());
    match w.rollover(2, 2) {
        Err(Error::Io(e)) => assert_eq!(e.kind(), std::io::ErrorKind::AlreadyExists),
        other => panic!("expected AlreadyExists, got {other:?}"),
    }
    assert_eq!(w.number(), 1);
    poisoned(w.append(2, &body(1, 0)), "append");
    poisoned(w.sync(), "sync");
    poisoned(w.rollover(3, 2), "rollover");
    // Segment 1 was synced by the rollover before the create failed.
    let r = ok(recover(&dynfs(&fs), store(), 1), "after");
    assert_eq!(seqs(&r), vec![1]);
}

/// Only names of the exact form `{n:016x}.log` are segments; other files are
/// neither read nor reported.
#[test]
fn only_exact_segment_names_count() {
    let a = vec![rec(1, 1)];
    let s1 = segment(&hdr(1, 0, 0, 1), &a);
    let other = |name: &str| (wal_dir().join(name), b"not a segment".to_vec());
    let files = vec![
        (segment_path(store(), 1), s1),
        other("00000000000000AB.log"),
        other("+000000000000002.log"),
        other("0000000000000003.log.tmp"),
        other("000000000000004.log"),
        other("00000000000000005.log"),
        other("0000000000000006.LOG"),
        other("LOCK"),
    ];
    let r = ok(
        recover(&dynfs(&build_files(&files)), store(), 0),
        "odd names",
    );
    assert_eq!(seqs(&r), vec![1]);
    assert_eq!(r.chain, vec![1]);
    assert!(r.garbage.is_empty(), "garbage {:?}", r.garbage);
}

/// A segment file named 0 is never valid: `prev = 0` means "none".
#[test]
fn segment_zero_is_garbage() {
    let s0 = segment(&hdr(0, 0, 0, 1), &[rec(1, 1)]);
    let r = ok(recover_segs(&[(0, s0)], 0), "segment 0");
    assert_eq!(r.tail, None);
    assert!(r.records.is_empty());
    assert_eq!(r.garbage, vec![0]);
}
