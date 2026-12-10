//! Slice 001 (WAL): tests for the maintainer decisions that
//! `tests/wal_crash.rs` leaves untested (decisions 2 to 5 in
//! `the design notes`), plus the implementer's own decisions
//! about the writer's arguments, poisoning and file names.
//!
//! Segments are built with a small encoder written from P1 here, so that a
//! header or record can carry fields a correct writer never produces (non-zero
//! flags, a wrong number) under a valid checksum.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::Error;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::wal::{Recovered, WalWriter, recover, segment_path};

const HDR: u64 = 64;
const SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");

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
        version: 1,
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

/// A record as the encoder writes it: seq, body and the flags field.
#[derive(Clone)]
struct Rec {
    seq: Seq,
    body: Vec<u8>,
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

fn rec(seq: Seq, ops: u32) -> Rec {
    Rec {
        seq,
        body: body(ops, seq as u8),
        flags: 0,
    }
}

/// A segment: header, then the records chained from the header checksum.
fn segment(h: &Hdr, recs: &[Rec]) -> Vec<u8> {
    let mut seg = encode_header(h);
    let mut link = u64::from_le_bytes(seg[56..64].try_into().unwrap());
    for r in recs {
        let mut head = (r.body.len() as u32).to_le_bytes().to_vec();
        head.extend_from_slice(&[1, 1]);
        head.extend_from_slice(&r.flags.to_le_bytes());
        head.extend_from_slice(&r.seq.to_le_bytes());
        let mut covered = head.clone();
        covered.extend_from_slice(&r.body);
        let checksum = xxh3(&covered, SEED_WAL);
        seg.extend_from_slice(&head);
        seg.extend_from_slice(&checksum.to_le_bytes());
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
            at += 32 + r.body.len() as u64;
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

fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&wal_dir()).unwrap();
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

/// Segment 1 with `a`, and segment 2 after it with `b`.
fn two_segments(a: &[Rec], b: &[Rec]) -> Vec<(u64, Vec<u8>)> {
    let first2 = a.last().map(|r| r.seq + 1).unwrap_or(1);
    vec![
        (1, segment(&hdr(1, 0, 0, 1), a)),
        (2, segment(&hdr(2, 1, len_of(a), first2), b)),
    ]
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

/// An empty tail whose header says `first_seq` = 50 raises `max_seq` to 49,
/// above every record.
#[test]
fn max_seq_includes_the_tail_header() {
    let a = vec![rec(1, 2), rec(3, 1)];
    let segs = vec![
        (1, segment(&hdr(1, 0, 0, 1), &a)),
        (2, segment(&hdr(2, 1, len_of(&a), 50), &[])),
    ];
    let r = ok(recover_segs(&segs, 1), "empty tail");
    assert_eq!(r.tail, Some((2, HDR)));
    assert_eq!(r.max_seq, 49);

    // Records above the header's first_seq win.
    let b = vec![rec(4, 2)];
    let segs = vec![
        (1, segment(&hdr(1, 0, 0, 1), &a)),
        (2, segment(&hdr(2, 1, len_of(&a), 4), &b)),
    ];
    assert_eq!(ok(recover_segs(&segs, 1), "records").max_seq, 5);

    // A non-tail header's first_seq does not count.
    let segs = vec![
        (1, segment(&hdr(1, 0, 0, 900), &[])),
        (2, segment(&hdr(2, 1, HDR, 7), &[])),
    ];
    assert_eq!(ok(recover_segs(&segs, 1), "old header").max_seq, 6);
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

    let mut bad = segment(&hdr(1, 0, 0, 100), &a);
    bad[0] ^= 1;
    let r = ok(recover_segs(&[(1, bad)], 0), "only an invalid header");
    assert_eq!((r.tail, r.max_seq), (None, 0));
    assert_eq!(r.garbage, vec![1]);
}

/// The writer's records round-trip to the same `max_seq`.
#[test]
fn max_seq_after_writing() {
    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 5).unwrap();
    w.append(5, &body(3, 1)).unwrap();
    w.append(8, &body(2, 2)).unwrap();
    w.rollover(2, 10).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "written");
    assert_eq!(seqs(&r), vec![5, 8]);
    assert_eq!(r.max_seq, 9);
}

// ---------------------------------------------------------------------------
// Decision 3: strict headers and records.
// ---------------------------------------------------------------------------

/// Header variants with a valid checksum that decision 3 makes invalid.
fn bad_headers(h: Hdr) -> Vec<(&'static str, Hdr)> {
    vec![
        ("flags 1", Hdr { flags: 1, ..h }),
        (
            "flags high bit",
            Hdr {
                flags: 1 << 31,
                ..h
            },
        ),
        ("reserved 1", Hdr { reserved: 1, ..h }),
        ("version 0", Hdr { version: 0, ..h }),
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
    ]
}

/// An invalid header on the newest segment makes it garbage.
#[test]
fn strict_header_on_the_tail_is_garbage() {
    let a = vec![rec(1, 1), rec(2, 2)];
    let b = vec![rec(4, 1)];
    for (what, h) in bad_headers(hdr(2, 1, len_of(&a), 4)) {
        let segs = vec![(1, segment(&hdr(1, 0, 0, 1), &a)), (2, segment(&h, &b))];
        let r = ok(recover_segs(&segs, 1), what);
        assert_eq!(r.records, bodies(&a), "{what}");
        assert_eq!(r.tail, Some((1, len_of(&a))), "{what}");
        assert_eq!(r.chain, vec![1], "{what}");
        assert_eq!(r.garbage, vec![2], "{what}");
    }
}

/// An invalid header on the chain is corruption.
#[test]
fn strict_header_on_the_chain_is_corruption() {
    let a = vec![rec(1, 1), rec(2, 2)];
    for (what, h) in bad_headers(hdr(1, 0, 0, 1)) {
        let segs = vec![
            (1, segment(&h, &a)),
            (2, segment(&hdr(2, 1, len_of(&a), 4), &[])),
        ];
        expect_corruption(recover_segs(&segs, 1), what);
        // With floor 0 the chain is followed to segment 1 as well.
        expect_corruption(recover_segs(&segs, 0), what);
    }
}

/// Record variants with a valid checksum and link that decision 3 makes bad.
fn bad_records(seq: Seq) -> Vec<(&'static str, Rec)> {
    vec![
        (
            "record flags 1",
            Rec {
                flags: 1,
                ..rec(seq, 1)
            },
        ),
        (
            "record flags high bit",
            Rec {
                flags: 0x8000,
                ..rec(seq, 1)
            },
        ),
        ("op count 0", rec(seq, 0)),
        (
            "body without an op count",
            Rec {
                seq,
                body: vec![1, 0],
                flags: 0,
            },
        ),
        (
            "empty body",
            Rec {
                seq,
                body: Vec::new(),
                flags: 0,
            },
        ),
    ]
}

/// A bad record ends the tail before it.
#[test]
fn strict_record_in_the_tail_ends_it() {
    let a = vec![rec(1, 1)];
    for (what, bad) in bad_records(3) {
        let b = vec![rec(2, 1), bad, rec(4, 1)];
        let r = ok(recover_segs(&two_segments(&a, &b), 1), what);
        assert_eq!(seqs(&r), vec![1, 2], "{what}");
        assert_eq!(r.tail, Some((2, ends(&b)[0])), "{what}");
        assert_eq!(r.max_seq, 2, "{what}");
    }
}

/// A bad record before the successor's prev_end is corruption.
#[test]
fn strict_record_on_the_chain_is_corruption() {
    for (what, bad) in bad_records(2) {
        let a = vec![rec(1, 1), bad, rec(3, 1)];
        expect_corruption(recover_segs(&two_segments(&a, &[]), 1), what);
    }
}

// ---------------------------------------------------------------------------
// Decision 4: ordering and floors.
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
        let s2 = segment(&hdr(2, 1, prev_end, 9), &[rec(9, 1)]);
        let segs = vec![(1, s1.clone()), (2, s2)];
        let ctx = format!("prev_end {prev_end}");
        match boundaries.iter().position(|&b| b == prev_end) {
            Some(k) => {
                let r = ok(recover_segs(&segs, 1), &ctx);
                let mut want: Vec<Seq> = a[..k].iter().map(|r| r.seq).collect();
                want.push(9);
                assert_eq!(seqs(&r), want, "{ctx}");
            }
            None => expect_corruption(recover_segs(&segs, 1), &ctx),
        }
    }
}

// ---------------------------------------------------------------------------
// Implementer decisions: writer arguments, poisoning, file names.
// ---------------------------------------------------------------------------

fn invalid_argument<T: std::fmt::Debug>(r: gluon_storage::Result<T>, ctx: &str) {
    match r {
        Err(Error::InvalidArgument(_)) => {}
        other => panic!("{ctx}: expected InvalidArgument, got {other:?}"),
    }
}

/// `append` refuses records that recovery would call bad, writes nothing, and
/// leaves the writer usable.
#[test]
fn append_rejects_records_recovery_would_reject() {
    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 1).unwrap();
    invalid_argument(w.append(1, &body(0, 0)), "op count 0");
    invalid_argument(w.append(1, &[1, 0, 0]), "short body");
    invalid_argument(w.append(1, &[]), "empty body");
    invalid_argument(w.append(0, &body(1, 0)), "seq 0");
    invalid_argument(w.append(MAX_SEQ, &body(2, 0)), "last op past MAX_SEQ");
    invalid_argument(w.append(u64::MAX, &body(2, 0)), "seq overflow");
    assert_eq!(w.len(), HDR);
    w.append(MAX_SEQ - 1, &body(2, 0)).unwrap();
    w.sync().unwrap();
    let r = ok(recover(&dynfs(&fs), store(), 1), "after rejects");
    assert_eq!(seqs(&r), vec![MAX_SEQ - 1]);
    assert_eq!(r.max_seq, MAX_SEQ);
}

/// `create` and `rollover` refuse a predecessor that does not come before.
#[test]
fn create_and_rollover_reject_bad_numbers() {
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
    let mut w = WalWriter::create(&f, store(), 3, 2, HDR, 1).unwrap();
    invalid_argument(w.rollover(3, 1), "rollover to the same number");
    invalid_argument(w.rollover(2, 1), "rollover backwards");
    w.rollover(4, 1).unwrap();
    assert_eq!(w.number(), 4);
}

/// A failed sync poisons the writer: every later call is `Poisoned`.
#[test]
fn failed_sync_poisons_the_writer() {
    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 1).unwrap();
    w.append(1, &body(1, 0)).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.sync().is_err());
    fs.set_fail_syncs(false);
    assert!(matches!(w.append(2, &body(1, 0)), Err(Error::Poisoned)));
    assert!(matches!(w.sync(), Err(Error::Poisoned)));
    assert!(matches!(w.rollover(2, 2), Err(Error::Poisoned)));
}

/// A failed append or a failed rollover poisons the writer too.
#[test]
fn failed_append_or_rollover_poisons_the_writer() {
    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 1).unwrap();
    fs.cut_power_after(0);
    assert!(w.append(1, &body(1, 0)).is_err());
    assert!(matches!(w.sync(), Err(Error::Poisoned)));

    let fs = new_fs();
    let mut w = WalWriter::create(&dynfs(&fs), store(), 1, 0, 0, 1).unwrap();
    w.append(1, &body(1, 0)).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.rollover(2, 2).is_err());
    assert_eq!(w.number(), 1);
    fs.set_fail_syncs(false);
    assert!(matches!(w.append(2, &body(1, 0)), Err(Error::Poisoned)));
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
