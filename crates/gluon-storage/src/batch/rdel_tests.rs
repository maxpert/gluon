//! Slice 049a, acceptance §4.1 at the unit level (`--lib batch::`): batch
//! op 3 (design 05 §2.1).
//!
//! ```text
//! u8 op = 3, varint keyspace = 0, varint start_len 0..=1,024,
//! varint end_len 0..=1,024 (0: no upper bound), start, end
//! ```
//!
//! The reference encoder below is written from §2.1, not from `batch.rs`.
//! Limits (`start >= end`, a bound above 1,024 bytes, `end = Some("")`) are
//! `InvalidArgument`; malformed bytes (op 4, a non-canonical varint,
//! keyspace 1, a body cut inside an op 3) are `Corruption`.
//!
//! **Ambiguity noted** (the slice and §2.1 leave it open): `end =
//! Some(b"")` has no encoding of its own (`end_len = 0` means unbounded).
//! These tests require only that a batch built with it is refused by
//! `WriteBatch::validate` with `InvalidArgument`, wherever the batch
//! remembers it.

use super::*;
use crate::wal::MAX_OPS;

/// One op of the reference encoder.
#[derive(Debug, Clone)]
enum R {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    Range(Vec<u8>, Option<Vec<u8>>),
}

fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The body of `ops`, from §2.1 and the batch module docs.
fn reference(ops: &[R]) -> Vec<u8> {
    let mut b = (ops.len() as u32).to_le_bytes().to_vec();
    for op in ops {
        match op {
            R::Put(k, v) => {
                b.push(1);
                varint(&mut b, 0);
                varint(&mut b, k.len() as u64);
                varint(&mut b, v.len() as u64);
                b.extend_from_slice(k);
                b.extend_from_slice(v);
            }
            R::Del(k) => {
                b.push(2);
                varint(&mut b, 0);
                varint(&mut b, k.len() as u64);
                b.extend_from_slice(k);
            }
            R::Range(s, e) => {
                b.push(3);
                varint(&mut b, 0);
                varint(&mut b, s.len() as u64);
                varint(&mut b, e.as_ref().map_or(0, |e| e.len() as u64));
                b.extend_from_slice(s);
                if let Some(e) = e {
                    b.extend_from_slice(e);
                }
            }
        }
    }
    b
}

fn range(s: &[u8], e: Option<&[u8]>) -> R {
    R::Range(s.to_vec(), e.map(<[u8]>::to_vec))
}

fn is_invalid(r: &Result<u32>) -> bool {
    matches!(r, Err(Error::InvalidArgument(_)))
}

fn is_corrupt(r: &Result<u32>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// Round trip: `put`, a bounded and an unbounded `delete_range`, a
/// `delete`, and `delete_range(b"", None)`, in order, as `Point` and
/// `Range`; `len()` counts each op once; the bytes are the reference's.
#[test]
fn op3_round_trip_matches_reference() {
    let mut b = WriteBatch::new();
    b.put(b"p", b"v")
        .delete_range(b"a", Some(b"c"))
        .delete_range(&[0xFF; 3], None)
        .delete(b"d")
        .delete_range(b"", None);
    assert_eq!(b.len(), 5, "each op counts once");
    let want = reference(&[
        R::Put(b"p".to_vec(), b"v".to_vec()),
        range(b"a", Some(b"c")),
        range(&[0xFF; 3], None),
        R::Del(b"d".to_vec()),
        range(b"", None),
    ]);
    assert_eq!(b.body(), &want[..], "the body is §2.1's encoding");
    assert_eq!(b.encoded_len(), want.len());
    let ops: Vec<BatchOp<'_>> = BatchIter::new(b.body())
        .unwrap()
        .map(|o| o.unwrap())
        .collect();
    assert_eq!(
        ops,
        vec![
            BatchOp::Point {
                kind: Kind::Value,
                key: b"p",
                value: b"v"
            },
            BatchOp::Range {
                start: b"a",
                end: Some(b"c")
            },
            BatchOp::Range {
                start: &[0xFF; 3],
                end: None
            },
            BatchOp::Point {
                kind: Kind::Tombstone,
                key: b"d",
                value: b""
            },
            BatchOp::Range {
                start: b"",
                end: None
            },
        ]
    );
    assert_eq!(validate_body(b.body()).unwrap(), 5);
    assert!(b.validate().is_ok());
}

/// The reference encoder's own bytes for one op 3 (pins §2.1's field order
/// before the engine is involved).
#[test]
fn op3_reference_bytes_are_pinned() {
    assert_eq!(
        reference(&[range(b"ab", Some(b"c"))]),
        vec![1, 0, 0, 0, 3, 0, 2, 1, b'a', b'b', b'c']
    );
    assert_eq!(reference(&[range(b"", None)]), vec![1, 0, 0, 0, 3, 0, 0, 0]);
}

/// Accepted: 1,024-byte start and end, and an empty start.
#[test]
fn op3_accepts_the_limits() {
    let mut e = vec![0xFF; 1024];
    let s = vec![0xFF; 1023];
    let mut b = WriteBatch::new();
    b.delete_range(&s, Some(&e));
    assert_eq!(validate_body(b.body()).unwrap(), 1, "1,024-byte end");
    let mut b = WriteBatch::new();
    let s1024 = vec![0x00; 1024];
    b.delete_range(&s1024, Some(&e));
    assert_eq!(validate_body(b.body()).unwrap(), 1, "1,024-byte start");
    let mut b = WriteBatch::new();
    b.delete_range(&s1024, None);
    assert_eq!(
        validate_body(b.body()).unwrap(),
        1,
        "1,024-byte start, unbounded"
    );
    let mut b = WriteBatch::new();
    b.delete_range(b"", Some(b"\x00"));
    assert_eq!(validate_body(b.body()).unwrap(), 1, "empty start");
    e.truncate(1);
    for body in [
        reference(&[range(&s1024, Some(&[0xFF; 1024]))]),
        reference(&[range(b"", Some(&e))]),
        reference(&[range(b"", None)]),
    ] {
        assert_eq!(validate_body(&body).unwrap(), 1);
    }
}

/// Refused as limits (`InvalidArgument`): `start = end`, `start > end`,
/// `end = Some(b"")`, and a 1,025-byte start or end.
#[test]
fn op3_limits_are_invalid_argument() {
    let k1025 = vec![0x61; 1025];
    let cases: Vec<(&str, R)> = vec![
        ("start = end", range(b"k", Some(b"k"))),
        ("start = end, both empty-ish", range(b"\x00", Some(b"\x00"))),
        ("start > end", range(b"z", Some(b"a"))),
        ("start > end (prefix)", range(b"ab", Some(b"a"))),
        ("1,025-byte start", range(&k1025, Some(&[0xFF; 1026]))),
        ("1,025-byte start, unbounded", range(&k1025, None)),
        ("1,025-byte end", range(b"a", Some(&k1025))),
    ];
    for (what, op) in cases {
        let body = reference(std::slice::from_ref(&op));
        let r = validate_body(&body);
        assert!(is_invalid(&r), "{what}: reference body: {r:?}");
        let mut b = WriteBatch::new();
        let R::Range(s, e) = &op else { unreachable!() };
        b.delete_range(s, e.as_deref());
        let r = b.validate();
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{what}: WriteBatch::validate: {r:?}"
        );
        // Beside valid ops, the batch is still refused.
        let mut b = WriteBatch::new();
        b.put(b"x", b"y").delete_range(s, e.as_deref()).delete(b"x");
        assert!(
            matches!(b.validate(), Err(Error::InvalidArgument(_))),
            "{what}: beside puts"
        );
    }
    // `end = Some(b"")`: no start is below the empty key.
    for s in [&b""[..], b"a", &[0xFF; 4]] {
        let mut b = WriteBatch::new();
        b.delete_range(s, Some(b""));
        let r = b.validate();
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "end = Some(\"\") with start {s:02x?}: {r:?}"
        );
    }
}

/// Refused as malformed bytes (`Corruption`): op 4, non-canonical
/// `start_len`, `end_len` and keyspace varints, keyspace 1, and a body cut
/// inside an op 3 (at every byte).
#[test]
fn op3_malformed_bytes_are_corruption() {
    let one = |op: &[u8]| {
        let mut b = 1u32.to_le_bytes().to_vec();
        b.extend_from_slice(op);
        b
    };
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("op 4", one(&[4, 0, 1, 1, b'a', b'b'])),
        ("op 4, empty", one(&[4, 0, 0, 0])),
        ("op 255", one(&[0xFF, 0, 0, 0])),
        (
            "non-canonical start_len",
            one(&[3, 0, 0x81, 0x00, 1, b'a', b'b']),
        ),
        (
            "non-canonical end_len",
            one(&[3, 0, 1, 0x81, 0x00, b'a', b'b']),
        ),
        ("non-canonical end_len 0", one(&[3, 0, 1, 0x80, 0x00, b'a'])),
        (
            "non-canonical keyspace",
            one(&[3, 0x80, 0x00, 1, 1, b'a', b'b']),
        ),
        ("keyspace 1", one(&[3, 1, 1, 1, b'a', b'b'])),
        ("trailing byte after op 3", {
            let mut b = one(&[3, 0, 1, 1, b'a', b'b']);
            b.push(0);
            b
        }),
    ];
    for (what, body) in cases {
        let r = validate_body(&body);
        assert!(is_corrupt(&r), "{what}: {r:?}");
        let it: Vec<_> = BatchIter::new(&body).unwrap().collect();
        assert!(
            it.iter().any(|o| o.is_err()),
            "{what}: BatchIter yields an error"
        );
    }
    // Control: the same op, well formed, is accepted.
    assert_eq!(validate_body(&one(&[3, 0, 1, 1, b'a', b'b'])).unwrap(), 1);

    // Cut inside an op 3: every proper prefix of the body after the count.
    let mut b = WriteBatch::new();
    b.put(b"k", b"v").delete_range(b"abc", Some(b"abd"));
    let body = b.body().to_vec();
    let op3_at = reference(&[R::Put(b"k".to_vec(), b"v".to_vec())]).len();
    for cut in op3_at..body.len() {
        let r = validate_body(&body[..cut]);
        assert!(is_corrupt(&r), "cut at {cut} of {}: {r:?}", body.len());
    }
    let mut b = WriteBatch::new();
    b.delete_range(&[0x61; 300], None);
    let body = b.body().to_vec();
    for cut in 4..body.len() {
        let r = validate_body(&body[..cut]);
        assert!(is_corrupt(&r), "unbounded: cut at {cut}: {r:?}");
    }
}

/// Op 3 counts as one op for `MAX_OPS`: `MAX_OPS` range ops are accepted,
/// one more is `InvalidArgument`.
#[test]
fn op3_counts_once_for_max_ops() {
    let mut b = WriteBatch::new();
    for _ in 0..MAX_OPS {
        b.delete_range(b"", None);
    }
    assert_eq!(b.len(), MAX_OPS);
    assert_eq!(validate_body(b.body()).unwrap(), MAX_OPS);
    b.delete_range(b"", None);
    let r = validate_body(b.body());
    assert!(is_invalid(&r), "MAX_OPS + 1: {r:?}");
}

/// Point ops decode as before: a batch without op 3 is byte-identical to
/// `main`'s encoding and decodes to `Point` only.
#[test]
fn batches_without_op3_are_unchanged() {
    let mut b = WriteBatch::new();
    b.put(b"", b"").delete(&[0xFF; 1024]).put(b"k", &[7; 100]);
    let want = reference(&[
        R::Put(Vec::new(), Vec::new()),
        R::Del(vec![0xFF; 1024]),
        R::Put(b"k".to_vec(), vec![7; 100]),
    ]);
    assert_eq!(b.body(), &want[..]);
    for op in BatchIter::new(b.body()).unwrap() {
        assert!(matches!(op.unwrap(), BatchOp::Point { .. }));
    }
}
