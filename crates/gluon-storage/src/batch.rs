//! Write batches.
//!
//! A [`WriteBatch`] is committed whole or not at all, and recovery applies all
//! of it or none. Its operations take effect in the order they were added, so of
//! two operations on one key the later one wins.

// Implementation notes.
//
// A batch is kept in its WAL body encoding from the start, so committing it
// copies no keys or values:
//
// ```text
// u32 op_count
// op_count × { u8 op, varint keyspace, varint key_len, [varint value_len], key, [value] }
//     op: 1 put (has value), 2 delete (no value)
//   | { u8 op = 3, varint keyspace, varint start_len, varint end_len, start, end }
//     op: 3 range delete `[start, end)` (slice 049a, design 05 §2.1);
//     `end_len = 0` is no upper bound
// ```
//
// Op 3's limits (`start < end` when bounded, both bounds at most
// `MAX_KEY_LEN`) are `InvalidArgument`, as the key and value limits are.
// `end = Some(b"")` has no encoding of its own (`end_len = 0` is no upper
// bound): [`WriteBatch::delete_range`] records it, and
// `WriteBatch::validate` refuses the batch.
//
// Operation `i` of a batch committed at sequence number `s` gets `s + i`, so
// two operations on the same key in one batch have a defined order: the
// later one wins. The batch is atomic: recovery applies all of it or none.

use crate::coding::{Reader, put_varint};
use crate::error::{Error, Result, Unknown};
use crate::key::{Kind, MAX_KEY_LEN, MAX_VALUE_LEN};
use crate::wal::{MAX_BODY_LEN, MAX_OPS};

const OP_PUT: u8 = 1;
const OP_DELETE: u8 = 2;
/// Slice 049a: a range delete (design 05 §2.1).
const OP_RANGE: u8 = 3;

/// An atomic group of writes, committed with [`Db::write`](crate::Db::write).
/// Recovery applies all of it or none. Of two operations on one key, the later
/// one wins.
#[derive(Debug, Clone)]
pub struct WriteBatch {
    body: Vec<u8>,
    count: u32,
    /// Slice 049a: a `delete_range` with `end = Some(b"")` was added. No
    /// key sorts below the empty key, so the range is refused by
    /// [`WriteBatch::validate`] (`InvalidArgument`); the body cannot say it
    /// (`end_len = 0` is no upper bound).
    empty_end: bool,
}

impl Default for WriteBatch {
    fn default() -> Self {
        Self::new()
    }
}

impl WriteBatch {
    /// An empty batch.
    pub fn new() -> Self {
        WriteBatch {
            body: vec![0; 4],
            count: 0,
            empty_end: false,
        }
    }

    /// Sets `key` to `value`.
    pub fn put(&mut self, key: &[u8], value: &[u8]) -> &mut Self {
        self.body.push(OP_PUT);
        put_varint(&mut self.body, 0);
        put_varint(&mut self.body, key.len() as u64);
        put_varint(&mut self.body, value.len() as u64);
        self.body.extend_from_slice(key);
        self.body.extend_from_slice(value);
        self.bump();
        self
    }

    /// Deletes `key`.
    pub fn delete(&mut self, key: &[u8]) -> &mut Self {
        self.body.push(OP_DELETE);
        put_varint(&mut self.body, 0);
        put_varint(&mut self.body, key.len() as u64);
        self.body.extend_from_slice(key);
        self.bump();
        self
    }

    /// Deletes every key in `[start, end)`; `None` is no upper bound.
    /// See [`Db::delete_range`](crate::Db::delete_range) for the limits.
    ///
    /// `Db::write` refuses a batch with `end = Some(b"")`, with
    /// `InvalidArgument`: nothing sorts below the empty key.
    pub fn delete_range(&mut self, start: &[u8], end: Option<&[u8]>) -> &mut Self {
        if end.is_some_and(<[u8]>::is_empty) {
            self.empty_end = true;
        }
        let end = end.unwrap_or_default();
        self.body.push(OP_RANGE);
        put_varint(&mut self.body, 0);
        put_varint(&mut self.body, start.len() as u64);
        put_varint(&mut self.body, end.len() as u64);
        self.body.extend_from_slice(start);
        self.body.extend_from_slice(end);
        self.bump();
        self
    }

    fn bump(&mut self) {
        self.count += 1;
        self.body[..4].copy_from_slice(&self.count.to_le_bytes());
    }

    /// Number of operations.
    pub fn len(&self) -> u32 {
        self.count
    }

    /// Whether the batch has no operations.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// Encoded size in bytes.
    pub fn encoded_len(&self) -> usize {
        self.body.len()
    }

    /// The WAL body encoding.
    pub(crate) fn body(&self) -> &[u8] {
        &self.body
    }

    /// Checks limits before the batch is committed.
    pub(crate) fn validate(&self) -> Result<()> {
        if self.empty_end {
            return Err(Error::InvalidArgument(
                "delete_range with an empty end: no key sorts below the empty key".into(),
            ));
        }
        validate_body(&self.body).map(|_| ())
    }
}

/// Slice FMT-A: the first op of `body` a newer build wrote: an op this
/// build does not know, or a keyspace other than 0 (ruling 5). `None` if
/// the body is malformed before one, or has none. Only for a body whose
/// record verifies, once it was refused.
#[cold]
pub(crate) fn unknown_op(body: &[u8]) -> Option<Unknown> {
    let mut it = BatchIter::new(body).ok()?;
    while it.left > 0 {
        let mut peek = it.r.clone();
        let op = peek.u8().ok()?;
        if !(OP_PUT..=OP_RANGE).contains(&op) {
            return Some(Unknown {
                what: "WAL batch op",
                found: u64::from(op),
                supported: u64::from(OP_RANGE),
            });
        }
        let keyspace = peek.varint().ok()?;
        if keyspace != 0 {
            return Some(Unknown {
                what: "WAL batch keyspace",
                found: keyspace,
                supported: 0,
            });
        }
        it.next()?.ok()?;
    }
    None
}

/// Checks an encoded batch body: an op count, then exactly that many
/// well-formed ops within the key and value limits, and nothing after them.
/// Returns the op count (which may be 0).
///
/// Slice 033 (WAL v2 limits): the body is at most [`MAX_BODY_LEN`] bytes
/// and holds at most [`MAX_OPS`] ops, each key at most [`MAX_KEY_LEN`]
/// (1 KiB) and each value at most [`MAX_VALUE_LEN`] (64 MiB). The body and
/// op limits are checked first, so an oversized body is refused without
/// decoding it.
///
/// Slice 049a: op 3's bounds are each at most [`MAX_KEY_LEN`], and a
/// bounded range has `start < end` (design 05 §2.1); both are limits.
///
/// Limits are `InvalidArgument`; malformed bytes are `Corruption`. The WAL
/// treats either as a bad record.
pub(crate) fn validate_body(body: &[u8]) -> Result<u32> {
    if body.len() > MAX_BODY_LEN {
        return Err(Error::InvalidArgument(format!(
            "batch body of {} bytes exceeds {MAX_BODY_LEN}",
            body.len()
        )));
    }
    let count = BatchIter::count(body)?;
    if count > MAX_OPS {
        return Err(Error::InvalidArgument(format!(
            "batch of {count} ops exceeds {MAX_OPS}"
        )));
    }
    for op in BatchIter::new(body)? {
        match op? {
            BatchOp::Point { key, value, .. } => {
                if key.len() > MAX_KEY_LEN {
                    return Err(Error::InvalidArgument(format!(
                        "key of {} bytes exceeds {MAX_KEY_LEN}",
                        key.len()
                    )));
                }
                if value.len() > MAX_VALUE_LEN {
                    return Err(Error::InvalidArgument(format!(
                        "value of {} bytes exceeds {MAX_VALUE_LEN}",
                        value.len()
                    )));
                }
            }
            BatchOp::Range { start, end } => {
                let end_len = end.map_or(0, <[u8]>::len);
                if start.len() > MAX_KEY_LEN || end_len > MAX_KEY_LEN {
                    return Err(Error::InvalidArgument(format!(
                        "range bound of {} bytes exceeds {MAX_KEY_LEN}",
                        start.len().max(end_len)
                    )));
                }
                if end.is_some_and(|e| start >= e) {
                    return Err(Error::InvalidArgument(
                        "range delete whose start is not below its end".into(),
                    ));
                }
            }
        }
    }
    Ok(count)
}

/// One decoded operation (slice 049a, decision 4): a point op (1 or 2),
/// or a range delete (op 3).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchOp<'a> {
    Point {
        kind: Kind,
        key: &'a [u8],
        value: &'a [u8],
    },
    Range {
        start: &'a [u8],
        end: Option<&'a [u8]>,
    },
}

/// Iterates the operations of an encoded batch body.
#[derive(Debug)]
pub(crate) struct BatchIter<'a> {
    r: Reader<'a>,
    left: u32,
    /// Set after the last op, or after the first error: nothing more to yield.
    done: bool,
}

impl<'a> BatchIter<'a> {
    pub fn new(body: &'a [u8]) -> Result<Self> {
        let mut r = Reader::new(body);
        let left = r.u32()?;
        Ok(BatchIter {
            r,
            left,
            done: false,
        })
    }

    /// Operation count from the header.
    pub fn count(body: &[u8]) -> Result<u32> {
        Reader::new(body).u32()
    }

    fn next_op(&mut self) -> Result<BatchOp<'a>> {
        let op = self.r.u8()?;
        let keyspace = self.r.varint()?;
        if keyspace != 0 {
            return Err(Error::corruption("unknown keyspace id in batch"));
        }
        let len = |v: u64, what: &str| usize::try_from(v).map_err(|_| Error::corruption(what));
        let klen = self.r.varint()?;
        let (kind, vlen) = match op {
            OP_PUT => (Kind::Value, self.r.varint()?),
            OP_DELETE => (Kind::Tombstone, 0),
            OP_RANGE => {
                // `klen` is `start_len`; then `end_len` (0: unbounded).
                let elen = self.r.varint()?;
                let start = self.r.take(len(klen, "range start length")?)?;
                let end = self.r.take(len(elen, "range end length")?)?;
                return Ok(BatchOp::Range {
                    start,
                    end: (elen > 0).then_some(end),
                });
            }
            _ => return Err(Error::corruption(format!("unknown batch op {op}"))),
        };
        let key = self.r.take(len(klen, "key length")?)?;
        let value = self.r.take(len(vlen, "value length")?)?;
        Ok(BatchOp::Point { kind, key, value })
    }
}

impl<'a> Iterator for BatchIter<'a> {
    type Item = Result<BatchOp<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }
        if self.left == 0 {
            self.done = true;
            if !self.r.is_empty() {
                return Some(Err(Error::corruption("trailing bytes in batch")));
            }
            return None;
        }
        self.left -= 1;
        let r = self.next_op();
        if r.is_err() {
            self.done = true;
        }
        Some(r)
    }
}

#[cfg(test)]
mod rdel_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let mut b = WriteBatch::new();
        b.put(b"k1", b"v1").delete(b"k2").put(b"", b"");
        let ops: Vec<_> = BatchIter::new(b.body())
            .unwrap()
            .map(|o| o.unwrap())
            .collect();
        assert_eq!(ops.len(), 3);
        assert_eq!(
            ops[0],
            BatchOp::Point {
                kind: Kind::Value,
                key: b"k1",
                value: b"v1"
            }
        );
        assert!(matches!(
            ops[1],
            BatchOp::Point {
                kind: Kind::Tombstone,
                key: b"k2",
                ..
            }
        ));
        assert_eq!(BatchIter::count(b.body()).unwrap(), 3);
    }

    /// Review round 1, decision 8: a count of `u32::MAX` is a count, not the
    /// iterator's "done" state, so a body that claims it and has no ops is an
    /// error rather than an empty batch.
    #[test]
    fn count_u32_max_is_not_a_sentinel() {
        let body = u32::MAX.to_le_bytes();
        let first = BatchIter::new(&body).unwrap().next();
        assert!(matches!(first, Some(Err(_))), "got {first:?}");
        assert!(validate_body(&body).is_err());

        let mut body = u32::MAX.to_le_bytes().to_vec();
        body.extend_from_slice(&[OP_DELETE, 0, 1, b'k']);
        let ops: Vec<_> = BatchIter::new(&body).unwrap().collect();
        assert_eq!(ops.len(), 2, "one op, then the error for the second");
        assert!(ops[0].is_ok() && ops[1].is_err());
        assert!(validate_body(&body).is_err());
    }

    /// The iterator stops after reporting trailing bytes once.
    #[test]
    fn trailing_bytes_are_reported_once() {
        let mut b = WriteBatch::new();
        b.delete(b"k");
        let mut body = b.body().to_vec();
        body.push(0);
        let ops: Vec<_> = BatchIter::new(&body).unwrap().collect();
        assert_eq!(ops.len(), 2);
        assert!(ops[0].is_ok() && ops[1].is_err());
    }

    /// `validate_body`: exactly `count` well-formed ops within the limits,
    /// nothing after them.
    #[test]
    fn validate_body_checks_structure_and_limits() {
        let mut b = WriteBatch::new();
        b.put(b"k", b"v").delete(b"");
        assert_eq!(validate_body(b.body()).unwrap(), 2);
        assert_eq!(validate_body(&0u32.to_le_bytes()).unwrap(), 0);

        let bad = |body: Vec<u8>, what: &str| {
            assert!(validate_body(&body).is_err(), "{what}");
        };
        bad(Vec::new(), "no count");
        bad(vec![1, 0, 0], "short count");
        let mut more = b.body().to_vec();
        more[0] = 3;
        bad(more, "count above the ops");
        let mut fewer = b.body().to_vec();
        fewer[0] = 1;
        bad(fewer, "count below the ops (trailing bytes)");
        let mut trailing = b.body().to_vec();
        trailing.push(0);
        bad(trailing, "trailing byte");
        bad(vec![1, 0, 0, 0, OP_DELETE, 1, 0], "keyspace 1");
        bad(vec![1, 0, 0, 0, 9, 0, 0], "unknown op");
        bad(
            vec![1, 0, 0, 0, OP_DELETE, 0, 0x80, 0x00],
            "non-canonical varint",
        );
        bad(
            vec![1, 0, 0, 0, OP_PUT, 0, 1, 5, b'k', 1],
            "value cut short",
        );

        let mut big_key = WriteBatch::new();
        big_key.delete(&vec![0; MAX_KEY_LEN + 1]);
        bad(big_key.body().to_vec(), "key over the limit");
        let mut max_key = WriteBatch::new();
        max_key.delete(&vec![0; MAX_KEY_LEN]);
        assert_eq!(validate_body(max_key.body()).unwrap(), 1);
    }
}
