//! Write batches.
//!
//! A batch is kept in its WAL body encoding from the start, so committing it
//! copies no keys or values:
//!
//! ```text
//! u32 op_count
//! op_count × { u8 op, varint keyspace, varint key_len, [varint value_len], key, [value] }
//!     op: 1 put (has value), 2 delete (no value)
//! ```
//!
//! Operation `i` of a batch committed at sequence number `s` gets `s + i`, so
//! two operations on the same key in one batch have a defined order: the
//! later one wins. The batch is atomic: recovery applies all of it or none.

use crate::coding::{Reader, put_varint};
use crate::error::{Error, Result};
use crate::key::{Kind, MAX_KEY_LEN, MAX_VALUE_LEN};

const OP_PUT: u8 = 1;
const OP_DELETE: u8 = 2;

/// An atomic group of writes.
#[derive(Debug, Clone)]
pub struct WriteBatch {
    body: Vec<u8>,
    count: u32,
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
        for op in BatchIter::new(&self.body)? {
            let op = op?;
            if op.key.len() > MAX_KEY_LEN {
                return Err(Error::InvalidArgument(format!(
                    "key of {} bytes exceeds {MAX_KEY_LEN}",
                    op.key.len()
                )));
            }
            if op.value.len() > MAX_VALUE_LEN {
                return Err(Error::InvalidArgument(format!(
                    "value of {} bytes exceeds {MAX_VALUE_LEN}",
                    op.value.len()
                )));
            }
        }
        Ok(())
    }
}

/// One decoded operation.
#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchOp<'a> {
    pub kind: Kind,
    pub key: &'a [u8],
    pub value: &'a [u8],
}

/// Iterates the operations of an encoded batch body.
#[derive(Debug)]
pub(crate) struct BatchIter<'a> {
    r: Reader<'a>,
    left: u32,
}

impl<'a> BatchIter<'a> {
    pub fn new(body: &'a [u8]) -> Result<Self> {
        let mut r = Reader::new(body);
        let left = r.u32()?;
        Ok(BatchIter { r, left })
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
        let klen = self.r.varint()?;
        let (kind, vlen) = match op {
            OP_PUT => (Kind::Value, self.r.varint()?),
            OP_DELETE => (Kind::Tombstone, 0),
            _ => return Err(Error::corruption(format!("unknown batch op {op}"))),
        };
        let klen = usize::try_from(klen).map_err(|_| Error::corruption("key length"))?;
        let vlen = usize::try_from(vlen).map_err(|_| Error::corruption("value length"))?;
        let key = self.r.take(klen)?;
        let value = self.r.take(vlen)?;
        Ok(BatchOp { kind, key, value })
    }
}

impl<'a> Iterator for BatchIter<'a> {
    type Item = Result<BatchOp<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.left == 0 {
            if !self.r.is_empty() {
                self.left = u32::MAX; // report once, then stop
                return Some(Err(Error::corruption("trailing bytes in batch")));
            }
            return None;
        }
        if self.left == u32::MAX {
            return None;
        }
        self.left -= 1;
        let r = self.next_op();
        if r.is_err() {
            self.left = 0;
            self.r = Reader::new(&[]);
        }
        Some(r)
    }
}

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
            (ops[0].kind, ops[0].key, ops[0].value),
            (Kind::Value, &b"k1"[..], &b"v1"[..])
        );
        assert_eq!((ops[1].kind, ops[1].key), (Kind::Tombstone, &b"k2"[..]));
        assert_eq!(BatchIter::count(b.body()).unwrap(), 3);
    }
}
