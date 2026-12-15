//! The reference encoder of batch bodies with op 3 (design 05 §2.1),
//! written from the spec and independent of `batch.rs`.
//!
//! ```text
//! u32 op_count, then per op:
//!   1 put:    u8 1, varint 0, varint key_len, varint value_len, key, value
//!   2 delete: u8 2, varint 0, varint key_len, key
//!   3 range:  u8 3, varint 0, varint start_len, varint end_len (0: no
//!             upper bound), start, end
//! ```

#![allow(dead_code)]

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Op {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    Range(Vec<u8>, Option<Vec<u8>>),
}

pub fn put(k: &[u8], v: &[u8]) -> Op {
    Op::Put(k.to_vec(), v.to_vec())
}

pub fn del(k: &[u8]) -> Op {
    Op::Del(k.to_vec())
}

pub fn range(s: &[u8], e: Option<&[u8]>) -> Op {
    Op::Range(s.to_vec(), e.map(<[u8]>::to_vec))
}

pub fn varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// The body of `ops`.
pub fn body(ops: &[Op]) -> Vec<u8> {
    let mut b = (ops.len() as u32).to_le_bytes().to_vec();
    for op in ops {
        match op {
            Op::Put(k, v) => {
                b.push(1);
                varint(&mut b, 0);
                varint(&mut b, k.len() as u64);
                varint(&mut b, v.len() as u64);
                b.extend_from_slice(k);
                b.extend_from_slice(v);
            }
            Op::Del(k) => {
                b.push(2);
                varint(&mut b, 0);
                varint(&mut b, k.len() as u64);
                b.extend_from_slice(k);
            }
            Op::Range(s, e) => {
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
