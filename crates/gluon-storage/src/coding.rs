//! Byte encoding shared by every persisted format.
//!
//! Portability rule: every integer is little-endian at a fixed width or a
//! canonical LEB128 varint; nothing depends on `usize`, host byte order or
//! struct layout. Every persisted hash is XXH3-64 with one of the fixed seeds
//! below.

use crate::error::{Error, Result};

const fn seed(s: &[u8; 8]) -> u64 {
    u64::from_le_bytes(*s)
}

/// Filter hashes and block tags.
pub const SEED_TABLE: u64 = seed(b"GLNTABLE");
/// WAL segment headers and records.
pub const SEED_WAL: u64 = seed(b"GLN-WAL-");
/// WAL v2 record header check (`head_check`, slice 033): the low 32 bits
/// of XXH3-64 over the record header's first 20 bytes (`0x00..0x14`).
pub const SEED_WAL_HEAD: u64 = seed(b"GLN-WALH");
/// Tables, manifest and `CURRENT`.
pub const SEED_FILE: u64 = seed(b"GLNFILE-");

/// XXH3-64 of `bytes` with `seed`.
#[inline]
pub fn xxh3(bytes: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(bytes, seed)
}

/// XXH3-64 over the concatenation of `parts`, without copying.
pub fn xxh3_parts(parts: &[&[u8]], seed: u64) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::with_seed(seed);
    for p in parts {
        h.update(p);
    }
    h.digest()
}

pub fn put_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
pub fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Unsigned LEB128.
pub fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// Bytes `put_varint` would write for `v`.
pub fn varint_len(mut v: u64) -> usize {
    let mut n = 1;
    while v >= 0x80 {
        v >>= 7;
        n += 1;
    }
    n
}

pub fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    put_varint(out, b.len() as u64);
    out.extend_from_slice(b);
}

pub fn get_u16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
pub fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().expect("4 bytes"))
}
pub fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().expect("8 bytes"))
}

/// A bounds-checked cursor over persisted bytes. Every read returns
/// `Corruption` instead of panicking on short or malformed input.
#[derive(Debug, Clone)]
pub struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Reader { buf, pos: 0 }
    }

    pub fn is_empty(&self) -> bool {
        self.pos >= self.buf.len()
    }

    pub fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| Error::corruption("truncated field"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    pub fn u32(&mut self) -> Result<u32> {
        Ok(get_u32(self.take(4)?, 0))
    }
    pub fn u64(&mut self) -> Result<u64> {
        Ok(get_u64(self.take(8)?, 0))
    }

    /// Canonical LEB128: at most 10 bytes, no redundant trailing zero groups,
    /// no overflow. Non-canonical encodings are corruption, so that one value
    /// has exactly one byte representation.
    pub fn varint(&mut self) -> Result<u64> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.u8()?;
            let bits = u64::from(b & 0x7F);
            if i == 9 && b > 1 {
                return Err(Error::corruption("varint overflow"));
            }
            v |= bits << (7 * i);
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err(Error::corruption("non-canonical varint"));
                }
                return Ok(v);
            }
        }
        Err(Error::corruption("varint too long"))
    }

    pub fn bytes(&mut self) -> Result<&'a [u8]> {
        let n = self.varint()?;
        let n = usize::try_from(n).map_err(|_| Error::corruption("length overflow"))?;
        self.take(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn varint_round_trip_and_canonical() {
        for v in [0u64, 1, 127, 128, 300, 1 << 35, u64::MAX] {
            let mut b = Vec::new();
            put_varint(&mut b, v);
            assert_eq!(b.len(), varint_len(v));
            let mut r = Reader::new(&b);
            assert_eq!(r.varint().unwrap(), v);
            assert!(r.is_empty());
        }
        // 0 encoded in two bytes is rejected.
        assert!(Reader::new(&[0x80, 0x00]).varint().is_err());
        // 11 bytes is rejected.
        assert!(Reader::new(&[0xFF; 11]).varint().is_err());
    }

    #[test]
    fn seeds_are_ascii() {
        assert_eq!(SEED_WAL.to_le_bytes(), *b"GLN-WAL-");
        // Slice 033: the WAL v2 `head_check` seed, which the golden vectors
        // in `tests/wal_v2.rs` pin.
        assert_eq!(SEED_WAL_HEAD.to_le_bytes(), *b"GLN-WALH");
    }
}
