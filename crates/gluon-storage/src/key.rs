//! Keys, sequence numbers, entry kinds, heads and tags.

use std::cmp::Ordering;

use crate::coding::{SEED_TABLE, xxh3};

/// A sequence number. 0 is reserved and never assigned to a write, so
/// "before every write" is representable.
pub type Seq = u64;

/// Largest sequence number a write may use. Reads at `MAX_SEQ` see everything.
pub const MAX_SEQ: Seq = (1 << 56) - 1;

/// Largest key, in bytes: 1 KiB, engine-wide (decision Q1, API-12; slice
/// 033). `Db` writes, write batches, WAL records, the table builder and
/// the table reader all enforce it: a longer key is `InvalidArgument` at a
/// write and `Corruption` (or a bad WAL record) when read.
pub const MAX_KEY_LEN: usize = 1 << 10;
/// Largest value, in bytes.
pub const MAX_VALUE_LEN: usize = 64 << 20;

/// What an entry does to its key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    /// The key holds the entry's value.
    Value = 0,
    /// The key is deleted.
    Tombstone = 1,
}

impl Kind {
    /// The kind stored as `b`; `None` for any other byte.
    pub fn from_u8(b: u8) -> Option<Kind> {
        match b {
            0 => Some(Kind::Value),
            1 => Some(Kind::Tombstone),
            _ => None,
        }
    }
}

/// Order of entries everywhere in the engine: user key ascending, then
/// sequence number descending (newest version first).
#[inline]
pub fn cmp_internal(ak: &[u8], aseq: Seq, bk: &[u8], bseq: Seq) -> Ordering {
    ak.cmp(bk).then(bseq.cmp(&aseq))
}

/// Order-preserving 4-byte head of `rest` (design section 6.1): the first
/// four bytes, zero padded, read big-endian, top bit flipped so a signed
/// compare gives unsigned byte order. Returned as the `i32` lane value; its
/// little-endian bytes are what blocks store.
#[inline]
pub fn head(rest: &[u8]) -> i32 {
    // Slice 038: a fixed-size load when 4 bytes are there (a variable
    // `copy_from_slice` compiled to a libc `memmove`), a byte loop below.
    let b = match rest.first_chunk::<4>() {
        Some(b) => *b,
        None => {
            let mut b = [0u8; 4];
            for (d, s) in b.iter_mut().zip(rest) {
                *d = *s;
            }
            b
        }
    };
    (u32::from_be_bytes(b) ^ 0x8000_0000) as i32
}

/// Value of unused head lanes.
pub const HEAD_PAD: i32 = i32::MAX;

/// XXH3-64 of a user key with the table seed: filter probes and tags.
#[inline]
pub fn key_hash(key: &[u8]) -> u64 {
    xxh3(key, SEED_TABLE)
}

/// One-byte tag derived from the key hash, remixed so that a filter false
/// positive is not also likely to match a tag.
#[inline]
pub fn tag(hash: u64) -> u8 {
    (hash.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 56) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heads_preserve_order() {
        let keys: [&[u8]; 8] = [
            b"",
            b"\0",
            b"\0\0\0\0\x01",
            b"a",
            b"ab",
            b"abcd",
            b"abce",
            b"\xFF\xFF\xFF\xFF",
        ];
        for w in keys.windows(2) {
            assert!(head(w[0]) <= head(w[1]), "{:?} {:?}", w[0], w[1]);
        }
        assert_eq!(head(b"\xFF\xFF\xFF\xFF"), HEAD_PAD);
    }

    /// Slice 038: the fixed-size `head` equals the original copy-based one
    /// for every length 0..=6 and many byte patterns.
    #[test]
    fn head_fast_path_equals_the_copy() {
        fn oracle(rest: &[u8]) -> i32 {
            let mut b = [0u8; 4];
            let n = rest.len().min(4);
            b[..n].copy_from_slice(&rest[..n]);
            (u32::from_be_bytes(b) ^ 0x8000_0000) as i32
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..2000 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            let bytes = x.to_le_bytes();
            for len in 0..=6 {
                let k = &bytes[..len];
                assert_eq!(head(k), oracle(k), "{k:?}");
            }
        }
        for k in [&b""[..], b"\0", b"\xFF", b"\xFF\xFF\xFF", b"\x80\0\0\0"] {
            assert_eq!(head(k), oracle(k), "{k:?}");
        }
    }
}
