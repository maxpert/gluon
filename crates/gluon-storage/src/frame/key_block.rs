//! The key block of a frame: the key, sequence number, kind, value length and
//! packed length of each row, in columns, the first bytes of the keys in planes.
//!
//! The same form, without the packed lengths, is the first part of an entry of
//! the block cache: the rows of one value block, then its unpacked bytes.
//!
//! [`KeyBlock`] checks and reads one; [`super::encode`] writes one.

use std::cmp::Ordering;
use std::ops::Range;

use gluon_simd::Kernels;

use crate::coding::{get_u16, get_u64};
use crate::error::{Error, Result};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, MAX_VALUE_LEN, Seq};
use crate::page::PAGE_SIZE;

use super::header::Head;
use super::value::{EndValue, is_cut};
use super::{MAX_BLOCKS, MAX_ROWS, SHARE, corrupt};

/// Bytes in front of the prefix.
pub(crate) const HEAD: usize = 20;
/// The most key planes. Bytes of longer rests lie in the tails.
pub(crate) const PLANES: usize = 32;
/// Bits of the flags: there is a column of key lengths; it has 2 bytes a row, not
/// one; there is a column of kinds.
pub(crate) const LENGTHS: u8 = 1;
pub(crate) const LENGTHS_2: u8 = 2;
pub(crate) const KINDS: u8 = 4;
/// Bits of a kind: the row is a delete; it has the key of the row before it.
pub(crate) const DELETE: u8 = 1;
pub(crate) const SAME_KEY: u8 = 2;

/// What a key block says about a row besides its key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RowInfo {
    pub seq: Seq,
    pub delete: bool,
    /// The row before it in its frame has the same key. For the first row of an
    /// entry that row is in another one.
    pub same_key: bool,
    /// Bytes of its value.
    pub raw: u32,
    /// Its value is the end value of the frame.
    pub end_value: bool,
}

/// A value block, and where a row's value lies in it. The rows of a block are
/// those of its cache entry: rows without bytes, and the row of an end value, go
/// with the block before them, or with block 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct BlockAt {
    /// Its number in the frame; 0 in an entry.
    pub no: usize,
    pub rows: Range<usize>,
    /// Where its stored bytes start: in a frame counted from the start of the
    /// first page, in an entry from the start of the value bytes.
    pub at: usize,
    /// Stored bytes; `raw` if it is not packed. 0 for a frame that has no block.
    pub stored: usize,
    /// Unpacked bytes.
    pub raw: usize,
    /// Where the row's value starts in the unpacked bytes.
    pub offset: usize,
}

/// A key block, unpacked: its columns.
///
/// ```text
/// 0   u8   n, rows, 1..=255
/// 1   u8   W, key planes: min(R, 32)
/// 2   u16  length of the prefix that all keys share
/// 4   u16  R, the longest rest: a key without the prefix
/// 6   u8   flags: LENGTHS, LENGTHS_2, KINDS
/// 7   u8   L, bytes of a value length, 0..=4
/// 8   u8   S, bytes of a sequence number difference, 0..=7
/// 9   u8   0
/// 10  u16  bytes of all key tails
/// 12  u64  the smallest sequence number
/// 20       prefix
///          W x n    key planes: byte 0 of each rest, then byte 1; 0 behind its end
///          n, 2 x n length of each rest, if LENGTHS; 2 bytes in planes
///          key tails: the bytes of each rest behind the first 32
///          L x n    value lengths, in planes, low bytes first
///          S x n    sequence numbers less the smallest, in planes
///          n        kinds, if KINDS
///          2 x c    packed lengths, low bytes, then high bytes
/// ```
///
/// `c` is `n`, or one less if the last value is cut. An entry of the cache has no
/// packed lengths. Rows are ordered by key, then from the newest version to the
/// oldest.
#[derive(Debug, Clone, Copy)]
pub(crate) struct KeyBlock<'a> {
    n: usize,
    prefix: &'a [u8],
    /// The longest rest.
    rest: usize,
    planes: &'a [u8],
    /// Bytes of a key length: 0, 1 or 2.
    len_width: usize,
    lens: &'a [u8],
    tails: &'a [u8],
    raws: &'a [u8],
    seqs: &'a [u8],
    min_seq: Seq,
    /// Empty if there are none.
    kinds: &'a [u8],
    /// The packed lengths; empty in an entry.
    stored: &'a [u8],
    /// Where block 0 starts.
    values_at: usize,
    /// Blocks, without the end value.
    blocks: usize,
    /// Where the end value starts, if the last row has one.
    end_at: Option<usize>,
    /// The packed length of an end value that is not cut.
    end_len: [u16; 1],
    dict: u8,
}

/// What [`KeyBlock`] knows of its bytes, without them: a walk keeps it from row to
/// row.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    n: usize,
    prefix: usize,
    rest: usize,
    planes: usize,
    len_width: usize,
    tails: usize,
    raws: usize,
    seqs: usize,
    kinds: usize,
    stored: usize,
    min_seq: Seq,
    values_at: usize,
    blocks: usize,
    end_at: Option<usize>,
    end_len: [u16; 1],
    dict: u8,
}

impl Shape {
    pub(crate) fn rows(&self) -> usize {
        self.n
    }

    /// The packed length of an end value that is not cut.
    pub(crate) fn end_len(&self) -> &[u16] {
        &self.end_len
    }

    /// The key block at the start of `b`, whose shape this is.
    #[inline]
    pub(crate) fn over<'a>(&self, mut b: &'a [u8]) -> Result<KeyBlock<'a>> {
        let mut take = |len: usize| {
            let (part, left) = b
                .split_at_checked(len)
                .ok_or_else(|| corrupt("a key block that is not whole"))?;
            b = left;
            Ok::<_, Error>(part)
        };
        take(HEAD)?;
        Ok(KeyBlock {
            n: self.n,
            prefix: take(self.prefix)?,
            rest: self.rest,
            planes: take(self.planes)?,
            len_width: self.len_width,
            lens: take(self.len_width * self.n)?,
            tails: take(self.tails)?,
            raws: take(self.raws)?,
            seqs: take(self.seqs)?,
            min_seq: self.min_seq,
            kinds: take(self.kinds)?,
            stored: take(self.stored)?,
            values_at: self.values_at,
            blocks: self.blocks,
            end_at: self.end_at,
            end_len: self.end_len,
            dict: self.dict,
        })
    }
}

/// Row `i` of `n` in a column of planes, the lowest byte first.
#[inline]
fn get(planes: &[u8], n: usize, i: usize) -> u64 {
    let bytes = planes.iter().skip(i).step_by(n);
    (0..)
        .zip(bytes)
        .fold(0, |v, (b, &x)| v | u64::from(x) << (8 * b))
}

/// The sum of `rows` in such a column of lengths. One simple loop for each plane,
/// which the compiler turns into vectors.
#[inline]
fn sum(planes: &[u8], n: usize, rows: Range<usize>) -> usize {
    (0..)
        .zip(planes.chunks_exact(n))
        .map(|(b, p)| {
            p[rows.clone()]
                .iter()
                .map(|&x| usize::from(x))
                .sum::<usize>()
                << (8 * b)
        })
        .sum()
}

impl<'a> KeyBlock<'a> {
    /// The key block of the frame with header `head`: `b`, all of it. Every rule
    /// is checked.
    pub(crate) fn parse(b: &'a [u8], head: &Head) -> Result<KeyBlock<'a>> {
        let kb = KeyBlock::parse_known(b, head)?;
        kb.check()?;
        Ok(kb)
    }

    /// The same, for bytes that [`KeyBlock::parse`] has checked before.
    pub(crate) fn parse_known(b: &'a [u8], head: &Head) -> Result<KeyBlock<'a>> {
        let (mut kb, stored) = KeyBlock::columns(b)?;
        let last = kb.raw(kb.n - 1) as usize;
        let c = kb.n - usize::from(is_cut(last));
        if stored.len() != 2 * c {
            return Err(corrupt("a key block of another length than its head says"));
        }
        kb.stored = stored;
        kb.values_at = head.values_at;
        kb.dict = head.dict;
        let (low, high) = stored.split_at(c);
        kb.blocks = low.iter().zip(high).filter(|&(l, h)| l | h != 0).count();
        let end = head.values_at + if c > 0 { sum(stored, c, 0..c) } else { 0 };
        if c < kb.n {
            kb.end_at = Some(end);
        } else if end > PAGE_SIZE && last > 0 {
            let len = kb.stored(c - 1);
            kb.end_len = [len as u16];
            kb.end_at = Some(end - len);
            kb.blocks = kb.blocks.saturating_sub(1);
        }
        Ok(kb)
    }

    /// The key block at the start of the cache entry `b`, and the value bytes
    /// behind it: all others of `b`. [`KeyBlock::slice`] wrote it, so its rows are
    /// not checked again.
    pub(crate) fn parse_entry(b: &'a [u8]) -> Result<(KeyBlock<'a>, &'a [u8])> {
        let (mut kb, values) = KeyBlock::columns(b)?;
        let all = sum(kb.raws, kb.n, 0..kb.n);
        if values.len() != all {
            // The value of the last row is not here.
            if values.len() + kb.raw(kb.n - 1) as usize != all {
                return Err(corrupt("an entry of another length than its rows"));
            }
            kb.end_at = Some(values.len());
        }
        kb.blocks = usize::from(!values.is_empty());
        Ok((kb, values))
    }

    /// The key block, and its bytes, in the cache entry `b` that
    /// [`KeyBlock::keys_entry`] wrote. No value can be read with it.
    pub(crate) fn parse_keys(b: &'a [u8]) -> Result<(KeyBlock<'a>, &'a [u8])> {
        let (keys, at) = b
            .split_last_chunk()
            .ok_or_else(|| corrupt("an entry of keys that is not whole"))?;
        let head = Head {
            sum: 0,
            dict: 0,
            values_at: u16::from_le_bytes(*at).into(),
        };
        Ok((KeyBlock::parse_known(keys, &head)?, keys))
    }

    /// Appends the cache entry of a frame's keys alone: its key block `b`, unpacked and
    /// checked, and where its first value block starts, which tells its blocks from an
    /// end value.
    pub(crate) fn keys_entry(b: &[u8], head: &Head, out: &mut Vec<u8>) {
        out.extend_from_slice(b);
        // Within a page.
        out.extend_from_slice(&(head.values_at as u16).to_le_bytes());
    }

    /// The columns up to the kinds, and what lies behind them.
    fn columns(b: &'a [u8]) -> Result<(KeyBlock<'a>, &'a [u8])> {
        let short = || corrupt("a key block of another length than its head says");
        let (h, mut b) = b.split_at_checked(HEAD).ok_or_else(short)?;
        let (n, w, flags) = (usize::from(h[0]), usize::from(h[1]), h[6]);
        let (prefix, rest) = (usize::from(get_u16(h, 2)), usize::from(get_u16(h, 4)));
        let (l, s) = (usize::from(h[7]), usize::from(h[8]));
        if n == 0 {
            return Err(corrupt("a key block without rows"));
        }
        if flags & !(LENGTHS | LENGTHS_2 | KINDS) != 0
            || flags & (LENGTHS | LENGTHS_2) == LENGTHS_2
            || h[9] != 0
        {
            return Err(corrupt("unknown bits of a key block"));
        }
        if prefix + rest > MAX_KEY_LEN || w != rest.min(PLANES) || l > 4 || s > 7 {
            return Err(corrupt("a length in the head of a key block"));
        }
        let len_width = match flags & (LENGTHS | LENGTHS_2) {
            0 => 0,
            LENGTHS => 1,
            _ => 2,
        };
        let mut take = |len: usize| {
            let (part, left) = b.split_at_checked(len).ok_or_else(short)?;
            b = left;
            Ok::<_, Error>(part)
        };
        let kb = KeyBlock {
            n,
            prefix: take(prefix)?,
            rest,
            planes: take(w * n)?,
            len_width,
            lens: take(len_width * n)?,
            tails: take(get_u16(h, 10).into())?,
            raws: take(l * n)?,
            seqs: take(s * n)?,
            min_seq: get_u64(h, 12),
            kinds: take(if flags & KINDS != 0 { n } else { 0 })?,
            stored: &[],
            values_at: 0,
            blocks: 0,
            end_at: None,
            end_len: [0],
            dict: 0,
        };
        Ok((kb, b))
    }

    /// The rules for the rows of a frame.
    fn check(&self) -> Result<()> {
        self.check_keys()?;
        let bad = |m: &str| Err(corrupt(m));
        let n = self.n;
        if self.min_seq > MAX_SEQ || (0..n).any(|i| self.seq(i) > MAX_SEQ) {
            return bad("a sequence number above the largest");
        }
        if self.blocks > MAX_BLOCKS {
            return bad("too many blocks");
        }
        // The rows with bytes of the open block, and its unpacked and packed
        // bytes.
        let (mut rows, mut raw, mut stored, mut at) = (0, 0, 0, self.values_at);
        for i in 0..n {
            let len = self.raw(i) as usize;
            let packed = self.stored(i);
            if len > MAX_VALUE_LEN {
                return bad("a value length above the limit");
            }
            if self.kind(i) & DELETE != 0 && len != 0 {
                return bad("a delete with a value");
            }
            if at + stored > PAGE_SIZE {
                return if len > 0 && packed == 0 && !is_cut(len) {
                    bad("a block of several rows that passes the first page")
                } else {
                    bad("a row behind an end value")
                };
            }
            if len == 0 {
                if packed != 0 {
                    return bad("a packed length without bytes");
                }
                continue;
            }
            if is_cut(len) {
                if i + 1 < n {
                    return bad("a row behind an end value");
                }
                // Its pieces have their lengths in the list.
                break;
            }
            if packed != 0 {
                if stored > raw {
                    return bad("a block that is longer packed");
                }
                at += stored;
                (rows, raw, stored) = (0, 0, packed);
            } else if stored == 0 {
                return bad("bytes without a block");
            }
            rows += 1;
            raw += len;
            if rows > 1 && raw > SHARE {
                return bad("a shared block above the limit");
            }
        }
        if stored > raw {
            return bad("a block that is longer packed");
        }
        Ok(())
    }

    /// The rules for the keys, their order and the kinds.
    fn check_keys(&self) -> Result<()> {
        let bad = |m: &str| Err(corrupt(m));
        let n = self.n;
        let (mut most, mut tails) = (0, 0);
        let mut lens = [0u8; MAX_ROWS];
        for (i, l) in lens.iter_mut().enumerate().take(n) {
            let len = self.rest_len(i);
            most = most.max(len);
            tails += len.saturating_sub(PLANES);
            *l = len.min(PLANES) as u8;
        }
        if most != self.rest || tails != self.tails.len() {
            return bad("the lengths of the keys");
        }
        // For each pair of rows: whether all planes so far are equal. Loops over
        // a plane at a time, which the compiler turns into vectors.
        let mut same = [true; MAX_ROWS];
        let (mut falls, mut filled) = (false, false);
        for (b, plane) in (0u8..).zip(self.planes.chunks_exact(n)) {
            for ((x, y), same) in plane.iter().zip(&plane[1..]).zip(&mut same) {
                falls |= *same & (x > y);
                *same &= x == y;
            }
            for (x, l) in plane.iter().zip(&lens) {
                filled |= (*l <= b) & (*x != 0);
            }
        }
        if filled {
            return bad("a key plane behind the end of a key");
        }
        if falls {
            return bad("rows out of order");
        }
        if self.kinds.iter().any(|k| k & !(DELETE | SAME_KEY) != 0) {
            return bad("unknown bits of a kind");
        }
        if self.kind(0) & SAME_KEY != 0 {
            return bad("a wrong bit for the same key");
        }
        let mut tail = 0;
        for i in 1..n {
            let before = self.tail_at(i - 1, tail);
            tail += before.len();
            let order = if same[i - 1] {
                (lens[i - 1], before).cmp(&(lens[i], self.tail_at(i, tail)))
            } else {
                Ordering::Less
            };
            let ok = match order {
                Ordering::Less => true,
                Ordering::Equal => self.seq(i - 1) > self.seq(i),
                Ordering::Greater => false,
            };
            if !ok {
                return bad("rows out of order");
            }
            if (self.kind(i) & SAME_KEY != 0) != (order == Ordering::Equal) {
                return bad("a wrong bit for the same key");
            }
        }
        Ok(())
    }

    pub(crate) fn rows(&self) -> usize {
        self.n
    }

    pub(crate) fn shape(&self) -> Shape {
        Shape {
            n: self.n,
            prefix: self.prefix.len(),
            rest: self.rest,
            planes: self.planes.len(),
            len_width: self.len_width,
            tails: self.tails.len(),
            raws: self.raws.len(),
            seqs: self.seqs.len(),
            kinds: self.kinds.len(),
            stored: self.stored.len(),
            min_seq: self.min_seq,
            values_at: self.values_at,
            blocks: self.blocks,
            end_at: self.end_at,
            end_len: self.end_len,
            dict: self.dict,
        }
    }

    /// The first row of block `b`, or `rows()` behind the last one.
    pub(crate) fn first_row(&self, b: usize) -> usize {
        match b.checked_sub(1) {
            None => 0,
            Some(before) => self.block_starts().nth(before).unwrap_or(self.n),
        }
    }

    /// Bytes at the start of every key that all of them share.
    pub(crate) fn shared(&self) -> usize {
        self.prefix.len()
    }

    /// The first row of each block but the first.
    pub(crate) fn block_starts(&self) -> impl Iterator<Item = usize> + '_ {
        let rows = (0..self.n).filter(|&i| self.stored(i) != 0);
        rows.take(self.blocks).skip(1)
    }

    /// The dictionary slot of its blocks.
    pub(crate) fn dict(&self) -> u8 {
        self.dict
    }

    /// Its value blocks, without an end value.
    pub(crate) fn blocks(&self) -> usize {
        self.blocks
    }

    /// Bytes of the rest of key `i`.
    #[inline]
    fn rest_len(&self, i: usize) -> usize {
        match self.len_width {
            0 => self.rest,
            1 => self.lens[i].into(),
            _ => get(self.lens, self.n, i) as usize,
        }
    }

    /// The bytes of key `i` behind the planes, which start at `at` of the tails.
    #[inline]
    fn tail_at(&self, i: usize, at: usize) -> &'a [u8] {
        &self.tails[at..at + self.rest_len(i).saturating_sub(PLANES)]
    }

    #[inline]
    fn tail(&self, i: usize) -> &'a [u8] {
        if self.rest <= PLANES {
            return &[];
        }
        let before = (0..i).map(|i| self.rest_len(i).saturating_sub(PLANES));
        self.tail_at(i, before.sum())
    }

    /// Bytes of the value of row `i`.
    #[inline]
    pub(crate) fn raw(&self, i: usize) -> u32 {
        // At most 4 planes.
        get(self.raws, self.n, i) as u32
    }

    #[inline]
    fn seq(&self, i: usize) -> Seq {
        // At most 7 planes; a smallest number that is no sequence number was
        // refused.
        self.min_seq.wrapping_add(get(self.seqs, self.n, i))
    }

    #[inline]
    fn kind(&self, i: usize) -> u8 {
        self.kinds.get(i).copied().unwrap_or(0)
    }

    /// The packed length of row `i`, 0 for a value that is cut.
    #[inline]
    fn stored(&self, i: usize) -> usize {
        let c = self.stored.len() / 2;
        if i < c {
            get(self.stored, c, i) as usize
        } else {
            0
        }
    }

    /// How key `i`, whose planes are those of `rest`, compares to `rest`.
    fn cmp_equal_planes(&self, i: usize, rest: &[u8]) -> Ordering {
        let tail = rest.get(PLANES..).unwrap_or(&[]);
        (self.rest_len(i).min(PLANES), self.tail(i)).cmp(&(rest.len().min(PLANES), tail))
    }

    /// (first row at or after `key`, whether it has that key).
    fn search(&self, key: &[u8], k: &Kernels) -> (usize, bool) {
        let shared = self.prefix.len().min(key.len());
        match key[..shared].cmp(&self.prefix[..shared]) {
            Ordering::Less => return (0, false),
            Ordering::Greater => return (self.n, false),
            Ordering::Equal if key.len() < self.prefix.len() => return (0, false),
            Ordering::Equal => {}
        }
        let rest = &key[shared..];
        let width = self.rest.min(PLANES);
        let mut needle = [0; PLANES];
        let len = rest.len().min(width);
        needle[..len].copy_from_slice(&rest[..len]);
        let (mut at, equal) = k.rank_planes(self.planes, self.n, &needle[..width]);
        let behind = at + equal;
        // Keys that differ behind the planes, or only in their length.
        let mut left = equal;
        while left > 0 {
            let half = left / 2;
            match self.cmp_equal_planes(at + half, rest) {
                Ordering::Less => {
                    at += half + 1;
                    left -= half + 1;
                }
                _ => left = half,
            }
        }
        let found = at < behind && self.cmp_equal_planes(at, rest).is_eq();
        (at, found)
    }

    /// The first row at or after the version of `key` that a reader at `snapshot`
    /// sees, `rows()` if none is, and whether it is that version.
    pub(crate) fn seek(&self, key: &[u8], snapshot: Seq, k: &Kernels) -> (usize, bool) {
        let (mut at, mut found) = self.search(key, k);
        while found && self.seq(at) > snapshot {
            at += 1;
            found = at < self.n && self.kind(at) & SAME_KEY != 0;
        }
        (at, found)
    }

    /// The newest version of `key` at or below `snapshot`.
    pub(crate) fn find(&self, key: &[u8], snapshot: Seq, k: &Kernels) -> Option<usize> {
        let (at, found) = self.seek(key, snapshot, k);
        found.then_some(at)
    }

    /// The first row whose key is at or after `key`; `rows()` if none is.
    pub(crate) fn lower_bound(&self, key: &[u8], k: &Kernels) -> usize {
        self.search(key, k).0
    }

    /// The first row behind every version of `key`, and of all keys before it.
    pub(crate) fn behind(&self, key: &[u8], k: &Kernels) -> usize {
        let (at, found) = self.seek(key, 0, k);
        at + usize::from(found)
    }

    /// The order of the key of row `i` and `key`.
    #[inline]
    pub(crate) fn cmp_key(&self, i: usize, key: &[u8]) -> Ordering {
        let (prefix, rest) = key.split_at(key.len().min(self.prefix.len()));
        let (planes, tail) = rest.split_at(rest.len().min(PLANES));
        let len = self.rest_len(i).min(PLANES);
        let mut own = [0; PLANES];
        let bytes = self.planes.iter().skip(i).step_by(self.n).take(len);
        own.iter_mut().zip(bytes).for_each(|(o, b)| *o = *b);
        (self.prefix.cmp(prefix))
            .then_with(|| own[..len].cmp(planes))
            .then_with(|| self.tail(i).cmp(tail))
    }

    /// Bytes of key `i`.
    pub(crate) fn key_len(&self, i: usize) -> usize {
        self.prefix.len() + self.rest_len(i)
    }

    /// Appends the key of row `i`.
    pub(crate) fn key_append(&self, i: usize, out: &mut Vec<u8>) {
        out.extend_from_slice(self.prefix);
        let len = self.rest_len(i).min(PLANES);
        out.extend(self.planes.iter().skip(i).step_by(self.n).take(len));
        out.extend_from_slice(self.tail(i));
    }

    /// Whether a reader at `snapshot` sees every row, and each is a value under a
    /// key of its own.
    #[inline]
    pub(crate) fn plain(&self, snapshot: Seq) -> bool {
        self.kinds.is_empty() && (0..self.n).all(|i| self.seq(i) <= snapshot)
    }

    pub(crate) fn row(&self, i: usize) -> RowInfo {
        let kind = self.kind(i);
        RowInfo {
            seq: self.seq(i),
            delete: kind & DELETE != 0,
            same_key: kind & SAME_KEY != 0,
            raw: self.raw(i),
            end_value: self.end_at.is_some() && i + 1 == self.n,
        }
    }

    /// The block of row `i`. The value of the row of an end value is not in it
    /// ([`KeyBlock::end_value`]).
    pub(crate) fn block_of(&self, i: usize) -> BlockAt {
        // Rows whose bytes can be in a block.
        let inner = self.n - usize::from(self.end_at.is_some());
        let c = self.stored.len() / 2;
        let (no, rows, at, stored) = if c == 0 {
            // An entry, or a frame with nothing but a cut value.
            let stored = sum(self.raws, self.n, 0..inner);
            (0, 0..self.n, self.values_at, stored)
        } else {
            let first = |i: &usize| self.stored(*i) != 0;
            let next = |from: usize| (from..inner).find(first);
            let before = |to: usize| (0..to).rev().find(first);
            // Rows in front of the first block belong to it.
            let own = before(inner.min(i + 1));
            match own.or_else(|| next(i.min(inner))) {
                None => (0, 0..self.n, self.values_at, 0),
                Some(own) => {
                    let (low, high) = self.stored.split_at(c);
                    let blocks = low[..own].iter().zip(high);
                    let no = blocks.map(|(l, h)| usize::from(l | h != 0)).sum();
                    let start = if no == 0 { 0 } else { own };
                    let end = next(own + 1).unwrap_or(self.n);
                    let at = self.values_at + sum(self.stored, c, 0..own);
                    (no, start..end, at, self.stored(own))
                }
            }
        };
        let raw = |to: usize| sum(self.raws, self.n, rows.start..to.max(rows.start));
        BlockAt {
            no,
            at,
            stored,
            raw: raw(rows.end.min(inner)),
            offset: raw(i.min(inner)),
            rows,
        }
    }

    /// The end value of the frame. `lens`: the stored lengths of its pieces from
    /// the list at the end of the frame ([`read_list`]), if it is cut; else they
    /// are not looked at. `None`: the frame has none, or this is an entry, which
    /// does not know its place.
    ///
    /// [`read_list`]: super::value::read_list
    pub(crate) fn end_value<'l>(&'l self, lens: &'l [u16]) -> Option<EndValue<'l>> {
        let at = self.end_at.filter(|_| self.values_at > 0)?;
        let last = self.row(self.n - 1);
        Some(EndValue {
            // Blocks in front of it end in the first page.
            at: at as u16,
            raw: last.raw,
            same_key: last.same_key,
            dict: self.dict,
            lens: if is_cut(last.raw as usize) {
                lens
            } else {
                &self.end_len
            },
        })
    }

    /// Appends a key block of the rows `rows` alone, without packed lengths: the
    /// start of their cache entry.
    pub(crate) fn slice(&self, rows: Range<usize>, out: &mut Vec<u8>) {
        let Range { start, end } = rows;
        let kinds = self.kinds.get(rows.clone()).unwrap_or(&[]);
        let has_kinds = kinds.iter().any(|&k| k != 0);
        let flags =
            [0, LENGTHS, LENGTHS | LENGTHS_2][self.len_width] | if has_kinds { KINDS } else { 0 };
        let (from, to) = if self.rest <= PLANES {
            (0, 0)
        } else {
            let tail = |i: usize| self.rest_len(i).saturating_sub(PLANES);
            let from: usize = (0..start).map(tail).sum();
            (from, from + rows.map(tail).sum::<usize>())
        };
        let width = |column: &[u8]| (column.len() / self.n) as u8;
        // Every length fits: a frame has them in the same fields.
        out.extend_from_slice(&[(end - start) as u8, width(self.planes)]);
        out.extend_from_slice(&(self.prefix.len() as u16).to_le_bytes());
        out.extend_from_slice(&(self.rest as u16).to_le_bytes());
        out.extend_from_slice(&[flags, width(self.raws), width(self.seqs), 0]);
        out.extend_from_slice(&((to - from) as u16).to_le_bytes());
        out.extend_from_slice(&self.min_seq.to_le_bytes());
        out.extend_from_slice(self.prefix);
        let planes = |column: &[u8], out: &mut Vec<u8>| {
            for p in column.chunks_exact(self.n) {
                out.extend_from_slice(&p[start..end]);
            }
        };
        planes(self.planes, out);
        planes(self.lens, out);
        out.extend_from_slice(&self.tails[from..to]);
        planes(self.raws, out);
        planes(self.seqs, out);
        if has_kinds {
            out.extend_from_slice(kinds);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Where the blocks start in these tests.
    const AT: usize = 1000;

    #[derive(Clone)]
    struct Row {
        key: Vec<u8>,
        seq: Seq,
        delete: bool,
        raw: usize,
        stored: usize,
    }

    fn row(key: &[u8], seq: Seq, raw: usize, stored: usize) -> Row {
        let key = key.to_vec();
        Row {
            key,
            seq,
            delete: false,
            raw,
            stored,
        }
    }

    fn delete(key: &[u8], seq: Seq) -> Row {
        let mut r = row(key, seq, 0, 0);
        r.delete = true;
        r
    }

    fn head() -> Head {
        Head {
            sum: 0,
            dict: 3,
            values_at: AT,
        }
    }

    fn planes(vals: &[u64], width: usize, out: &mut Vec<u8>) {
        for b in 0..width {
            out.extend(vals.iter().map(|v| v.to_le_bytes()[b]));
        }
    }

    fn width(vals: &[u64]) -> usize {
        let most = vals.iter().max().unwrap();
        (64 - most.leading_zeros() as usize).div_ceil(8)
    }

    /// The key block of `rows`, field by field as the format says. Nothing is
    /// checked.
    fn block(rows: &[Row]) -> Vec<u8> {
        let first = &rows[0].key;
        let shared = |r: &Row| first.iter().zip(&r.key).take_while(|(a, b)| a == b).count();
        let p = rows.iter().map(shared).min().unwrap();
        let rests: Vec<_> = rows.iter().map(|r| &r.key[p..]).collect();
        let longest = rests.iter().map(|r| r.len()).max().unwrap();
        let min = rows.iter().map(|r| r.seq).min().unwrap();
        let raws: Vec<_> = rows.iter().map(|r| r.raw as u64).collect();
        let seqs: Vec<_> = rows.iter().map(|r| r.seq - min).collect();
        let kinds: Vec<u8> = (0..rows.len())
            .map(|i| {
                let same = i > 0 && rows[i].key == rows[i - 1].key;
                u8::from(rows[i].delete) | if same { 2 } else { 0 }
            })
            .collect();
        let lens = rests.iter().any(|r| r.len() != longest);
        let flags = u8::from(lens)
            | if lens && longest > 255 { 2 } else { 0 }
            | if kinds.iter().any(|&k| k != 0) { 4 } else { 0 };
        let tails: Vec<u8> = rests
            .iter()
            .flat_map(|r| r.iter().skip(32))
            .copied()
            .collect();
        let w = longest.min(32);

        let mut b = vec![rows.len() as u8, w as u8];
        b.extend((p as u16).to_le_bytes());
        b.extend((longest as u16).to_le_bytes());
        b.extend([flags, width(&raws) as u8, width(&seqs) as u8, 0]);
        b.extend((tails.len() as u16).to_le_bytes());
        b.extend(min.to_le_bytes());
        b.extend(&first[..p]);
        for i in 0..w {
            b.extend(rests.iter().map(|r| r.get(i).copied().unwrap_or(0)));
        }
        if lens {
            let lens: Vec<_> = rests.iter().map(|r| r.len() as u64).collect();
            planes(&lens, if longest > 255 { 2 } else { 1 }, &mut b);
        }
        b.extend(tails);
        planes(&raws, width(&raws), &mut b);
        planes(&seqs, width(&seqs), &mut b);
        if flags & 4 != 0 {
            b.extend(kinds);
        }
        let cut = rows.last().unwrap().raw > 16_384;
        let c = rows.len() - usize::from(cut);
        let stored: Vec<_> = rows[..c].iter().map(|r| r.stored as u64).collect();
        planes(&stored, 2, &mut b);
        b
    }

    fn damaged(r: Result<KeyBlock<'_>>, what: &str) {
        match r {
            Err(Error::Corruption(m)) => assert!(m.contains(what), "{m}, not {what}"),
            other => panic!("{what}: {other:?}"),
        }
    }

    fn key_of(kb: &KeyBlock<'_>, i: usize) -> Vec<u8> {
        let mut out = Vec::new();
        kb.key_append(i, &mut out);
        out
    }

    /// All answers of a key block, against a walk over its rows.
    fn answers(kb: &KeyBlock<'_>, rows: &[Row]) {
        let k = gluon_simd::kernels();
        assert_eq!(kb.rows(), rows.len());
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(key_of(kb, i), r.key, "row {i}");
            let got = kb.row(i);
            assert_eq!((got.seq, got.delete), (r.seq, r.delete), "row {i}");
            assert_eq!(got.raw as usize, r.raw, "row {i}");
            if i > 0 {
                assert_eq!(got.same_key, rows[i - 1].key == r.key, "row {i}");
            }
        }
        let mut ask: Vec<Vec<u8>> = vec![vec![], vec![0xFF; 40]];
        for r in rows {
            ask.push(r.key.clone());
            ask.push([&r.key[..], &[0]].concat());
            ask.push([&r.key[..], &[7; 40]].concat());
            ask.extend(r.key.split_last().map(|(_, k)| k.to_vec()));
            for at in [0, r.key.len() / 2, r.key.len().saturating_sub(1)] {
                for d in [1, 0xFF] {
                    let mut key = r.key.clone();
                    if let Some(c) = key.get_mut(at) {
                        *c = c.wrapping_add(d);
                    }
                    ask.push(key);
                }
            }
        }
        for key in ask {
            let at = rows.iter().position(|r| r.key >= key);
            let want = at.unwrap_or(rows.len());
            assert_eq!(kb.lower_bound(&key, k), want, "{key:x?}");
            for snap in rows
                .iter()
                .flat_map(|r| [r.seq, r.seq.wrapping_sub(1), MAX_SEQ])
            {
                let want = rows.iter().position(|r| r.key == key && r.seq <= snap);
                assert_eq!(kb.find(&key, snap, k), want, "{key:x?} at {snap}");
            }
        }
    }

    /// Every byte where the format says.
    #[test]
    fn the_bytes_of_a_key_block() {
        let rows = [
            row(b"user/a", 0x0102, 0x0110, 0x0101),
            row(b"user/ab", 0x0103, 2, 0),
            row(b"user/ab", 0x0100, 0, 0),
            delete(b"user/c", 0x0101),
            row(b"user/d", 0x0100, 0x0100, 0x0100),
        ];
        let b = block(&rows);
        #[rustfmt::skip]
        let want = [
            5, 2, 5, 0, 2, 0, 0b101, 2, 1, 0, 0, 0, 0x00, 0x01, 0, 0, 0, 0, 0, 0,
            b'u', b's', b'e', b'r', b'/',
            b'a', b'a', b'a', b'c', b'd',   0, b'b', b'b', 0, 0,
            1, 2, 2, 1, 1,
            0x10, 2, 0, 0, 0,   1, 0, 0, 0, 1,
            2, 3, 0, 1, 0,
            0, 0, 2, 1, 0,
            1, 0, 0, 0, 0,   1, 0, 0, 0, 1,
        ];
        assert_eq!(b, want);
        let kb = KeyBlock::parse(&b, &head()).unwrap();
        answers(&kb, &rows);
        assert_eq!(kb.blocks(), 2);
        let at = |i: usize| kb.block_of(i);
        let first = BlockAt {
            no: 0,
            rows: 0..4,
            at: AT,
            stored: 0x0101,
            raw: 0x0112,
            offset: 0,
        };
        assert_eq!(at(0), first);
        assert_eq!(
            at(1),
            BlockAt {
                offset: 0x0110,
                ..first.clone()
            }
        );
        assert_eq!(
            at(3),
            BlockAt {
                offset: 0x0112,
                ..first
            }
        );
        let second = BlockAt {
            no: 1,
            rows: 4..5,
            at: AT + 0x0101,
            stored: 0x0100,
            raw: 0x0100,
            offset: 0,
        };
        assert_eq!(at(4), second);
        assert_eq!(kb.end_value(&[]), None);
        assert_eq!((kb.shared(), kb.row(0).same_key), (5, false));
        assert_eq!(kb.block_starts().collect::<Vec<_>>(), [4]);
    }

    /// Rests around the 32 planes, the longest key, keys that differ only behind
    /// the planes, and keys that are another one and zero bytes.
    #[test]
    fn keys_of_every_length_are_found() {
        for len in [0usize, 1, 31, 32, 33, 34, 300, 1021] {
            let base: Vec<u8> = (0..len).map(|i| (i * 37 % 251) as u8).collect();
            let mut keys = vec![base.clone()];
            for more in [&[0][..], &[0, 0], &[0, 0, 0], &[0, 9], &[5]] {
                keys.push([&base[..], more].concat());
            }
            if let Some(i) = len.checked_sub(1) {
                let mut other = base.clone();
                other[i] = 0xFF;
                keys.push(other);
            }
            keys.sort();
            let rows: Vec<_> = (1..).zip(&keys).map(|(s, k)| row(k, s, 3, 0)).collect();
            let mut rows = rows;
            rows[0].stored = 9;
            let b = block(&rows);
            answers(&KeyBlock::parse(&b, &head()).unwrap(), &rows);
        }
        // One key alone has no rest at all.
        let one = [row(&[7; 1024], 1, 3, 3)];
        let b = block(&one);
        assert_eq!(b.len(), 20 + 1024 + 1 + 2);
        answers(&KeyBlock::parse(&b, &head()).unwrap(), &one);
    }

    /// Many rows and versions, with the largest and the smallest number.
    #[test]
    fn versions_are_found_by_snapshot() {
        let mut rows = Vec::new();
        for i in 0..85u32 {
            let key = [&b"k"[..], &(i * 3).to_be_bytes()].concat();
            rows.push(row(&key, MAX_SEQ - u64::from(i), 5, 0));
            rows.push(delete(&key, 1000));
            rows.push(row(&key, 0, 5, 0));
        }
        rows[0].stored = 700;
        let b = block(&rows);
        let kb = KeyBlock::parse(&b, &head()).unwrap();
        assert_eq!((kb.rows(), kb.blocks()), (255, 1));
        answers(&kb, &rows);
    }

    /// Rows without bytes in front of the first block, between blocks, behind the
    /// last and in front of an end value.
    #[test]
    fn a_row_without_bytes_goes_with_the_block_before_it() {
        let k = |i: usize| [b'k', i as u8];
        for end in [
            None,
            Some((9000, 4000)),
            Some((16_384, 16_384)),
            Some((20_000, 0)),
        ] {
            let mut rows = vec![
                delete(&k(0), 9),
                row(&k(1), 9, 0, 0),
                row(&k(2), 9, 100, 80),
                delete(&k(3), 9),
                row(&k(4), 9, 50, 0),
                row(&k(5), 9, 4097, 900),
                row(&k(6), 9, 0, 0),
            ];
            rows.extend(end.map(|(raw, stored)| row(&k(7), 9, raw, stored)));
            let n = rows.len();
            let b = block(&rows);
            let kb = KeyBlock::parse(&b, &head()).unwrap();
            answers(&kb, &rows);
            assert_eq!(kb.blocks(), 2);
            for i in 0..n {
                let b = kb.block_of(i);
                let (no, of, at, stored, raw) = if i < 5 {
                    (0, 0..5, AT, 80, 150)
                } else {
                    (1, 5..n, AT + 80, 900, 4097)
                };
                assert_eq!((b.no, b.rows, b.at), (no, of, at), "row {i}");
                assert_eq!((b.stored, b.raw), (stored, raw), "row {i}");
                let offset = [0, 0, 0, 100, 100, 0, 4097, 4097][i];
                assert_eq!(b.offset, offset, "row {i}");
                assert_eq!(kb.row(i).end_value, i == 7);
            }
            let lens = [10, 20];
            let own = [end.map_or(0, |e| e.1 as u16)];
            let want = end.map(|(raw, _)| EndValue {
                at: (AT + 980) as u16,
                raw: raw as u32,
                same_key: false,
                dict: 3,
                lens: if raw > 16_384 { &lens } else { &own },
            });
            assert_eq!(kb.end_value(&lens), want);
            entries(&kb, &rows);
        }
    }

    /// The entry of every block has the answers of its rows.
    fn entries(kb: &KeyBlock<'_>, rows: &[Row]) {
        let mut i = 0;
        while i < rows.len() {
            let at = kb.block_of(i);
            assert_eq!(at.rows.start, i);
            let mut entry = Vec::new();
            kb.slice(at.rows.clone(), &mut entry);
            let keys = entry.len();
            entry.extend((0..at.raw).map(|i| i as u8));
            let (e, values) = KeyBlock::parse_entry(&entry).unwrap();
            assert_eq!(values, &entry[keys..]);
            let own = &rows[at.rows.clone()];
            answers(&e, own);
            let kinds = (at.rows.clone()).any(|r| rows[r].delete || kb.row(r).same_key);
            let newest = own.iter().map(|r| r.seq).max().unwrap();
            assert_eq!(e.plain(newest), !kinds);
            assert!(newest == 0 || !e.plain(newest - 1));
            assert_eq!(e.row(0).same_key, kb.row(i).same_key);
            assert_eq!(e.end_value(&[]), None);
            for j in at.rows.clone() {
                let (whole, own) = (kb.block_of(j), e.block_of(j - i));
                assert_eq!((own.no, own.at, own.rows), (0, 0, 0..at.rows.len()));
                assert_eq!((own.raw, own.stored), (at.raw, at.raw));
                assert_eq!(own.offset, whole.offset);
                assert_eq!(e.row(j - i).end_value, kb.row(j).end_value);
            }
            if at.raw > 0 {
                damaged(
                    KeyBlock::parse_entry(&entry[..entry.len() - 1]).map(|e| e.0),
                    "length",
                );
            }
            i = at.rows.end;
        }
    }

    /// Entries cut out of the middle of versions of a key and of long keys.
    #[test]
    fn an_entry_has_the_rows_of_its_block() {
        let long = |i: u8, n: usize| [&[b'x'; 40][..], &vec![i; n]].concat();
        let mut rows = vec![
            row(&long(1, 1), 9, 10, 10),
            row(&long(1, 1), 8, 10, 0),
            row(&long(1, 1), 7, 10, 10),
            delete(&long(1, 1), 6),
            row(&long(2, 300), 5, 10, 8),
            row(&long(3, 33), 5, 10, 0),
            row(&long(4, 32), 5, 10, 10),
        ];
        for last in [None, Some(row(&long(4, 32), 4, 70_000, 0))] {
            rows.extend(last);
            let b = block(&rows);
            let kb = KeyBlock::parse(&b, &head()).unwrap();
            entries(&kb, &rows);
            // The entry of the keys alone has them all, and knows the blocks.
            let mut keys = Vec::new();
            KeyBlock::keys_entry(&b, &head(), &mut keys);
            let (e, bytes) = KeyBlock::parse_keys(&keys).unwrap();
            assert_eq!(bytes, b);
            answers(&e, &rows);
            assert_eq!(e.blocks(), kb.blocks());
            assert!(e.block_starts().eq(kb.block_starts()));
            for cut in [0, 1, 12, keys.len() - 1] {
                assert!(KeyBlock::parse_keys(&keys[..cut]).is_err());
            }
        }
        // Nothing but an end value: a key and no bytes.
        for (raw, stored) in [(70_000, 0), (5000, 4000)] {
            let rows = [delete(b"a", 1), row(b"b", 1, raw, stored)];
            let b = block(&rows);
            let kb = KeyBlock::parse(&b, &head()).unwrap();
            assert_eq!(kb.blocks(), 0);
            assert_eq!(kb.block_of(1).rows, 0..2);
            assert_eq!(kb.end_value(&[]).unwrap().at as usize, AT);
            entries(&kb, &rows);
        }
    }

    /// Each rule for the rows, broken once.
    #[test]
    fn rows_that_break_a_rule_are_refused() {
        let refused = |rows: &[Row], what: &str| {
            damaged(KeyBlock::parse(&block(rows), &head()), what);
        };
        let (a, z) = (row(b"a", 5, 100, 100), row(b"z", 5, 100, 100));
        let good = [a.clone(), z.clone()];
        KeyBlock::parse(&block(&good), &head()).unwrap();
        refused(&[z.clone(), a.clone()], "rows out of order");
        refused(&[a.clone(), a.clone()], "rows out of order");
        refused(&[row(b"a", 4, 1, 1), a.clone()], "rows out of order");
        refused(&[row(b"a\0", 5, 1, 1), a.clone()], "rows out of order");
        let long = |c: u8| [&[1; 50][..], &[c]].concat();
        let first = row(&[0], 9, 1, 1);
        let two = [first, row(&long(2), 5, 1, 1), row(&long(1), 5, 1, 1)];
        refused(&two, "rows out of order");
        refused(
            &[a.clone(), row(b"z", MAX_SEQ + 1, 1, 1)],
            "sequence number",
        );
        let mut d = delete(b"z", 5);
        d.raw = 7;
        refused(&[a.clone(), d], "a delete with a value");
        refused(&[a.clone(), row(b"z", 5, 0, 7)], "a packed length without");
        refused(&[row(b"a", 5, 7, 0), z.clone()], "bytes without a block");
        refused(&[row(b"a", 5, 7, 8), z.clone()], "longer packed");
        refused(&[a.clone(), row(b"z", 5, 7, 8)], "longer packed");
        let shared = |raw: usize| [row(b"a", 5, 4000, 90), row(b"z", 5, raw, 0)];
        KeyBlock::parse(&block(&shared(96)), &head()).unwrap();
        refused(&shared(97), "a shared block above");
        refused(
            &[row(b"a", 5, 5000, 90), row(b"z", 5, 1, 0)],
            "a shared block above",
        );
        // The first page has 3,096 bytes for blocks here.
        let fits = [row(b"a", 5, 5000, 3096), delete(b"z", 5)];
        KeyBlock::parse(&block(&fits), &head()).unwrap();
        refused(
            &[row(b"a", 5, 5000, 3097), delete(b"z", 5)],
            "behind an end value",
        );
        refused(
            &[row(b"a", 5, 5000, 3097), z.clone()],
            "behind an end value",
        );
        refused(
            &[row(b"a", 5, 20_000, 3000), z.clone()],
            "behind an end value",
        );
        let over = [row(b"a", 5, 4000, 3097), row(b"z", 5, 9, 0)];
        refused(&over, "several rows that passes");
        refused(
            &[a, row(b"z", 5, (64 << 20) + 1, 0)],
            "a value length above",
        );
        let blocks = |n: u8| (0..n).map(|i| row(&[i], 5, 100, 100)).collect::<Vec<_>>();
        KeyBlock::parse(&block(&blocks(16)), &head()).unwrap();
        refused(&blocks(17), "too many blocks");
        // An end value does not count.
        let mut most = blocks(16);
        most.push(row(&[99], 5, 9000, 5000));
        KeyBlock::parse(&block(&most), &head()).unwrap();
    }

    /// Each field of the head, and the columns that no writer makes wrong.
    #[test]
    fn a_head_that_breaks_a_rule_is_refused() {
        let rows = [
            row(b"p/a", 5, 100, 100),
            row(b"p/bcd", 5, 100, 100),
            delete(b"p/bcd", 4),
        ];
        let good = block(&rows);
        KeyBlock::parse(&good, &head()).unwrap();
        let with = |at: usize, x: u8, what: &str| {
            let mut b = good.clone();
            assert_ne!(b[at], x);
            b[at] = x;
            damaged(KeyBlock::parse(&b, &head()), what);
        };
        let len = "another length than its head says";
        with(0, 0, "without rows");
        with(0, 4, len);
        with(1, 2, "a length in the head");
        with(2, 4, len);
        with(3, 4, "a length in the head");
        with(4, 4, "a length in the head");
        with(5, 4, "a length in the head");
        with(6, 0b1101, "unknown bits");
        with(6, 0b110, "unknown bits");
        with(6, 0b100, len);
        with(7, 5, "a length in the head");
        with(7, 0, len);
        with(8, 8, "a length in the head");
        with(8, 2, len);
        with(9, 1, "unknown bits");
        with(10, 1, len);
        with(19, 1, "sequence number");
        // Behind the prefix of 2: planes a b b, 0 c c, 0 d d; lengths 1 3 3.
        let planes = 22;
        with(planes + 3, 1, "behind the end of a key");
        let lens = planes + 9;
        with(lens, 4, "the lengths of the keys");
        with(lens + 1, 2, "behind the end of a key");
        // One plane of raw lengths and one of numbers, then the kinds.
        let kinds = lens + 9;
        assert_eq!(good[kinds..kinds + 3], [0, 0, 3]);
        with(kinds, 4, "unknown bits of a kind");
        with(kinds, 2, "the same key");
        with(kinds + 1, 2, "the same key");
        with(kinds + 2, 1, "the same key");
        for len in 0..good.len() {
            assert!(KeyBlock::parse(&good[..len], &head()).is_err(), "{len}");
        }
        let long = [&good[..], &[0]].concat();
        damaged(KeyBlock::parse(&long, &head()), len);
        let entry = KeyBlock::parse_entry(&good[..19]);
        damaged(entry.map(|e| e.0), len);
    }
}
