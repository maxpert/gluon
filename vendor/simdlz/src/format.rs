//! The block format (the format specification, section 1): limits, header, tokens. Plain Rust.

use crate::{Error, MAX_BLOCK_SIZE, MAX_BLOCK_SIZE_WITH_DICT};

/// Bytes of the header of a coded block.
pub(crate) const HEADER: usize = 2;
/// Bit 15 of the header of a block of at most [`NARROW_MAX`] bytes: its offsets have 12 bits, and it
/// has no dictionary.
pub(crate) const NARROW: u16 = 1 << 15;
/// The largest content of a narrow block.
pub(crate) const NARROW_MAX: usize = 4096;
/// The shortest match with a new offset.
pub(crate) const MIN_MATCH: usize = 5;
/// The longest match of one op, but for the [`LONG`] ones.
pub(crate) const MAX_OP_MATCH: usize = 32;
/// The content of each part of a longer block; only the last part may have less.
pub(crate) const PART: usize = 1 << 16;
/// Bytes of the length in front of each part.
pub(crate) const PART_HEAD: usize = 3;

// ------------------------------------------------------------------ blocks

/// `raw_len` limits: 1..=MAX_BLOCK_SIZE.
#[inline]
pub(crate) fn check_raw_len(n: usize) -> Result<(), Error> {
    if n == 0 {
        Err(Error::EmptyInput)
    } else if n > MAX_BLOCK_SIZE {
        Err(Error::InputTooLarge)
    } else {
        Ok(())
    }
}

/// The same for a block with a dictionary: 1..=MAX_BLOCK_SIZE_WITH_DICT.
#[inline]
pub(crate) fn check_raw_len_with_dict(n: usize) -> Result<(), Error> {
    check_raw_len(n)?;
    if n > MAX_BLOCK_SIZE_WITH_DICT {
        return Err(Error::InputTooLarge);
    }
    Ok(())
}

/// What a block of up to [`PART`] bytes of content is, or a part of a longer one, by its length and
/// header.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Kind {
    /// The content itself.
    Raw,
    /// Literals, offsets and `n_ops` tokens. There are at least 3 bytes, and the tokens fit behind
    /// the header.
    Ops { n_ops: usize, narrow: bool },
}

/// Tells the kind of the block or part `src` of `n` (1..=PART) decoded bytes. An op count of 0 is
/// reserved for later kinds, which are to be told apart here.
#[inline(always)]
pub(crate) fn kind(src: &[u8], n: usize) -> Result<Kind, Error> {
    if src.len() >= n {
        return if src.len() == n {
            Ok(Kind::Raw)
        } else {
            Err(Error::InputTooLarge)
        };
    }
    if src.len() <= HEADER {
        return Err(Error::BadHeader);
    }
    let h = u16::from_le_bytes([src[0], src[1]]);
    let narrow = n <= NARROW_MAX && h & NARROW != 0;
    let n_ops = if narrow { h & !NARROW } else { h } as usize;
    if n_ops == 0 {
        return Err(Error::Unsupported);
    }
    if n_ops > src.len() - HEADER {
        return Err(Error::Corrupt);
    }
    Ok(Kind::Ops { n_ops, narrow })
}

/// Takes the next part of a block of more than [`PART`] bytes off `src`.
#[inline]
pub(crate) fn next_part<'a>(src: &mut &'a [u8]) -> Result<&'a [u8], Error> {
    let (head, rest) = src.split_first_chunk::<PART_HEAD>().ok_or(Error::Corrupt)?;
    let len = u32::from_le_bytes([head[0], head[1], head[2], 0]) as usize;
    let (part, rest) = rest.split_at_checked(len).ok_or(Error::Corrupt)?;
    *src = rest;
    Ok(part)
}

/// Bytes of `n` stored offsets.
#[inline(always)]
pub(crate) const fn offsets_len(n: usize, narrow: bool) -> usize {
    if narrow {
        (3 * n).div_ceil(2)
    } else {
        2 * n
    }
}

// ------------------------------------------------------------------ tokens

/// A row of [`ROWS`].
type Row = (bool, u8, &'static [(u8, u8)]);

/// The tokens with a match, 0 to 234: whether the match repeats the last offset, the literals, and
/// ranges (both ends included) of match lengths.
#[rustfmt::skip]
const ROWS: [Row; 20] = [
    (false, 0, &[(5, 32)]),
    (false, 1, &[(5, 19), (30, 32)]),
    (false, 2, &[(5, 18), (30, 30), (32, 32)]),
    (false, 3, &[(5, 20), (22, 22), (28, 28), (31, 32)]),
    (false, 4, &[(5, 16), (18, 19), (21, 21), (32, 32)]),
    (false, 5, &[(5, 18), (20, 20), (25, 25), (29, 29), (32, 32)]),
    (false, 6, &[(5, 17), (19, 19), (25, 25), (28, 28)]),
    (false, 7, &[(5, 14), (16, 16)]),
    (false, 8, &[(5, 15)]),
    (false, 9, &[(5, 11)]),
    (false, 10, &[(5, 11)]),
    (false, 11, &[(5, 10)]),
    (false, 12, &[(5, 10)]),
    (false, 13, &[(5, 9)]),
    (false, 14, &[(5, 10)]),
    (false, 15, &[(5, 9)]),
    (true, 0, &[(1, 32)]),
    (true, 1, &[(5, 7), (15, 15), (32, 32)]),
    (true, 2, &[(6, 6)]),
    (true, 9, &[(7, 7)]),
];
/// The first token of a match that repeats the last offset.
pub(crate) const FIRST_REPEAT: u8 = 196;
/// The first token without a match.
pub(crate) const FIRST_LITERAL: u8 = 235;
/// 32 literals, and 48.
pub(crate) const LITERALS_32: u8 = 235;
pub(crate) const LITERALS_48: u8 = 236;
/// This token plus 1 to 16 is an op of that many literals.
pub(crate) const LITERALS: u8 = 236;
/// The first of three tokens with a byte `b` behind them, which counts as a token in the header. They are
/// matches without literals, at an offset of at least 32: `33 + b` bytes with a new offset, as many at
/// the last offset, and `256 * (1 + b)` at the last offset. The decoder finds them by a bit of their
/// [`Op`].
pub(crate) const LONG: u8 = 253;
pub(crate) const LONG_NEW: u8 = 253;
pub(crate) const LONG_LAST: u8 = 254;
pub(crate) const LONG_256: u8 = 255;
/// The longest match of the first two.
pub(crate) const LONG_MOST: usize = 33 + 255;

/// The length of the match of a [`LONG`] token and the byte behind it.
#[inline(always)]
pub(crate) const fn long_len(token: u8, b: u8) -> usize {
    if token == LONG_256 {
        256 * (1 + b as usize)
    } else {
        33 + b as usize
    }
}

/// What a token stands for, as the decoder needs it. There are two layouts, each the faster one on its
/// CPUs. On x86-64, which takes each of the lowest two bytes and the highest one with one instruction,
/// but needs up to three for other bits: in bits 0..8 the literals, but at most 16; in 8..16 the length
/// of the match; in 16..24 the bytes of its offset, 0 or 2; in 24..31 the literals after the first 16.
/// Elsewhere: in bits 0..8 the length of the match; in 8..16 the literals, but at most 16; in 16..18
/// the bytes of its offset; in 18..24 the literals after the first 16; in 24..32 all of its output.
///
/// In both, bit 31 marks a [`LONG`] token, whose length is in the byte behind it: here it has
/// [`MAX_OP_MATCH`] bytes, which its offset has to reach.
#[derive(Clone, Copy)]
pub(crate) struct Op(u32);

/// Whether it is the layout for x86-64.
const BYTES: bool = cfg!(target_arch = "x86_64");

impl Op {
    const LONG_BIT: u32 = 1 << 31;
    const fn new(lits: u32, more: u32, matched: u32, new: bool) -> Op {
        let offset = if new { 2 } else { 0 };
        if BYTES {
            Op(lits | matched << 8 | offset << 16 | more << 24)
        } else {
            Op(matched | lits << 8 | offset << 16 | more << 18 | (lits + more + matched) << 24)
        }
    }
    /// The literals, at most 16.
    #[inline(always)]
    pub(crate) const fn lits(self) -> usize {
        self.0 as usize >> if BYTES { 0 } else { 8 } & 0xFF
    }
    /// The literals after the first 16: 0, 16 or 32. Without the mark of a [`LONG`] token.
    #[inline(always)]
    pub(crate) const fn more_lits(self) -> usize {
        if BYTES {
            self.0 as usize >> 24 & 0x7F
        } else {
            self.0 as usize >> 18 & 63
        }
    }
    /// The length of the match, 0 to 32.
    #[inline(always)]
    pub(crate) const fn matched(self) -> usize {
        self.0 as usize >> if BYTES { 8 } else { 0 } & 0xFF
    }
    /// The length of all of its output, 1 to 48. Not for a [`LONG`] token.
    #[inline(always)]
    pub(crate) const fn output(self) -> usize {
        if BYTES {
            self.lits() + self.matched() + self.more_lits()
        } else {
            self.0 as usize >> 24
        }
    }
    /// For [`Op::is_long`]: whether one of the two is.
    #[inline(always)]
    pub(crate) const fn or(self, other: Op) -> Op {
        Op(self.0 | other.0)
    }
    /// Whether this is a [`LONG`] token.
    #[inline(always)]
    pub(crate) const fn is_long(self) -> bool {
        (self.0 as i32) < 0
    }
    /// 2 if the op takes a new offset, else 0.
    #[inline(always)]
    pub(crate) const fn offset_bytes(self) -> usize {
        self.0 as usize >> 16 & if BYTES { 0xFF } else { 3 }
    }
}

/// The op of each token.
pub(crate) static OPS: [Op; 256] = {
    let mut t = [Op(0); 256];
    let (mut at, mut row) = (0, 0);
    while row < ROWS.len() {
        let (repeat, lits, lengths) = ROWS[row];
        let mut i = 0;
        while i < lengths.len() {
            let mut m = lengths[i].0;
            while m <= lengths[i].1 {
                t[at] = Op::new(lits as u32, 0, m as u32, !repeat);
                at += 1;
                m += 1;
            }
            i += 1;
        }
        row += 1;
    }
    assert!(at == FIRST_LITERAL as usize);
    t[LITERALS_32 as usize] = Op::new(16, 16, 0, false);
    t[LITERALS_48 as usize] = Op::new(16, 32, 0, false);
    let mut n = 1;
    while n <= 16 {
        t[LITERALS as usize + n] = Op::new(n as u32, 0, 0, false);
        n += 1;
    }
    let mut at = LONG as usize;
    while at < 256 {
        t[at] = Op(Op::new(0, 0, MAX_OP_MATCH as u32, at == LONG_NEW as usize).0 | Op::LONG_BIT);
        at += 1;
    }
    t
};

/// The tokens for some literals and a match at one offset: one token if there is one for both, else
/// two.
#[derive(Clone, Copy)]
pub(crate) struct Tokens(u32);

impl Tokens {
    /// Both tokens, the first in the low byte. The second is 0 if there is only one.
    #[inline(always)]
    pub(crate) fn bytes(self) -> u16 {
        self.0 as u16
    }
    /// How many: 1 or 2.
    #[inline(always)]
    pub(crate) fn count(self) -> usize {
        (self.0 >> 16 & 0xFF) as usize
    }
    /// 2 if they take a new offset, else 0.
    #[inline(always)]
    pub(crate) fn offset_bytes(self) -> usize {
        (self.0 >> 24) as usize
    }
}

/// `TOKENS[repeat][literals][match length]`: how to write 0 to 15 literals and a match of 1 to 32
/// bytes, which has at least [`MIN_MATCH`] if its offset is new.
pub(crate) static TOKENS: [[[Tokens; MAX_OP_MATCH + 1]; 16]; 2] = {
    // The token of each op, or NONE.
    const NONE: u32 = u32::MAX;
    let mut token = [[[NONE; MAX_OP_MATCH + 1]; 16]; 2];
    let mut i = 0;
    while i < FIRST_LITERAL as usize {
        let op = OPS[i];
        token[(op.offset_bytes() == 0) as usize][op.lits()][op.matched()] = i as u32;
        i += 1;
    }
    let mut t = [[[Tokens(0); MAX_OP_MATCH + 1]; 16]; 2];
    let mut repeat = 0;
    while repeat < 2 {
        let (shortest, offset) = if repeat == 1 {
            (1, 0)
        } else {
            (MIN_MATCH, 2 << 24)
        };
        let mut lits = 0;
        while lits < 16 {
            let mut m = shortest;
            while m <= MAX_OP_MATCH {
                // The longest match that has a token with these literals.
                let mut k = m;
                while k > 0 && token[repeat][lits][k] == NONE {
                    k -= 1;
                }
                let (first, second) = if k == m {
                    (token[repeat][lits][m], NONE)
                } else if k > 0 {
                    // The rest of the match at the same offset.
                    (token[repeat][lits][k], token[1][0][m - k])
                } else {
                    // The literals apart.
                    (LITERALS as u32 + lits as u32, token[repeat][0][m])
                };
                t[repeat][lits][m] = Tokens(if second == NONE {
                    first | 1 << 16 | offset
                } else {
                    first | second << 8 | 2 << 16 | offset
                });
                m += 1;
            }
            lits += 1;
        }
        repeat += 1;
    }
    t
};

/// The token of `m` (1 to 32) bytes at the last offset.
pub(crate) const fn repeat_token(m: usize) -> u8 {
    debug_assert!(m >= 1 && m <= MAX_OP_MATCH);
    FIRST_REPEAT - 1 + m as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The digest of the table in the format specification, section 1.4.
    const DIGEST: u64 = 0x35DC_E434_98AD_CC91;
    #[test]
    fn the_token_table_is_that_of_the_format() {
        let mut b = Vec::new();
        for op in &OPS[..FIRST_LITERAL as usize] {
            assert_eq!((op.output(), op.more_lits()), (op.lits() + op.matched(), 0));
            b.extend([
                (op.offset_bytes() == 0) as u8,
                op.lits() as u8,
                op.matched() as u8,
            ]);
        }
        assert_eq!(xxhash_rust::xxh3::xxh3_64(&b), DIGEST);
        for (t, n) in [(235, 32), (236, 48)]
            .into_iter()
            .chain((237..).zip(1..=16))
        {
            let op = OPS[t];
            assert_eq!((op.matched(), op.offset_bytes()), (0, 0));
            assert_eq!((op.output(), op.lits() + op.more_lits()), (n, n));
            assert!(!op.is_long());
        }
        for (t, new) in [(253, 2), (254, 0), (255, 0)] {
            let op = OPS[t];
            assert!(op.is_long());
            assert_eq!((op.lits(), op.more_lits(), op.offset_bytes()), (0, 0, new));
        }
        let lengths = [(253, 0), (253, 255), (254, 7), (255, 0), (255, 255)];
        assert_eq!(
            lengths.map(|(t, b)| long_len(t, b)),
            [33, 288, 40, 256, 65_536]
        );
    }

    /// The tokens that the encoder takes stand for the literals and the match that it asks for.
    #[test]
    #[allow(clippy::needless_range_loop)]
    fn encoder_tokens_add_up() {
        for repeat in [false, true] {
            for lits in 0..16 {
                for m in if repeat { 1 } else { MIN_MATCH }..=MAX_OP_MATCH {
                    let t = TOKENS[repeat as usize][lits][m];
                    let ops: Vec<Op> = t.bytes().to_le_bytes()[..t.count()]
                        .iter()
                        .map(|&b| OPS[b as usize])
                        .collect();
                    let sum = |f: fn(Op) -> usize| ops.iter().map(|&o| f(o)).sum::<usize>();
                    let ctx = format!("{repeat} {lits} {m}");
                    assert_eq!((sum(Op::lits), sum(Op::matched)), (lits, m), "{ctx}");
                    assert_eq!(sum(Op::offset_bytes), t.offset_bytes(), "{ctx}");
                    assert_eq!(t.offset_bytes(), if repeat { 0 } else { 2 }, "{ctx}");
                    // The literals are in front, and so is the new offset of the first match.
                    assert_eq!(ops[0].lits(), lits, "{ctx}");
                    if ops[0].matched() > 0 {
                        assert_eq!(ops[0].offset_bytes(), t.offset_bytes(), "{ctx}");
                    }
                }
            }
        }
        for m in 1..=MAX_OP_MATCH {
            let op = OPS[repeat_token(m) as usize];
            assert_eq!((op.lits(), op.matched(), op.offset_bytes()), (0, m, 0));
        }
    }

    #[test]
    fn parts() {
        let block = [2, 0, 0, 8, 9, 0, 0, 0, 1, 0, 0, 7];
        let mut src = &block[..];
        assert_eq!(next_part(&mut src), Ok(&[8, 9][..]));
        assert_eq!(next_part(&mut src), Ok(&[][..]));
        assert_eq!(next_part(&mut src), Ok(&[7][..]));
        assert!(src.is_empty());
        for bad in [&[][..], &[0, 0], &[1, 0, 0], &[0, 0, 1, 5]] {
            assert_eq!(next_part(&mut &bad[..]), Err(Error::Corrupt));
        }
    }

    #[test]
    fn kinds() {
        let ops = |n_ops, narrow| Ok(Kind::Ops { n_ops, narrow });
        assert_eq!(kind(&[1, 2, 3], 3), Ok(Kind::Raw));
        assert_eq!(kind(&[1, 2, 3], 2), Err(Error::InputTooLarge));
        assert_eq!(kind(&[1, 0], 3), Err(Error::BadHeader));
        for h in [[0, 0], [0, 0x80]] {
            assert_eq!(kind(&[h[0], h[1], 9], 4096), Err(Error::Unsupported));
        }
        assert_eq!(kind(&[1, 0x80, 9], 4096), ops(1, true));
        assert_eq!(kind(&[1, 0, 9], 4096), ops(1, false));
        assert_eq!(kind(&[2, 0x80, 9], 4096), Err(Error::Corrupt));
        // Above 4,096 bytes bit 15 belongs to the count.
        assert_eq!(kind(&[1, 0x80, 9], 4097), Err(Error::Corrupt));
        let mut long = vec![0; 40_000];
        long[1] = 0x80;
        assert_eq!(kind(&long, 65_536), ops(32_768, false));
    }
}
