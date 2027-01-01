//! The encoder: greedy LZ77 parse with one hash table.
//!
//! Plain Rust, generic over the level's [`Simd`] primitives, which are only used to copy literals.
//! Everything else (hashing, probing, match lengths, tokens, the block assembly) is shared scalar
//! code, so every level writes the same bytes.
//!
//! There are three loops, all with one lookup at each position, minimum match 5 and candidates at any
//! distance from 1:
//!
//! - [`encode_plain`], without a dictionary: the table holds the last position in the block per hash
//!   of 5 bytes. It is cleared for each block; its size depends on the block's ([`table_bits`]).
//! - [`encode_part`], for a part of a block of more than [`PART`] bytes: the same, but the table is
//!   kept from part to part, so that matches reach into the part before. A block that is flushed before
//!   its end is written in such parts too, whatever its size.
//! - [`encode_dict`], with a dictionary: the table starts as a copy of the dictionary's index, by a hash
//!   of 6 bytes, and takes the positions in the block as well. Block and dictionary are read where they
//!   are, and an entry says by itself in which of the two it is.
//!
//! After every four misses in a row the step grows by a fraction of the distance since the last
//! match. All write a match as soon as they have it ([`Out`]): a token comes from a table, by the
//! numbers of literals and match bytes.

use core::hint::{cold_path, select_unpredictable};
use core::{mem, ptr, slice};
use std::sync::Arc;

use crate::dec::SEAM;
use crate::format::{
    offsets_len, repeat_token, HEADER, LITERALS, LITERALS_32, LITERALS_48, LONG_256, LONG_LAST,
    LONG_MOST, LONG_NEW, MAX_OP_MATCH, MIN_MATCH, NARROW, NARROW_MAX, PART, TOKENS,
};
use crate::simd::Simd;
use crate::Error;

/// Minimum match length.
const MM: usize = MIN_MATCH;
const P64: u64 = 0x9E37_79B1_85EB_CA87;
/// Log2 of the in-block table's entries, for blocks of up to 1 KiB, up to 4 KiB, and longer.
pub(crate) const BITS_1K: u32 = 10;
pub(crate) const BITS_4K: u32 = 12;
pub(crate) const BITS_64K: u32 = 13;
/// After four misses the step grows by the distance since the last match, shifted right by this.
const SKIP: u32 = 5;
/// Blocks shorter than this are not searched for matches.
const MIN_SEARCH: usize = 16;
/// The hash of a dictionary's index: of 6 bytes ([`hmul`]).
pub(crate) const IX_HSH: u32 = 64 - 8 * 6;
/// Log2 of the slots of a dictionary's two indexes, for blocks shorter than [`IX_LARGE_MIN`] bytes
/// and for the others. The index is copied for every block, so short blocks use a small one.
pub(crate) const IX_SMALL_BITS: u32 = 13;
pub(crate) const IX_LARGE_BITS: u32 = 14;
const IX_LARGE_MIN: usize = 16 * 1024;
/// Blocks of up to this many bytes undo their entries in a table that is kept, because that takes
/// less time than a copy of the index. Longer ones make more entries.
pub(crate) const UNDO_MAX: usize = 1024;
/// Where the first compare of a match starts without a dictionary ([`diff`]): behind the 4 bytes that
/// are known to agree on x86, where that is faster, and at the match elsewhere, because it was 4 to 7%
/// slower on ARM. The lengths found, and so the blocks written, are the same.
pub(crate) const PLAIN_AT: usize = if cfg!(target_arch = "x86_64") { 4 } else { 0 };
/// The same with a dictionary, on every CPU.
const DICT_AT: usize = 4;
/// Where the positions of a dictionary end and those of a block start, modulo 2^16.
const DICT_END: usize = 1 << 16;
/// A block is stored raw unless it saves more than its length shifted right by this: a smaller
/// saving is not worth decoding.
const MIN_SAVING_SHIFT: u32 = 6;
/// Room for a block under construction past `raw_len`: the header, the literals, whose copies end with
/// the input, and one offset more than there are.
pub(crate) const ENC_ROOM: usize = 16;
/// A destination of at least `raw_len + DIRECT_ROOM` bytes takes the literals and the offsets as they
/// are found (the direct path); for a smaller one the block is assembled from the scratch.
pub(crate) const DIRECT_ROOM: usize = ENC_ROOM;
/// What [`Out::put`] may write past the last token.
const TOKEN_ROOM: usize = 16;
/// The offset of a match of `m` bytes is at least the smaller of this and `m`, or [`Out::put_near`]
/// writes it.
const NEAR: usize = MAX_OP_MATCH;
/// Matches from this length on take a token with a length behind it. Shorter ones take ops of up to 32
/// bytes: at most one token more, and the decoder stays in its loop.
const LONG_MIN: usize = 97;
/// How far the window of [`encode_part`] moves at once.
const SLIDE: usize = PART / 4;
/// Behind a part that saves less than its length shifted right by this, the search is a cheaper one.
const WEAK_SHIFT: u32 = 5;
/// The most of the distance since the last match that goes on into the part behind a raw one.
const FAR: usize = 1024;

/// Log2 of the in-block table's entries for a block of `len` bytes. Clearing the table is part of
/// the cost of a block, so short blocks use a small one.
#[inline(always)]
pub(crate) const fn table_bits(len: usize) -> u32 {
    match len {
        0..=1024 => BITS_1K,
        1025..=4096 => BITS_4K,
        _ => BITS_64K,
    }
}

/// Log2 of the table's entries for a block of `len` bytes with a dictionary.
#[inline(always)]
pub(crate) const fn dict_table_bits(len: usize) -> u32 {
    if len < IX_LARGE_MIN {
        IX_SMALL_BITS
    } else {
        IX_LARGE_BITS
    }
}

/// `x << sh` drops the bytes that do not count: the top bits are a hash of the first
/// `8 - sh / 8` bytes at `x`.
#[inline(always)]
pub(crate) fn hmul(x: u64, sh: u32) -> u64 {
    (x << sh).wrapping_mul(P64)
}
#[inline(always)]
unsafe fn rd32(p: *const u8) -> u32 {
    // SAFETY: caller guarantees 4 readable bytes.
    u32::from_le(unsafe { ptr::read_unaligned(p as *const u32) })
}
#[inline(always)]
unsafe fn rd64(p: *const u8) -> u64 {
    // SAFETY: caller guarantees 8 readable bytes.
    u64::from_le(unsafe { ptr::read_unaligned(p as *const u64) })
}

/// Common prefix of a and b, at most `lim` bytes, all of which are readable. Eight bytes at a time:
/// most matches are short, and a vector compare takes longer to tell where they end.
#[inline(always)]
pub(crate) unsafe fn common(a: *const u8, b: *const u8, lim: usize) -> usize {
    // SAFETY: every read is below `lim` from a and b (caller contract).
    unsafe {
        let mut k = 0usize;
        // The first eight apart from the loop: many matches end there, and a branch of its own took
        // fewer cycles.
        if lim >= 8 {
            let x = rd64(a) ^ rd64(b);
            if x != 0 {
                return (x.trailing_zeros() >> 3) as usize;
            }
            k = 8;
        }
        while k + 8 <= lim {
            let x = rd64(a.add(k)) ^ rd64(b.add(k));
            if x != 0 {
                return k + (x.trailing_zeros() >> 3) as usize;
            }
            k += 8;
        }
        while k < lim && *a.add(k) == *b.add(k) {
            k += 1;
        }
        k
    }
}

// ------------------------------------------------------------------ dictionary view

/// An [`EncoderDict`](crate::EncoderDict) as the parse reads it.
///
/// Invariant, on which the bounds of [`encode_dict`] rest: every slot is a position in the dictionary,
/// before its end.
pub(crate) struct IndexRef<'a> {
    /// 1 to `MAX_DICT_SIZE` bytes, then [`SEAM`] bytes more, which are not part of it.
    pub(crate) dict: &'a [u8],
    /// 2^[`IX_SMALL_BITS`] and 2^[`IX_LARGE_BITS`] slots: a position by its hash, counted so that the
    /// dictionary ends at 2^16. An empty slot is the start of the dictionary, which needs no mark: it
    /// is a candidate like any other.
    pub(crate) small: &'a [u16],
    pub(crate) large: &'a [u16],
    /// The identity of the dictionary: no other one has the same allocation.
    pub(crate) id: &'a Arc<()>,
}

// ------------------------------------------------------------------ encoder scratch

/// What a part of a long block leaves to the next one.
#[derive(Default)]
pub(crate) struct Before {
    /// How many bytes before the next part the window starts, which is where the entries of the table
    /// count from. The window always starts at a multiple of [`SLIDE`] in the block. 0: there is no part
    /// before, or the table has been used for something else.
    pub(crate) back: usize,
    /// Log2 of the entries of the table that the block uses. 0 counts as [`BITS_64K`].
    pub(crate) bits: u32,
    /// The part saved less than 1/32 of its length.
    pub(crate) weak: bool,
    /// The distance that the step of the search had grown with, if the part is raw; at most [`FAR`].
    far: usize,
}

/// Per-context encoder state, grown to the largest block or part seen or reserved.
pub(crate) struct EncScratch {
    /// The hash table: a position per hash. Every block overwrites the part it uses first. An empty
    /// entry is position 0.
    table: Vec<u16>,
    /// The small index of a dictionary, for blocks of up to [`UNDO_MAX`] bytes. They change it, and
    /// change it back. Empty until there is such a block.
    undo_table: Vec<u16>,
    /// Which dictionary that is. Holding on to the identity keeps its address from being given to a
    /// later dictionary; it does not keep the dictionary itself.
    undo_dict: Option<Arc<()>>,
    /// Whether `undo_table` is the index of that dictionary.
    undo_ready: bool,
    /// What such a block replaced there: the slot above the 16 bits of the old entry. `UNDO_MAX`
    /// entries, or empty like the table.
    undo: Vec<u32>,
    /// The tokens of the block under construction.
    tokens: Vec<u8>,
    /// The header, the literals and the offsets of the block under construction when the caller's destination is
    /// small. Empty until one is, or until it is reserved.
    buf: Vec<u8>,
    /// The part before, if the next call is for a part.
    pub(crate) before: Before,
    max: usize,
    /// How many allocations succeed before one fails.
    #[cfg(test)]
    allocations: usize,
}

impl EncScratch {
    pub(crate) fn new() -> EncScratch {
        EncScratch {
            table: Vec::new(),
            undo_table: Vec::new(),
            undo_dict: None,
            undo_ready: false,
            undo: Vec::new(),
            tokens: Vec::new(),
            buf: Vec::new(),
            before: Before::default(),
            max: 0,
            #[cfg(test)]
            allocations: usize::MAX,
        }
    }

    /// Stands before each allocation. In the tests, the chosen one fails and unwinds.
    #[inline(always)]
    fn may_unwind(&mut self) {
        #[cfg(test)]
        match self.allocations {
            0 => std::panic::resume_unwind(Box::new(())),
            _ => self.allocations -= 1,
        }
    }

    /// The most tokens for `max` bytes: 3 for 8 bytes. That is what 2 literals and a match of 6 bytes
    /// take, if it repeats the last offset and that is 5: a token for the literals, one for 5 bytes and
    /// one for the last ([`Out::put_near`]). A test tries all lengths up to 120; from there on, a token
    /// stands for 32 bytes or more of what is added.
    const fn most_tokens(max: usize) -> usize {
        max * 3 / 8
    }

    /// Sizes the scratch for blocks or parts of up to `max` (<= PART) bytes, but for
    /// [`EncScratch::reserve_buf`].
    pub(crate) fn reserve(&mut self, max: usize) {
        debug_assert!(max <= PART);
        if max <= self.max {
            return;
        }
        self.reserve_table(table_bits(max));
        // Room for no block until all of it is there: a failed allocation may unwind.
        self.max = 0;
        // The old memory first: never both at once.
        self.tokens = Vec::new();
        self.may_unwind();
        self.tokens = vec![0; Self::most_tokens(max) + TOKEN_ROOM];
        self.max = max;
    }

    /// Makes room for a block of `len` bytes, which is reserved, and a destination of less than
    /// `len + DIRECT_ROOM` bytes. If there is too little, then at once for the largest block reserved.
    #[cold]
    pub(crate) fn reserve_buf(&mut self, len: usize) {
        debug_assert!(len <= self.max);
        if self.buf.len() < len + ENC_ROOM {
            // The old memory first, as in `reserve`.
            self.buf = Vec::new();
            self.may_unwind();
            self.buf = vec![0; self.max + ENC_ROOM];
        }
    }

    /// Makes the table hold at least 2^`bits` entries.
    pub(crate) fn reserve_table(&mut self, bits: u32) {
        if self.table.len() < 1 << bits {
            // As in `reserve`: no room while there is no table.
            let max = mem::take(&mut self.max);
            self.table = Vec::new();
            self.may_unwind();
            self.table = vec![0; 1 << bits];
            self.max = max;
        }
    }

    /// Prepares the tables for a block of `len` bytes, which is reserved, with this dictionary.
    #[inline(always)]
    pub(crate) fn load_dict(&mut self, ix: &IndexRef<'_>, len: usize) {
        if self.max > UNDO_MAX {
            self.reserve_table(dict_table_bits(self.max));
        }
        if len <= UNDO_MAX {
            let same = matches!(&self.undo_dict, Some(d) if Arc::ptr_eq(d, ix.id));
            if !(same && self.undo_ready) {
                self.fill_undo(ix);
            }
        }
    }

    /// Copies the small index for blocks of up to [`UNDO_MAX`] bytes.
    #[cold]
    #[inline(never)]
    fn fill_undo(&mut self, ix: &IndexRef<'_>) {
        // No index until all of it is there: a failed allocation may unwind.
        self.undo_ready = false;
        self.undo_table.clear();
        self.may_unwind();
        self.undo_table.reserve_exact(ix.small.len());
        self.undo_table.extend_from_slice(ix.small);
        if self.undo.is_empty() {
            self.may_unwind();
            self.undo = vec![0; UNDO_MAX];
        }
        self.undo_dict = Some(Arc::clone(ix.id));
        self.undo_ready = true;
    }

    /// The most that [`EncScratch::bytes`] can be for blocks of up to `max` bytes and dictionaries of
    /// up to `dict` bytes, without [`EncScratch::reserve_buf`]. No more is allocated at any time.
    #[cfg(feature = "frame")]
    pub(crate) const fn most_bytes(max: usize, dict: usize) -> usize {
        let plain = Self::most_tokens(max) + TOKEN_ROOM;
        let mut bits = table_bits(max);
        if dict == 0 {
            return plain + (2 << bits);
        }
        if max > UNDO_MAX && bits < dict_table_bits(max) {
            bits = dict_table_bits(max);
        }
        plain + (2 << bits) + (2 << IX_SMALL_BITS) + 4 * UNDO_MAX
    }

    pub(crate) fn bytes(&self) -> usize {
        self.table.capacity() * 2
            + self.undo_table.capacity() * 2
            + self.undo.capacity() * 4
            + self.tokens.capacity()
            + self.buf.capacity()
    }
}

// ------------------------------------------------------------------ ops

/// Whether the loop for parts, and [`Out::put_near`], write a long match by a call: [`Out::long_apart`]. With it,
/// an Ivy Bridge CPU writes blocks of 1 MiB in 1.3% fewer cycles, and an Apple M3 Pro in no fewer.
const LONG_APART: bool = cfg!(target_arch = "x86_64");
/// The other loops do not.
const INLINE: bool = false;

/// Where the parse writes: the tokens into the scratch, the rest into the block or, for a small
/// destination, into a buffer like it. Both have [`ENC_ROOM`] bytes more than the content.
///
/// The literals start behind the header and grow upwards. The offsets grow downwards from the end of
/// that room, so they are in the order in which a wide block has them. The two never meet: a new offset
/// takes 2 bytes and stands for a match of at least [`MM`], which are no literals. With `k` offsets for
/// the first `at` bytes of the content, `len` in all, the literals end at most at `HEADER + at - 5 * k`,
/// and the offsets start at `len + ENC_ROOM - 2 * k`.
struct Out {
    /// Behind the last literal.
    lit: *mut u8,
    /// Behind the last token.
    tok: *mut u8,
    /// At the last new offset; the next one goes below it.
    off: *mut u8,
    /// The offset of the last match, or 0.
    last: usize,
}

impl Out {
    /// Appends the literals `sp[at..at + lits]`, then a match of `m` bytes at distance `off`. `sp`
    /// has `len` bytes.
    ///
    /// # Safety
    /// `at + lits + m <= len`; `m >= MM`, or `m >= 1` if `off` is the last offset; `off` is at least
    /// the smaller of `m` and [`MAX_OP_MATCH`]. What was put before covers the bytes of the block
    /// before `at`, all of them, and the scratch and the block have room for `len` bytes.
    #[inline(always)]
    unsafe fn put<S: Simd, const APART: bool>(
        &mut self,
        sp: *const u8,
        len: usize,
        mut at: usize,
        mut lits: usize,
        m: usize,
        off: usize,
    ) {
        // SAFETY: the literals are read below at + lits < len, or 16 bytes at once if these are there.
        // A copy that ends at `end` <= len of the content ends at HEADER + end - 5 * k at most, with k
        // offsets so far: that is before the offsets, and before the place of one more, which is
        // written in any case (Out). The tokens fit, with TOKEN_ROOM behind them
        // (EncScratch::most_tokens). The indexes of TOKENS are at most 1, 15 and MAX_OP_MATCH.
        unsafe {
            if lits > 15 {
                while lits >= 48 {
                    S::copy32(self.lit, sp.add(at));
                    S::copy16(self.lit.add(32), sp.add(at + 32));
                    self.literal_op(LITERALS_48, 48);
                    at += 48;
                    lits -= 48;
                }
                if lits >= 32 {
                    S::copy32(self.lit, sp.add(at));
                    self.literal_op(LITERALS_32, 32);
                    at += 32;
                    lits -= 32;
                } else if lits >= 16 {
                    S::copy16(self.lit, sp.add(at));
                    self.literal_op(LITERALS + 16, 16);
                    at += 16;
                    lits -= 16;
                }
            }
            if at + 16 <= len {
                S::copy16(self.lit, sp.add(at));
            } else {
                cold_path();
                ptr::copy_nonoverlapping(sp.add(at), self.lit, lits);
            }
            self.lit = self.lit.add(lits);

            let repeat = off == self.last;
            self.last = off;
            if m >= LONG_MIN {
                return if APART {
                    self.long_apart(lits, m, off, repeat)
                } else {
                    self.long(lits, m, off, repeat)
                };
            }
            debug_assert!(repeat && m >= 1 || m >= MM);
            debug_assert!(off >= m.min(MAX_OP_MATCH));
            let tokens = *TOKENS
                .get_unchecked(repeat as usize)
                .get_unchecked(lits)
                .get_unchecked(m.min(MAX_OP_MATCH));
            // Written in any case, and kept if it is new.
            ptr::write_unaligned(self.off.sub(2) as *mut u16, (off as u16).to_le());
            self.off = self.off.sub(tokens.offset_bytes());
            ptr::write_unaligned(self.tok as *mut u16, tokens.bytes().to_le());
            self.tok = self.tok.add(tokens.count());
            if m > MAX_OP_MATCH {
                self.repeat(m - MAX_OP_MATCH);
            }
        }
    }

    /// The tokens of `lits` <= 15 literals, which have been copied, and of a match of `m` >=
    /// [`LONG_MIN`] bytes at `off`, and the offset.
    ///
    /// # Safety
    /// As `put`, its only caller, but `off` is at least [`MAX_OP_MATCH`]. `repeat`: it is the offset
    /// of the match before.
    #[inline(always)]
    unsafe fn long(&mut self, lits: usize, m: usize, off: usize, repeat: bool) {
        debug_assert!(lits <= 15 && m >= LONG_MIN && off >= MAX_OP_MATCH);
        // SAFETY: as for the tokens and the offset of `put`: one token for the literals, and 2, 4 or 6
        // for the match (the first 288 bytes, multiples of 256, the rest), which has more than 8 bytes for
        // each of them.
        unsafe {
            *self.tok = LITERALS + lits as u8;
            self.tok = self.tok.add((lits > 0) as usize);
            // Written in any case, and kept if it is new.
            ptr::write_unaligned(self.off.sub(2) as *mut u16, (off as u16).to_le());
            self.off = self.off.sub(2 * !repeat as usize);
            let k = m.min(LONG_MOST);
            self.token_and_length(if repeat { LONG_LAST } else { LONG_NEW }, k - 33);
            let mut rest = m - k;
            if rest > 0 {
                cold_path();
                if rest > LONG_MOST {
                    // A match is in one part, so this is at most 254.
                    self.token_and_length(LONG_256, rest / 256 - 1);
                    rest %= 256;
                }
                if rest > 2 * MAX_OP_MATCH {
                    self.token_and_length(LONG_LAST, rest - 33);
                } else {
                    self.repeat(rest);
                }
            }
        }
    }

    /// [`Out::long`] by a call.
    #[inline(never)]
    unsafe fn long_apart(&mut self, lits: usize, m: usize, off: usize, repeat: bool) {
        // SAFETY: forwarded caller contract.
        unsafe { self.long(lits, m, off, repeat) }
    }

    /// A token of [`Out::long`] and the byte behind it.
    #[inline(always)]
    unsafe fn token_and_length(&mut self, token: u8, b: usize) {
        debug_assert!(b <= 255);
        // SAFETY: as in `long`, its only caller.
        unsafe {
            ptr::write_unaligned(self.tok as *mut [u8; 2], [token, b as u8]);
            self.tok = self.tok.add(2);
        }
    }

    /// A token for literals that have been copied.
    #[inline(always)]
    unsafe fn literal_op(&mut self, token: u8, lits: usize) {
        // SAFETY: as in `put`, its only caller.
        unsafe {
            *self.tok = token;
            self.tok = self.tok.add(1);
            self.lit = self.lit.add(lits);
        }
    }

    /// `m` more bytes at the last offset, which is at least the smaller of `m` and
    /// [`MAX_OP_MATCH`].
    #[inline(always)]
    unsafe fn repeat(&mut self, m: usize) {
        const FULL: u8 = repeat_token(MAX_OP_MATCH);
        let (full, rest) = (m / MAX_OP_MATCH, m % MAX_OP_MATCH);
        // SAFETY: as for the tokens of `put`; up to TOKEN_ROOM of them at once.
        unsafe {
            if full <= TOKEN_ROOM {
                ptr::write_bytes(self.tok, FULL, TOKEN_ROOM);
            } else {
                cold_path();
                ptr::write_bytes(self.tok, FULL, full);
            }
            self.tok = self.tok.add(full);
            if rest > 0 {
                *self.tok = repeat_token(rest);
                self.tok = self.tok.add(1);
            }
        }
    }

    /// As `put`, for a match that is longer than its offset, and an offset under [`NEAR`]: the bytes
    /// that repeat become literals until there are [`MM`] of them ([`near_lits`]). Then each op copies
    /// what there is of the pattern so far, which doubles, at a multiple of the offset.
    ///
    /// # Safety
    /// As `put`, but for the offset; `m >= near_lits(off) + MM`.
    #[cold]
    #[inline(never)]
    unsafe fn put_near<S: Simd>(
        &mut self,
        sp: *const u8,
        len: usize,
        mut at: usize,
        lits: usize,
        m: usize,
        off: usize,
    ) {
        // For a long match 8 bytes: one op less.
        let extra = if m >= 24 && off < 8 {
            8usize.div_ceil(off) * off - off
        } else {
            near_lits(off)
        };
        let (mut lits, mut rest, mut off) = (lits + extra, m - extra, off + extra);
        debug_assert!(rest >= MM && off >= MM);
        // SAFETY: the parts cover the literals and the match in order. In every round rest >= MM, as
        // it is at the start, and later more than the offset of the round before. No op is longer
        // than its offset.
        unsafe {
            loop {
                let k = if off < NEAR { rest.min(off) } else { rest };
                self.put::<S, LONG_APART>(sp, len, at, lits, k, off);
                at += lits + k;
                lits = 0;
                rest -= k;
                if rest == 0 {
                    return;
                }
                if rest <= off {
                    return self.repeat(rest);
                }
                off *= 2;
            }
        }
    }
}

/// How many bytes of a match at the offset `off` become literals, so that a multiple of the offset is
/// at least [`MM`], the smallest one that there is.
#[inline(always)]
fn near_lits(off: usize) -> usize {
    if off >= MM {
        0
    } else {
        MM.div_ceil(off) * off - off
    }
}

/// Whether the match of `sp[r..]` and `sp[q..]`, less than [`MM`] bytes apart, is too short for
/// [`Out::put_near`]. The arguments are those of [`match_len`]. If `r` is not less than `q`, it is not a
/// position in `sp`, and the answer is no.
#[cold]
#[inline(never)]
unsafe fn too_short<const AT: usize>(
    sp: *const u8,
    r: usize,
    q: usize,
    x: u64,
    lim: usize,
) -> bool {
    // SAFETY: forwarded caller contract.
    unsafe { r < q && match_len::<AT>(sp, r, q, x, lim) < near_lits(q - r) + MM }
}

/// The xor of 8 bytes at two places, which agree in their first 4: of the bytes from `AT` on, which is 0
/// or 4.
///
/// With 4, more matches end within these 8 bytes, so [`match_len`] goes on less often: that is a
/// branch which is hard to predict.
///
/// `AT + 8` bytes are readable at both.
#[inline(always)]
unsafe fn diff<const AT: usize>(a: *const u8, b: *const u8) -> u64 {
    // SAFETY: caller contract.
    unsafe { rd64(b.add(AT)) ^ rd64(a.add(AT)) }
}

/// As [`diff`], where only `lim` >= 8 bytes are left at `q`. For the bytes behind them the result
/// says that they differ.
#[inline(always)]
unsafe fn diff_at_end<const AT: usize>(sp: *const u8, r: usize, q: usize, lim: usize) -> u64 {
    // SAFETY: caller contract; r <= q, so as many bytes are readable at r.
    unsafe { diff_at_end_of::<AT>(sp.add(r), sp.add(q), lim) }
}

/// [`diff_at_end`] of two places. `lim` bytes are readable at both, or `AT + 8` if that is less.
#[inline(always)]
unsafe fn diff_at_end_of<const AT: usize>(a: *const u8, b: *const u8, lim: usize) -> u64 {
    // SAFETY: caller contract; the reads end at AT + 8 <= lim, or at lim.
    unsafe {
        if AT == 0 || lim >= AT + 8 {
            return diff::<AT>(a, b);
        }
        cold_path();
        // The last 8 bytes, moved down so that byte AT is the lowest. Here AT is 4 and lim 8 to 11:
        // both shifts are below 64.
        let x = rd64(b.add(lim - 8)) ^ rd64(a.add(lim - 8));
        (x >> (8 * (AT + 8 - lim))) | (1 << (8 * (lim - AT)))
    }
}

/// Whether at least [`MM`] bytes agree, by the [`diff`] of a candidate whose first 4 do.
#[inline(always)]
fn enough<const AT: usize>(x: u64) -> bool {
    x << (8 * (AT + 8 - MM)) == 0
}

/// The length of the match of `sp[r..]` and `sp[ip..]`: `x` is their [`diff`], or their
/// [`diff_at_end`]. `lim` bytes are left at `ip`.
#[inline(always)]
unsafe fn match_len<const AT: usize>(
    sp: *const u8,
    r: usize,
    ip: usize,
    x: u64,
    lim: usize,
) -> usize {
    if x != 0 {
        return AT + (x.trailing_zeros() >> 3) as usize;
    }
    let k = AT + 8;
    // SAFETY: r < ip, and lim bytes are readable at ip. x = 0 means that the first k agree and are
    // among them: diff_at_end gives no 0 for fewer.
    unsafe { k + common(sp.add(r + k), sp.add(ip + k), lim - k) }
}

/// Extends the match of `sp[ip..]` with `sp[r..]` backwards, to `anchor` at most. Returns where it
/// starts. `r < ip`, `anchor <= ip`, and 8 bytes are readable at `r` and `ip`.
#[inline(always)]
unsafe fn extend_back(sp: *const u8, ip: usize, r: usize, anchor: usize) -> usize {
    // SAFETY: every read is at least 0 and below r or ip: the first test excludes r = 0 and ip =
    // anchor, the word is read only with 8 bytes before r (so before ip as well), and the loop reads
    // at p - 1 >= anchor and at r - (ip - p) - 1 >= 0.
    unsafe {
        // Most matches do not extend: one byte tells.
        if r == 0 || ip == anchor || *sp.add(ip - 1) != *sp.add(r - 1) {
            return ip;
        }
        let mut p = ip;
        if r >= 8 {
            // Eight bytes at once: how many of those next to the match agree.
            let z = rd64(sp.add(ip - 8)) ^ rd64(sp.add(r - 8));
            let same = (z.leading_zeros() >> 3) as usize;
            p = (ip - same).max(anchor);
            if same < 8 {
                return p;
            }
        }
        while p > anchor && ip - p < r && *sp.add(p - 1) == *sp.add(r - (ip - p) - 1) {
            p -= 1;
        }
        p
    }
}

/// How many bytes before `a` and before `b` agree, at most `most`. There are `before_a` bytes to read
/// before `a`, and `before_b`, at least `most`, before `b`. The first ones are known to agree, and
/// `most` is not 0.
#[inline(always)]
unsafe fn same_before(
    a: *const u8,
    before_a: usize,
    b: *const u8,
    before_b: usize,
    most: usize,
) -> usize {
    // SAFETY: 1 byte is read only if both have one, a word only if both have 8, and the loop goes on
    // only while both have more than k.
    unsafe {
        let mut k = 1;
        if before_a.min(before_b) >= 8 {
            let z = rd64(b.sub(8)) ^ rd64(a.sub(8));
            let same = (z.leading_zeros() >> 3) as usize;
            k = same.min(most);
            if same < 8 {
                return k;
            }
        }
        while k < most && k < before_a && *b.sub(k + 1) == *a.sub(k + 1) {
            k += 1;
        }
        k
    }
}

// ------------------------------------------------------------------ the two loops

/// Where the search for matches ends: 8 bytes can be read at every position before it.
#[inline(always)]
fn search_limit(len: usize) -> usize {
    if len < MIN_SEARCH {
        0
    } else {
        len - 8
    }
}

/// What the loops share before the parse. `$len` is the block's length. The place under construction
/// has `$len + ENC_ROOM` bytes.
macro_rules! start {
    ($sc:ident, $dst:ident, $cap:ident, $len:ident) => {{
        debug_assert!($len > 0 && $len <= $sc.max);
        let block = if $cap >= $len + DIRECT_ROOM {
            $dst
        } else {
            // It is not reserved with the rest.
            assert!($sc.buf.len() >= $len + ENC_ROOM);
            $sc.buf.as_mut_ptr()
        };
        Out {
            lit: block.add(HEADER),
            tok: $sc.tokens.as_mut_ptr(),
            off: block.add($len + ENC_ROOM),
            last: 0,
        }
    }};
}

/// Appends the match that a loop has found, `$ip - $r` apart, from `$p` on to `$end`.
/// `$apart`: whether the tokens of a long match are written by a call.
macro_rules! put {
    ($apart:ident, $out:ident, $sp:ident, $len:ident, $anchor:ident, $p:ident, $end:ident, $off:expr) => {{
        let (lits, m, off) = ($p - $anchor, $end - $p, $off);
        if off < NEAR.min(m) {
            $out.put_near::<S>($sp, $len, $anchor, lits, m, off);
        } else {
            $out.put::<S, $apart>($sp, $len, $anchor, lits, m, off);
        }
    }};
}

/// Encodes one block (1..=PART bytes, scratch reserved for it) without a dictionary into
/// `dst` (`cap` writable bytes) and returns its length. `BITS` is `table_bits(src.len())`.
///
/// With `cap >= len + DIRECT_ROOM` the parse writes literals and offsets straight into `dst` (which
/// may then be uninitialised); otherwise into the scratch, and the block is assembled into `dst`
/// (whose `cap` bytes must then be initialised) if it fits (`OutputTooSmall` if not). Called
/// only through a level's entry point.
#[inline(always)]
pub(crate) unsafe fn encode_plain<S: Simd, const BITS: u32, const AT: usize>(
    sc: &mut EncScratch,
    src: &[u8],
    dst: *mut u8,
    cap: usize,
) -> Result<usize, Error> {
    let len = src.len();
    let limit = search_limit(len);
    let sp = src.as_ptr();
    let mut anchor = 0usize;
    // Where the misses are counted from: the last match, or one that was too short for its offset.
    let mut base = 0usize;
    debug_assert!(sc.table.len() >= 1 << BITS);
    // SAFETY: a probe is at q < limit = len - 8, so 8 bytes are readable there, which is what
    // diff_at_end asks; four at once load the 8 bytes at the first of them. Table entries are 0 or an
    // earlier probe or match, so below q >= 1, and what is readable at q is readable there; hashes
    // are below 1 << BITS. A match ends at most at len. The literals and the offsets go to a buffer of
    // len + ENC_ROOM bytes (dst or the scratch).
    unsafe {
        let mut out = start!(sc, dst, cap, len);
        let table = sc.table.as_mut_ptr();
        ptr::write_bytes(table, 0, 1 << BITS);
        let hash = |x: u64| (hmul(x, 24) >> (64 - BITS)) as usize;
        // Position 0 has nothing before it; an empty entry names it, which is a valid candidate.
        let mut ip = 1usize;
        'outer: loop {
            let (r, x) = 'search: {
                // Looks up ip + $k and enters it; $w holds the 8 bytes at ip. The hash and the first
                // test use 5 bytes.
                macro_rules! at {
                    ($w:ident, $k:literal) => {
                        let q = ip + $k;
                        let y = $w >> (8 * $k);
                        let e = table.add(hash(y));
                        let r = *e as usize;
                        *e = q as u16;
                        if rd32(sp.add(r)) == y as u32 {
                            let x = diff_at_end::<AT>(sp, r, q, len - q);
                            if enough::<AT>(x) {
                                if q - r < MM && too_short::<AT>(sp, r, q, x, len - q) {
                                    // The older entry stays, so that a run is found again once it is
                                    // far enough away.
                                    *e = r as u16;
                                    // The last positions of the block step by 1 and do not use it.
                                    #[allow(unused_assignments)]
                                    {
                                        base = q;
                                    }
                                } else {
                                    ip = q;
                                    break 'search (r, x);
                                }
                            }
                            cold_path();
                        }
                    };
                }
                while ip + 3 < limit {
                    // One load for four positions: the 5 bytes of the last are its last ones.
                    let w = rd64(sp.add(ip));
                    at!(w, 0);
                    at!(w, 1);
                    at!(w, 2);
                    at!(w, 3);
                    ip += 4;
                    ip += (ip - base) >> SKIP;
                }
                while ip < limit {
                    let w = rd64(sp.add(ip));
                    at!(w, 0);
                    ip += 1;
                }
                break 'outer;
            };
            let end = ip + match_len::<AT>(sp, r, ip, x, len - ip);
            let p = extend_back(sp, ip, r, anchor);
            put!(INLINE, out, sp, len, anchor, p, end, ip - r);
            anchor = end;
            base = end;
            if end >= limit {
                break;
            }
            *table.add(hash(rd64(sp.add(end - 2)))) = (end - 2) as u16;
            ip = end;
        }
        assemble(sc, sp, len, dst, cap, out, anchor, len <= NARROW_MAX)
    }
}

/// Encodes one part of a block of more than [`PART`] bytes as [`encode_plain`] encodes a block, but its
/// matches may reach up to 65,535 bytes back into the part before. The part is `src[from..]`, or the
/// first [`PART`] bytes of that. `from` is 0 for the first part of a block. For the others, the bytes
/// before `from` are what is before the part in the block: the part before is enough.
///
/// An entry of the table is a position in a window of 64 KiB, so a candidate costs what it costs in
/// [`encode_plain`]: no wrapping, no test of its distance. When the search reaches the end of the
/// window, the window moves by [`SLIDE`] bytes, and one pass over the table subtracts them. An entry that
/// falls out becomes 0, the start of the window, which is a candidate like any other. So 48 to 64 KiB
/// are in reach.
///
/// A part can also be shorter, if the content was flushed, and then the next one goes on behind it. No
/// part goes over a multiple of [`PART`] in its block. So the window, which starts at a multiple of
/// [`SLIDE`], never has to move behind the start of a part.
///
/// The table has 2^`BITS` entries. Blocks that fit in one part need fewer ([`table_bits`]).
///
/// `WEAK`: the part before hardly got smaller ([`Before::weak`]). Then a match of less than 12 bytes, 16
/// or more behind the last one, takes only 32 times its length off the distance that the step grows
/// with: a few short matches do not slow the search down.
///
/// # Safety
/// As [`encode_plain`], for the part instead of the block. Since the part before, `sc` was only used
/// for this block, or [`Before::back`] was set to 0. The bytes of `src` may be others than then: that
/// gives other matches, no access out of bounds.
#[inline(always)]
pub(crate) unsafe fn encode_part<S: Simd, const WEAK: bool, const BITS: u32, const AT: usize>(
    sc: &mut EncScratch,
    src: &[u8],
    from: usize,
    dst: *mut u8,
    cap: usize,
) -> Result<usize, Error> {
    let len = (src.len() - from).min(PART);
    assert!(len > 0 && len <= sc.max && sc.table.len() >= 1 << BITS);
    // Until this part is done, there is no part before the next one.
    let before = mem::take(&mut sc.before);
    let first = before.back == 0;
    // All positions count from the start of the window: this is the one of the part.
    let mut start = before.back;
    // The part does not go over a multiple of PART in its block.
    assert!(start % SLIDE + len <= PART);
    let slides = (start + 3).saturating_sub(PART - 1).div_ceil(SLIDE);
    start -= slides * SLIDE;
    assert!(start <= from);
    let mut end_at = start + len;
    let mut anchor = start;
    // May be before the window: only the distance to it counts.
    let mut base = anchor.wrapping_sub(if WEAK { before.far } else { 0 });
    // Position 0 has nothing before it.
    let mut ip = anchor + first as usize;
    let mut limit = if len < MIN_SEARCH { 0 } else { end_at - 8 };
    // Why no position gets below 0: the window moves only while ip < limit = end_at - 8 and
    // ip + 3 >= PART, and by the fewest steps that bring ip + 3 below PART. So end_at stays above
    // PART - SLIDE, and `start` = end_at - len above -SLIDE + start % SLIDE, by the check above. It moves by
    // multiples of SLIDE, which do not change start % SLIDE, so it is not below 0, and `anchor`, `ip` and
    // `limit` are not below `start`. The first move leaves `start` at PART - SLIDE - 3 or more.
    //
    // The entries are 0, or probes and matches of this part and the ones before, each less what the
    // window has moved by since. So they are less than the probe q, or 0. A probe is entered only below 2^16: ip + 3 < PART in the loop of four, and in the other one
    // limit <= PART.
    //
    // SAFETY: as in encode_plain, with the end of the part for the end of the block, and with positions
    // in the window. That begins in `src` (start <= from, checked above) and goes up to that end.
    unsafe {
        let mut sp = src.as_ptr().add(from - start);
        let mut out = start!(sc, dst, cap, len);
        let table = sc.table.as_mut_ptr();
        if first {
            ptr::write_bytes(table, 0, 1 << BITS);
        } else if slides > 0 {
            slide_table(slice::from_raw_parts_mut(table, 1 << BITS), slides);
        }
        // Moves the window so far that the next positions are in it.
        macro_rules! slide {
            () => {{
                let slides = (ip + 3 - (PART - 1)).div_ceil(SLIDE);
                slide_table(slice::from_raw_parts_mut(table, 1 << BITS), slides);
                let by = slides * SLIDE;
                sp = sp.add(by);
                start -= by;
                ip -= by;
                anchor -= by;
                base = base.wrapping_sub(by);
                end_at -= by;
                limit -= by;
            }};
        }
        let hash = |x: u64| (hmul(x, 24) >> (64 - BITS)) as usize;
        'outer: loop {
            let (r, x) = 'search: {
                // As in encode_plain.
                macro_rules! at {
                    ($w:ident, $k:literal) => {
                        let q = ip + $k;
                        let y = $w >> (8 * $k);
                        let e = table.add(hash(y));
                        let r = *e as usize;
                        *e = q as u16;
                        if rd32(sp.add(r)) == y as u32 {
                            let x = diff_at_end::<AT>(sp, r, q, end_at - q);
                            if enough::<AT>(x) {
                                if q - r < MM && too_short::<AT>(sp, r, q, x, end_at - q) {
                                    *e = r as u16;
                                    #[allow(unused_assignments)]
                                    {
                                        base = q;
                                    }
                                } else {
                                    ip = q;
                                    break 'search (r, x);
                                }
                            }
                            cold_path();
                        }
                    };
                }
                loop {
                    let stage = limit.min(PART);
                    while ip + 3 < stage {
                        let w = rd64(sp.add(ip));
                        at!(w, 0);
                        at!(w, 1);
                        at!(w, 2);
                        at!(w, 3);
                        ip += 4;
                        ip += ip.wrapping_sub(base) >> SKIP;
                    }
                    if limit <= PART || ip >= limit {
                        break;
                    }
                    cold_path();
                    slide!();
                }
                while ip < limit {
                    let w = rd64(sp.add(ip));
                    at!(w, 0);
                    ip += 1;
                }
                break 'outer;
            };
            let end = ip + match_len::<AT>(sp, r, ip, x, end_at - ip);
            let p = extend_back(sp, ip, r, anchor);
            put!(LONG_APART, out, sp, end_at, anchor, p, end, ip - r);
            base = if !WEAK || p - anchor < 16 || end - p >= 12 {
                end
            } else {
                let left = end.wrapping_sub(base).saturating_sub(32 * (end - ip));
                end.wrapping_sub(left)
            };
            anchor = end;
            ip = end;
            if end >= limit {
                break;
            }
            if end >= PART {
                cold_path();
                slide!();
            }
            *table.add(hash(rd64(sp.add(ip - 2)))) = (ip - 2) as u16;
        }
        let far = ip.wrapping_sub(base).min(FAR);
        let narrow = first && len <= NARROW_MAX;
        let k = assemble(
            sc,
            sp.add(start),
            len,
            dst,
            cap,
            out,
            anchor - start,
            narrow,
        )?;
        sc.before = Before {
            back: end_at,
            bits: BITS,
            weak: k + (len >> WEAK_SHIFT) >= len,
            far: if k == len { far } else { 0 },
        };
        Ok(k)
    }
}

/// Moves the window that the entries count from by `slides` times [`SLIDE`] bytes.
#[inline(always)]
fn slide_table(table: &mut [u16], slides: usize) {
    let by = (slides * SLIDE).min(0xFFFF) as u16;
    for e in table {
        *e = e.saturating_sub(by);
    }
}

/// As [`encode_plain`], with a dictionary, which is read where it is: no context has a copy. The table
/// starts as a copy of the dictionary's index. So there is one table and one lookup at each position.
/// `BITS` is `dict_table_bits(src.len())`.
///
/// Positions in the block count from 0, and those in the dictionary so that it ends at 2^16
/// ([`DICT_END`]): it is behind the block, as far as the numbers go. An entry has 16 bits. At position
/// `q`, all entries of the block are less than `q`. So one that is not is in the dictionary, and `q`
/// minus the entry, modulo 2^16, is the distance. One that is less than `q` is a position in the block,
/// also if it was entered for the dictionary: there the distance would be more than an offset can hold.
/// It is only a candidate like any other: what counts is whether the bytes match. A distance of 0
/// (exactly 65,536 back) is not a candidate.
///
/// With `UNDO`, for blocks of up to [`UNDO_MAX`] bytes, there is no copy of the index: the block uses
/// [`EncScratch::undo_table`], which holds the small index already, and takes its own entries out
/// again at the end.
///
/// A match that starts in the dictionary ends there too, and one that starts in the block does not
/// extend back into the dictionary. What follows is a match or literals of its own.
///
/// The tables must be ready ([`EncScratch::load_dict`]).
#[inline(always)]
pub(crate) unsafe fn encode_dict<S: Simd, const BITS: u32, const UNDO: bool>(
    sc: &mut EncScratch,
    src: &[u8],
    ix: &IndexRef<'_>,
    dst: *mut u8,
    cap: usize,
) -> Result<usize, Error> {
    let len = src.len();
    let limit = search_limit(len);
    let n = ix.dict.len() - SEAM;
    // Checked: from here on the table has 1 << BITS entries, which are those of the index.
    assert!((1..DICT_END).contains(&n) && len <= PART);
    if UNDO {
        assert!(sc.undo_table.len() == 1 << BITS && sc.undo.len() == UNDO_MAX && len <= UNDO_MAX);
        debug_assert!(sc.undo_table == ix.small);
    } else {
        let index = if BITS == IX_LARGE_BITS {
            ix.large
        } else {
            ix.small
        };
        sc.table[..1 << BITS].copy_from_slice(index);
    }
    // Until the entries of this block are out of undo_table again, nothing may use it: load_dict fills
    // it anew. Only a panic in the loop, which has none, would leave it so.
    if UNDO {
        sc.undo_ready = false;
    }
    let sp = src.as_ptr();
    // Added to an entry of the dictionary, this gives its address.
    let dp = ix.dict.as_ptr().wrapping_add(n).wrapping_sub(DICT_END);
    let dict_start = DICT_END - n;
    // An entry e that is looked up at q is a slot of the index, from dict_start to 2^16 - 1 (IndexRef),
    // or an earlier probe or match in this block, which is below q.
    // - If e < q, the candidate is sp + e, with more bytes behind it in the block than q has.
    // - Otherwise it is a slot, and the candidate is dp + e, in the dictionary. The SEAM bytes behind
    //   the dictionary are more than the 12 of a diff.
    //
    // The positions entered grow strictly: ip only grows, and end - 2 is behind the start of the
    // match, which is the last one looked up, and before the next, which is end. They are below limit,
    // so there are fewer than len <= UNDO_MAX of them: the log has room.
    //
    // Hashes are below 1 << BITS. A probe is at q < limit = len - 8, so 8 bytes are readable
    // there; two probes at once load the 8 bytes at the first. All but the probes that use
    // diff_at_end_of are at most at limit - 4 = len - 12, so that diff may read 12 bytes at q. What is
    // readable at a candidate is said above. too_short reads only for e < q. DICT_END - e
    // is what the dictionary has from a slot on, and for an entry of the block more than len - ip: a
    // match ends on its own side, and at most at len, and its length is at least MM. For a slot it is
    // not more than the distance. end - 2 is hashed only if MM <= end < limit. One byte before a
    // candidate is read only if it is not the first on its side; same_before gets how many there are.
    //
    // SAFETY: all reads and entries are in bounds, as said above. The literals and the offsets go to a buffer of len + ENC_ROOM bytes. The length of the log was
    // checked above.
    unsafe {
        let mut out = start!(sc, dst, cap, len);
        let table = if UNDO {
            sc.undo_table.as_mut_ptr()
        } else {
            sc.table.as_mut_ptr()
        };
        let mut log = sc.undo.as_mut_ptr();
        let hash = |x: u64| (hmul(x, IX_HSH) >> (64 - BITS)) as usize;
        // Puts position $q into slot $h; the value is what was there. Only as a usize: a second copy of
        // it in 16 bits would cost a register and a step before the first compare.
        macro_rules! enter {
            ($h:expr, $q:expr) => {{
                let h: usize = $h;
                let e = table.add(h);
                let old = *e as usize;
                *e = $q as u16;
                if UNDO {
                    *log = (h as u32) << 16 | old as u32;
                    log = log.add(1);
                }
                old
            }};
        }
        let mut anchor = 0usize;
        // As in encode_plain.
        let mut base = 0usize;
        let mut ip = 0usize;
        'outer: loop {
            let (e, from, x) = 'search: {
                // Looks up ip + $k and enters it; $w holds the 8 bytes at that position or at the
                // one before it. The hash and the first test use 6 bytes. $end: fewer than 12 bytes
                // may be left.
                macro_rules! at {
                    ($w:ident, $k:literal, $end:literal) => {
                        let q = ip + $k;
                        let y = $w >> (8 * ($k & 1));
                        let e = enter!(hash(y), q);
                        // As signed numbers: a conditional move for unsigned ones takes one step
                        // more on some x86 CPUs.
                        let in_block = (e as isize) < q as isize;
                        let from = select_unpredictable(in_block, sp, dp).wrapping_add(e);
                        if rd32(from) == y as u32 {
                            let x = if $end {
                                diff_at_end_of::<DICT_AT>(from, sp.add(q), len - q)
                            } else {
                                diff::<DICT_AT>(from, sp.add(q))
                            };
                            // At least MM equal bytes, and in reach.
                            if enough::<DICT_AT>(x) && e != q {
                                // How far away it is in memory: for the block, the distance. The
                                // block can be a part of the dictionary itself, so that alone does
                                // not say that the candidate is in the block. too_short does: a
                                // test of the side here is a branch that is hard to predict.
                                let near = (sp as usize + q).wrapping_sub(from as usize);
                                if near < MM && too_short::<DICT_AT>(sp, e, q, x, len - q) {
                                    *table.add(hash(y)) = (q - near) as u16;
                                    // The last positions of the block step by 1 and do not use it.
                                    #[allow(unused_assignments)]
                                    {
                                        base = q;
                                    }
                                } else {
                                    ip = q;
                                    break 'search (e, from, x);
                                }
                            }
                            cold_path();
                        }
                    };
                }
                // The first position apart from the loop: a match often follows directly on another,
                // and a branch of its own is predicted better.
                if ip + 7 <= limit {
                    let w0 = rd64(sp.add(ip));
                    at!(w0, 0, false);
                    ip += 1;
                }
                while ip + 7 <= limit {
                    let w0 = rd64(sp.add(ip));
                    at!(w0, 0, false);
                    at!(w0, 1, false);
                    let w2 = rd64(sp.add(ip + 2));
                    at!(w2, 2, false);
                    at!(w2, 3, false);
                    ip += 4;
                    ip += (ip - base) >> SKIP;
                }
                while ip < limit {
                    let w0 = rd64(sp.add(ip));
                    at!(w0, 0, true);
                    ip += 1;
                }
                break 'outer;
            };
            let here = sp.add(ip);
            let mut m = if x != 0 {
                DICT_AT + (x.trailing_zeros() >> 3) as usize
            } else {
                // What is left on the side of the candidate.
                let lim = (len - ip).min(DICT_END - e);
                const K: usize = DICT_AT + 8;
                K + common(from.wrapping_add(K), here.add(K), lim.saturating_sub(K))
            };
            if e + m > DICT_END {
                cold_path();
                m = DICT_END - e;
                // Only with a dictionary that has no 6 bytes to hash.
                if m < MM {
                    ip += 1;
                    continue;
                }
            }
            let end = ip + m;
            // Most matches do not extend: one byte tells, unless one of the two has none before it.
            let p = if ip == anchor
                || e == 0
                || e == dict_start && e >= ip
                || *here.sub(1) != *from.sub(1)
            {
                ip
            } else {
                let before = if e < ip { e } else { e - dict_start };
                ip - same_before(from, before, here, ip, ip - anchor)
            };
            put!(
                INLINE,
                out,
                sp,
                len,
                anchor,
                p,
                end,
                ip.wrapping_sub(e) & 0xFFFF
            );
            anchor = end;
            base = end;
            if end >= limit {
                break;
            }
            enter!(hash(rd64(sp.add(end - 2))), end - 2);
            ip = end;
        }
        if UNDO {
            // Every way out of the loop leads here. Newest first: a slot entered more than once gets
            // back what was there before the first time.
            let first = sc.undo.as_mut_ptr();
            debug_assert!(log.offset_from(first) as usize <= len);
            while log > first {
                log = log.sub(1);
                *table.add((*log >> 16) as usize) = *log as u16;
            }
            sc.undo_ready = true;
        }
        assemble(sc, sp, len, dst, cap, out, anchor, false)
    }
}

// ------------------------------------------------------------------ block assembly

/// Writes the 16-bit offsets of `offs`, as a wide block has them, with 12 bits each to the
/// `offsets_len(offs.len() / 2, true)` bytes that end at `end`.
#[inline(always)]
unsafe fn put_offsets12(end: *mut u8, offs: &[u8]) {
    // From the first offset on, which is the last one in memory.
    let (odd, pairs) = offs.as_rchunks::<4>();
    // SAFETY: 3 bytes for each pair and 2 for an odd one: as many as the caller has room for.
    unsafe {
        let mut w = end;
        for p in pairs.iter().rev() {
            let v = u32::from_le_bytes(*p);
            let v = v >> 16 << 12 | v & 0xFFF;
            w = w.sub(3);
            ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), w, 3);
        }
        if let [a, b] = *odd {
            let v = u16::from_le_bytes([a, b]) << 4;
            ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), w.sub(2), 2);
        }
    }
}

/// From the parse to the block: the literals behind the last match, the offsets, the tokens and the
/// header; or a raw block, if that saves too little ([`MIN_SAVING_SHIFT`]).
///
/// # Safety
/// As [`encode_plain`]; `out` is where the parse of the `len` bytes at `src` with this scratch ended,
/// and `anchor` the end of its last match. `narrow` only without a dictionary and for up to [`NARROW_MAX`] bytes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn assemble(
    sc: &mut EncScratch,
    src: *const u8,
    len: usize,
    dst: *mut u8,
    cap: usize,
    out: Out,
    anchor: usize,
    narrow: bool,
) -> Result<usize, Error> {
    let direct = cap >= len + DIRECT_ROOM;
    // SAFETY: the literals are part of the block. They end below out.off, as described at Out: with k offsets,
    // at HEADER + len - 5 * k at most, and the offsets start at len + ENC_ROOM - 2 * k. The same
    // numbers say that the place of the offsets in the block, behind the literals, ends before they
    // start, also in dst itself. The tokens go to dst after that. The sections are written there only if
    // total <= cap.
    unsafe {
        let rest = len - anchor;
        ptr::copy_nonoverlapping(src.add(anchor), out.lit, rest);
        let block = if direct { dst } else { sc.buf.as_mut_ptr() };
        let lits_end = out.lit.offset_from(block) as usize + rest;
        let offs_len = block.add(len + ENC_ROOM).offset_from(out.off) as usize;
        debug_assert!(lits_end + offs_len <= out.off.offset_from(block) as usize);
        let offs = core::slice::from_raw_parts(out.off, offs_len);
        let toks = &sc.tokens[..out.tok.offset_from(sc.tokens.as_ptr()) as usize];
        debug_assert!(toks.len() <= EncScratch::most_tokens(anchor));
        let toks_at = lits_end + offsets_len(offs.len() / 2, narrow);
        let total = toks_at + toks.len();
        if total + (len >> MIN_SAVING_SHIFT) < len {
            if total > cap {
                return Err(Error::OutputTooSmall);
            }
            if !direct {
                ptr::copy_nonoverlapping(block, dst, lits_end);
            }
            if narrow {
                put_offsets12(dst.add(toks_at), offs);
            } else {
                ptr::copy_nonoverlapping(offs.as_ptr(), dst.add(lits_end), offs.len());
            }
            ptr::copy_nonoverlapping(toks.as_ptr(), dst.add(toks_at), toks.len());
            // Fewer tokens than bytes in the block, which are fewer than len: at most 65,535, and
            // less than NARROW in a narrow block.
            let header = toks.len() as u16 | if narrow { NARROW } else { 0 };
            ptr::copy_nonoverlapping(header.to_le_bytes().as_ptr(), dst, HEADER);
            return Ok(total);
        }
        if len > cap {
            return Err(Error::OutputTooSmall);
        }
        ptr::copy_nonoverlapping(src, dst, len);
        Ok(len)
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::simd::scalar::Scalar;
    use crate::{Compressor, Decompressor, EncoderDict, Isa};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    /// The compare finds the same length from byte 0 and from byte 4 on, for every length and every
    /// distance to the end of the input, in memory that ends there.
    #[test]
    fn match_lengths_from_either_byte() {
        fn length<const AT: usize>(a: &[u8], lim: usize, end: bool) -> (bool, usize) {
            let (sp, q) = (a.as_ptr(), a.len() - lim);
            // SAFETY: r = 0 < q, lim >= 8 bytes are left at q, and AT + 8 unless `end`.
            unsafe {
                let x = if end {
                    diff_at_end::<AT>(sp, 0, q, lim)
                } else {
                    diff::<AT>(sp, sp.add(q))
                };
                (enough::<AT>(x), match_len::<AT>(sp, 0, q, x, lim))
            }
        }
        for lim in 8..=40usize {
            for ml in 4..=lim {
                let mut a: Vec<u8> = (0..lim as u8).chain(0..lim as u8).collect();
                if ml < lim {
                    a[lim + ml] ^= 0x80;
                }
                let want = (ml >= MM, ml);
                assert_eq!(length::<0>(&a, lim, false), want, "{ml} of {lim}");
                assert_eq!(length::<0>(&a, lim, true), want, "{ml} of {lim}");
                assert_eq!(length::<4>(&a, lim, true), want, "{ml} of {lim}");
                if lim >= 12 {
                    assert_eq!(length::<4>(&a, lim, false), want, "{ml} of {lim}");
                }
            }
        }
    }

    /// Pieces of earlier data and new bytes: `n` bytes with matches of all lengths.
    pub(crate) fn mixture(seed: u64, n: usize) -> Vec<u8> {
        let mut x = seed.wrapping_mul(P64) | 1;
        let mut next = |below: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % below
        };
        let mut v: Vec<u8> = Vec::with_capacity(n + 64);
        while v.len() < n {
            for _ in 0..next(20) {
                v.push(next(256) as u8);
            }
            if !v.is_empty() {
                let from = next(v.len());
                for i in from..from + next(40) {
                    v.push(v[i % v.len()]);
                }
            }
        }
        v.truncate(n);
        v
    }

    /// No literals and match that the loops can find take more than [`EncScratch::most_tokens`], and
    /// their literals and offsets stay apart as [`Out`] says.
    #[test]
    fn tokens_and_offsets_have_room() {
        const LEN: usize = 400;
        let src = [7u8; LEN];
        let mut block = [0u8; LEN + ENC_ROOM];
        let mut tokens = [0u8; LEN];
        let most = if cfg!(miri) { 20 } else { 120 };
        for lits in 0..most {
            for m in MM..most {
                for off in 1..=40 {
                    // With a new offset, or that of the match before: `put_near` starts with one of
                    // two multiples.
                    let multiples = [off + near_lits(off), 8usize.div_ceil(off) * off];
                    for last in [0, off, multiples[0], multiples[1]] {
                        let start = block.as_mut_ptr();
                        // SAFETY: the content, the block and the tokens have more room than this
                        // needs. A match so short that the loops leave it out is left out.
                        let (l, o, t) = unsafe {
                            let mut out = Out {
                                lit: start.add(HEADER),
                                tok: tokens.as_mut_ptr(),
                                off: start.add(LEN + ENC_ROOM),
                                last,
                            };
                            let (sp, tok) = (src.as_ptr(), out.tok);
                            if off >= NEAR.min(m) {
                                out.put::<Scalar, false>(sp, LEN, 0, lits, m, off);
                            } else if m >= near_lits(off) + MM {
                                out.put_near::<Scalar>(sp, LEN, 0, lits, m, off);
                            } else {
                                continue;
                            }
                            (
                                out.lit.offset_from(start) as usize - HEADER,
                                start.add(LEN + ENC_ROOM).offset_from(out.off) as usize,
                                out.tok.offset_from(tok) as usize,
                            )
                        };
                        let ctx = || format!("{lits} literals, {m} at {off}: {l} {o} {t}");
                        assert!(t <= EncScratch::most_tokens(lits + m), "{}", ctx());
                        assert!(l + MM * (o / 2) <= lits + m, "{}", ctx());
                    }
                }
            }
        }
    }

    /// A whole block of what takes the most tokens: 2 new bytes and 6 that repeat those 5 before them,
    /// again and again.
    #[test]
    fn a_block_with_the_most_tokens() {
        let n = if cfg!(miri) { 2048 } else { PART };
        let mut src = Vec::with_capacity(n);
        let mut new = 1u64;
        while src.len() < n {
            new = new.wrapping_mul(P64) ^ new >> 29;
            src.extend_from_slice(&new.to_le_bytes()[6..]);
            for _ in 0..6 {
                src.push(if src.len() < 5 { 0 } else { src[src.len() - 5] });
            }
        }
        // Of 0.375 for each byte; the ends of the block have fewer. Checked before there is a block: with
        // less room, its tokens would be written past the end.
        let many = n * 36 / 100;
        assert!(EncScratch::most_tokens(n) >= many);
        let mut block = Vec::new();
        Compressor::new()
            .compress_block_append(&src, None, &mut block)
            .unwrap();
        let tokens = u16::from_le_bytes([block[0], block[1]]) & !NARROW;
        assert!(block.len() < n && tokens as usize >= many, "{tokens}");
        let mut d = match cfg!(miri) {
            // Miri does not have the NEON instructions that unpack 12-bit offsets.
            true => Decompressor::with_isa(Isa::Scalar).unwrap(),
            false => Decompressor::new(),
        };
        let mut out = Vec::new();
        d.decompress_block_append(&block, n, &mut out).unwrap();
        assert!(out == src);
    }

    /// The parts of a long block are the same if only the part before is there, and if the destination has
    /// no room to work in. If the table was used for something else, a part refers to nothing before it.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn parts_one_at_a_time() {
        let mut src = mixture(5, PART + 20_000);
        // Behind a raw part, the search for matches is another one.
        let noise = |i: u64| ((i.wrapping_mul(P64) ^ i << 40).wrapping_mul(P64) >> 56) as u8;
        src.extend((0..2 * PART as u64).map(noise));
        src.extend_from_within(3 * PART..);
        src.extend(mixture(6, 6 * PART + 9000 - src.len()));
        let block = crate::block::compress(&src).unwrap();
        let (mut whole, mut room, mut tight) = (&block[..], Compressor::new(), Compressor::new());
        let mut raw = 0;
        for from in (0..src.len()).step_by(PART) {
            let before = from.min(PART);
            let part = &src[from - before..src.len().min(from + PART)];
            let want = crate::format::next_part(&mut whole).unwrap();
            let mut dst = vec![0; PART + DIRECT_ROOM];
            let k = room.compress_part(part, before, 1 << 20, &mut dst).unwrap();
            assert!(dst[..k] == *want, "{from}");
            let k = tight.compress_part(part, before, 1 << 20, &mut dst[..want.len()]);
            assert!(k == Ok(want.len()) && dst[..want.len()] == *want, "{from}");
            raw += (want.len() == part.len() - before) as usize;
        }
        assert!(whole.is_empty() && raw > 0, "{raw}");

        let same = [&src[..PART], &src[..PART]].concat();
        let mut dst = vec![0; PART + DIRECT_ROOM];
        for something_else in [false, true] {
            let mut c = Compressor::new();
            c.compress_part(&same[..PART], 0, 1 << 20, &mut dst)
                .unwrap();
            if something_else {
                c.compress_block_append(&src[PART..][..5000], None, &mut Vec::new())
                    .unwrap();
            }
            let k = c.compress_part(&same, PART, 1 << 20, &mut dst).unwrap();
            let alone =
                Decompressor::new().decompress_block_append(&dst[..k], PART, &mut Vec::new());
            assert_eq!(alone.is_ok(), something_else);
        }
    }

    /// Parts of any length, one behind the other as flushes make them, for all sizes of the table. They give
    /// back the content, find it again behind a flush, also after the window has moved, and are the same if
    /// the destination has no room to work in. A new block, or one with another table, starts with nothing.
    #[test]
    #[cfg(feature = "frame")]
    #[cfg_attr(miri, ignore)]
    fn parts_of_any_length() {
        let d = Decompressor::new();
        for (block, once) in [(1024, 200), (4096, 900), (PART, 9000), (1 << 20, 20_000)] {
            let src = mixture(5, once).repeat(block / once + 1);
            for lens in [
                &[100][..],
                &[1, 700, 9, 16, 15],
                &[PART - 1, 1, 1, PART],
                &[20_001],
            ] {
                let (mut room, mut tight) = (Compressor::new(), Compressor::new());
                let mut all = [0, 0];
                for sum in &mut all {
                    let (mut back, mut i) = (Vec::with_capacity(block + 64), 0);
                    while back.len() < block {
                        let at = back.len();
                        let len = lens[i % lens.len()].min(PART - at % PART).min(block - at);
                        i += 1;
                        let from = at.min(PART);
                        let part = &src[at - from..at + len];
                        let mut dst = vec![0; len + DIRECT_ROOM];
                        let k = room.compress_part(part, from, block, &mut dst).unwrap();
                        let mut exact = vec![0; k];
                        let n = tight.compress_part(part, from, block, &mut exact);
                        assert!(n == Ok(k) && exact == dst[..k], "{len} at {at}");
                        back.resize(at + len, 0);
                        d.decompress_behind(
                            &exact,
                            len,
                            from.min(crate::MAX_DICT_SIZE),
                            &mut back,
                            at,
                        )
                        .unwrap();
                        assert!(back[at..] == src[at..at + len], "{len} at {at} of {block}");
                        *sum += k;
                    }
                }
                assert_eq!(all[0], all[1], "the same block again");
                if lens[0] == 100 {
                    // Nothing in it repeats within 100 bytes as well as at the distance of `once`.
                    assert!(all[0] < block / 3, "{} of {block}", all[0]);
                }
            }
            // Behind another size of the table, nothing before counts.
            let mut c = Compressor::new();
            let mut dst = vec![0; 200 + DIRECT_ROOM];
            c.compress_part(&src[..200], 0, block, &mut dst).unwrap();
            let other = if block == 1024 { 4096 } else { 1024 };
            let twice = src[..200].repeat(2);
            let k = c.compress_part(&twice, 200, other, &mut dst).unwrap();
            let mut out = vec![0; 200];
            d.decompress_behind(&dst[..k], 200, 0, &mut out, 0).unwrap();
            assert!(out == src[..200]);
        }
    }

    /// The window of a part that goes over a multiple of [`PART`] could move behind its start.
    #[test]
    #[cfg(feature = "frame")]
    #[should_panic(expected = "start % SLIDE + len <= PART")]
    fn a_part_over_the_end_of_its_place() {
        let src = mixture(5, PART + 100);
        let (mut c, mut dst) = (Compressor::new(), vec![0; PART + DIRECT_ROOM]);
        c.compress_part(&src[..100], 0, 1 << 20, &mut dst).unwrap();
        let _ = c.compress_part(&src, 100, 1 << 20, &mut dst);
    }

    /// [`PLAIN_AT`] depends on the CPU, and the blocks do not.
    #[test]
    fn plain_blocks_do_not_depend_on_the_first_compare() {
        fn block<const BITS: u32, const AT: usize>(sc: &mut EncScratch, src: &[u8]) -> Vec<u8> {
            let mut out = vec![0u8; src.len() + DIRECT_ROOM];
            sc.reserve(src.len());
            // SAFETY: the scratch is reserved, and out has out.len() initialised bytes.
            let n = unsafe {
                encode_plain::<Scalar, BITS, AT>(sc, src, out.as_mut_ptr(), out.len()).unwrap()
            };
            out.truncate(n);
            out
        }
        fn same<const BITS: u32>(sc: &mut EncScratch, src: &[u8]) {
            assert!(
                block::<BITS, 0>(sc, src) == block::<BITS, 4>(sc, src),
                "{} B",
                src.len()
            );
        }
        let sc = &mut EncScratch::new();
        for n in 1..if cfg!(miri) { 40 } else { 300 } {
            same::<BITS_1K>(sc, &mixture(n as u64, n));
        }
        if !cfg!(miri) {
            same::<BITS_4K>(sc, &mixture(1, 4096));
            same::<BITS_64K>(sc, &mixture(2, PART));
        }
    }

    /// Blocks that are parts of the dictionary's own memory, so that a candidate can be at the same
    /// address as the position, or right before it; the shortest dictionaries; and a saved one.
    #[test]
    fn blocks_and_dictionaries_of_all_kinds_of_places() {
        fn check(src: &[u8], d: &EncoderDict) -> Vec<u8> {
            let mut block = Vec::new();
            Compressor::new()
                .compress_block_append(src, Some(d), &mut block)
                .unwrap();
            let mut out = vec![0; src.len()];
            let dict = crate::Dict::new(d.as_bytes()).unwrap();
            crate::MultiDictDecompressor::new()
                .decompress_block_into(&block, src.len(), &dict, &mut out)
                .unwrap();
            assert!(out == src);
            block
        }
        let runs = [&[7u8; 3000][..], &mixture(9, 3000)].concat();
        for content in [&runs[..], &mixture(8, 65_535)] {
            let d = EncoderDict::new(content).unwrap();
            let loaded = EncoderDict::from_bytes(&d.to_bytes()).unwrap();
            let own = d.as_bytes();
            for from in 0..12 {
                for len in [20, 900, 3000, own.len() - 12] {
                    for src in [&own[from..][..len], &own[own.len() - len - from..][..len]] {
                        let block = check(src, &d);
                        assert!(
                            block == check(&[src, &[]].concat(), &loaded),
                            "{from} {len}"
                        );
                    }
                }
            }
        }
        for n in 0..20 {
            let d = EncoderDict::new(&runs[2995..][..n]).unwrap();
            for len in [1, 16, 17, 40, 3000, 20_000] {
                check(
                    &runs[2990..]
                        .iter()
                        .cycle()
                        .take(len)
                        .copied()
                        .collect::<Vec<u8>>(),
                    &d,
                );
            }
        }
    }

    /// A block that did not come to its end does not leave `undo_ready`, and then the next one gets a new
    /// copy of the index. Longer blocks need none.
    #[test]
    fn an_unfinished_block_has_the_table_filled_again() {
        let dict = mixture(3, 500);
        let small: Vec<u16> = (0..1 << IX_SMALL_BITS).map(|i| i % 400).collect();
        let large = vec![0u16; 1 << IX_LARGE_BITS];
        let id = Arc::new(());
        let ix = IndexRef {
            dict: &dict,
            small: &small,
            large: &large,
            id: &id,
        };
        let mut sc = EncScratch::new();
        sc.reserve(100);
        sc.load_dict(&ix, 100);
        assert!(sc.undo_table == small);
        sc.undo_table.fill(u16::MAX);
        sc.undo_ready = false;
        sc.load_dict(&ix, UNDO_MAX + 1);
        assert!(sc.undo_table != small && !sc.undo_ready);
        sc.load_dict(&ix, 100);
        assert!(sc.undo_table == small && sc.undo_ready);
    }

    /// An allocation that fails and unwinds, at each place in turn, leaves a scratch that does not
    /// claim room it has not got, and that the next blocks can use.
    #[test]
    fn a_failed_allocation_leaves_a_usable_scratch() {
        fn check(s: &EncScratch, ctx: &str) {
            if s.max > 0 {
                assert!(s.table.len() >= 1 << table_bits(s.max), "{ctx}");
                let tokens = EncScratch::most_tokens(s.max) + TOKEN_ROOM;
                assert!(s.tokens.len() >= tokens, "{ctx}");
            }
            if s.undo_ready {
                assert!(s.undo_dict.is_some(), "{ctx}");
                assert_eq!(s.undo_table.len(), 1 << IX_SMALL_BITS, "{ctx}");
                assert_eq!(s.undo.len(), UNDO_MAX, "{ctx}");
            }
        }
        let pack = |c: &mut Compressor, src: &[u8], dict: Option<&EncoderDict>| {
            let mut out = Vec::new();
            c.compress_block_append(src, dict, &mut out).unwrap();
            // Also from the scratch to a destination of just that size.
            let mut exact = vec![0; out.len()];
            c.compress_block_into(src, dict, &mut exact).unwrap();
            assert!(exact == out);
            out
        };
        // For Miri little to do, but the same allocations: they depend on the same limits.
        let [n_short, n_long, n_small, n_middle, n_large, varied] = if cfg!(miri) {
            [100, 1000, 100, UNDO_MAX + 50, IX_LARGE_MIN, 1000]
        } else {
            [500, 9000, 300, 3000, 20_000, 20_000]
        };
        let short = EncoderDict::new(&mixture(3, n_short)).unwrap();
        let long = EncoderDict::new(&mixture(4, n_long)).unwrap();
        let (small, middle) = (mixture(5, n_small), mixture(6, n_middle));
        let large: Vec<u8> = mixture(7, varied)
            .into_iter()
            .cycle()
            .take(n_large)
            .collect();
        for first in [None, Some(&short)] {
            let mut fail_at = 0;
            loop {
                let ctx = format!("allocation {fail_at}, first {}", first.is_some());
                let mut c = Compressor::new();
                pack(&mut c, &middle, first);
                c.s.allocations = fail_at;
                let grow = AssertUnwindSafe(|| {
                    pack(&mut c, &large, Some(&long));
                    pack(&mut c, &small, Some(&long));
                });
                let done = catch_unwind(grow).is_ok();
                c.s.allocations = usize::MAX;
                check(&c.s, &ctx);
                for (src, dict) in [
                    (&small, first),
                    (&middle, first),
                    (&middle, Some(&long)),
                    (&small, None),
                    (&large, Some(&long)),
                    (&large, None),
                ] {
                    let got = pack(&mut c, src, dict);
                    check(&c.s, &ctx);
                    assert!(got == pack(&mut Compressor::new(), src, dict), "{ctx}");
                }
                if done {
                    break;
                }
                fail_at += 1;
            }
            // The tokens, a larger table, the literals and the two for short blocks; and
            // the table for blocks without a dictionary, unless a dictionary had it grown before.
            assert_eq!(fail_at, if first.is_some() { 5 } else { 6 });
        }
    }
}
