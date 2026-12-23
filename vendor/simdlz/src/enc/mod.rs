//! The encoder: greedy LZ77 parse with one hash table.
//!
//! Plain Rust, generic over the level's [`Simd`] primitives, which are only used to copy literals.
//! Everything else (hashing, probing, match lengths, tokens, the block assembly) is shared scalar
//! code, so every level writes the same bytes.
//!
//! There are two loops, both with one lookup at each position, minimum match 5 and candidates at any
//! distance from 1:
//!
//! - [`encode_plain`], without a dictionary: the table holds the last position in the block per hash
//!   of 5 bytes. It is cleared for each block; its size depends on the block's ([`table_bits`]).
//! - [`encode_dict`], with a dictionary: the block is copied directly behind the dictionary, and both
//!   are searched as one input (the window). The table starts as a copy of the dictionary's index, by
//!   a hash of 6 bytes, and takes the positions in the block as well.
//!
//! After every four misses in a row the step grows by a fraction of the distance since the last
//! match. Both write a match as soon as they have it ([`Out`]): a token comes from a table, by the
//! numbers of literals and match bytes.

use core::hint::cold_path;
use core::ptr;
use std::sync::Arc;

use crate::format::{
    offsets_len, repeat_token, HEADER, LITERALS, LITERALS_32, LITERALS_48, MAX_OP_MATCH, MIN_MATCH,
    NARROW, NARROW_MAX, TOKENS,
};
use crate::simd::Simd;
use crate::{Error, MAX_BLOCK_SIZE};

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
/// A block is stored raw unless it saves more than its length shifted right by this: a smaller
/// saving is not worth decoding.
const MIN_SAVING_SHIFT: u32 = 6;
/// Room for a block under construction past `raw_len`: the header and the literals, whose copies end
/// with the input.
pub(crate) const ENC_ROOM: usize = 16;
/// A destination of at least `raw_len + DIRECT_ROOM` bytes takes the literals as they are found (the
/// direct path); for a smaller one the block is assembled from the scratch.
pub(crate) const DIRECT_ROOM: usize = ENC_ROOM;
/// What [`Out::put`] may write past the last token.
const TOKEN_ROOM: usize = 16;
/// The offset of a match of `m` bytes is at least the smaller of this and `m`, or [`Out::put_near`]
/// writes it.
const NEAR: usize = MAX_OP_MATCH;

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
/// Invariant, on which the bounds of [`encode_dict`] rest: every slot is 0 or a position in `dict`.
pub(crate) struct IndexRef<'a> {
    /// 1 to `MAX_DICT_SIZE` bytes.
    pub(crate) dict: &'a [u8],
    /// 2^[`IX_SMALL_BITS`] and 2^[`IX_LARGE_BITS`] slots: a position by its hash. An empty slot is 0,
    /// which needs no mark: position 0 is a candidate like any other.
    pub(crate) small: &'a [u16],
    pub(crate) large: &'a [u16],
    /// The identity of the dictionary: no other one has the same allocation.
    pub(crate) id: &'a Arc<()>,
}

// ------------------------------------------------------------------ encoder scratch

/// Per-context encoder state, grown to the largest block seen or reserved.
pub(crate) struct EncScratch {
    /// The hash table: a position per hash. Every block overwrites the part it uses first. An empty
    /// entry is position 0.
    table: Vec<u16>,
    /// The dictionary in use, then room for a block. Empty until a dictionary is used.
    window: Vec<u8>,
    /// Which dictionary the window holds. Holding on to the identity keeps its address from being
    /// given to a later dictionary; it does not keep the dictionary itself.
    window_dict: Option<Arc<()>>,
    /// The largest block for which the window and the table have room behind that dictionary.
    window_max: usize,
    /// The small index of that dictionary, for blocks of up to [`UNDO_MAX`] bytes. They change it,
    /// and change it back.
    undo_table: Vec<u16>,
    /// What such a block replaced there: the slot above the 16 bits of the old entry. `UNDO_MAX`
    /// entries, or empty like the window.
    undo: Vec<u32>,
    /// The offsets of the block under construction, downwards from [`EncScratch::seqs_at`], and its
    /// tokens, upwards from there: so they are in the order in which a wide block has them.
    seqs: Vec<u8>,
    /// `max + ENC_ROOM` bytes: the header and the literals of the block under construction when the
    /// caller's destination is small.
    buf: Vec<u8>,
    max: usize,
}

impl EncScratch {
    pub(crate) fn new() -> EncScratch {
        EncScratch {
            table: Vec::new(),
            window: Vec::new(),
            window_dict: None,
            window_max: 0,
            undo_table: Vec::new(),
            undo: Vec::new(),
            seqs: Vec::new(),
            buf: Vec::new(),
            max: 0,
        }
    }

    /// Where in `seqs` the offsets end and the tokens start: every new offset stands for a match of
    /// at least [`MM`] bytes, and one more is written before it is known to be new.
    fn seqs_at(max: usize) -> usize {
        2 * (max / MM + 1)
    }

    /// Sizes the scratch for blocks of up to `max` (<= MAX_BLOCK_SIZE) bytes. Every token stands for
    /// at least one byte of the block.
    pub(crate) fn reserve(&mut self, max: usize) {
        debug_assert!(max <= MAX_BLOCK_SIZE);
        if max <= self.max {
            return;
        }
        self.reserve_table(table_bits(max));
        self.seqs = vec![0; Self::seqs_at(max) + max + TOKEN_ROOM];
        self.buf = vec![0; max + ENC_ROOM];
        self.max = max;
    }

    /// Makes the table hold at least 2^`bits` entries.
    fn reserve_table(&mut self, bits: u32) {
        if self.table.len() < 1 << bits {
            self.table = vec![0; 1 << bits];
        }
    }

    /// Puts the dictionary into the window, unless it is there, and makes room behind it for the
    /// largest block reserved.
    #[inline(always)]
    pub(crate) fn load_dict(&mut self, ix: &IndexRef<'_>) {
        let same = matches!(&self.window_dict, Some(d) if Arc::ptr_eq(d, ix.id));
        if !same || self.max > self.window_max {
            self.fill_window(ix);
        }
    }

    #[cold]
    #[inline(never)]
    fn fill_window(&mut self, ix: &IndexRef<'_>) {
        let n = ix.dict.len();
        // Before the window and the table: where these end up in memory then made blocks of 4 KiB 2%
        // faster on an Apple M3, measured over 20 heap layouts.
        self.undo_table.clear();
        self.undo_table.reserve_exact(ix.small.len());
        self.undo_table.extend_from_slice(ix.small);
        self.undo.resize(UNDO_MAX, 0);
        // Rounded up, so that slowly growing blocks do not allocate a window each.
        let need = n + self.max.next_power_of_two();
        if self.window.len() < need {
            // The old one first: never both at once.
            self.window = Vec::new();
            self.window = vec![0; need];
        }
        self.window[..n].copy_from_slice(ix.dict);
        if self.max > UNDO_MAX {
            self.reserve_table(dict_table_bits(self.max));
        }
        self.window_dict = Some(Arc::clone(ix.id));
        self.window_max = self.max;
    }

    pub(crate) fn bytes(&self) -> usize {
        self.table.capacity() * 2
            + self.window.capacity()
            + self.undo_table.capacity() * 2
            + self.undo.capacity() * 4
            + self.seqs.capacity()
            + self.buf.capacity()
    }
}

// ------------------------------------------------------------------ ops

/// Where the parse writes: the literals straight into the block, the rest into the scratch.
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
    /// the smaller of `m` and [`MAX_OP_MATCH`]. All that was put before and this covers different
    /// bytes of a block for which the scratch and the literals' buffer have room.
    #[inline(always)]
    unsafe fn put<S: Simd>(
        &mut self,
        sp: *const u8,
        len: usize,
        mut at: usize,
        mut lits: usize,
        m: usize,
        off: usize,
    ) {
        // SAFETY: the literals are read below at + lits < len, or 16 bytes at once if these are there.
        // As many bytes were written to `lit` as were read before `at`, or fewer, so a copy that
        // ends before `len` ends in its buffer. Each token stands for one byte or more, so the tokens
        // fit, with TOKEN_ROOM behind them; so do the offsets (EncScratch::seqs_at). The indexes of
        // TOKENS are at most 1, 15 and MAX_OP_MATCH.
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
                self.put::<S>(sp, len, at, lits, k, off);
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
/// [`Out::put_near`]. The arguments are those of [`match_len`].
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
    unsafe { match_len::<AT>(sp, r, q, x, lim) < near_lits(q - r) + MM }
}

/// The xor of 8 bytes at `sp[r..]` and `sp[q..]`, which agree in their first 4: of the bytes from
/// `AT` on, which is 0 or 4.
///
/// With 4, more matches end within these 8 bytes, so [`match_len`] goes on less often: that is a
/// branch which is hard to predict.
///
/// `r <= q`, and `AT + 8` bytes are readable at `q`.
#[inline(always)]
unsafe fn diff<const AT: usize>(sp: *const u8, r: usize, q: usize) -> u64 {
    // SAFETY: caller contract; r <= q, so as many bytes are readable at r.
    unsafe { rd64(sp.add(q + AT)) ^ rd64(sp.add(r + AT)) }
}

/// As [`diff`], where only `lim` >= 8 bytes are left at `q`. For the bytes behind them the result
/// says that they differ.
#[inline(always)]
unsafe fn diff_at_end<const AT: usize>(sp: *const u8, r: usize, q: usize, lim: usize) -> u64 {
    // SAFETY: caller contract; the reads end at AT + 8 <= lim, or at lim.
    unsafe {
        if AT == 0 || lim >= AT + 8 {
            return diff::<AT>(sp, r, q);
        }
        cold_path();
        // The last 8 bytes, moved down so that byte AT is the lowest. Here AT is 4 and lim 8 to 11:
        // both shifts are below 64.
        let x = rd64(sp.add(q + lim - 8)) ^ rd64(sp.add(r + lim - 8));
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

/// What the loops share before the parse. `$len` is the block's length.
macro_rules! start {
    ($sc:ident, $dst:ident, $cap:ident, $len:ident) => {{
        debug_assert!($len > 0 && $len <= $sc.max);
        let direct = $cap >= $len + DIRECT_ROOM;
        let mid = $sc.seqs.as_mut_ptr().add(EncScratch::seqs_at($sc.max));
        Out {
            lit: if direct { $dst } else { $sc.buf.as_mut_ptr() }.add(HEADER),
            tok: mid,
            off: mid,
            last: 0,
        }
    }};
}

/// Appends the match that a loop has found, `$ip - $r` apart, from `$p` on to `$end`.
macro_rules! put {
    ($out:ident, $sp:ident, $len:ident, $anchor:ident, $p:ident, $end:ident, $off:expr) => {{
        let (lits, m, off) = ($p - $anchor, $end - $p, $off);
        if off < NEAR.min(m) {
            $out.put_near::<S>($sp, $len, $anchor, lits, m, off);
        } else {
            $out.put::<S>($sp, $len, $anchor, lits, m, off);
        }
    }};
}

/// Encodes one block (1..=MAX_BLOCK_SIZE bytes, scratch reserved for it) without a dictionary into
/// `dst` (`cap` writable bytes) and returns its length. `BITS` is `table_bits(src.len())`.
///
/// With `cap >= len + DIRECT_ROOM` the parse writes literals straight into `dst` (which may
/// then be uninitialised); otherwise into the scratch, and the block is assembled into `dst`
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
    // are below 1 << BITS. A match ends at most at len. The literals go to a buffer of len + ENC_ROOM
    // bytes (dst or the scratch).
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
            put!(out, sp, len, anchor, p, end, ip - r);
            anchor = end;
            base = end;
            if end >= limit {
                break;
            }
            *table.add(hash(rd64(sp.add(end - 2)))) = (end - 2) as u16;
            ip = end;
        }
        assemble(sc, src, dst, cap, out, anchor, len <= NARROW_MAX)
    }
}

/// As [`encode_plain`], with a dictionary: `src` is copied behind it in the scratch's window, and the
/// table starts as a copy of the dictionary's index. So there is one input, one table and one lookup
/// at each position. `BITS` is `dict_table_bits(src.len())`.
///
/// Positions count from the start of the window, and an entry keeps the low 16 bits of one. Taking
/// them from the current position mod 2^16 gives a distance of at most 65,535, the largest offset.
/// It is the distance of the position that was entered if that is in reach, and otherwise that of
/// the position 65,536 further on, which is only a candidate like any other: what counts is whether
/// the bytes match. A distance of 0 (exactly 65,536 back) is not a candidate.
///
/// With `UNDO`, for blocks of up to [`UNDO_MAX`] bytes, there is no copy of the index: the block uses
/// [`EncScratch::undo_table`], which holds the small index already, and takes its own entries out
/// again at the end.
///
/// The dictionary must be in the window ([`EncScratch::load_dict`]).
#[inline(always)]
pub(crate) unsafe fn encode_dict<S: Simd, const BITS: u32, const UNDO: bool>(
    sc: &mut EncScratch,
    src: &[u8],
    ix: &IndexRef<'_>,
    dst: *mut u8,
    cap: usize,
) -> Result<usize, Error> {
    let len = src.len();
    let n = ix.dict.len();
    let (end_all, limit) = (n + len, n + search_limit(len));
    // Both copies are checked: from here on the window has at least end_all bytes, and the table
    // 1 << BITS entries, which are those of the index.
    sc.window[n..end_all].copy_from_slice(src);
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
    debug_assert!(sc.window[..n] == *ix.dict);
    // Until the entries of this block are out of undo_table again, nothing may use it: a room of 0
    // makes load_dict fill it anew. Only a panic in the loop, which has none, would leave it so.
    let room = sc.window_max;
    if UNDO {
        sc.window_max = 0;
    }
    // An entry holds the low 16 bits of a position e <= q when q is looked up: a slot of the index,
    // which is 0 or below n (IndexRef) and so before the block, or an earlier probe or match in this
    // block. The distance (q - e) mod 2^16 is at most q - e, so the candidate r = q - distance is in
    // e..=q: inside the window, with at least as many bytes behind it as q has. This holds for any n
    // up to 65,535 and any len up to 65,536, whatever wrapped.
    //
    // The positions entered grow strictly: ip only grows, and end - 2 is behind the start of the
    // match, which is the last one looked up, and before the next, which is end. They are in
    // n..limit, so there are fewer than len <= UNDO_MAX of them: the log has room.
    //
    // SAFETY: hashes are below 1 << BITS. A probe is at q < limit = end_all - 8, so 8 bytes are
    // readable there and at r <= q; two probes at once load the 8 bytes at the first. All but the
    // probes that use diff_at_end are at most at limit - 4 = end_all - 12, so that diff may read 12
    // bytes at q and r. end - 2 is hashed only if n + MM <= end < limit. A match has r < q and ends
    // at most at end_all, and extend_back stays in the window. The literals go to a buffer of len +
    // ENC_ROOM bytes. The log has UNDO_MAX entries whenever a dictionary is in the window.
    unsafe {
        let mut out = start!(sc, dst, cap, len);
        let wp = sc.window.as_ptr();
        let table = if UNDO {
            sc.undo_table.as_mut_ptr()
        } else {
            sc.table.as_mut_ptr()
        };
        let mut log = sc.undo.as_mut_ptr();
        let hash = |x: u64| (hmul(x, IX_HSH) >> (64 - BITS)) as usize;
        // Puts position $q into slot $h; the value is what was there.
        macro_rules! enter {
            ($h:expr, $q:expr) => {{
                let h: usize = $h;
                let e = table.add(h);
                let old = *e;
                *e = $q as u16;
                if UNDO {
                    *log = (h as u32) << 16 | old as u32;
                    log = log.add(1);
                }
                old
            }};
        }
        let mut anchor = n;
        // As in encode_plain.
        let mut base = n;
        let mut ip = n;
        'outer: loop {
            let (r, x) = 'search: {
                // Looks up ip + $k and enters it; $w holds the 8 bytes at that position or at the
                // one before it. The hash and the first test use 6 bytes. $end: fewer than 12 bytes
                // may be left.
                macro_rules! at {
                    ($w:ident, $k:literal, $end:literal) => {
                        let q = ip + $k;
                        let y = $w >> (8 * ($k & 1));
                        let old = enter!(hash(y), q);
                        let r = q - (q as u16).wrapping_sub(old) as usize;
                        if rd32(wp.add(r)) == y as u32 {
                            let x = if $end {
                                diff_at_end::<DICT_AT>(wp, r, q, end_all - q)
                            } else {
                                diff::<DICT_AT>(wp, r, q)
                            };
                            // At least MM equal bytes, and not q itself.
                            if enough::<DICT_AT>(x) && r != q {
                                if q - r < MM && too_short::<DICT_AT>(wp, r, q, x, end_all - q) {
                                    *table.add(hash(y)) = old;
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
                // The first position apart from the loop: a match often follows directly on another,
                // and a branch of its own is predicted better.
                if ip + 7 <= limit {
                    let w0 = rd64(wp.add(ip));
                    at!(w0, 0, false);
                    ip += 1;
                }
                while ip + 7 <= limit {
                    let w0 = rd64(wp.add(ip));
                    at!(w0, 0, false);
                    at!(w0, 1, false);
                    let w2 = rd64(wp.add(ip + 2));
                    at!(w2, 2, false);
                    at!(w2, 3, false);
                    ip += 4;
                    ip += (ip - base) >> SKIP;
                }
                while ip < limit {
                    let w0 = rd64(wp.add(ip));
                    at!(w0, 0, true);
                    ip += 1;
                }
                break 'outer;
            };
            let end = ip + match_len::<DICT_AT>(wp, r, ip, x, end_all - ip);
            let p = extend_back(wp, ip, r, anchor);
            put!(out, wp, end_all, anchor, p, end, ip - r);
            anchor = end;
            base = end;
            if end >= limit {
                break;
            }
            enter!(hash(rd64(wp.add(end - 2))), end - 2);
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
            sc.window_max = room;
        }
        assemble(sc, src, dst, cap, out, anchor - n, false)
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
/// As [`encode_plain`]; `out` is where the parse of `src` with this scratch ended, and `anchor` the
/// end of its last match. `narrow` only without a dictionary and for up to [`NARROW_MAX`] bytes.
#[inline(always)]
unsafe fn assemble(
    sc: &mut EncScratch,
    src: &[u8],
    dst: *mut u8,
    cap: usize,
    out: Out,
    anchor: usize,
    narrow: bool,
) -> Result<usize, Error> {
    let len = src.len();
    let direct = cap >= len + DIRECT_ROOM;
    let mid = EncScratch::seqs_at(sc.max);
    // SAFETY: the literals are part of src, and their buffer holds the header and len bytes. The
    // sections are written at dst only if total <= cap.
    unsafe {
        let rest = len - anchor;
        ptr::copy_nonoverlapping(src.as_ptr().add(anchor), out.lit, rest);
        let block = if direct { dst } else { sc.buf.as_mut_ptr() };
        let lits_end = out.lit.offset_from(block) as usize + rest;
        let seqs = sc.seqs.as_ptr();
        let offs = &sc.seqs[out.off.offset_from(seqs) as usize..mid];
        let toks = &sc.seqs[mid..out.tok.offset_from(seqs) as usize];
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
        ptr::copy_nonoverlapping(src.as_ptr(), dst, len);
        Ok(len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::scalar::Scalar;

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
                    diff::<AT>(sp, 0, q)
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
    fn mixture(seed: u64, n: usize) -> Vec<u8> {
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
            same::<BITS_64K>(sc, &mixture(2, MAX_BLOCK_SIZE));
        }
    }

    /// A block that did not come to its end leaves a window room of 0, and then the next block gets a
    /// new copy of the index.
    #[test]
    fn an_unfinished_block_has_the_table_filled_again() {
        let dict = mixture(3, 500);
        let small: Vec<u16> = (0..1 << IX_SMALL_BITS).map(|i| i % 500).collect();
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
        sc.load_dict(&ix);
        assert!(sc.undo_table == small);
        sc.undo_table.fill(u16::MAX);
        sc.window_max = 0;
        sc.load_dict(&ix);
        assert!(sc.undo_table == small && sc.window_max == 100);
    }
}
