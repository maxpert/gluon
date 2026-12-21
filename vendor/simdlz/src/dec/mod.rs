//! The decoder: a port of zxc-C 1.1.0's sequence decode loop (`zxc_decode_block_spl_impl`,
//! `DECODE_SPL_BATCH_4X` / `DECODE_SPL_SEQ`, the 1x wild-copy loop, the exact tail).
//!
//! Generic over the level's [`Simd`] primitives: `copy16`, `copy32`, `fill16` (fill runs),
//! `overlap_short` / `overlap_run32` (in-output offsets 2..31). Everything else (parsing,
//! varints, every bound and offset check, the loop structure) is shared plain Rust; the loop
//! body is one `#[inline(never)]` function per level (`Simd::spl`), compiled with the level's
//! features.
//!
//! Three output modes, fixed per entry point:
//! - `MODE_PAD`: the output has `n + ZPAD` writable, initialised bytes (the decoder's own
//!   `[dictionary | block | tail]` buffer). The 4x and 1x loops may write into the pad; a failed
//!   batch reserve means the block is corrupt. This is zxc-C's own shape.
//! - `MODE_UNINIT`: the same, in `n + ZPAD` bytes that need not be initialised: a `Vec`'s spare
//!   capacity, or a caller's `dst` of `decompressed_buffer_len(n)` bytes. Never reads a byte it
//!   has not written: in-output offsets below 32 (which the crate's own encoder never emits
//!   without a dictionary) are copied byte by byte instead of by the 32-byte shuffles, which
//!   read ahead of the write position. Without a dictionary it is the fastest loop (measured on
//!   NEON at 4 KiB: 5-6% fewer instructions per block than `MODE_PAD` without a dictionary).
//! - `MODE_EXACT`: the output is exactly the caller's `n` bytes. The 4x loop runs while a
//!   batch's worst case fits; when an escaped sequence's reserve fails, that one sequence is
//!   decoded with exact copies and the rest of the block goes to the 1x and exact loops. No
//!   per-batch rollback state.
//!
//! Corrupt input is an error, never a panic or an out-of-bounds access: every check of the C
//! safe paths is kept (the varint sentinel included).

use core::hint::cold_path;
use core::ptr;

pub(crate) use crate::format::Spl;
use crate::format::{block, check_tail, parse_spl, Block};
use crate::simd::{
    Simd, EXACT_SEQ_IN_LOOP, INLINE_OVERLAP_BYTES, PLAIN_CAP, SIMD_COPY_OUT, UNINIT_ROOM_BOUND,
};
use crate::Error;

/// Working room past `n` the pad modes write into (`decompressed_buffer_len` is `n + ZPAD`).
pub(crate) const ZPAD: usize = 192;
/// Bytes past the block start of a decoder's own buffer: `ZPAD`, plus room for the 32-byte
/// pattern reads that start below the capacity.
pub(crate) const BTAIL: usize = 256;

pub(crate) const MODE_PAD: u8 = 0;
pub(crate) const MODE_UNINIT: u8 = 1;
pub(crate) const MODE_EXACT: u8 = 2;

const PAD_SIZE: usize = 32; // ZXC_PAD_SIZE
const MAX_SEQ_OUT: usize = 33; // ZXC_SPL_MAX_INLINE_OUT_PER_SEQ
const MARGIN_4X: usize = 4 * MAX_SEQ_OUT + PAD_SIZE + 4; // d_margin_4x = 168
const LIT_MARGIN_4X: usize = 56; // 4 * (ZXC_TOKEN_LL_MASK - 1)
const VARINT_INVALID: usize = 2 << 21; // 2 * ZXC_BLOCK_SIZE_MAX
const MIN_ML: usize = 5;
const MAX_INLINE_ML: usize = 19;

// ------------------------------------------------------------------ copies (plain Rust over S)

/// zxc_wild_copy32: at least one chunk, overshoot <= 31.
#[inline(always)]
unsafe fn wild_copy32<S: Simd>(mut d: *mut u8, mut s: *const u8, len: usize) {
    // SAFETY: caller guarantees roundup32(max(len, 1)) bytes readable at s and writable at d.
    unsafe {
        S::copy32(d, s);
        if len > 32 {
            cold_path();
            let mut rem = len - 32;
            d = d.add(32);
            s = s.add(32);
            while rem > 32 {
                S::copy32(d, s);
                d = d.add(32);
                s = s.add(32);
                rem -= 32;
            }
            S::copy32(d, s);
        }
    }
}

/// A literal run's wild copy: the same 32-byte chunks as `wild_copy32` (at 0, 32, .. below
/// `len`, at least one), so the same bytes. In `MODE_UNINIT` and `MODE_EXACT` it peels the
/// second chunk (no pointer setup for 33..=64-byte runs, the common long run) and counts the
/// rest down, a 4-instruction loop on aarch64 with post-incremented pointers; `MODE_PAD` uses
/// `wild_copy32` as is.
///
/// Measured (`simdlz-gate counters`, crate instructions per block against `wild_copy32`): on
/// NEON `wild_copy32` compiles to a base+index loop of 8 instructions per 32 bytes in
/// `MODE_UNINIT` (the baseline gets 5 from the same source), costing literal-heavy blocks up to
/// 1.04x the baseline; this form cuts osdb 12% and no cell rises (NEON, scalar; x86 SSE4.2 and
/// scalar under callgrind). `MODE_PAD` keeps `wild_copy32`: there this form moves the
/// dictionary gates' register allocation (scalar P1/P2 up to +3.5%). `MODE_EXACT` takes it
/// together with the held 4x bound (see `spl_impl`); on its own it cost x86 scalar 3.4%.
#[inline(always)]
unsafe fn lit_copy32<S: Simd, const MODE: u8>(d: *mut u8, s: *const u8, len: usize) {
    // SAFETY: caller guarantees roundup32(max(len, 1)) bytes readable at s and writable at d.
    // Chunk i (at 32 * i) is copied for i < max(1, ceil(len / 32)): chunk 1 only when
    // len > 32, and the loop copies chunks 2 ..= 1 + k with k = ceil(len / 32) - 2 =
    // (len - 33) >> 5 >= 1 (len > 64), so every access is below roundup32(len).
    unsafe {
        if MODE == MODE_PAD {
            wild_copy32::<S>(d, s, len);
            return;
        }
        S::copy32(d, s);
        if len > 32 {
            cold_path();
            S::copy32(d.add(32), s.add(32));
            if len > 64 {
                let mut k = (len - 33) >> 5;
                let mut d = d.add(32);
                let mut s = s.add(32);
                loop {
                    d = d.add(32);
                    s = s.add(32);
                    S::copy32(d, s);
                    k -= 1;
                    if k == 0 {
                        break;
                    }
                }
            }
        }
    }
}

/// 32 bytes of `b` at d.
#[inline(always)]
unsafe fn splat32<S: Simd>(d: *mut u8, b: u8) {
    // SAFETY: caller guarantees 32 writable bytes at d.
    unsafe {
        S::fill16(d, b);
        S::fill16(d.add(16), b);
    }
}

/// zxc_decode_fill_run (off == 1).
#[inline(always)]
unsafe fn fill_run<S: Simd>(d: *mut u8, b: u8, ml: usize) {
    // SAFETY: caller guarantees d .. d + roundup32(ml) + 32 writable.
    unsafe {
        splat32::<S>(d, b);
        if ml > 32 {
            cold_path();
            let mut p = d;
            let last = d.add(ml - 32);
            loop {
                p = p.add(32);
                splat32::<S>(p, b);
                if p >= last {
                    break;
                }
            }
        }
    }
}

/// An overlapping in-output match (off 2..=31) byte by byte: reads only bytes it or the
/// decoder wrote (`MODE_UNINIT`).
#[cold]
#[inline(never)]
unsafe fn overlap_bytes(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: caller guarantees off bytes written before d and ml writable at d; byte i reads
    // d - off + i < d + i, written before it.
    unsafe {
        for i in 0..ml {
            *d.add(i) = *d.add(i).sub(off);
        }
    }
}

/// `MODE_UNINIT`'s overlapping match: `overlap_bytes` as a call, or with
/// `INLINE_OVERLAP_BYTES` (x86) the same loop inlined as a cold path.
#[inline(always)]
unsafe fn overlap_uninit(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: as overlap_bytes.
    unsafe {
        if INLINE_OVERLAP_BYTES {
            cold_path();
            for i in 0..ml {
                *d.add(i) = *d.add(i).sub(off);
            }
        } else {
            overlap_bytes(d, off, ml);
        }
    }
}

/// zxc_decode_copy_match (any ml).
#[inline(always)]
unsafe fn copy_match<S: Simd, const MODE: u8>(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: caller contract of spl_impl (off checked against the floor; output room).
    unsafe {
        if off >= 32 {
            wild_copy32::<S>(d, d.sub(off), ml);
        } else if off == 1 {
            fill_run::<S>(d, *d.sub(1), ml);
        } else if MODE == MODE_UNINIT {
            overlap_uninit(d, off, ml);
        } else {
            S::overlap_run32(d, off, ml);
        }
    }
}

/// zxc_decode_copy_match_short (ml <= 32).
#[inline(always)]
unsafe fn copy_match_short<S: Simd, const MODE: u8>(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: as copy_match.
    unsafe {
        // C: LIKELY(off >= 32)
        if off >= 32 {
            S::copy32(d, d.sub(off));
        } else if off == 1 {
            cold_path();
            fill_run::<S>(d, *d.sub(1), ml);
        } else if MODE == MODE_UNINIT {
            overlap_uninit(d, off, ml);
        } else {
            cold_path();
            S::overlap_short(d, off, ml);
        }
    }
}

#[inline(always)]
unsafe fn copy_match_spl<S: Simd, const MODE: u8>(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: as copy_match.
    unsafe {
        if ml <= MAX_INLINE_ML {
            copy_match_short::<S, MODE>(d, off, ml);
        } else {
            copy_match::<S, MODE>(d, off, ml);
        }
    }
}

/// zxc_decode_copy_match_exact: no overshoot; overlapping runs by doubling. Plain Rust.
#[inline(never)]
unsafe fn copy_match_exact(d: *mut u8, off: usize, ml: usize) {
    // SAFETY: caller guarantees off <= bytes before d in the buffer and ml writable at d; every
    // read is of a byte written before it.
    unsafe {
        let s = d.sub(off);
        if off >= ml {
            ptr::copy_nonoverlapping(s, d, ml);
        } else if ml < 16 {
            for i in 0..ml {
                *d.add(i) = *s.add(i);
            }
        } else {
            let mut n = off;
            ptr::copy_nonoverlapping(s, d, n);
            while n <= ml - n {
                ptr::copy_nonoverlapping(d, d.add(n), n);
                n <<= 1;
            }
            ptr::copy_nonoverlapping(d, d.add(n), ml - n);
        }
    }
}

/// zxc_read_varint: VARINT_INVALID on a short or out-of-spec varint (never reads past end).
#[inline(always)]
unsafe fn rvarint(e: &mut *const u8, end: *const u8) -> usize {
    let p = *e;
    // SAFETY: every read is below `end`, checked before it.
    unsafe {
        if p >= end {
            return VARINT_INVALID;
        }
        let b0 = *p as usize;
        if b0 < 0x80 {
            *e = p.add(1);
            return b0;
        }
        if b0 < 0xC0 {
            if p.add(1) >= end {
                *e = end;
                return VARINT_INVALID;
            }
            *e = p.add(2);
            return (b0 & 0x3F) | ((*p.add(1) as usize) << 6);
        }
        if b0 < 0xE0 {
            if p.add(2) >= end {
                *e = end;
                return VARINT_INVALID;
            }
            *e = p.add(3);
            return (b0 & 0x1F) | ((*p.add(1) as usize) << 5) | ((*p.add(2) as usize) << 13);
        }
    }
    *e = end;
    VARINT_INVALID
}

#[inline(always)]
unsafe fn le32(p: *const u8) -> u32 {
    // SAFETY: callers pass a pointer with 4 readable bytes.
    u32::from_le(unsafe { ptr::read_unaligned(p as *const u32) })
}
#[inline(always)]
unsafe fn le64(p: *const u8) -> u64 {
    // SAFETY: callers pass a pointer with 8 readable bytes.
    u64::from_le(unsafe { ptr::read_unaligned(p as *const u64) })
}

/// `MODE_EXACT`: one sequence with exact copies, after its batch reserve failed. `ll` literal
/// bytes still to copy (0 when already copied), `ml` the full match length.
#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn seq_exact(
    d: *mut u8,
    d_end: *mut u8,
    d_floor: *const u8,
    l: *const u8,
    l_end: *const u8,
    ll: usize,
    ml: usize,
    off: usize,
) -> Result<(*mut u8, *const u8), Error> {
    // SAFETY: every copy is checked against d_end and l_end first; the offset against d_floor.
    // A batch may have moved the literal cursor past l_end (literal lengths are checked against
    // the literals only at the end of a batch), so l > l_end is rejected before any distance
    // between the two is taken; d <= d_end holds (batch entry margin).
    unsafe {
        if l > l_end || ll > l_end.offset_from(l) as usize || ll > d_end.offset_from(d) as usize {
            return Err(Error::Corrupt);
        }
        ptr::copy_nonoverlapping(l, d, ll);
        let (d, l) = (d.add(ll), l.add(ll));
        if (d as usize - d_floor as usize) < off {
            return Err(Error::BadOffset);
        }
        if ml > d_end.offset_from(d) as usize {
            return Err(Error::Corrupt);
        }
        copy_match_exact(d, off, ml);
        Ok((d.add(ml), l))
    }
}

/// The sequence loop for a block of `n` bytes, trailing literals included. Returns the extras
/// cursor after the last sequence (in `[ext start, ext end]`); the caller checks the extras and
/// the tail ([`finish`]).
///
/// `n` is not passed: it is `cap - ZPAD` in the pad modes and `cap` in `MODE_EXACT`, so the
/// block end is `d_end` less the pad. Values needed only at the block end are not kept across
/// the loops (the block start, `n`, the extras start), and the result fits in two registers.
/// Each value kept live across the 4x batch costs a register the batch needs (measured on NEON:
/// keeping the three to the end cost up to 12% more instructions per block on the dictionary
/// gates, from spills and rematerialised table addresses in the escape paths).
///
/// # Safety
/// `cap` bytes writable at dst (`n + ZPAD` in the pad modes, `n` in `MODE_EXACT`; `n` is
/// derived from `cap` this way, so `cap` must be exactly that), initialised
/// except in `MODE_UNINIT`; in `MODE_PAD` 32 more readable past `cap` (the pattern reads);
/// with DICT, `dn` initialised bytes before dst in the same allocation; `s` as `parse_spl`
/// returns it (lits.len() >= n_lit + 32; tok n_seq bytes; off n_seq * width bytes). Called only
/// from the level's `spl` entry.
#[inline(always)]
pub(crate) unsafe fn spl_impl<S: Simd, const DICT: bool, const OFF8: bool, const MODE: u8>(
    s: &Spl<'_>,
    dst: *mut u8,
    cap: usize,
    dn: usize,
) -> Result<*const u8, Error> {
    let cap = if PLAIN_CAP {
        cap
    } else {
        core::hint::black_box(cap)
    };
    let dict_size = if DICT { dn } else { 0 };
    let exact = MODE == MODE_EXACT;
    // SAFETY: (whole body) pointer arithmetic stays inside the buffers described above; every
    // copy is preceded by the C safe paths' bound checks (batch entry margins, escape reserves,
    // 1x reserve, exact checks), and every offset is checked against d_floor while
    // d_ptr < d_bounds (past it no encodable offset reaches below d_floor).
    unsafe {
        let lp0 = s.lits.as_ptr();
        let mut l_ptr = lp0;
        let l_end = lp0.add(s.n_lit);
        // RAW: lits runs to the payload end; RLE: n_lit + 32. Either way C's zxc_raw_lit_stop.
        let reach = LIT_MARGIN_4X + PAD_SIZE;
        let l_stop = if s.lits.len() < reach {
            lp0
        } else {
            lp0.add((s.lits.len() - reach).min(s.n_lit) + 1)
        };
        let mut t_ptr = s.tok.as_ptr();
        let mut o_ptr = s.off.as_ptr();
        let mut e_ptr = s.ext.as_ptr();
        let e_end = e_ptr.add(s.ext.len());
        let mut d_ptr = dst;
        let d_end = dst.add(cap);
        let d_floor = (dst as *const u8).wrapping_sub(dict_size);
        let d_end_safe = if cap > MARGIN_4X {
            d_end.sub(MARGIN_4X)
        } else {
            dst
        };
        // Room for a 4x batch at d (d <= d_end always holds). MODE_PAD and MODE_EXACT compare
        // against the precomputed bound; on aarch64 MODE_UNINIT recomputes the distance each
        // batch, which keeps one value fewer live across the loop (x86 MODE_UNINIT takes the
        // bound: see UNINIT_ROOM_BOUND). MODE_EXACT measured best with the bound plus the
        // peeled literal copy (`lit_copy32`) on every level (P4-exact crate instructions per
        // block against the distance form with `wild_copy32`: NEON 0.96x, aarch64 scalar 0.98x,
        // x86 SSE4.2 0.94x and scalar 0.93x with EXACT_SEQ_IN_LOOP); the bound alone cost NEON
        // 1.8%.
        let room4 = |d: *mut u8| {
            if MODE != MODE_UNINIT || UNINIT_ROOM_BOUND {
                d < d_end_safe
            } else {
                d_end as usize - d as usize > MARGIN_4X
            }
        };
        let off_span: usize = if OFF8 { 1 << 8 } else { 1 << 16 };
        let span = off_span.saturating_sub(dict_size);
        let d_bounds = if span >= cap { d_end } else { dst.add(span) };
        let ow: usize = if OFF8 { 1 } else { 2 };
        let mut n_seq = s.n_seq;
        // A 4x loop whose mode bit is set in S::DEC_TOKEN_END_SAFE / _FAST tests the token
        // cursor against the token end and leaves n_seq alone; n_seq is rederived after it
        // (every batch and every failed reserve leaves t_ptr at the next sequence to decode).
        let tok_safe = S::DEC_TOKEN_END_SAFE & (1 << MODE) != 0;
        let tok_fast = S::DEC_TOKEN_END_FAST & (1 << MODE) != 0;
        // One past the token section (parse_spl splits exactly n_seq tokens off).
        let t_end = t_ptr.add(s.n_seq);
        let more4_safe = |t: *const u8, n: usize| {
            if tok_safe {
                t_end as usize - t as usize >= 4
            } else {
                n >= 4
            }
        };
        let more4_fast = |t: *const u8, n: usize| {
            if tok_fast {
                t_end as usize - t as usize >= 4
            } else {
                n >= 4
            }
        };
        // MODE_EXACT: the sequence whose reserve failed (literals still to copy, match length,
        // offset), decoded by seq_exact after the loop, unless EXACT_SEQ_IN_LOOP (x86) decodes
        // it at the failed reserve. On aarch64 keeping that call out of the loop body keeps the
        // batch's values in registers (a call inside clobbers the caller-saved ones); on x86 the
        // call inside measured better (see EXACT_SEQ_IN_LOOP).
        let mut pend = (0usize, 0usize, 0usize);

        // One sequence of a 4x batch: `$k` its index (0..4), `$nrem` the sequences after it.
        macro_rules! seq {
            ($k:expr, $ll:expr, $ml:expr, $off:expr, $reserve:expr, $nrem:expr, $safe:expr, $lb:lifetime) => {{
                let mut ll: usize = $ll;
                let mut ml: usize = $ml;
                let off: usize = $off;
                if ll == 15 {
                    cold_path();
                    ll += rvarint(&mut e_ptr, e_end);
                    let reserve: usize = $reserve;
                    if (ll + reserve) as isize > l_end.offset_from(l_ptr) || ll + ml + MIN_ML + $nrem * MAX_SEQ_OUT + PAD_SIZE > d_end.offset_from(d_ptr) as usize {
                        if !exact {
                            return Err(Error::Corrupt);
                        }
                        if ml == 15 {
                            ml += rvarint(&mut e_ptr, e_end);
                        }
                        if EXACT_SEQ_IN_LOOP {
                            (d_ptr, l_ptr) = seq_exact(d_ptr, d_end, d_floor, l_ptr, l_end, ll, ml + MIN_ML, off)?;
                        } else {
                            pend = (ll, ml + MIN_ML, off);
                        }
                        t_ptr = t_ptr.sub($nrem);
                        o_ptr = o_ptr.sub($nrem * ow);
                        if !(if $safe { tok_safe } else { tok_fast }) {
                            n_seq -= $k + 1;
                        }
                        break $lb false;
                    }
                    lit_copy32::<S, MODE>(d_ptr, l_ptr, ll);
                } else {
                    S::copy16(d_ptr, l_ptr);
                }
                l_ptr = l_ptr.add(ll);
                d_ptr = d_ptr.add(ll);
                if ml == 15 {
                    cold_path();
                    ml += rvarint(&mut e_ptr, e_end);
                    if ml + MIN_ML + $nrem * MAX_SEQ_OUT + PAD_SIZE > d_end.offset_from(d_ptr) as usize {
                        if !exact {
                            return Err(Error::Corrupt);
                        }
                        if EXACT_SEQ_IN_LOOP {
                            (d_ptr, l_ptr) = seq_exact(d_ptr, d_end, d_floor, l_ptr, l_end, 0, ml + MIN_ML, off)?;
                        } else {
                            pend = (0, ml + MIN_ML, off);
                        }
                        t_ptr = t_ptr.sub($nrem);
                        o_ptr = o_ptr.sub($nrem * ow);
                        if !(if $safe { tok_safe } else { tok_fast }) {
                            n_seq -= $k + 1;
                        }
                        break $lb false;
                    }
                    ml += MIN_ML;
                    if $safe && (d_ptr as usize - d_floor as usize) < off {
                        return Err(Error::BadOffset);
                    }
                    copy_match::<S, MODE>(d_ptr, off, ml);
                } else {
                    ml += MIN_ML;
                    if $safe && (d_ptr as usize - d_floor as usize) < off {
                        return Err(Error::BadOffset);
                    }
                    copy_match_short::<S, MODE>(d_ptr, off, ml);
                }
                d_ptr = d_ptr.add(ml);
            }};
        }
        // Sequence `$k`'s offset (0..4) in a batch, after o_ptr moved past the batch's 4 offsets:
        // from the batch's offsets word `$offs`, or (S::DEC_OFF_LOADS) loaded on its own at
        // o_ptr - (4 - k) * ow, inside the 4 * ow bytes the batch consumes (the bytes the word
        // holds; a batch runs only while 4 sequences remain).
        macro_rules! off_at {
            ($offs:expr, $k:expr, $shift:expr) => {{
                let k: usize = $k;
                1 + if !S::DEC_OFF_LOADS {
                    (($offs >> $shift) & 0xFFFF) as usize
                } else if OFF8 {
                    *o_ptr.sub(4 - k) as usize
                } else {
                    u16::from_le(ptr::read_unaligned(o_ptr.sub(2 * (4 - k)) as *const u16)) as usize
                }
            }};
        }
        macro_rules! batch {
            ($safe:expr, $lb:lifetime) => {{
                let tokens = le32(t_ptr) as usize;
                t_ptr = t_ptr.add(4);
                let offs: u64 = if S::DEC_OFF_LOADS {
                    o_ptr = o_ptr.add(4 * ow);
                    0
                } else if OFF8 {
                    let x = le32(o_ptr) as u64;
                    o_ptr = o_ptr.add(4);
                    let x = (x | (x << 16)) & 0x0000_FFFF_0000_FFFF;
                    (x | (x << 8)) & 0x00FF_00FF_00FF_00FF
                } else {
                    let x = le64(o_ptr);
                    o_ptr = o_ptr.add(8);
                    x
                };
                seq!(
                    0usize,
                    (tokens & 0xF0) >> 4,
                    tokens & 0x0F,
                    off_at!(offs, 0usize, 0),
                    ((tokens >> 12) & 0xF) + ((tokens >> 20) & 0xF) + ((tokens >> 28) & 0xF),
                    3usize,
                    $safe,
                    $lb
                );
                seq!(
                    1usize,
                    (tokens & 0xF000) >> 12,
                    (tokens & 0xF00) >> 8,
                    off_at!(offs, 1usize, 16),
                    ((tokens >> 20) & 0xF) + ((tokens >> 28) & 0xF),
                    2usize,
                    $safe,
                    $lb
                );
                seq!(
                    2usize,
                    (tokens & 0xF0_0000) >> 20,
                    (tokens & 0x0F_0000) >> 16,
                    off_at!(offs, 2usize, 32),
                    (tokens >> 28) & 0xF,
                    1usize,
                    $safe,
                    $lb
                );
                seq!(
                    3usize,
                    (tokens >> 28) & 0xF,
                    (tokens >> 24) & 0x0F,
                    off_at!(offs, 3usize, 48),
                    0usize,
                    0usize,
                    $safe,
                    $lb
                );
                if !(if $safe { tok_safe } else { tok_fast }) {
                    n_seq -= 4;
                }
            }};
        }

        // SAFE loop: offsets checked until d_bounds. In MODE_EXACT a failed reserve decodes its
        // sequence exactly (at the reserve with EXACT_SEQ_IN_LOOP, else from `pend` after the
        // loops; seq_exact checks the offset) and leaves the rest of the block to the 1x and
        // exact loops.
        let mut tail = false;
        while more4_safe(t_ptr, n_seq) && room4(d_ptr) && l_ptr < l_stop && d_ptr < d_bounds {
            let ok = 'b: {
                batch!(true, 'b);
                true
            };
            if !ok {
                tail = true;
                break;
            }
        }
        if tok_safe && !tok_fast {
            n_seq = t_end as usize - t_ptr as usize;
        }
        // FAST loop: no encodable offset reaches below d_floor.
        while !tail && more4_fast(t_ptr, n_seq) && room4(d_ptr) && l_ptr < l_stop {
            let ok = 'f: {
                batch!(false, 'f);
                true
            };
            if !ok {
                tail = true;
                break;
            }
        }
        if tok_fast {
            n_seq = t_end as usize - t_ptr as usize;
        }
        if exact && tail && !EXACT_SEQ_IN_LOOP {
            let (ll, ml, off) = pend;
            (d_ptr, l_ptr) = seq_exact(d_ptr, d_end, d_floor, l_ptr, l_end, ll, ml, off)?;
        }
        if l_ptr > l_end {
            return Err(Error::Corrupt);
        }
        // 1x fast path (wild copies), hands over to the exact path near the end.
        while n_seq > 0 {
            let (t_save, o_save, e_save) = (t_ptr, o_ptr, e_ptr);
            let token = *t_ptr as usize;
            t_ptr = t_ptr.add(1);
            let off = 1 + if OFF8 {
                let v = *o_ptr as usize;
                o_ptr = o_ptr.add(1);
                v
            } else {
                let v = u16::from_le(ptr::read_unaligned(o_ptr as *const u16)) as usize;
                o_ptr = o_ptr.add(2);
                v
            };
            let mut ll = token >> 4;
            let mut ml = token & 15;
            if ll == 15 {
                ll += rvarint(&mut e_ptr, e_end);
            }
            if ml == 15 {
                ml += rvarint(&mut e_ptr, e_end);
            }
            ml += MIN_ML;
            if ll + ml + PAD_SIZE > d_end.offset_from(d_ptr) as usize
                || ll > l_end.offset_from(l_ptr) as usize
            {
                t_ptr = t_save;
                o_ptr = o_save;
                e_ptr = e_save;
                break;
            }
            if ll < 15 {
                S::copy16(d_ptr, l_ptr);
            } else {
                lit_copy32::<S, MODE>(d_ptr, l_ptr, ll);
            }
            l_ptr = l_ptr.add(ll);
            d_ptr = d_ptr.add(ll);
            if d_ptr < d_bounds && (d_ptr as usize - d_floor as usize) < off {
                return Err(Error::BadOffset);
            }
            copy_match_spl::<S, MODE>(d_ptr, off, ml);
            d_ptr = d_ptr.add(ml);
            n_seq -= 1;
        }
        // Exact path.
        while n_seq > 0 {
            let token = *t_ptr as usize;
            t_ptr = t_ptr.add(1);
            let off = 1 + if OFF8 {
                let v = *o_ptr as usize;
                o_ptr = o_ptr.add(1);
                v
            } else {
                let v = u16::from_le(ptr::read_unaligned(o_ptr as *const u16)) as usize;
                o_ptr = o_ptr.add(2);
                v
            };
            let mut ll = token >> 4;
            let mut ml = token & 15;
            if ll == 15 {
                ll += rvarint(&mut e_ptr, e_end);
            }
            if ml == 15 {
                ml += rvarint(&mut e_ptr, e_end);
            }
            ml += MIN_ML;
            if ll > l_end.offset_from(l_ptr) as usize || ll > d_end.offset_from(d_ptr) as usize {
                return Err(Error::Corrupt);
            }
            ptr::copy_nonoverlapping(l_ptr, d_ptr, ll);
            l_ptr = l_ptr.add(ll);
            d_ptr = d_ptr.add(ll);
            if (d_ptr as usize - d_floor as usize) < off {
                return Err(Error::BadOffset);
            }
            if ml > d_end.offset_from(d_ptr) as usize {
                return Err(Error::Corrupt);
            }
            copy_match_exact(d_ptr, off, ml);
            d_ptr = d_ptr.add(ml);
            n_seq -= 1;
        }
        // The sequences ended at d_ptr <= d_end (the 4x entry margin and escape reserves, the 1x
        // reserve and the exact checks bound every advance by d_end); the remaining literals
        // must produce exactly the rest of the block, whose end is d_end less the pad (cap is
        // n + ZPAD in the pad modes, n in MODE_EXACT). room < pad is d_ptr past the block end.
        let room = d_end.offset_from(d_ptr) as usize;
        let pad = if exact { 0 } else { ZPAD };
        if room < pad {
            return Err(Error::Corrupt);
        }
        let rem = l_end.offset_from(l_ptr) as usize;
        if rem != room - pad {
            return Err(Error::LengthMismatch);
        }
        ptr::copy_nonoverlapping(l_ptr, d_ptr, rem);
        Ok(e_ptr)
    }
}

/// The extras and tail checks after `spl_impl` returned its extras cursor `e`.
#[inline(always)]
fn finish(s: &Spl<'_>, e: *const u8) -> Result<(), Error> {
    // e is in [ext start, ext end] (rvarint never moves past the end): plain address arithmetic.
    check_tail(s, e as usize - s.ext.as_ptr() as usize)
}

/// Copies exactly `n` bytes from s to d (non-overlapping): 64 bytes per step with the level's
/// copies, then 16-byte steps, then a byte tail.
#[inline(always)]
unsafe fn copy_out<S: Simd>(d: *mut u8, s: *const u8, n: usize) {
    // SAFETY: caller guarantees n readable at s, n writable at d, no overlap; every access
    // below is inside [0, n).
    unsafe {
        let mut i = 0;
        while i + 64 <= n {
            S::copy32(d.add(i), s.add(i));
            S::copy32(d.add(i + 32), s.add(i + 32));
            i += 64;
        }
        while i + 16 <= n {
            S::copy16(d.add(i), s.add(i));
            i += 16;
        }
        while i < n {
            *d.add(i) = *s.add(i);
            i += 1;
        }
    }
}

/// Decodes a sequence block into the buffer at `base` (`dn` dictionary bytes before it, `n +
/// BTAIL` initialised bytes from it).
#[inline(always)]
unsafe fn spl_own<S: Simd>(s: &Spl<'_>, base: *mut u8, dn: usize, n: usize) -> Result<(), Error> {
    let cap = n + ZPAD;
    // SAFETY: the buffer holds dn dictionary bytes then n + BTAIL >= cap + 32 bytes; cap is
    // n + ZPAD (spl_impl takes the block end as cap - ZPAD in MODE_PAD).
    let e = unsafe {
        match (dn == 0, s.off8) {
            (true, true) => S::spl::<false, true, MODE_PAD>(s, base, cap, 0),
            (true, false) => S::spl::<false, false, MODE_PAD>(s, base, cap, 0),
            (false, true) => S::spl::<true, true, MODE_PAD>(s, base, cap, dn),
            (false, false) => S::spl::<true, false, MODE_PAD>(s, base, cap, dn),
        }
    }?;
    finish(s, e)
}

/// Decodes into `buf` = `[dictionary (dn) | block | tail]` (`buf.len() >= dn + out.len() +
/// BTAIL`), then copies the block to `out`. Called only through a level's entry point.
#[inline(always)]
pub(crate) unsafe fn own_into_impl<S: Simd>(
    rle: &mut Vec<u8>,
    buf: &mut [u8],
    dn: usize,
    src: &[u8],
    out: &mut [u8],
) -> Result<(), Error> {
    let n = out.len();
    debug_assert!(buf.len() >= dn + n + BTAIL);
    match block(src)? {
        Block::Raw(p) => {
            if p.len() != n {
                return Err(Error::LengthMismatch);
            }
            out.copy_from_slice(p);
            Ok(())
        }
        Block::Seq(p) => {
            let s = parse_spl::<S>(p, rle, n)?;
            // Derived from the whole buffer: the decode loop reads the dictionary before base.
            // SAFETY: dn <= buf.len().
            let base = unsafe { buf.as_mut_ptr().add(dn) };
            // SAFETY: buf holds dn dictionary bytes then >= n + BTAIL initialised bytes.
            unsafe { spl_own::<S>(&s, base, dn, n) }?;
            if SIMD_COPY_OUT {
                // SAFETY: base holds n decoded bytes; out holds n; distinct allocations.
                unsafe { copy_out::<S>(out.as_mut_ptr(), base, n) };
            } else {
                out.copy_from_slice(&buf[dn..dn + n]);
            }
            Ok(())
        }
    }
}

/// Decodes into `buf` = `[dictionary (dn) | block | tail]`, leaving the block at
/// `buf[dn..dn + n]`. Called only through a level's entry point.
#[inline(always)]
pub(crate) unsafe fn own_ref_impl<S: Simd>(
    rle: &mut Vec<u8>,
    buf: &mut [u8],
    dn: usize,
    src: &[u8],
    n: usize,
) -> Result<(), Error> {
    debug_assert!(buf.len() >= dn + n + BTAIL);
    match block(src)? {
        Block::Raw(p) => {
            if p.len() != n {
                return Err(Error::LengthMismatch);
            }
            buf[dn..dn + n].copy_from_slice(p);
            Ok(())
        }
        Block::Seq(p) => {
            let s = parse_spl::<S>(p, rle, n)?;
            // SAFETY: dn <= buf.len() (as own_into_impl).
            let base = unsafe { buf.as_mut_ptr().add(dn) };
            // SAFETY: as own_into_impl.
            unsafe { spl_own::<S>(&s, base, dn, n) }
        }
    }
}

/// Decodes a block without a dictionary into exactly `out`. Called only through a level's
/// entry point.
#[inline(always)]
pub(crate) unsafe fn exact_impl<S: Simd>(
    rle: &mut Vec<u8>,
    src: &[u8],
    out: &mut [u8],
) -> Result<(), Error> {
    let n = out.len();
    match block(src)? {
        Block::Raw(p) => {
            if p.len() != n {
                return Err(Error::LengthMismatch);
            }
            out.copy_from_slice(p);
            Ok(())
        }
        Block::Seq(p) => {
            let s = parse_spl::<S>(p, rle, n)?;
            let d = out.as_mut_ptr();
            // SAFETY: out holds exactly n initialised bytes; MODE_EXACT writes and reads only
            // inside them; cap is n (spl_impl takes the block end as cap in MODE_EXACT).
            let e = unsafe {
                if s.off8 {
                    S::spl::<false, true, MODE_EXACT>(&s, d, n, 0)
                } else {
                    S::spl::<false, false, MODE_EXACT>(&s, d, n, 0)
                }
            }?;
            finish(&s, e)
        }
    }
}

/// Decodes a block without a dictionary into `dst`, which has `n + ZPAD` writable, possibly
/// uninitialised bytes (a `Vec`'s spare capacity, or a caller's padded slice). On `Ok`,
/// `dst[..n]` holds the block; `dst[n..n + ZPAD]` is working room, written only with bytes of
/// `src`, of the RLE scratch or of the output itself; nothing past `n + ZPAD` is touched.
/// Called only through a level's entry point.
#[inline(always)]
pub(crate) unsafe fn append_impl<S: Simd>(
    rle: &mut Vec<u8>,
    src: &[u8],
    n: usize,
    dst: *mut u8,
) -> Result<(), Error> {
    match block(src)? {
        Block::Raw(p) => {
            if p.len() != n {
                return Err(Error::LengthMismatch);
            }
            // SAFETY: n writable bytes at dst; p is n bytes of another allocation.
            unsafe { ptr::copy_nonoverlapping(p.as_ptr(), dst, n) };
            Ok(())
        }
        Block::Seq(p) => {
            let s = parse_spl::<S>(p, rle, n)?;
            // SAFETY: n + ZPAD writable bytes at dst; MODE_UNINIT reads only bytes it wrote; cap
            // is n + ZPAD (spl_impl takes the block end as cap - ZPAD in MODE_UNINIT).
            let e = unsafe {
                if s.off8 {
                    S::spl::<false, true, MODE_UNINIT>(&s, dst, n + ZPAD, 0)
                } else {
                    S::spl::<false, false, MODE_UNINIT>(&s, dst, n + ZPAD, 0)
                }
            }?;
            finish(&s, e)
        }
    }
}
