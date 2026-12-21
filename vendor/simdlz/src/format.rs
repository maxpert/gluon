//! Block v1: header, limits and section parsing. Plain Rust.

use crate::simd::Simd;
use crate::{Error, MAX_BLOCK_SIZE};

/// The longest block a conforming encoder writes (`raw_len + 8`).
pub(crate) const MAX_BLOCK_BYTES: usize = MAX_BLOCK_SIZE + 8;
/// Bytes that follow the literal section in every sequence block (the tail pad); the decoder
/// over-reads literals into them.
pub(crate) const SLACK: usize = 32;
/// RLE literal scratch past `n_lit`: 16-byte run copies over-write up to 15 bytes, and the
/// decode loop over-reads `SLACK` zeroed bytes.
pub(crate) const RLE_ROOM: usize = 160;

const G: u64 = 0x9E37_79B9_7F4A_7C15;

/// The header check: `((x ^ G) * G) >> 56`, `x` = the header as LE u64 with byte 7 taken as 0.
#[inline]
pub(crate) fn hdr_check(h: &[u8; 8]) -> u8 {
    let mut b = *h;
    b[7] = 0;
    ((u64::from_le_bytes(b) ^ G).wrapping_mul(G) >> 56) as u8
}

/// Builds a sealed 8-byte header.
#[inline]
pub(crate) fn header(typ: u8, comp_len: u32) -> [u8; 8] {
    let c = comp_len.to_le_bytes();
    let mut h = [typ, 0, 0, c[0], c[1], c[2], c[3], 0];
    h[7] = hdr_check(&h);
    h
}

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

/// A block's payload by type.
pub(crate) enum Block<'a> {
    Raw(&'a [u8]),
    Seq(&'a [u8]),
}

/// Header checks, the block length limit and the type.
#[inline]
pub(crate) fn block(src: &[u8]) -> Result<Block<'_>, Error> {
    let Some(h) = src.first_chunk::<8>() else {
        return Err(Error::BadHeader);
    };
    if h[1] != 0 || h[2] != 0 || h[7] != hdr_check(h) {
        return Err(Error::BadHeader);
    }
    let comp = u32::from_le_bytes([h[3], h[4], h[5], h[6]]) as usize;
    if src.len() - 8 != comp {
        return Err(Error::BadHeader);
    }
    if src.len() > MAX_BLOCK_BYTES {
        return Err(Error::InputTooLarge);
    }
    let p = &src[8..];
    match h[0] {
        0 => Ok(Block::Raw(p)),
        1 => Ok(Block::Seq(p)),
        _ => Err(Error::Unsupported),
    }
}

/// The sections of a sequence block.
pub(crate) struct Spl<'a> {
    pub(crate) n_seq: usize,
    /// The literals, then at least `SLACK` readable bytes.
    pub(crate) lits: &'a [u8],
    pub(crate) n_lit: usize,
    pub(crate) tok: &'a [u8],
    pub(crate) off: &'a [u8],
    pub(crate) off8: bool,
    /// Extras and tail pad (everything after the offsets).
    pub(crate) ext: &'a [u8],
}

#[inline(always)]
fn rd32(p: &[u8], i: usize) -> usize {
    u32::from_le_bytes([p[i], p[i + 1], p[i + 2], p[i + 3]]) as usize
}

/// RLE literal decode of the section `p[q..q + sl]` into `rle` (n bytes +
/// `RLE_ROOM` of scratch, grow-only). `p` has at least `SLACK` bytes after the section.
#[inline(always)]
fn rle_decode<S: Simd>(
    p: &[u8],
    q: usize,
    sl: usize,
    n: usize,
    rle: &mut Vec<u8>,
) -> Result<(), Error> {
    debug_assert!(q + sl + SLACK <= p.len());
    let sec = &p[q..q + sl];
    rle.clear();
    rle.reserve(n + RLE_ROOM);
    let dst = rle.as_mut_ptr();
    // The 16-byte literal copies read up to 15 bytes past the section: the source pointer is
    // derived from the whole payload, which holds them.
    // SAFETY: q + sl <= p.len().
    let sp = unsafe { p.as_ptr().add(q) };
    let (mut r, mut w) = (0usize, 0usize);
    while r < sl && w < n {
        let t = sec[r];
        r += 1;
        if t < 0x80 {
            let len = t as usize + 1;
            if w + len > n || r + len > sl {
                return Err(Error::Corrupt);
            }
            // SAFETY: reads sp[r .. r + roundup16(len)] <= sl + 15 < sl + SLACK, inside p (the
            // caller guarantees SLACK bytes after the section); writes dst[w .. w + roundup16(len)] <= n + 15
            // < capacity n + RLE_ROOM.
            unsafe {
                let mut k = 0;
                while k < len {
                    S::copy16(dst.add(w + k), sp.add(r + k));
                    k += 16;
                }
            }
            r += len;
            w += len;
        } else {
            let len = (t & 0x7F) as usize + 4;
            if w + len > n || r >= sl {
                return Err(Error::Corrupt);
            }
            let v = sec[r];
            r += 1;
            // SAFETY: writes dst[w .. w + roundup16(len)] <= n + 15 < capacity.
            unsafe {
                let mut k = 0;
                while k < len {
                    S::fill16(dst.add(w + k), v);
                    k += 16;
                }
            }
            w += len;
        }
    }
    if w != n || r != sl {
        return Err(Error::Corrupt);
    }
    // SAFETY: n + SLACK <= capacity; bytes 0..n were written above, the slack is zeroed here so
    // the decode loop's over-reads see defined bytes.
    unsafe {
        core::ptr::write_bytes(dst.add(n), 0, SLACK);
        rle.set_len(n + SLACK);
    }
    Ok(())
}

/// Parses a sequence block's payload for a block of `n` (1..=MAX_BLOCK_SIZE) bytes: the fixed
/// part, the `n_seq` and `n_lit` limits, and the section bounds. Decodes RLE literals into
/// `rle`.
#[inline(always)]
pub(crate) fn parse_spl<'a, S: Simd>(
    p: &'a [u8],
    rle: &'a mut Vec<u8>,
    n: usize,
) -> Result<Spl<'a>, Error> {
    if p.len() < 12 {
        return Err(Error::Corrupt);
    }
    let n_seq = rd32(p, 0);
    let n_lit = rd32(p, 4);
    let (lit_enc, b9, b10, ow) = (p[8], p[9], p[10], p[11]);
    if lit_enc > 1 || ow > 1 {
        return Err(Error::Unsupported);
    }
    if b9 != 0 || b10 != 0 {
        return Err(Error::Corrupt);
    }
    if n_seq > n / 5 || n_lit > n {
        return Err(Error::Corrupt);
    }
    let (q, lit_sec) = if lit_enc == 1 {
        if p.len() < 16 {
            return Err(Error::Corrupt);
        }
        (16, rd32(p, 12))
    } else {
        (12, n_lit)
    };
    let w = if ow == 1 { 1 } else { 2 };
    let after = p.len() - q;
    // n_seq <= 13,107 and lit_sec < 2^32: no overflow in usize >= 32 bits beyond the first
    // comparison, which guards the subtraction.
    if lit_sec > after || after - lit_sec < SLACK || n_seq * (1 + w) > after - lit_sec {
        return Err(Error::Corrupt);
    }
    let rest = &p[q + lit_sec..];
    let (tok, rest) = rest.split_at(n_seq);
    let (off, ext) = rest.split_at(n_seq * w);
    let lits: &'a [u8] = if lit_enc == 0 {
        &p[q..]
    } else {
        rle_decode::<S>(p, q, lit_sec, n_lit, rle)?;
        &rle[..]
    };
    Ok(Spl {
        n_seq,
        lits,
        n_lit,
        tok,
        off,
        off8: ow == 1,
        ext,
    })
}

/// The end-of-block rules new in block v1: the extras are fully consumed (`used` bytes) and followed
/// by exactly `pad_len` zero bytes.
#[inline(always)]
pub(crate) fn check_tail(s: &Spl<'_>, used: usize) -> Result<(), Error> {
    let w = if s.off8 { 1 } else { 2 };
    let Some(rest) = s.ext.get(used..) else {
        return Err(Error::Corrupt);
    };
    let pad = SLACK.saturating_sub(s.n_seq * (1 + w) + used);
    if rest.len() != pad || rest.iter().any(|&b| b != 0) {
        return Err(Error::Corrupt);
    }
    Ok(())
}
