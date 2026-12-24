//! The decoder: one loop over the ops of a block.
//!
//! [`ops`] copies a fixed number of bytes for each op and advances by the real lengths, so there is
//! no branch on them: 16 bytes for the literals, then 32 bytes for the match, or for the literals
//! after the first 16. It does so four ops at a time, then one at a time, as long as there is room
//! for that in the block and in the output. The ops near the end of either are copied by
//! [`ops_at_end`], which copies exactly the bytes asked for.
//!
//! Both are generic over the level's [`Simd`] primitives and compiled once per level, for 12-bit and
//! for 16-bit offsets. A dictionary right before the output makes no difference to them: it is output
//! that came before. For one that is elsewhere they are compiled twice more: see [`SEAM`].
//!
//! The output may be memory that nothing has written, such as the spare capacity of a `Vec`. A copy of
//! 32 bytes from a match closer than that also copies bytes which the block has not written yet. That
//! is what [`Simd::copy32`] allows, and nothing else ever looks at bytes of the output: no branch,
//! comparison or arithmetic depends on them. They are not in the result either. See [`ops`].
//!
//! Corrupt input is an error, never a panic or an access out of bounds. The loops only find out that
//! a block is wrong; [`error_of`] then tells what is wrong with it.

use core::hint::{cold_path, select_unpredictable};
use core::mem::MaybeUninit;
use core::ptr;

use crate::format::{
    kind, offsets_len, Kind, FIRST_LITERAL, FIRST_REPEAT, HEADER, NARROW_MAX, OPS,
};
use crate::simd::{Kernels, Simd, OFFSETS_OVERRUN};
use crate::Error;

/// The most that the copies of one op read from the literals or write to the output, counted from
/// where the op starts. It is also the longest op, so four in a row need four times that.
const OP_ROOM: usize = 48;
/// Ops per step of the first loop.
const STEP: usize = 4;
/// Working room past `n` with which the first loop runs to the end of the output
/// (`decompressed_buffer_len` is `n + ZPAD`).
pub(crate) const ZPAD: usize = STEP * OP_ROOM;
/// Bytes past the block start of a decoder's own buffer.
pub(crate) const BTAIL: usize = ZPAD + 64;
/// Up to this length, a block without working room behind its destination is decoded elsewhere and
/// copied. That is faster than to take many of its last ops one by one.
pub(crate) const COPY_MAX: usize = 4096;
/// As many bytes as a match copy reads. A match is not longer than that.
///
/// So where a dictionary is in another place than right before the output, a match that starts at
/// least `SEAM` bytes before its end is copied from the dictionary, and the copy reads nothing else.
/// One that starts later may run on into the output. It is copied from a place that has the last
/// `SEAM` bytes of the dictionary and then the start of the output: see [`BEHIND_SEAM`] and [`APART`].
pub(crate) const SEAM: usize = 32;

// Where the dictionary is: a const parameter of the loops.
/// Right before the output.
const JOINED: u8 = 0;
/// Anywhere, and its last [`SEAM`] bytes, or all if it has fewer, are also right before the output.
/// That is the faster way for a buffer that has room for them.
pub(crate) const BEHIND_SEAM: u8 = 1;
/// Anywhere, and nothing is known about what is before the output. The loops keep the last [`SEAM`]
/// bytes of the dictionary and the first `SEAM` bytes of the output in an array.
pub(crate) const APART: u8 = 2;

/// The largest offset.
const MAX_OFFSET: usize = 0xFFFF;

#[inline(always)]
unsafe fn le16(p: *const u8) -> usize {
    // SAFETY: callers pass a pointer with 2 readable bytes.
    u16::from_le(unsafe { ptr::read_unaligned(p as *const u16) }) as usize
}

// ------------------------------------------------------------------ the loops

/// Where a decode stands.
struct Cursor {
    /// The next token.
    t: *const u8,
    /// The next literal.
    l: *const u8,
    /// The offset of the last match. Offsets are read downwards.
    o: *const u8,
    /// The end of the output so far.
    d: *mut u8,
}

/// Decodes the ops and the last literals of a block of `n` bytes with 16-bit offsets to `dst`.
/// Returns whether the block is valid. If it is not, what `dst` holds is unspecified.
///
/// # Safety
/// `src` as [`kind`] accepts it, with `n_ops`; `cap >= n` writable bytes at `dst`, which may be
/// uninitialised, and before it, in the same allocation, the `dn` bytes of the dictionary. If this
/// returns true, the first `n` bytes at `dst` are initialised.
#[inline(always)]
pub(crate) unsafe fn ops_wide<S: Simd>(
    src: &[u8],
    n_ops: usize,
    dst: *mut u8,
    dn: usize,
    n: usize,
    cap: usize,
) -> bool {
    // SAFETY: caller contract; the tokens are the last n_ops bytes of src, and the offsets are before
    // them.
    unsafe {
        let offsets = src.as_ptr().add(src.len() - n_ops);
        let dict = core::slice::from_raw_parts(dst.sub(dn), dn);
        ops::<S, false, JOINED>(src, n_ops, offsets, dst, dict, n, cap)
    }
}

/// As [`ops_wide`], with the dictionary in any place: `DICT` is [`BEHIND_SEAM`] or [`APART`].
///
/// # Safety
/// As [`ops_wide`], but the dictionary does not have to be before `dst`. With `BEHIND_SEAM`, the last
/// [`SEAM`] bytes of it, or all if it has fewer, are there, in the allocation of `dst`.
#[inline(always)]
pub(crate) unsafe fn ops_in_place<S: Simd, const DICT: u8>(
    src: &[u8],
    n_ops: usize,
    dst: *mut u8,
    dict: &[u8],
    n: usize,
    cap: usize,
) -> bool {
    // SAFETY: caller contract; the offsets are as in `ops_wide`.
    unsafe {
        let offsets = src.as_ptr().add(src.len() - n_ops);
        ops::<S, false, DICT>(src, n_ops, offsets, dst, dict, n, cap)
    }
}

/// As [`ops_wide`], with 12-bit offsets. The block has no dictionary, and `n` is at most
/// [`NARROW_MAX`].
///
/// # Safety
/// As [`ops_wide`].
#[inline(always)]
pub(crate) unsafe fn ops_narrow<S: Simd>(
    src: &[u8],
    n_ops: usize,
    dst: *mut u8,
    n: usize,
    cap: usize,
) -> bool {
    debug_assert!(n_ops < src.len() && src.len() < n && n <= NARROW_MAX);
    let mut wide = [const { MaybeUninit::<u16>::uninit() }; NARROW_MAX + OFFSETS_OVERRUN];
    // SAFETY: the tokens are the last n_ops bytes of src. The array has room for an offset per op, of
    // which there are fewer than NARROW_MAX, and the overrun; offsets12 writes one for each op, and
    // `ops` reads no others.
    unsafe {
        let end = wide.as_mut_ptr().add(wide.len()) as *mut u16;
        let tokens = src.as_ptr().add(src.len() - n_ops);
        S::offsets12(tokens, src.as_ptr(), n_ops, end);
        ops::<S, true, JOINED>(src, n_ops, end as *const u8, dst, &[], n, cap)
    }
}

/// The body of all three. `offsets` is the end of the offsets: the first one is right before it.
///
/// # Safety
/// As [`ops_wide`], where `dict` is the `dn` bytes before `dst`, or if `DICT` is not
/// [`JOINED`], as [`ops_in_place`]; with `NARROW`, there are `n_ops` offsets of 16 bits before `offsets`, in the
/// order and the byte order of a wide block.
#[inline(always)]
unsafe fn ops<S: Simd, const NARROW: bool, const DICT: u8>(
    src: &[u8],
    n_ops: usize,
    offsets: *const u8,
    dst: *mut u8,
    dict: &[u8],
    n: usize,
    cap: usize,
) -> bool {
    debug_assert!(n_ops > 0 && n_ops + HEADER <= src.len() && cap >= n);
    // Why the accesses below are in bounds:
    //
    // - Tokens are read only while t < t_end.
    // - Literals: each op reads at most OP_ROOM bytes from l, inside the block: the loops check that
    //   first. A block may ask for more literals than it has; then the bytes read are its other
    //   sections, and the sum at the end is wrong.
    // - Offsets: with NARROW there is one for each op. Without, the loops check that all that a step
    //   may take are behind the header. No offset is read before the first match, which has to take
    //   one.
    // - Output: each op writes at most OP_ROOM bytes from d, which the loops check first.
    // - Matches: the offset is compared with the bytes before the match before the copy, so this
    //   reads from the floor on, and ends at most 32 bytes behind the start of the match, inside what
    //   the op may write. An offset of 0, or one below the length of the match, only gives wrong
    //   bytes. `bad` collects it.
    // - That comparison is right because the subtraction does not wrap: if the output starts in the
    //   first 64 KiB of the address space, the loops are not used. No test shows that, because the
    //   systems that the tests run on do not give a program memory there.
    // - Matches in a dictionary that is not JOINED: an address below the output stands for the byte of
    //   the dictionary that is as far from its end. The comparison with the floor is the same, so there
    //   is one. If the match starts more than SEAM bytes before the output, the 32 bytes from that byte
    //   on end inside the dictionary. Otherwise it starts in the SEAM bytes before the output or, with
    //   APART, in the first half of `edge`. The 32 bytes from there on end inside what the op may write,
    //   or inside `edge`, which has twice that length.
    // - `edge` is right when a match is copied from it: its second half is copied from the output right
    //   before that, until there are 32 bytes of output, and then once more. They do not change after
    //   that. If a loop stops before there are so many, there is no room for the loops after it either.
    //   That copy reads the first 32 bytes of the output, which has at least OP_ROOM.
    //
    // Why dst[..n] is initialised in a valid block, whatever was there before: after each op, all bytes
    // before d are. Its literals are bytes of the block. The bytes of its match come from before the
    // match, since the offset is not less than the length, and so from the ops before it, its own
    // literals or the dictionary, some by way of `edge`. The copies are at least as long as the lengths
    // by which d advances, and what they write past the new d, initialised or not, is overwritten: the
    // next op writes from d on, and the last literals go up to n.
    //
    // SAFETY: caller contract, and the reasons above.
    unsafe {
        let start = src.as_ptr();
        let t_end = start.add(src.len());
        let (mut t, mut l) = (t_end.sub(n_ops), start.add(HEADER));
        let (mut o, mut d) = (offsets, dst);
        // Its top bit is set once an offset was less than the length of its match.
        let mut bad = 0usize;
        let dn = dict.len();
        let floor = if DICT == JOINED {
            dst as usize - dn
        } else {
            // The output may have a lower address than the dictionary is long: then no loops.
            (dst as usize).saturating_sub(dn)
        };
        // Added to the address of a match below `seam`, `moved` gives its place in the dictionary.
        let seam = (dst as usize).wrapping_sub(SEAM);
        let moved = dict.as_ptr().wrapping_add(dn).wrapping_sub(dst as usize);
        // With APART, `moved_edge` does the same for one between `seam` and the output, in `edge`.
        let mut edge = [MaybeUninit::new(0u8); 2 * SEAM];
        let edge = edge.as_mut_ptr() as *mut u8;
        if DICT == APART {
            let k = dn.min(SEAM);
            ptr::copy_nonoverlapping(dict.as_ptr().add(dn - k), edge.add(SEAM - k), k);
        }
        let moved_edge = edge.wrapping_sub(seam);
        if floor > MAX_OFFSET && cap >= OP_ROOM && src.len() >= OP_ROOM {
            // An op needs d <= d_last, l <= l_last and o >= o_last.
            let (d_last, l_last) = (dst.add(cap - OP_ROOM), t_end.sub(OP_ROOM));
            let o_last = start.add(HEADER + 2);

            // The ops before the first match. That must have a new offset: there is no last one that
            // it could repeat. From then on, the last offset is always one that was in reach.
            while t < t_end && *t >= FIRST_LITERAL && d <= d_last && l <= l_last {
                S::copy16(d, l);
                S::copy32(d.add(16), l.add(16));
                let k = OPS[*t as usize].output();
                t = t.add(1);
                l = l.add(k);
                d = d.add(k);
            }
            if t < t_end && (FIRST_REPEAT..FIRST_LITERAL).contains(&*t) {
                return false;
            }
            // If the next op still has no match, there is no room for it, and so none for the loops.

            macro_rules! op {
                ($check_reach:expr, $first:expr) => {
                    let op = *OPS.get_unchecked(*t as usize);
                    t = t.add(1);
                    S::copy16(d, l);
                    l = l.add(op.lits());
                    let to = d.add(op.lits());
                    // An op without a match has the last offset again, which is still in reach, and
                    // copies something that the next ops replace.
                    o = o.sub(op.offset_bytes());
                    let offset = le16(o);
                    let from = to.wrapping_sub(offset);
                    if $check_reach && (from as usize) < floor {
                        cold_path();
                        return false;
                    }
                    bad |= offset.wrapping_sub(op.matched());
                    let more = op.more_lits();
                    let mut from = from as *const u8;
                    let at = from as usize;
                    if DICT == BEHIND_SEAM {
                        from = select_unpredictable(at < seam, moved.wrapping_add(at), from);
                    }
                    if DICT == APART {
                        if $first && at.wrapping_sub(seam) < SEAM {
                            cold_path();
                            S::copy32(edge.add(SEAM), dst);
                        }
                        let there = select_unpredictable(at < seam, moved, moved_edge);
                        from =
                            select_unpredictable(at < dst as usize, there.wrapping_add(at), from);
                    }
                    S::copy32(to, select_unpredictable(more == 0, from, l));
                    l = l.add(more);
                    d = d.add(op.output());
                };
            }
            macro_rules! one_by_one {
                ($more:expr, $first:expr) => {
                    while $more
                        && t < t_end
                        && d <= d_last
                        && l <= l_last
                        && (NARROW || o >= o_last)
                    {
                        op!(true, $first);
                    }
                };
            }
            if DICT == APART {
                one_by_one!(d < dst.add(SEAM), true);
                S::copy32(edge.add(SEAM), dst);
            }
            if cap >= STEP * OP_ROOM && src.len() >= STEP * OP_ROOM {
                let (d_last, l_last) = (
                    d_last.sub((STEP - 1) * OP_ROOM),
                    l_last.sub((STEP - 1) * OP_ROOM),
                );
                let o_last = o_last.add((STEP - 1) * 2);
                macro_rules! steps {
                    ($check_reach:expr) => {
                        while t_end.offset_from(t) >= STEP as isize
                            && d <= d_last
                            && l <= l_last
                            && (NARROW || o >= o_last)
                        {
                            op!($check_reach, false);
                            op!($check_reach, false);
                            op!($check_reach, false);
                            op!($check_reach, false);
                        }
                    };
                }
                // No offset reaches before a dictionary of the largest size.
                if !NARROW && dn >= MAX_OFFSET {
                    steps!(false);
                } else {
                    steps!(true);
                }
            }
            one_by_one!(true, false);
            if (bad as isize) < 0 {
                return false;
            }
        }
        if t < t_end {
            let mut c = Cursor { t, l, o, d };
            if !ops_at_end::<S, NARROW, DICT>(&mut c, src, offsets, dst, dict, n, cap) {
                return false;
            }
            Cursor { l, o, d, .. } = c;
        }

        // What is left of the literals must be what is left of the output. The first literal and the
        // offsets are where the lengths of all sections say, so this one sum checks them all.
        let done = d.offset_from(dst) as usize;
        let taken = offsets_len(offsets.offset_from(o) as usize / 2, NARROW);
        let lits = l.offset_from(start) as usize;
        if done > n || lits + (n - done) + taken + n_ops != src.len() {
            return false;
        }
        let left = n - done;
        if left <= 32 && cap - done >= 32 && src.len() - lits >= 32 {
            S::copy32(d, l);
        } else {
            ptr::copy_nonoverlapping(l, d, left);
        }
        true
    }
}

/// The ops that the loops of [`ops`] have left, one by one and with every check: they are near the end
/// of the literals or of the output. Returns whether they are valid.
///
/// # Safety
/// As [`ops`], with `c` where its loops stopped, or at the start.
#[cold]
#[inline(never)]
unsafe fn ops_at_end<S: Simd, const NARROW: bool, const DICT: u8>(
    c: &mut Cursor,
    src: &[u8],
    offsets: *const u8,
    dst: *mut u8,
    dict: &[u8],
    n: usize,
    cap: usize,
) -> bool {
    // SAFETY: before each copy, the lengths and the offset are compared with what is left of the block
    // and of the output, and with what is before the match. The pointers to compare are in one
    // allocation each, and none is past its end. A match in a dictionary that is not JOINED starts
    // `before` bytes before its end, at most all of it. If that is SEAM or more, the 32 bytes of a copy
    // are inside it. Otherwise the match takes no more than those `before` bytes, and the rest from the
    // start of the output: that is not more than there is so far, since the offset is not less than m.
    unsafe {
        let t_end = src.as_ptr().add(src.len());
        while c.t < t_end {
            let op = OPS[*c.t as usize];
            c.t = c.t.add(1);
            let (lits, m) = (op.lits() + op.more_lits(), op.matched());
            let done = c.d.offset_from(dst) as usize;
            let readable = t_end.offset_from(c.l) as usize;
            if lits > readable || done + lits + m > n {
                return false;
            }
            if lits <= 16 && readable >= 16 && cap - done >= 16 {
                S::copy16(c.d, c.l);
            } else {
                ptr::copy_nonoverlapping(c.l, c.d, lits);
            }
            c.l = c.l.add(lits);
            c.d = c.d.add(lits);
            if m == 0 {
                continue;
            }
            if op.offset_bytes() > 0 {
                if !NARROW && (c.o.offset_from(src.as_ptr()) as usize) < HEADER + 2 {
                    return false;
                }
                c.o = c.o.sub(2);
            } else if c.o == offsets {
                // There is no last offset yet.
                return false;
            }
            let offset = le16(c.o);
            if offset < m || offset > done + lits + dict.len() {
                return false;
            }
            // How far before the output the match starts, or 0.
            let before = offset.saturating_sub(done + lits);
            let from = if DICT == JOINED || before == 0 {
                c.d.sub(offset) as *const u8
            } else {
                let from = dict.as_ptr().add(dict.len() - before);
                if before < SEAM {
                    let k = before.min(m);
                    ptr::copy_nonoverlapping(from, c.d, k);
                    ptr::copy_nonoverlapping(dst, c.d.add(k), m - k);
                    c.d = c.d.add(m);
                    continue;
                }
                from
            };
            if cap - (done + lits) >= 32 {
                S::copy32(c.d, from);
            } else {
                // Not longer than its offset: no overlap.
                ptr::copy_nonoverlapping(from, c.d, m);
            }
            c.d = c.d.add(m);
        }
        true
    }
}

// ------------------------------------------------------------------ errors

/// What is wrong with a block of `n` bytes that [`ops`] refused, with a dictionary of `dn` bytes: the
/// first rule for decoders, in the order of the ops, that it breaks.
#[cold]
#[inline(never)]
fn error_of(src: &[u8], n_ops: usize, narrow: bool, dn: usize, n: usize) -> Error {
    let (body, tokens) = src.split_at(src.len() - n_ops);
    let ops = || tokens.iter().map(|&t| OPS[t as usize]);
    let n_off = ops().filter(|o| o.offset_bytes() > 0).count();
    let sections = HEADER + offsets_len(n_off, narrow);
    if sections > body.len() {
        return Error::Corrupt;
    }
    let mut lits = body.len() - sections;
    // Offset i, counted from the end. All n_off of them are inside `body`.
    let offset = |i: usize| {
        let le = |at: usize| u16::from_le_bytes([body[at], body[at + 1]]) as usize;
        match (narrow, i % 2) {
            (false, _) => le(body.len() - 2 * (i + 1)),
            (true, 0) => le(body.len() - 3 * (i / 2) - 2) >> 4,
            (true, _) => le(body.len() - 3 * (i / 2) - 3) & 0xFFF,
        }
    };
    let (mut done, mut taken, mut last) = (0, 0, 0);
    for op in ops() {
        let k = op.lits() + op.more_lits();
        if k > lits {
            return Error::Corrupt;
        }
        lits -= k;
        done += k;
        let m = op.matched();
        if m == 0 {
            continue;
        }
        if op.offset_bytes() > 0 {
            last = offset(taken);
            taken += 1;
        }
        // Also a first match without an offset: `last` is 0 then.
        if last < m {
            return Error::Corrupt;
        }
        if last > done + dn {
            return Error::BadOffset;
        }
        done += m;
        if done > n {
            return Error::LengthMismatch;
        }
    }
    Error::LengthMismatch
}

// ------------------------------------------------------------------ entries

/// Decodes the block `src` of `n` bytes to `dst`. On `Ok`, `dst[..n]` is the block. The rest, and all
/// of `dst` after an error, is unspecified. With `cap >= n + ZPAD` it is fastest.
///
/// # Safety
/// The level of `k` is available; `n` is in 1..=MAX_BLOCK_SIZE; `cap >= n` writable bytes at `dst`,
/// which may be uninitialised, and before it, in the same allocation, the `dn` bytes of the
/// dictionary. On `Ok`, `dst[..n]` is initialised.
#[inline(always)]
pub(crate) unsafe fn decode(
    k: &'static Kernels,
    src: &[u8],
    dst: *mut u8,
    dn: usize,
    n: usize,
    cap: usize,
) -> Result<(), Error> {
    debug_assert!(cap >= n);
    match kind(src, n)? {
        Kind::Raw => {
            // SAFETY: src has n bytes, of another allocation; n writable bytes at dst.
            unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, n) };
            Ok(())
        }
        Kind::Ops { n_ops, narrow } => {
            // A narrow block has no dictionary.
            let dn = if narrow { 0 } else { dn };
            // SAFETY: forwarded caller contract; `kind` has accepted the block, a narrow one only if
            // n <= NARROW_MAX.
            let ok = unsafe {
                if narrow {
                    (k.ops_narrow)(src, n_ops, dst, n, cap)
                } else {
                    (k.ops_wide)(src, n_ops, dst, dn, n, cap)
                }
            };
            if ok {
                Ok(())
            } else {
                Err(error_of(src, n_ops, narrow, dn, n))
            }
        }
    }
}

/// As [`decode`], with the dictionary in any place: `DICT` is [`BEHIND_SEAM`] or [`APART`].
///
/// # Safety
/// As [`decode`], but before `dst` there are only the bytes that [`ops_in_place`] asks for.
#[inline(always)]
pub(crate) unsafe fn decode_in_place<const DICT: u8>(
    k: &'static Kernels,
    src: &[u8],
    dst: *mut u8,
    dict: &[u8],
    n: usize,
    cap: usize,
) -> Result<(), Error> {
    debug_assert!(cap >= n);
    match kind(src, n)? {
        Kind::Ops {
            n_ops,
            narrow: false,
        } => {
            let ops = if DICT == APART {
                k.ops_apart
            } else {
                k.ops_behind_seam
            };
            // SAFETY: forwarded caller contract; `kind` has accepted the block.
            if unsafe { ops(src, n_ops, dst, dict, n, cap) } {
                Ok(())
            } else {
                Err(error_of(src, n_ops, false, dict.len(), n))
            }
        }
        // SAFETY: forwarded caller contract. A raw or a narrow block has no dictionary.
        _ => unsafe { decode(k, src, dst, 0, n, cap) },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::{Op, LITERALS, OPS};
    use crate::Isa;

    /// A block of literals, matches at `offset` and `tail` literals, and what it decodes to.
    struct Case {
        block: Vec<u8>,
        out: Vec<u8>,
    }

    /// 16 literals, three matches of 16 bytes, so that the block gets smaller, then two ops of 3
    /// literals and a match of `m` bytes at `offset`, then `tail` literals.
    fn case(dict: &[u8], offset: usize, m: usize, tail: usize, narrow: bool) -> Case {
        let token = |lits, m| {
            let has = |op: &Op| op.offset_bytes() > 0 && (op.lits(), op.matched()) == (lits, m);
            OPS.iter().position(has).unwrap() as u8
        };
        let mut next = 0u8;
        let mut fresh = |k: usize| -> Vec<u8> {
            let from = next;
            next += k as u8;
            (from..next).collect()
        };
        let (mut all, mut lits) = (dict.to_vec(), fresh(16));
        all.extend_from_slice(&lits);
        let (mut tokens, mut offsets) = (vec![LITERALS + 16], vec![]);
        for (k, offset, m) in [
            (0, 16, 16),
            (0, 16, 16),
            (0, 16, 16),
            (3, offset, m),
            (3, offset, m),
        ] {
            let l = fresh(k);
            all.extend_from_slice(&l);
            lits.extend(l);
            let from = all.len() - offset;
            all.extend_from_within(from..from + m);
            tokens.push(token(k, m));
            offsets.push(offset);
        }
        let l = fresh(tail);
        all.extend_from_slice(&l);
        lits.extend(l);

        let mut stored = Vec::new();
        for pair in offsets.chunks(2).rev() {
            match *pair {
                [a, b] if narrow => stored.extend(&((a << 12 | b) as u32).to_le_bytes()[..3]),
                [a] if narrow => stored.extend(((a << 4) as u16).to_le_bytes()),
                _ => pair
                    .iter()
                    .rev()
                    .for_each(|&o| stored.extend((o as u16).to_le_bytes())),
            }
        }
        let header = tokens.len() as u16 | (narrow as u16) << 15;
        Case {
            block: [&header.to_le_bytes()[..], &lits, &stored, &tokens].concat(),
            out: all.split_off(dict.len()),
        }
    }

    /// Matches closer than the 32 bytes of a copy, which end at every distance from the end of the
    /// output, into memory that holds nothing yet and into memory with something else in it, with
    /// and without room behind the output. Under Miri this finds bytes of the output that were not
    /// written or are copies of such bytes; without it, the two fillings do.
    #[test]
    fn decodes_into_uninitialised_memory() {
        let dictionary: Vec<u8> = (100..140).collect();
        for isa in [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2] {
            let Ok(k) = Kernels::for_isa(isa) else {
                continue;
            };
            for (dict, narrow) in [(&[][..], true), (&[][..], false), (&dictionary[..], false)] {
                if cfg!(miri) && isa == Isa::Neon && narrow {
                    continue; // Miri does not have the instructions that unpack 12-bit offsets.
                }
                for (offset, m) in [(5, 5), (6, 5), (15, 14), (17, 17), (31, 5), (31, 20)] {
                    for tail in 0..=OP_ROOM + 2 {
                        let c = case(dict, offset, m, tail, narrow);
                        let (dn, n) = (dict.len(), c.out.len());
                        assert!(c.block.len() < n);
                        for (room, fill) in [
                            (0, None),
                            (OP_ROOM, None),
                            (ZPAD, None),
                            (0, Some(0)),
                            (0, Some(0xFF)),
                            (ZPAD, Some(0)),
                            (ZPAD, Some(0xFF)),
                        ] {
                            if cfg!(miri) && fill.is_some() {
                                continue;
                            }
                            let mut buf = Box::<[u8]>::new_uninit_slice(dn + n + room);
                            for (b, &d) in buf.iter_mut().zip(dict) {
                                b.write(d);
                            }
                            if let Some(x) = fill {
                                buf[dn..].fill(MaybeUninit::new(x));
                            }
                            let p = buf.as_mut_ptr().cast::<u8>();
                            // SAFETY: the level is available; behind the dictionary there are n + room
                            // bytes. After Ok, the first n of them are initialised.
                            let got = unsafe {
                                let r = decode(k, &c.block, p.add(dn), dn, n, n + room);
                                r.map(|()| core::slice::from_raw_parts(p.add(dn), n))
                            };
                            assert_eq!(
                                got,
                                Ok(&c.out[..]),
                                "{isa:?} narrow {narrow} {offset} {m} {tail} {room} {fill:?}"
                            );
                        }
                    }
                }
            }
        }
    }
}
