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
//! The parts of a block of more than [`PART`] bytes are decoded in the same way, one after the other
//! ([`decode_parts`]): what is before a part, up to 65,535 bytes, is its dictionary.
//!
//! The output may be memory that nothing has written, such as the spare capacity of a `Vec`. A copy of
//! 32 bytes from a match closer than that also copies bytes which the block has not written yet. That
//! is what [`Simd::copy32`] allows, and nothing else ever looks at bytes of the output: no branch,
//! comparison or arithmetic depends on them. They are not in the result either. See [`ops`].
//!
//! Corrupt input is an error, never a panic or an access out of bounds. The loops only find out that
//! a block is wrong; [`error_of`] then tells what is wrong with it.

#[cfg(target_arch = "x86_64")]
use core::hint::assert_unchecked;
use core::hint::{black_box, cold_path, select_unpredictable};
use core::mem::MaybeUninit;
#[cfg(any(feature = "frame", test))]
use core::ops::Range;
use core::ptr;

use crate::format::{
    kind, long_len, next_part, offsets_len, Kind, Op, FIRST_LITERAL, FIRST_REPEAT, HEADER, LONG,
    LONG_NEW, MAX_OP_MATCH, NARROW_MAX, OPS, PART,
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
/// As many bytes as a match copy reads. A longer match takes several copies.
///
/// In a valid block, a match that starts in the dictionary ends there too. So where a dictionary is in
/// another place than right before the output, each copy of such a match is from the dictionary alone.
/// It may read less than `SEAM` bytes behind its end: see [`BEHIND_SEAM`] and [`APART`].
pub(crate) const SEAM: usize = 32;

// Where the dictionary is: a const parameter of the loops.
/// Right before the output.
const JOINED: u8 = 0;
/// Anywhere, and its last [`SEAM`] bytes, or all if it has fewer, are also right before the output.
/// That is the faster way for a buffer that has room for them.
pub(crate) const BEHIND_SEAM: u8 = 1;
/// Anywhere, with [`SEAM`] bytes behind it that never change: the slice that the loops get has them at
/// its end. Nothing is known about what is before the output. A damaged block whose match runs over the
/// end of the dictionary gets those bytes, where the other two get the start of the output.
pub(crate) const APART: u8 = 2;

/// The length of the dictionary in the slice `dict` that the loops get.
#[inline(always)]
fn dict_len<const DICT: u8>(dict: &[u8]) -> usize {
    if DICT == APART {
        // A shorter slice breaks the contract of `ops_in_place`. No unsafe code may run then.
        dict.len()
            .checked_sub(SEAM)
            .expect("no room behind the dictionary")
    } else {
        dict.len()
    }
}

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
/// [`SEAM`] bytes of it, or all if it has fewer, are there, in the allocation of `dst`. With `APART`,
/// the last `SEAM` bytes of `dict` are not part of the dictionary, but the ones behind it.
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
    // - Long matches: the token and its byte are read only if both are there. The copies write 64 bytes at
    //   a time, less than 64 past the end of the match, for which there is room or the loop is left. The
    //   offset is at least 32 or `bad` tells, and each copy starts as far back as the first, so none
    //   starts before the floor. What is said below about matches holds for each copy of 32 bytes.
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
    //   is one. With APART, the match starts at least one byte before the end of the dictionary, whatever
    //   its length says, so the 32 bytes from there on end inside the SEAM bytes behind it, which are
    //   part of `dict`. With BEHIND_SEAM, if it starts more than SEAM bytes before the output, they end
    //   inside the dictionary; otherwise it starts in the SEAM bytes before the output, and they end
    //   inside what the op may write.
    //
    // Why dst[..n] is initialised in a valid block, whatever was there before: after each op, all bytes
    // before d are. Its literals are bytes of the block. The bytes of its match come from before the
    // match, since the offset is not less than the length, and so from the ops before it, its own
    // literals or the dictionary, or are the ones behind it. The copies are at least as long as the lengths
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
        let dn = dict_len::<DICT>(dict);
        let floor = if DICT == JOINED {
            dst as usize - dn
        } else {
            // The output may have a lower address than the dictionary is long: then no loops.
            (dst as usize).saturating_sub(dn)
        };
        // Added to the address of a match below `seam`, or with APART below the output, `moved` gives
        // its place in the dictionary.
        let seam = (dst as usize).wrapping_sub(SEAM);
        let moved = dict.as_ptr().wrapping_add(dn).wrapping_sub(dst as usize);
        if floor > MAX_OFFSET && cap >= OP_ROOM && src.len() >= OP_ROOM {
            // An op needs d <= d_last, l <= l_last and o >= o_last.
            let (d_last, l_last) = (dst.add(cap - OP_ROOM), t_end.sub(OP_ROOM));
            let o_last = start.add(HEADER + 2);

            // The ops before the first match. That must have a new offset: there is no last one that
            // it could repeat. From then on, the last offset is always one that was in reach.
            while t < t_end && (FIRST_LITERAL..LONG).contains(&*t) && d <= d_last && l <= l_last {
                S::copy16(d, l);
                S::copy32(d.add(16), l.add(16));
                let k = OPS[*t as usize].output();
                t = t.add(1);
                l = l.add(k);
                d = d.add(k);
            }
            if t < t_end && ((FIRST_REPEAT..FIRST_LITERAL).contains(&*t) || *t > LONG_NEW) {
                return false;
            }
            // If the next op still has no match, there is no room for it, and so none for the loops.

            // Where the bytes of a match are that starts at this address, as far as the offset goes.
            let place = |from: *mut u8| {
                let (from, at) = (from as *const u8, from as usize);
                if DICT == BEHIND_SEAM {
                    select_unpredictable(at < seam, moved.wrapping_add(at), from)
                } else if DICT == APART {
                    select_unpredictable(at < dst as usize, moved.wrapping_add(at), from)
                } else {
                    from
                }
            };
            // Hidden: from the contents of the table, the compiler would turn the test of the bit for a long
            // match into one of the token, which takes more instructions.
            let ops = black_box(OPS.as_ptr());
            // The op of the token $at behind the next one.
            macro_rules! load {
                ($at:expr) => {
                    *ops.add(*t.add($at) as usize)
                };
            }
            macro_rules! op {
                ($op:expr, $check_reach:expr) => {
                    let op: Op = $op;
                    // On x86-64, `more_lits` would need an instruction to mask the mark of a long match.
                    // SAFETY: each use of this macro comes after a test that left if the op is one.
                    #[cfg(target_arch = "x86_64")]
                    assert_unchecked(!op.is_long());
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
                    S::copy32(to, select_unpredictable(more == 0, place(from), l));
                    l = l.add(more);
                    d = d.add(op.output());
                };
            }
            // A long match, which is next; o >= o_last. If there is no room for it, $out leaves the loop.
            macro_rules! long {
                ($out:expr) => {
                    if t_end.offset_from(t) < 2 {
                        $out;
                    }
                    let new = *t == LONG_NEW;
                    let m = long_len(*t, *t.add(1));
                    // Copied in steps of 64 bytes: up to 63 more.
                    if dst.add(cap).offset_from(d) < m as isize + 63 {
                        $out;
                    }
                    let after = d.add(m);
                    t = t.add(2);
                    o = o.sub(2 * new as usize);
                    let offset = le16(o);
                    let from = d.wrapping_sub(offset);
                    if (from as usize) < floor {
                        return false;
                    }
                    bad |= offset.wrapping_sub(MAX_OP_MATCH);
                    loop {
                        S::copy32(d, place(d.wrapping_sub(offset)));
                        let half = d.add(MAX_OP_MATCH);
                        S::copy32(half, place(half.wrapping_sub(offset)));
                        d = half.add(MAX_OP_MATCH);
                        if d >= after {
                            break;
                        }
                    }
                    d = after;
                };
            }
            // Two ops, or leaves the loop $long before them if one is a long match: one test for both.
            macro_rules! two {
                ($step:ident, $at:literal, $check_reach:expr, $long:lifetime) => {
                    if $step[$at].or($step[$at + 1]).is_long() {
                        cold_path();
                        break $long $at;
                    }
                    op!($step[$at], $check_reach);
                    op!($step[$at + 1], $check_reach);
                };
            }
            macro_rules! one_by_one {
                () => {
                    while t < t_end && d <= d_last && l <= l_last && (NARROW || o >= o_last) {
                        let next = load!(0);
                        if next.is_long() {
                            cold_path();
                            long!(break);
                        } else {
                            op!(next, true);
                            t = t.add(1);
                        }
                    }
                };
            }
            if cap >= STEP * OP_ROOM && src.len() >= STEP * OP_ROOM {
                let (d_last, l_last) = (
                    d_last.sub((STEP - 1) * OP_ROOM),
                    l_last.sub((STEP - 1) * OP_ROOM),
                );
                let o_last = o_last.add((STEP - 1) * 2);
                macro_rules! steps {
                    ($check_reach:expr) => {
                        'steps: loop {
                            let passed = 'step: loop {
                                if !(t_end.offset_from(t) >= STEP as isize
                                    && d <= d_last
                                    && l <= l_last
                                    && (NARROW || o >= o_last))
                                {
                                    break 'steps;
                                }
                                // All four are loaded before the first copy: measured faster than each one
                                // right before its own copies, for the same number of instructions.
                                let step: [Op; STEP] = [load!(0), load!(1), load!(2), load!(3)];
                                two!(step, 0, $check_reach, 'step);
                                two!(step, 2, $check_reach, 'step);
                                t = t.add(STEP);
                            };
                            // One of the next two ops is the long match. The step has the room for them.
                            t = t.add(passed);
                            loop {
                                let next = load!(0);
                                if next.is_long() {
                                    break;
                                }
                                op!(next, true);
                                t = t.add(1);
                            }
                            long!(break 'steps);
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
            one_by_one!();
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
    // What a match in a dictionary reads, if that is not JOINED. It starts
    // `before` bytes before its end, at least 1 and at most all of it. If that is SEAM or more, the 32
    // bytes of a copy are inside it. With APART they are always inside `dict`, which has SEAM bytes more.
    // Otherwise the match takes no more than those `before` bytes, and the rest from the start of the
    // output: that is not more than there is so far, since the offset is not less than m. Of a longer
    // match than 32 bytes, this holds for each 32: the offset is not less than that, and `before` gets
    // less with each.
    //
    // SAFETY: before each copy, the lengths and the offset are compared with what is left of the block
    // and of the output, and with what is before the match; for another dictionary see above. The
    // pointers to compare are in one allocation each, and none is past its end.
    unsafe {
        let dn = dict_len::<DICT>(dict);
        let t_end = src.as_ptr().add(src.len());
        while c.t < t_end {
            let token = *c.t;
            let op = OPS[token as usize];
            c.t = c.t.add(1);
            let (lits, mut m) = (op.lits() + op.more_lits(), op.matched());
            if op.is_long() {
                if c.t == t_end {
                    return false;
                }
                m = long_len(token, *c.t);
                c.t = c.t.add(1);
            }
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
            if offset < m.min(MAX_OP_MATCH) || offset > done + lits + dn {
                return false;
            }
            // A long match is copied 32 bytes at a time.
            while m > MAX_OP_MATCH {
                m -= MAX_OP_MATCH;
                let done = c.d.offset_from(dst) as usize;
                let before = offset.saturating_sub(done);
                if DICT == JOINED || before == 0 {
                    ptr::copy_nonoverlapping(c.d.sub(offset), c.d, MAX_OP_MATCH);
                } else {
                    let from = dict.as_ptr().add(dn - before);
                    let k = if DICT == APART {
                        MAX_OP_MATCH
                    } else {
                        before.min(MAX_OP_MATCH)
                    };
                    ptr::copy_nonoverlapping(from, c.d, k);
                    ptr::copy_nonoverlapping(dst, c.d.add(k), MAX_OP_MATCH - k);
                }
                c.d = c.d.add(MAX_OP_MATCH);
            }
            let done = c.d.offset_from(dst) as usize;
            // How far before the output the match starts, or 0.
            let before = offset.saturating_sub(done);
            let from = if DICT == JOINED || before == 0 {
                c.d.sub(offset) as *const u8
            } else {
                let from = dict.as_ptr().add(dn - before);
                if DICT != APART && before < SEAM {
                    let k = before.min(m);
                    ptr::copy_nonoverlapping(from, c.d, k);
                    ptr::copy_nonoverlapping(dst, c.d.add(k), m - k);
                    c.d = c.d.add(m);
                    continue;
                }
                from
            };
            if cap - done >= 32 {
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
    // Each op and the length of its match: none for a token whose length is missing.
    let ops = || {
        let mut tokens = tokens.iter();
        core::iter::from_fn(move || {
            let t = *tokens.next()?;
            let op = OPS[t as usize];
            Some((
                op,
                match op.is_long() {
                    true => tokens.next().map(|&b| long_len(t, b)),
                    false => Some(op.matched()),
                },
            ))
        })
    };
    let n_off = ops().filter(|(o, _)| o.offset_bytes() > 0).count();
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
    for (op, m) in ops() {
        let Some(m) = m else {
            return Error::Corrupt;
        };
        let k = op.lits() + op.more_lits();
        if k > lits {
            return Error::Corrupt;
        }
        lits -= k;
        done += k;
        if m == 0 {
            continue;
        }
        if op.offset_bytes() > 0 {
            last = offset(taken);
            taken += 1;
        }
        // Also a first match without an offset: `last` is 0 then.
        if last < m.min(MAX_OP_MATCH) {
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

/// Decodes the block or part `src` of `n` bytes to `dst`. On `Ok`, `dst[..n]` is the block. The rest, and all
/// of `dst` after an error, is unspecified. With `cap >= n + ZPAD` it is fastest.
///
/// # Safety
/// The level of `k` is available; `n` is in 1..=PART; `cap >= n` writable bytes at `dst`,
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
                Err(error_of(src, n_ops, false, dict_len::<DICT>(dict), n))
            }
        }
        // SAFETY: forwarded caller contract. A raw or a narrow block has no dictionary.
        _ => unsafe { decode(k, src, dst, 0, n, cap) },
    }
}

/// Decodes the block `src` of `n` bytes, which has no dictionary, to `dst`, as [`decode`] does.
///
/// # Safety
/// As [`decode`] without a dictionary, but `n` is in 1..=MAX_BLOCK_SIZE.
#[inline(always)]
pub(crate) unsafe fn decode_plain(
    k: &'static Kernels,
    src: &[u8],
    dst: *mut u8,
    n: usize,
    cap: usize,
) -> Result<(), Error> {
    // SAFETY: forwarded caller contract.
    unsafe {
        if n <= PART {
            decode(k, src, dst, 0, n, cap)
        } else {
            decode_parts(k, src, dst, n, n, cap).map(|_| ())
        }
    }
}

/// Decodes the parts of the block `src` of `n` > [`PART`] bytes to `dst`, up to the one with the byte
/// `until - 1` of the content. Returns how many bytes that are: `dst` begins with them. The parts behind
/// it are not looked at.
///
/// # Safety
/// The level of `k` is available; `cap >= n` writable bytes at `dst`, which may be uninitialised. On
/// `Ok(at)`, `dst[..at]` is initialised.
#[inline(never)]
pub(crate) unsafe fn decode_parts(
    k: &'static Kernels,
    mut src: &[u8],
    dst: *mut u8,
    n: usize,
    until: usize,
    cap: usize,
) -> Result<usize, Error> {
    debug_assert!(n > PART && cap >= n);
    let mut at = 0;
    while at < until.min(n) {
        let part = next_part(&mut src)?;
        let len = (n - at).min(PART);
        // SAFETY: at + len <= n <= cap, and the `at` bytes before are the parts before, initialised.
        unsafe { decode(k, part, dst.add(at), at.min(MAX_OFFSET), len, cap - at)? };
        at += len;
    }
    if at == n && !src.is_empty() {
        return Err(Error::LengthMismatch);
    }
    Ok(at)
}

/// Decodes a block part by part, without a buffer for all of it: the last two parts are kept, since the
/// next one may refer to the one before it.
///
/// A part may come in pieces: a stream that sends what it has ends the record there, and goes on in the
/// same block. Each piece is decoded behind the ones before it. None of them may go over the end of the
/// part.
#[cfg(any(feature = "frame", test))]
pub(crate) struct PartRing {
    /// `[SEAM | a part | the next part | ZPAD]`, zero-initialised. For blocks of up to [`PART`] bytes there
    /// is one place, which need not be longer than what is in it, as long as nothing follows in the block.
    buf: Vec<u8>,
    /// Where the part begins that the last piece belongs to: at SEAM or at SEAM + PART.
    at: usize,
    /// How much there is of it.
    len: usize,
    /// The other place holds the part before it.
    before: bool,
    /// How many bytes of the block are there, up to the end of the last piece.
    #[cfg(feature = "frame")]
    held: usize,
    /// The bytes of the last piece that the reader has not taken.
    left: Range<usize>,
}

#[cfg(any(feature = "frame", test))]
impl PartRing {
    /// The place behind the first one.
    const SECOND: usize = SEAM + PART;

    /// The most that it allocates for blocks of up to `block` bytes.
    pub(crate) const fn most_bytes(block: usize) -> usize {
        SEAM + ZPAD + if block > PART { 2 * PART } else { block }
    }
    /// Allocates nothing.
    pub(crate) fn new() -> PartRing {
        PartRing {
            buf: Vec::new(),
            at: SEAM,
            len: 0,
            before: false,
            #[cfg(feature = "frame")]
            held: 0,
            left: 0..0,
        }
    }
    pub(crate) fn capacity(&self) -> usize {
        self.buf.capacity()
    }
    /// The next piece is the first one of a block.
    pub(crate) fn start(&mut self) {
        (self.at, self.len, self.before) = (SEAM, 0, false);
        #[cfg(feature = "frame")]
        {
            self.held = 0;
        }
        self.left = 0..0;
    }
    /// Makes room for a piece of `n` bytes, and if another one follows it, for all of a block of `block`
    /// bytes. If the memory grows, nothing is in it that counts.
    fn reserve(&mut self, n: usize, block: usize, follows: bool) {
        let most = Self::most_bytes(block);
        let need = if follows {
            most
        } else {
            self.at + self.len + n + ZPAD
        };
        if self.buf.len() < need {
            debug_assert!(self.len == 0 && !self.before);
            let size = (2 * self.buf.len()).min(most).max(need);
            // The old memory is freed first.
            self.buf = Vec::new();
            self.buf = vec![0; size];
        }
    }
    /// Decodes the next piece of a block, of `n` bytes. `block` is the most that the block can have, and
    /// `follows` is whether another piece of it can come. After an error, the same piece can be tried
    /// again, or the next one has to be the first of a block.
    pub(crate) fn decode(
        &mut self,
        k: &'static Kernels,
        src: &[u8],
        n: usize,
        block: usize,
        follows: bool,
    ) -> Result<(), Error> {
        if self.len == PART {
            (self.at, self.len, self.before) = (SEAM + Self::SECOND - self.at, 0, true);
            #[cfg(feature = "frame")]
            {
                self.held = self.held.min(PART);
            }
        }
        assert!(n > 0 && n <= PART - self.len);
        self.left = 0..0;
        self.reserve(n, block, follows);
        if self.at == SEAM && self.before && n < PART && follows {
            // The next piece needs both this one and the part before, which has to be in front.
            self.buf
                .copy_within(Self::SECOND..Self::SECOND + PART, SEAM);
            self.at = Self::SECOND;
        }
        let to = self.at + self.len;
        if self.at == SEAM && self.before {
            // The part before is behind this one, and there is no more working room than up to it.
            debug_assert!(self.len == 0);
            let (a, b) = self.buf.split_at_mut(Self::SECOND);
            let room = &mut a[..SEAM + (n + ZPAD).min(PART)];
            crate::dec_behind_seam(k, &b[1..PART], src, n, room)?;
        } else {
            let there = if self.before { MAX_OFFSET } else { self.len };
            let cap = (self.buf.len() - to).min(n + ZPAD);
            assert!(cap >= n && there <= to);
            // SAFETY: the level is available; there are cap >= n bytes at `to`, initialised, and `there`
            // bytes before them, in the same allocation, which are the pieces before.
            unsafe {
                decode(
                    k,
                    src,
                    self.buf.as_mut_ptr().add(to),
                    there.min(MAX_OFFSET),
                    n,
                    cap,
                )?
            };
        }
        self.len += n;
        #[cfg(feature = "frame")]
        {
            self.held += n;
        }
        self.left = to..to + n;
        Ok(())
    }
    /// The last piece, but for what was taken of it.
    #[inline]
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.buf[self.left.clone()]
    }
}

/// What only streams and cursors need.
#[cfg(feature = "frame")]
impl PartRing {
    /// Whether all of the last piece was taken.
    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.left.is_empty()
    }
    /// Room for a block of `n` bytes that is one piece and has nothing before it, with working room.
    /// After [`PartRing::whole`] was called with it, the bytes are there.
    pub(crate) fn room(&mut self, n: usize, block: usize) -> &mut [u8] {
        self.start();
        self.reserve(n, block, false);
        &mut self.buf[SEAM..][..n + ZPAD]
    }
    pub(crate) fn whole(&mut self, n: usize) {
        (self.len, self.held, self.left) = (n, n, SEAM..SEAM + n);
    }
    /// Takes over a block that was decoded elsewhere up to here: `done` bytes, and `tail` ends with the
    /// last 65,535 of them, or with all if there are fewer. Another piece follows.
    pub(crate) fn resume(&mut self, tail: &[u8], done: usize, block: usize) {
        self.start();
        self.reserve(0, block, true);
        let part = done % PART;
        if done > PART && part > 0 {
            (self.at, self.len, self.before) = (Self::SECOND, part, true);
        } else {
            self.len = done.min(PART);
        }
        let end = self.at + self.len;
        let n = tail.len().min(end - SEAM).min(PART);
        self.buf[end - n..end].copy_from_slice(&tail[tail.len() - n..]);
        self.held = n;
        self.left = end..end;
    }
    /// The content of the block from `n` bytes before the end of the last piece on: up to that end, or up to the
    /// end of the part before. Empty if it is not there any more.
    pub(crate) fn back(&self, n: usize) -> &[u8] {
        if n > self.held {
            return &[];
        }
        let (end, n) = if n <= self.len {
            (self.at + self.len, n)
        } else {
            // The part before is in the other place, and that is full.
            (SEAM + Self::SECOND - self.at + PART, n - self.len)
        };
        &self.buf[end - n..end]
    }
    /// Drops the first `n` of these bytes.
    #[inline]
    pub(crate) fn take(&mut self, n: usize) {
        self.left.start += n;
    }
    /// Moves as many of them as fit to the start of `to`, and returns how many.
    #[inline]
    pub(crate) fn give(&mut self, to: &mut [u8]) -> usize {
        let n = self.left.len().min(to.len());
        to[..n].copy_from_slice(&self.bytes()[..n]);
        self.take(n);
        n
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::format::LITERALS;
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

    /// What the ops of a wide block and its last literals give, byte by byte, and how many matches run
    /// over the end of the dictionary: behind it are zeros. For blocks that the decoder accepts.
    fn model(block: &[u8], dict: &[u8], n: usize) -> (Vec<u8>, usize) {
        if block.len() == n {
            return (block.to_vec(), 0);
        }
        let n_ops = u16::from_le_bytes([block[0], block[1]]) as usize;
        let (body, tokens) = block.split_at(block.len() - n_ops);
        let (mut l, mut o, mut last) = (HEADER, body.len(), 0);
        let (mut out, mut crossing) = (Vec::new(), 0);
        let mut tokens = tokens.iter();
        while let Some(&t) = tokens.next() {
            let op = OPS[t as usize];
            let (k, mut m) = (op.lits() + op.more_lits(), op.matched());
            if op.is_long() {
                m = long_len(t, *tokens.next().unwrap());
            }
            out.extend_from_slice(&body[l..l + k]);
            l += k;
            if m > 0 && op.offset_bytes() > 0 {
                o -= 2;
                last = u16::from_le_bytes([body[o], body[o + 1]]) as usize;
            }
            // A long match is copied 32 bytes at a time.
            while m > 0 {
                let k = m.min(MAX_OP_MATCH);
                let before = last.saturating_sub(out.len());
                crossing += (k > before && before > 0) as usize;
                for i in 0..k {
                    out.push(match before {
                        0 => out[out.len() - last],
                        _ => *dict.get(dict.len() - before + i).unwrap_or(&0),
                    });
                }
                m -= k;
            }
        }
        out.extend_from_slice(&body[l..o]);
        (out, crossing)
    }

    /// The encoder ends each match that starts in the dictionary there. The loops for a dictionary in
    /// another place give what [`model`] gives: the content, and for damaged blocks the same bytes or
    /// the same error on every level, with and without room. Nothing is written outside of `cap` bytes.
    #[test]
    fn no_match_crosses_the_end_of_the_dictionary() {
        let mut x = 1u64;
        let mut random = move |n: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x >> 20) as usize % n
        };
        let noise: Vec<u8> = (0..0xFFFF).map(|_| random(256) as u8).collect();
        let (mut joints, mut refused, mut crossed) = (0, 0, 0);
        for dn in [6, 20, 31, 32, 33, 100, 5000, 0xFFFF] {
            let dict = &noise[..dn];
            let followed = crate::Dict::followed(dict);
            let encoder = crate::EncoderDict::new(dict).unwrap();
            for n in [100, 1000, 4096, 20_000, 65_536] {
                // Literals, parts of the dictionary, and its end with the start of the block.
                let mut raw: Vec<u8> = (0..40).map(|_| random(256) as u8).collect();
                while raw.len() < n {
                    let end = dn - random(dn.min(16));
                    match random(3) {
                        0 => raw.extend((0..random(20)).map(|_| random(256) as u8)),
                        1 => raw.extend_from_slice(&dict[end - end.min(random(40))..end]),
                        _ => {
                            raw.extend_from_slice(&dict[dn - dn.min(6 + random(20))..]);
                            raw.extend_from_within(..6 + random(20));
                            joints += 1;
                        }
                    }
                }
                raw.truncate(n);
                let mut good = Vec::new();
                crate::Compressor::new()
                    .compress_block_append(&raw, Some(&encoder), &mut good)
                    .unwrap();
                assert!(model(&good, dict, n) == (raw, 0), "{dn} {n}");
                for damage in 0..400 {
                    let mut block = good.clone();
                    for _ in 0..damage.min(3) {
                        // Often an offset, which is before the tokens.
                        let n_ops = u16::from_le_bytes([good[0], good[1]]) as usize;
                        let near = block.len().saturating_sub(n_ops + 1 + random(60));
                        let at = [random(block.len()), near.max(2)][random(2)];
                        block[at] = random(256) as u8;
                    }
                    let mut first = None;
                    for isa in [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2] {
                        let Ok(k) = Kernels::for_isa(isa) else {
                            continue;
                        };
                        for room in [0, 1, OP_ROOM, ZPAD] {
                            let ctx = format!("{isa:?} {dn} {n} {damage} {room}");
                            let cap = n + room;
                            let mut out = vec![0xA5; cap + OP_ROOM];
                            let p = out.as_mut_ptr();
                            // SAFETY: the level is available; cap bytes at p; SEAM bytes behind the
                            // dictionary.
                            let r = unsafe {
                                decode_in_place::<APART>(k, &block, p, &followed, n, cap)
                            };
                            assert!(out[cap..].iter().all(|&x| x == 0xA5), "{ctx}");
                            out.truncate(n);
                            let got = r.map(|()| out);
                            let first = first.get_or_insert_with(|| {
                                // A narrow block has no dictionary.
                                if let (Ok(got), true) = (&got, block[1] < 0x80 || n > NARROW_MAX) {
                                    let (want, k) = model(&block, dict, n);
                                    assert!(*got == want, "{ctx}");
                                    crossed += k;
                                }
                                refused += got.is_err() as usize;
                                got.clone()
                            });
                            assert!(got == *first, "{ctx}");
                        }
                    }
                }
            }
        }
        assert!(
            joints > 1000 && refused > 1000 && crossed > 50,
            "{joints} {refused} {crossed}"
        );
    }

    /// A block with long matches and matches of up to 64 KiB back, and its content of `n` bytes.
    fn long_block(seed: u64, n: usize) -> (Vec<u8>, Vec<u8>) {
        let piece = |i: usize, k| crate::enc::tests::mixture(seed + i as u64, k);
        let mut v = piece(0, 30_000);
        while v.len() < n {
            let i = v.len();
            v.extend(piece(i, 500 + i % 3000));
            let (from, k) = (i.saturating_sub(65_535 - i % 40_000), 100 + i % 2000);
            v.extend_from_within(from..from + k);
        }
        v.truncate(n);
        let block = crate::block::compress(&v).unwrap();
        assert!(block.len() < n);
        (block, v)
    }

    /// All parts of `block`, by a [`PartRing`].
    fn by_ring(k: &'static Kernels, mut block: &[u8], n: usize) -> Result<Vec<u8>, Error> {
        let (mut ring, mut out) = (PartRing::new(), Vec::new());
        // Something else before the block.
        ring.decode(k, &[9; 700], 700, n, false).unwrap();
        assert_eq!(ring.bytes(), [9; 700]);
        ring.start();
        while out.len() < n {
            let part = next_part(&mut block)?;
            let k_n = (n - out.len()).min(PART);
            ring.decode(k, part, k_n, n, out.len() + k_n < n)?;
            out.extend_from_slice(ring.bytes());
        }
        assert_eq!(ring.capacity(), PartRing::most_bytes(n));
        Ok(out)
    }

    /// As far as the byte that is asked for, in a destination without working room.
    fn up_to(k: &'static Kernels, block: &[u8], n: usize, until: usize) -> Result<Vec<u8>, Error> {
        let mut out = vec![0; n];
        // SAFETY: the level is available, and out has n bytes.
        let at = unsafe { decode_parts(k, block, out.as_mut_ptr(), n, until, n)? };
        out.truncate(at);
        Ok(out)
    }

    #[test]
    #[cfg_attr(miri, ignore)]
    fn long_blocks_part_by_part() {
        for isa in [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2] {
            let Ok(k) = Kernels::for_isa(isa) else {
                continue;
            };
            for (n, last) in [
                (PART + 1, 1),
                (PART + 100, 100),
                (2 * PART, PART),
                (3 * PART + 5000, 5000),
                (4 * PART + 65_500, 65_500),
            ] {
                let (block, v) = long_block(n as u64, n);
                assert!(by_ring(k, &block, n).as_ref() == Ok(&v), "{isa:?} {n}");
                for until in [
                    1,
                    PART - 1,
                    PART,
                    PART + 1,
                    n - last,
                    n - last + 1,
                    n,
                    n + 9,
                ] {
                    let want = until.div_ceil(PART) * PART;
                    let got = up_to(k, &block, n, until).unwrap();
                    assert!(got == v[..want.min(n)], "{isa:?} {n} {until}");
                    // What is behind is not read.
                    let mut rest = &block[..];
                    for _ in 0..want.min(n).div_ceil(PART) {
                        next_part(&mut rest).unwrap();
                    }
                    let start = &block[..block.len() - rest.len()];
                    assert!(up_to(k, start, n, until) == Ok(got), "{isa:?} {n} {until}");
                    assert!(up_to(k, &start[..start.len() - 1], n, until).is_err());
                }
            }
        }
    }

    /// The ring gives the bytes and the errors of the other way, on every level.
    #[test]
    #[cfg_attr(miri, ignore)]
    fn damaged_long_blocks_part_by_part() {
        let n = 3 * PART + 3000;
        let (block, _) = long_block(3, n);
        let (mut bad, mut good) = (0, 0);
        for i in 0..150 {
            let mut b = block.clone();
            // Anywhere, or near the end of a part, where its offsets and tokens are.
            let mut at = (i * 7919 + 13) % b.len();
            if i % 2 == 0 {
                let mut rest = &block[..];
                for _ in 0..1 + i / 2 % 4 {
                    next_part(&mut rest).unwrap();
                }
                at = b.len() - rest.len() - 1 - at % 20_000.min(b.len() - rest.len());
            }
            b[at] = b[at].wrapping_add(1 + (i * 31) as u8 % 255);
            let mut first = None;
            for isa in [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2] {
                let Ok(k) = Kernels::for_isa(isa) else {
                    continue;
                };
                for got in [by_ring(k, &b, n), up_to(k, &b, n, n)] {
                    let first = first.get_or_insert_with(|| {
                        *(if got.is_ok() { &mut good } else { &mut bad }) += 1;
                        got.clone()
                    });
                    assert!(got == *first, "{isa:?}, {i}: byte {at}");
                }
            }
        }
        assert!(good > 10 && bad > 10, "{good} {bad}");
    }

    /// The error of a block with a long match, for each rule about it.
    #[test]
    fn errors_of_long_matches() {
        const N: usize = 400;
        let block = |lits: usize, off: u16, tokens: &[u8]| {
            let head = (tokens.len() as u16).to_le_bytes();
            let mut b = [&head[..], &vec![5; lits], &off.to_le_bytes(), tokens].concat();
            if off == 0 {
                b.drain(2 + lits..4 + lits);
            }
            b
        };
        let k = Kernels::detect();
        for (block, want) in [
            // 32 literals and 288 + 80 bytes.
            (block(32, 32, &[235, 253, 255, 254, 47]), Ok(())),
            (block(48, 32, &[236, 253, 63, 255, 0]), Ok(())),
            // No length behind the last token.
            (block(32, 32, &[235, 253, 255, 254]), Err(Error::Corrupt)),
            // The offset is less than 32.
            (
                block(32, 31, &[235, 253, 255, 254, 47]),
                Err(Error::Corrupt),
            ),
            // It is new only if the token says so.
            (block(32, 0, &[235, 254, 255, 254, 47]), Err(Error::Corrupt)),
            (
                block(32, 33, &[235, 253, 255, 254, 47]),
                Err(Error::BadOffset),
            ),
            (
                block(32, 32, &[235, 253, 255, 254, 48]),
                Err(Error::LengthMismatch),
            ),
            (
                block(32, 32, &[235, 253, 255, 254, 46]),
                Err(Error::LengthMismatch),
            ),
            (
                block(32, 32, &[235, 253, 255, 255, 255]),
                Err(Error::LengthMismatch),
            ),
        ] {
            for room in [0, OP_ROOM, ZPAD] {
                let mut out = vec![0; N + room];
                // SAFETY: the level is available, and out has N + room bytes.
                let r = unsafe { decode(k, &block, out.as_mut_ptr(), 0, N, N + room) };
                assert_eq!(r, want, "{:?} {room}", &block[2..]);
                assert!(r.is_err() || out[..N].iter().all(|&b| b == 5));
            }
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
