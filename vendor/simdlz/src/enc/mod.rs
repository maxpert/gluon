//! The encoder: greedy LZ77 parse over an in-block hash table and a shared, read-only dictionary
//! index, emitting block v1.
//!
//! Plain Rust, generic over the level's [`Simd`] primitives, which are used in exactly four
//! places: `common` (match length: `mismatch_w`), `copy_lits` (`copy16`), the u8-offset
//! narrowing (`narrow_u16`) and the RLE prefilter (`run4_count`). Everything else (hashing,
//! probing, parsing, varints, the block assembly, RLE encoding) is shared scalar code, so every
//! level writes the same bytes.
//!
//! Configuration: minimum match 5; in-block candidates at distance >= 32
//! from a 2^12-entry table of the last position per 8-byte hash; dictionary candidates from a
//! 2^14-slot index (u16 tag + u16 position per slot, 6-byte hash); after four misses in a row
//! the step grows by `(ip - anchor) >> 4`. The table and index hashes share one multiply.

use core::hint::cold_path;
use core::ptr;

use crate::format::{hdr_check, header, SLACK};
use crate::simd::{Simd, SPLIT_EXITS, UNROLL_PROBES};
use crate::{Error, MAX_BLOCK_SIZE};

/// Minimum match length.
const MM: usize = 5;
/// Zero bytes after the dictionary bytes in an index's copy (match extension reads).
pub(crate) const DPAD: usize = 64;
const MAX_OFF: usize = 65535;
const P64: u64 = 0x9E37_79B1_85EB_CA87;
/// In-block table: 2^12 entries.
const PT_BITS: u32 = 12;
/// Minimum in-block match distance.
const MIN_OFF: usize = 32;
/// Skip shift after four misses.
const SKIP_SH: u32 = 4;
/// Dictionary index: 6-byte hash, 2^14 slots of 4 B (u16 tag << 16 | u16 position).
pub(crate) const IX_HSH: u32 = 64 - 8 * 6;
pub(crate) const IX_BITS: u32 = 14;
pub(crate) const IX_SLOTS: usize = 1 << IX_BITS;
/// Encoder working room past `raw_len` in the parse buffer (literal over-copies and the header).
pub(crate) const ENC_ROOM: usize = 128;
/// A destination of at least `raw_len + DIRECT_ROOM` bytes is the parse buffer itself (the
/// direct path); a smaller one gets the block assembled from the scratch.
pub(crate) const DIRECT_ROOM: usize = ENC_ROOM + 8;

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

/// Common prefix of a and b, at most `lim` bytes, reading at most `room` bytes from each
/// (room >= lim, or the byte loop's reads up to lim are valid). Scalar 8-byte head, then
/// `S::CMP_W`-byte SIMD compares, then 8-byte and byte tails. Result = min(lim, first mismatch)
/// on every level.
#[inline(always)]
pub(crate) unsafe fn common<S: Simd>(a: *const u8, b: *const u8, lim: usize, room: usize) -> usize {
    // SAFETY: (whole body) every read is below `room` from a and b, or below `lim` in the byte
    // loop (caller contract).
    unsafe {
        let mut k = 0usize;
        if room >= 8 {
            let x = rd64(a) ^ rd64(b);
            if x != 0 {
                return ((x.trailing_zeros() >> 3) as usize).min(lim);
            }
            k = 8;
            if k >= lim {
                return lim;
            }
        }
        while k + S::CMP_W <= room {
            let m = S::mismatch_w(a.add(k), b.add(k));
            if m < S::CMP_W {
                return (k + m).min(lim);
            }
            k += S::CMP_W;
            if k >= lim {
                return lim;
            }
        }
        while k + 8 <= room {
            let x = rd64(a.add(k)) ^ rd64(b.add(k));
            if x != 0 {
                return (k + (x.trailing_zeros() as usize >> 3)).min(lim);
            }
            k += 8;
            if k >= lim {
                return lim;
            }
        }
        while k < lim && *a.add(k) == *b.add(k) {
            k += 1;
        }
        k
    }
}

// ------------------------------------------------------------------ dictionary index view

/// A dictionary index as the parse reads it: the dictionary bytes followed by `DPAD` zero
/// bytes, and `IX_SLOTS` slots (`(tag << 16) | pos`, empty = `u32::MAX`).
pub(crate) struct IndexRef<'a> {
    /// `n + DPAD` bytes.
    pub(crate) d: &'a [u8],
    pub(crate) n: usize,
    pub(crate) tab: &'a [u32; IX_SLOTS],
}

static EMPTY_D: [u8; DPAD] = [0; DPAD];
static EMPTY_TAB: [u32; IX_SLOTS] = [u32::MAX; IX_SLOTS];

impl IndexRef<'static> {
    /// The index of the empty dictionary (no slot ever matches a position).
    pub(crate) fn empty() -> IndexRef<'static> {
        IndexRef {
            d: &EMPTY_D,
            n: 0,
            tab: &EMPTY_TAB,
        }
    }
}

impl IndexRef<'_> {
    /// The range half of a probe: a slot's position is a usable dictionary candidate at `ip`.
    #[inline(always)]
    fn probe_rest(&self, pos: usize, ip: usize) -> bool {
        let n = self.n;
        (pos < n) & (n + ip - pos.min(n) <= MAX_OFF)
    }
}

// ------------------------------------------------------------------ encoder scratch

/// Per-context encoder state, grown to the largest block seen or reserved.
pub(crate) struct EncScratch {
    pt: Vec<u32>,
    gen: u32,
    toks: Vec<u8>,
    offs: Vec<u16>,
    ext: Vec<u8>,
    /// `max + ENC_ROOM` bytes: the block under construction when the caller's destination is
    /// small, or the RLE literal section when it is large.
    buf: Vec<u8>,
    max: usize,
}

impl EncScratch {
    pub(crate) fn new() -> EncScratch {
        EncScratch {
            pt: Vec::new(),
            gen: 1 << 17,
            toks: Vec::new(),
            offs: Vec::new(),
            ext: Vec::new(),
            buf: Vec::new(),
            max: 0,
        }
    }

    /// Sizes the scratch for blocks of up to `max` (<= MAX_BLOCK_SIZE) bytes. Every sequence
    /// covers >= MM bytes, so n_seq <= max / 5; a 1-byte varint needs a length >= 15 (literals)
    /// or >= 20 (matches), a 2-byte one >= 143, a 3-byte one >= 16,399, so the extras take at
    /// most max / 15 bytes.
    pub(crate) fn reserve(&mut self, max: usize) {
        debug_assert!(max <= MAX_BLOCK_SIZE);
        if self.pt.is_empty() {
            self.pt = vec![0; 1 << PT_BITS];
        }
        if max <= self.max {
            return;
        }
        let ns = max / MM + 16;
        self.toks = vec![0; ns];
        self.offs = vec![0; ns];
        self.ext = vec![0; max / 15 + 16];
        self.buf = vec![0; max + ENC_ROOM];
        self.max = max;
    }

    pub(crate) fn bytes(&self) -> usize {
        self.pt.capacity() * 4
            + self.toks.capacity()
            + self.offs.capacity() * 2
            + self.ext.capacity()
            + self.buf.capacity()
    }
}

// ------------------------------------------------------------------ parse + emit

struct Em {
    lit: *mut u8,
    tok: *mut u8,
    off: *mut u16,
    ext: *mut u8,
    max_off: usize,
}

#[inline(always)]
unsafe fn put_varint(e: *mut u8, v: usize) -> *mut u8 {
    // SAFETY: the ext scratch bound (EncScratch::reserve) covers every varint.
    unsafe {
        if v < 0x80 {
            *e = v as u8;
            e.add(1)
        } else if v < 0x4000 {
            *e = 0x80 | (v & 0x3F) as u8;
            *e.add(1) = (v >> 6) as u8;
            e.add(2)
        } else {
            *e = 0xC0 | (v & 0x1F) as u8;
            *e.add(1) = (v >> 5) as u8;
            *e.add(2) = (v >> 13) as u8;
            e.add(3)
        }
    }
}

/// Copy `n` literal bytes; 16-byte vector copies when the source can be over-read safely. The
/// destination has >= 16 bytes of slack (ENC_ROOM).
#[inline(always)]
unsafe fn copy_lits<S: Simd>(dst: *mut u8, s: *const u8, n: usize, src_room: usize) {
    // SAFETY: n + 16 <= src_room bounds the over-read; the destination holds len + ENC_ROOM.
    unsafe {
        if n + 16 <= src_room {
            let mut k = 0;
            loop {
                S::copy16(dst.add(k), s.add(k));
                k += 16;
                if k >= n {
                    break;
                }
            }
        } else {
            ptr::copy_nonoverlapping(s, dst, n);
        }
    }
}

impl Em {
    #[inline(always)]
    unsafe fn seq<S: Simd>(
        &mut self,
        sp: *const u8,
        len: usize,
        anchor: usize,
        p: usize,
        mlen: usize,
        off: usize,
    ) {
        // SAFETY: scratch bounds as EncScratch::reserve; literals stay below lit0 + len.
        unsafe {
            let ll = p - anchor;
            copy_lits::<S>(self.lit, sp.add(anchor), ll, len - anchor);
            self.lit = self.lit.add(ll);
            let mlc = mlen - 5;
            self.max_off = self.max_off.max(off - 1);
            *self.tok = ((ll.min(15) << 4) | mlc.min(15)) as u8;
            self.tok = self.tok.add(1);
            *self.off = (off - 1) as u16;
            self.off = self.off.add(1);
            if ll >= 15 {
                self.ext = put_varint(self.ext, ll - 15);
            }
            if mlc >= 15 {
                self.ext = put_varint(self.ext, mlc - 15);
            }
        }
    }
}

struct St {
    sp: *const u8,
    len: usize,
    limit: usize,
    ip: usize,
    anchor: usize,
    pt: *mut u32,
    base: u32,
    done: bool,
}

#[derive(Clone, Copy)]
struct Probe {
    okp: bool,
    rpos: usize,
    okd: bool,
    pos: usize,
}

/// Dictionary candidate length at p.
#[inline(always)]
unsafe fn ext_dict<S: Simd>(
    dp: *const u8,
    sp: *const u8,
    n: usize,
    r: usize,
    p: usize,
    lim: usize,
    room: usize,
) -> usize {
    // SAFETY: dictionary reads stay below r + dl + DPAD (padded copy); block reads below room.
    unsafe {
        let dl = n - r;
        if dl >= lim {
            common::<S>(dp.add(r), sp.add(p), lim, room.min(dl + DPAD))
        } else {
            let l1 = common::<S>(dp.add(r), sp.add(p), dl, room.min(dl + DPAD));
            if l1 == dl {
                dl + common::<S>(sp, sp.add(p + dl), lim - dl, room - dl)
            } else {
                l1
            }
        }
    }
}

/// `extend_emit`'s in-block-candidate flag: read from the probe.
const OKP_RUN: u8 = 0;
/// `extend_emit`'s in-block-candidate flag: known set by the caller.
const OKP_SET: u8 = 1;
/// `extend_emit`'s in-block-candidate flag: known clear by the caller.
const OKP_CLEAR: u8 = 2;

/// Extends the candidates of a probe at `ip`, emits the best match of at least MM bytes (with
/// backward extension), and moves the parse past it. Returns false if no candidate is long
/// enough. `OKP` says whether the in-block-candidate flag is `pr.okp` (`OKP_RUN`) or known to the
/// caller (`OKP_SET`, `OKP_CLEAR`, equal to `pr.okp`).
#[inline(always)]
unsafe fn extend_emit<S: Simd, const OKP: u8>(
    s: &mut St,
    ix: &IndexRef<'_>,
    em: &mut Em,
    ip: usize,
    pr: &Probe,
) -> bool {
    // SAFETY: p < limit so lim = len - p >= 9; in-block candidates rpos < p; dictionary
    // candidates pos < n with DPAD bytes of padding behind the dictionary copy.
    unsafe {
        let n = ix.n;
        let dp = ix.d.as_ptr();
        let sp = s.sp;
        let len = s.len;
        let p = ip;
        let lim = len - p;
        let room = len - p;
        let mut bl = MM - 1;
        let mut bv = usize::MAX;
        let okp = match OKP {
            OKP_RUN => pr.okp,
            OKP_SET => true,
            _ => false,
        };
        if okp {
            let l = 4 + common::<S>(sp.add(pr.rpos + 4), sp.add(p + 4), lim - 4, room - 4);
            if l > bl {
                bl = l;
                bv = n + pr.rpos;
            }
        }
        if pr.okd && (!SPLIT_EXITS || ix.probe_rest(pr.pos, p)) {
            let l = ext_dict::<S>(dp, sp, n, pr.pos, p, lim, room);
            if l > bl {
                bl = l;
                bv = pr.pos;
            }
        }
        if bl < MM {
            return false;
        }
        let anchor = s.anchor;
        let mut p = p;
        let vbyte = |v: usize| -> u8 {
            if v < n {
                *dp.add(v)
            } else {
                *sp.add(v - n)
            }
        };
        while p > anchor && bv > 0 && vbyte(bv - 1) == *sp.add(p - 1) {
            p -= 1;
            bv -= 1;
            bl += 1;
        }
        let off = n + p - bv;
        em.seq::<S>(sp, len, anchor, p, bl, off);
        let mend = p + bl;
        // mend >= MM, and q < limit = len - 8 (the parse runs only for len >= 16) leaves 8
        // readable bytes at q: one compare instead of three.
        let q = mend - 2;
        if q < s.limit {
            let hq = (hmul(rd64(sp.add(q)), 24) >> (64 - PT_BITS)) as usize;
            *s.pt.add(hq) = s.base + q as u32;
        }
        s.ip = mend;
        s.anchor = mend;
        s.done = mend >= s.limit;
        true
    }
}

/// The parse of one block: sequences into the scratch and `em`, literals at `em.lit`. Returns
/// the anchor (start of the trailing literals).
#[inline(always)]
unsafe fn parse<S: Simd>(sc: &mut EncScratch, src: &[u8], ix: &IndexRef<'_>, em: &mut Em) -> usize {
    let len = src.len();
    debug_assert!(sc.pt.len() == 1 << PT_BITS);
    if sc.gen > u32::MAX - (1 << 18) {
        sc.pt.fill(0);
        sc.gen = 1 << 17;
    }
    let base = sc.gen;
    sc.gen += 1 << 17;
    let mut s = St {
        sp: src.as_ptr(),
        len,
        limit: len.saturating_sub(8),
        ip: 0,
        anchor: 0,
        pt: sc.pt.as_mut_ptr(),
        base,
        done: len < 16,
    };
    if s.done {
        return s.anchor;
    }
    // A tight search loop over locals, leaving it only for a candidate. The in-block table
    // index is bits 44..56 of the index hash ((x << 24) * P == ((x << 16) * P) << 8).
    let (sp, pt, limit) = (s.sp, s.pt, s.limit);
    let tab = ix.tab.as_ptr();
    let (mut ip, mut run, mut anchor) = (0usize, 0u32, 0usize);
    // One probe at q: (candidate, probe).
    macro_rules! probe {
        ($q:expr) => {{
            let q: usize = $q;
            let x = rd64(sp.add(q));
            let h = hmul(x, IX_HSH);
            let hpi = ((h >> (64 - PT_BITS - 8)) as usize) & ((1 << PT_BITS) - 1);
            let e = *pt.add(hpi);
            *pt.add(hpi) = base + q as u32;
            let rel = e.wrapping_sub(base) as usize;
            // u64: rel < 2^32 never overflows, also where usize is 32 bits
            let okd_dist = rel as u64 + MIN_OFF as u64 <= q as u64;
            let rpos = if okd_dist { rel } else { q };
            let okp = okd_dist & (rd32(sp.add(rpos)) == x as u32);
            let slot = *tab.add((h >> (64 - IX_BITS)) as usize);
            let tag = ((h >> (64 - IX_BITS - 16)) & 0xFFFF) as u32;
            let tok = (slot >> 16) == tag;
            (
                okp | tok,
                Probe {
                    okp,
                    rpos,
                    okd: tok,
                    pos: (slot & 0xFFFF) as usize,
                },
            )
        }};
    }
    'outer: loop {
        // The exit's page-candidate flag: a constant per exit with `SPLIT_EXITS`, else
        // `OKP_RUN` (read from the probe).
        let mut okp_at = OKP_RUN;
        // SAFETY: every probe is at q < limit = len - 8: 8 bytes readable at q;
        // rel + MIN_OFF <= q => rpos < q; hash indexes are below the table sizes.
        let pr = unsafe {
            'srch: {
                loop {
                    if UNROLL_PROBES && run == 0 && ip + 3 < limit {
                        // One streak of 4 probes unrolled (run implicit), skip after.
                        let (c, pr) = probe!(ip);
                        if c {
                            break 'srch pr;
                        }
                        let (c, pr) = probe!(ip + 1);
                        if c {
                            ip += 1;
                            run = 1;
                            break 'srch pr;
                        }
                        let (c, pr) = probe!(ip + 2);
                        if c {
                            ip += 2;
                            run = 2;
                            break 'srch pr;
                        }
                        let (c, pr) = probe!(ip + 3);
                        if c {
                            ip += 3;
                            run = 3;
                            break 'srch pr;
                        }
                        ip += 4;
                        ip += (ip - anchor) >> SKIP_SH;
                    } else {
                        let (c, pr) = probe!(ip);
                        if SPLIT_EXITS {
                            // The range check waits for the candidate code (`SPLIT_EXITS`).
                            if pr.okp {
                                okp_at = OKP_SET;
                                break 'srch pr;
                            }
                            if pr.okd {
                                okp_at = OKP_CLEAR;
                                break 'srch pr;
                            }
                        } else if c {
                            break 'srch pr;
                        }
                        ip += 1;
                        run += 1;
                        if run == 4 {
                            cold_path();
                            ip += (ip - anchor) >> SKIP_SH;
                            run = 0;
                        }
                    }
                    if ip >= limit {
                        break 'outer;
                    }
                }
            }
        };
        let mut pr = pr;
        if !SPLIT_EXITS {
            pr.okd &= ix.probe_rest(pr.pos, ip);
        }
        s.ip = ip;
        // SAFETY: ip < limit.
        let hit = unsafe {
            match okp_at {
                OKP_SET => extend_emit::<S, OKP_SET>(&mut s, ix, em, ip, &pr),
                OKP_CLEAR => extend_emit::<S, OKP_CLEAR>(&mut s, ix, em, ip, &pr),
                _ => (pr.okp | pr.okd) && extend_emit::<S, OKP_RUN>(&mut s, ix, em, ip, &pr),
            }
        };
        if hit {
            if s.done {
                break;
            }
            ip = s.ip;
            anchor = s.anchor;
            run = 0;
            continue;
        }
        ip += 1;
        run += 1;
        if run == 4 {
            ip += (ip - anchor) >> SKIP_SH;
            run = 0;
        }
        if ip >= limit {
            break;
        }
    }
    s.anchor
}

/// Exact prefilter: RLE can only win if the literals hold enough 4-byte runs.
#[inline(always)]
fn rle_may_win<S: Simd>(l: &[u8]) -> bool {
    let n = l.len();
    if n < 4 {
        return false;
    }
    let bar = (n * 16) >> 8;
    2 * run4_total::<S>(l) > bar
}

/// Positions `j < n - 3` with `l[j] == l[j+1] == l[j+2] == l[j+3]` (`n = l.len() >= 4`): the
/// level's `run4_count`, then the rest byte by byte.
#[inline(always)]
fn run4_total<S: Simd>(l: &[u8]) -> usize {
    let n = l.len();
    // SAFETY: run4_count reads below its returned end + 3 <= n.
    let (mut q, i) = unsafe { S::run4_count(l.as_ptr(), n) };
    // The rest: positions i .. n - 3, as a pointer walk with a count-down (one loop counter;
    // an index loop kept `i` and the pointer apart, one more instruction per byte).
    let mut k = n - 3 - i;
    // SAFETY: i + 3 <= n (run4_count), so each read p[0..4] stays below l.as_ptr() + n.
    unsafe {
        let mut p = l.as_ptr().add(i);
        while k != 0 {
            if *p == *p.add(1) && *p.add(1) == *p.add(2) && *p.add(2) == *p.add(3) {
                q += 1;
            }
            p = p.add(1);
            k -= 1;
        }
    }
    q
}

/// RLE literal section: writes the encoding into `out` while it fits and returns
/// its exact length (bytes past `out.len()` are counted, not written).
fn rle_encode(lits: &[u8], out: &mut [u8]) -> usize {
    let cap = out.len();
    let mut w = 0usize;
    let mut put = |w: &mut usize, b: &[u8]| {
        if *w + b.len() <= cap {
            out[*w..*w + b.len()].copy_from_slice(b);
        }
        *w += b.len();
    };
    let n = lits.len();
    let mut i = 0;
    while i < n {
        let b = lits[i];
        let start = i;
        i += 1;
        while i < n && lits[i] == b {
            i += 1;
        }
        let mut run = i - start;
        if run >= 4 {
            while run >= 4 {
                let c = run.min(131);
                put(&mut w, &[0x80 | (c - 4) as u8, b]);
                run -= c;
            }
            if run > 0 {
                put(&mut w, &[(run - 1) as u8]);
                put(&mut w, &lits[i - run..i]);
            }
        } else {
            let ls = start;
            while i < n {
                if i + 3 < n
                    && lits[i] == lits[i + 1]
                    && lits[i + 1] == lits[i + 2]
                    && lits[i + 2] == lits[i + 3]
                {
                    break;
                }
                i += 1;
            }
            let mut k = ls;
            while k < i {
                let c = (i - k).min(128);
                put(&mut w, &[(c - 1) as u8]);
                put(&mut w, &lits[k..k + c]);
                k += c;
            }
        }
    }
    w
}

/// Encodes one block (1..=MAX_BLOCK_SIZE bytes, scratch reserved for it) into `dst` (`cap`
/// writable bytes) and returns its length.
///
/// With `cap >= len + DIRECT_ROOM` the parse writes literals straight into `dst` (which may
/// then be uninitialised); otherwise into the scratch, and the block is assembled into `dst`
/// (whose `cap` bytes must then be initialised) if it fits (`OutputTooSmall` if not). Called
/// only through a level's entry point.
#[inline(always)]
pub(crate) unsafe fn encode_impl<S: Simd>(
    sc: &mut EncScratch,
    src: &[u8],
    ix: &IndexRef<'_>,
    dst: *mut u8,
    cap: usize,
) -> Result<usize, Error> {
    let len = src.len();
    debug_assert!(len > 0 && len <= sc.max);
    let direct = cap >= len + DIRECT_ROOM;
    // SAFETY: the parse buffer (dst when direct, else the scratch's buf) holds len + ENC_ROOM
    // bytes: literals (<= len, 16 B over-copy) start at 20; the token/offset/extra scratch is
    // sized for any block <= max (EncScratch::reserve); the parse reads src and the padded
    // dictionary within bounds.
    unsafe {
        let pbuf = if direct { dst } else { sc.buf.as_mut_ptr() };
        let lit0 = pbuf.add(20);
        let mut em = Em {
            lit: lit0,
            tok: sc.toks.as_mut_ptr(),
            off: sc.offs.as_mut_ptr(),
            ext: sc.ext.as_mut_ptr(),
            max_off: 0,
        };
        let anchor = parse::<S>(sc, src, ix, &mut em);
        let ll = len - anchor;
        ptr::copy_nonoverlapping(src.as_ptr().add(anchor), em.lit, ll);
        em.lit = em.lit.add(ll);
        let n_lit = em.lit.offset_from(lit0) as usize;
        let n_seq = em.tok.offset_from(sc.toks.as_ptr()) as usize;
        let n_ext = em.ext.offset_from(sc.ext.as_ptr()) as usize;
        // The literal bytes were all written by the parse.
        let lits = core::slice::from_raw_parts(lit0, n_lit);

        // RLE literals: encoded into the scratch's buf (direct) or straight into the block's
        // place in dst (else); the length is exact either way.
        let mut rle_len = 0usize;
        let mut enc_lit = 0u8;
        if n_lit > 0 && rle_may_win::<S>(lits) {
            let rle_out: &mut [u8] = if direct {
                &mut sc.buf[..]
            } else if cap > 24 {
                // Not direct: dst's cap bytes are initialised (contract above).
                core::slice::from_raw_parts_mut(dst.add(24), cap - 24)
            } else {
                &mut []
            };
            rle_len = rle_encode(lits, rle_out);
            if rle_len + ((n_lit * 16) >> 8) < n_lit {
                enc_lit = 1;
            }
        }
        let off8 = em.max_off <= 255;
        let ow = if off8 { 1 } else { 2 };
        let lit_sec = if enc_lit == 1 { 4 + rle_len } else { n_lit };
        let behind = n_seq * (1 + ow) + n_ext;
        let total = 20 + lit_sec + behind + SLACK.saturating_sub(behind);
        if total < len {
            if total > cap {
                return Err(Error::OutputTooSmall);
            }
            // Literal section.
            if enc_lit == 1 {
                ptr::copy_nonoverlapping((rle_len as u32).to_le_bytes().as_ptr(), dst.add(20), 4);
                if direct {
                    ptr::copy_nonoverlapping(sc.buf.as_ptr(), dst.add(24), rle_len);
                }
            } else if !direct {
                ptr::copy_nonoverlapping(lit0, dst.add(20), n_lit);
            }
            let mut o = 20 + lit_sec;
            ptr::copy_nonoverlapping(sc.toks.as_ptr(), dst.add(o), n_seq);
            o += n_seq;
            if off8 {
                S::narrow_u16(dst.add(o), sc.offs.as_ptr(), n_seq);
            } else if cfg!(target_endian = "little") {
                // The u16 offsets are already little-endian: one copy.
                ptr::copy_nonoverlapping(sc.offs.as_ptr() as *const u8, dst.add(o), 2 * n_seq);
            } else {
                for (i, &v) in sc.offs[..n_seq].iter().enumerate() {
                    ptr::copy_nonoverlapping(v.to_le_bytes().as_ptr(), dst.add(o + 2 * i), 2);
                }
            }
            o += n_seq * ow;
            ptr::copy_nonoverlapping(sc.ext.as_ptr(), dst.add(o), n_ext);
            o += n_ext;
            ptr::write_bytes(dst.add(o), 0, total - o);
            let mut fixed = [0u8; 20];
            fixed[..8].copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
            fixed[8..12].copy_from_slice(&(n_seq as u32).to_le_bytes());
            fixed[12..16].copy_from_slice(&(n_lit as u32).to_le_bytes());
            fixed[16..20].copy_from_slice(&[enc_lit, 0, 0, off8 as u8]);
            fixed[3..7].copy_from_slice(&((total - 8) as u32).to_le_bytes());
            let mut h = [0u8; 8];
            h.copy_from_slice(&fixed[..8]);
            fixed[7] = hdr_check(&h);
            ptr::copy_nonoverlapping(fixed.as_ptr(), dst, 20);
            return Ok(total);
        }
        // Raw block.
        if len + 8 > cap {
            return Err(Error::OutputTooSmall);
        }
        let h = header(0, len as u32);
        ptr::copy_nonoverlapping(h.as_ptr(), dst, 8);
        ptr::copy_nonoverlapping(src.as_ptr(), dst.add(8), len);
        Ok(len + 8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The run-of-4 count of the scalar level (word-at-a-time `run4_count`, then the byte
    /// tail) equals a byte-by-byte count, for every length up to 120 on run-rich and run-poor
    /// data (every lane of the word step, the step boundary and the byte tail are hit), and on
    /// high-bit alphabets: the SWAR zero-byte test must not count a lone 0x80 difference byte
    /// as a run, and a carry out of a difference byte >= 0x81 must not hide a run in the lane
    /// above it. Random draws for n 4..=200 at every word offset 0..8, plus every string over
    /// {00, 80, 01} of length 11 and 12 (one full word step, then the tail).
    #[test]
    fn scalar_run4_total_matches_bytewise() {
        use crate::simd::scalar::Scalar;
        fn bytewise(l: &[u8]) -> usize {
            l.windows(4)
                .filter(|w| w[0] == w[1] && w[1] == w[2] && w[2] == w[3])
                .count()
        }
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for n in 4..120 {
            for dens in [1u64, 2, 3, 256] {
                for _ in 0..8 {
                    let l: Vec<u8> = (0..n).map(|_| (next() % dens) as u8).collect();
                    let want = bytewise(&l);
                    assert_eq!(run4_total::<Scalar>(&l), want, "n {n} dens {dens}");
                }
            }
        }
        // High-bit alphabets, random draws, every word offset.
        let alphabets: [&[u8]; 7] = [
            &[0x00, 0x80],
            &[0x7F, 0xFF],
            &[0x00, 0x01, 0x80, 0x81],
            &[0x00, 0xFF],
            &[0x7F, 0x80, 0xFF, 0x00],
            &[0x00, 0x80, 0x01],
            &[0x01, 0x82, 0xFE],
        ];
        let mut buf = vec![0u8; 200 + 8];
        for a in alphabets {
            for n in 4..=200 {
                for off in 0..8 {
                    for _ in 0..2 {
                        for b in buf.iter_mut() {
                            *b = a[(next() % a.len() as u64) as usize];
                        }
                        let l = &buf[off..off + n];
                        assert_eq!(
                            run4_total::<Scalar>(l),
                            bytewise(l),
                            "alphabet {a:02X?} n {n} off {off} input {l:02X?}"
                        );
                    }
                }
            }
        }
        // Exhaustive over {00, 80, 01} at lengths 11 and 12.
        let sym = [0x00u8, 0x80, 0x01];
        for n in [11usize, 12] {
            let mut l = vec![0u8; n];
            for code in 0..3usize.pow(n as u32) {
                let mut c = code;
                for b in l.iter_mut() {
                    *b = sym[c % 3];
                    c /= 3;
                }
                assert_eq!(
                    run4_total::<Scalar>(&l),
                    bytewise(&l),
                    "exhaustive n {n} input {l:02X?}"
                );
            }
        }
    }
}
