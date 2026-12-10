//! A minimal `GB2` data-page writer and reader (design 03 §1.2, §1.3).
//!
//! P1 owns the real page builder (`crate::page`); until it is merged this
//! module writes and reads pages for P2 (slice file, "Reads"). It writes
//! every byte the design fixes:
//!
//! - header, hints, groups (heads after the page's common prefix per D01
//!   §6.1, tags from the key hash, key ends, kinds with the head-count and
//!   `SAME_KEY` bits), the seq column, the value-end column (relative to
//!   the value heap), the key heap (`cp_len` prefix bytes, then each key's
//!   whole suffix `key[cp_len..]`, head bytes included, as the red tests
//!   fix `kheap_len`), the value heap, zeros elsewhere;
//! - the trailer, with the checksum seeded by `object_seed` (§1.2). The
//!   spike has no store uuid, shard or nonce, so those inputs are zero.
//!
//! Builder rules: a page closes when the next entry does not fit in 4,072
//! bytes, when `n` would pass 256, or (tie rule) when the next entry would
//! shorten `cp_len` by more than 4 bytes and the page already holds 16
//! entries. `cp_len` is the common prefix of every key in the page; for
//! sorted entries that is the common prefix of the first and last key, as
//! §1.3 says, and for the canary's misordered entries it keeps every key
//! decodable.
//!
//! Scalar on purpose: P2 measures the seal's sort. The page-build kernels
//! (K10 to K13) belong to P1 and M2.

use std::cmp::Ordering;

use gluon_storage::key::{HEAD_PAD, Kind, head, tag};

use super::PAGE_SIZE;
use super::buffer::Rec;

/// End of the payload: the trailer starts here.
pub(super) const PAYLOAD_END: usize = 0xFE8;
const GROUPS_START: usize = 0x80;
const GROUP_BYTES: usize = 128;
const MAX_ENTRIES: usize = 256;

const FLAG_UNIQUE: u16 = 1 << 0;
const FLAG_ALL_PLAIN: u16 = 1 << 1;
const FLAG_CONT_PREV: u16 = 1 << 2;
const FLAG_CONT_NEXT: u16 = 1 << 3;
const FLAG_TOMBSTONE: u16 = 1 << 4;

const PAGE_TYPE_DATA: u8 = 1;
const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");

fn align8(x: usize) -> usize {
    x.next_multiple_of(8)
}

/// Smallest allowed width that holds `diff`.
fn seq_width(diff: u64) -> usize {
    match diff {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

/// Section offsets of a page, derived from its counts (§1.3 builder rules).
#[derive(Debug, Clone, Copy)]
struct Layout {
    seq_off: usize,
    vend_off: usize,
    kheap_off: usize,
    kheap_len: usize,
    vheap_off: usize,
    end: usize,
}

impl Layout {
    fn new(n: usize, seq_w: usize, kheap_len: usize, vheap_len: usize) -> Layout {
        let groups_end = GROUPS_START + GROUP_BYTES * n.div_ceil(16);
        let (seq_off, seq_end) = if seq_w == 0 {
            (0, groups_end)
        } else {
            let o = align8(groups_end);
            (o, o + seq_w * n)
        };
        let vend_off = align8(seq_end);
        let kheap_off = align8(vend_off + 2 * n);
        let vheap_off = align8(kheap_off + kheap_len);
        Layout {
            seq_off,
            vend_off,
            kheap_off,
            kheap_len,
            vheap_off,
            end: vheap_off + vheap_len,
        }
    }
}

/// The object seed of §1.2 with a zero store uuid, shard 0 and nonce 0.
fn object_seed(object_id: u64) -> u64 {
    let mut b = [0u8; 36];
    b[20..28].copy_from_slice(&object_id.to_le_bytes());
    xxhash_rust::xxh3::xxh3_64_with_seed(&b, SEED_FILE)
}

/// What [`build`] returns.
#[derive(Debug)]
pub(super) struct Built {
    pub(super) bytes: Vec<u8>,
    pub(super) pages: usize,
    pub(super) entries: usize,
    /// The last key of each page, concatenated; `fence_ends[p]` ends page
    /// `p`'s key.
    pub(super) fence_keys: Vec<u8>,
    pub(super) fence_ends: Vec<u32>,
}

/// Builds the pages of `n` entries, `entry(i)` in run order.
pub(super) fn build<'a>(object_id: u64, n: usize, entry: impl Fn(usize) -> Rec<'a>) -> Built {
    let seed = object_seed(object_id);
    let mut out = Built {
        bytes: Vec::with_capacity(PAGE_SIZE * (n / 16 + 1)),
        pages: 0,
        entries: n,
        fence_keys: Vec::new(),
        fence_ends: Vec::new(),
    };
    let mismatch = gluon_simd::kernels();
    let mut i = 0;
    while i < n {
        // Choose the page's entries [i, j).
        let first = entry(i);
        let mut cp = first.key.len();
        let (mut sumk, mut sumv) = (first.key.len(), first.value.len());
        let (mut smin, mut smax) = (first.seq, first.seq);
        let mut j = i + 1;
        while j < n && j - i < MAX_ENTRIES {
            let e = entry(j);
            let ncp = mismatch.mismatch(&first.key[..cp], e.key);
            let m = j - i;
            if m >= 16 && cp - ncp > 4 {
                break;
            }
            let (nmin, nmax) = (smin.min(e.seq), smax.max(e.seq));
            let (nk, nv) = (sumk + e.key.len(), sumv + e.value.len());
            let kheap = nk - m * ncp;
            if Layout::new(m + 1, seq_width(nmax - nmin), kheap, nv).end > PAYLOAD_END {
                break;
            }
            (cp, smin, smax, sumk, sumv) = (ncp, nmin, nmax, nk, nv);
            j += 1;
        }
        let m = j - i;
        let lay = Layout::new(m, seq_width(smax - smin), sumk - (m - 1) * cp, sumv);
        let prev_key = if i > 0 { Some(entry(i - 1).key) } else { None };
        let next_key = if j < n { Some(entry(j).key) } else { None };
        let base = out.bytes.len();
        out.bytes.resize(base + PAGE_SIZE, 0);
        let page: &mut [u8; PAGE_SIZE] = (&mut out.bytes[base..base + PAGE_SIZE])
            .try_into()
            .expect("one page");
        let last = write_page(
            page,
            PageInput {
                lay,
                cp,
                seq_base: smin,
                seq_max: smax,
                prev_key,
                next_key,
                object_id,
                page_no: out.pages as u32,
                seed,
            },
            (i..j).map(&entry),
        );
        out.fence_keys.extend_from_slice(last);
        out.fence_ends.push(out.fence_keys.len() as u32);
        out.pages += 1;
        i = j;
    }
    out
}

struct PageInput<'k> {
    lay: Layout,
    cp: usize,
    seq_base: u64,
    seq_max: u64,
    prev_key: Option<&'k [u8]>,
    next_key: Option<&'k [u8]>,
    object_id: u64,
    page_no: u32,
    seed: u64,
}

fn put16(p: &mut [u8], at: usize, v: usize) {
    p[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
}

/// Writes one page (zeroed on entry) and returns its last key.
fn write_page<'a>(
    p: &mut [u8; PAGE_SIZE],
    inp: PageInput<'_>,
    entries: impl Iterator<Item = Rec<'a>>,
) -> &'a [u8] {
    let lay = inp.lay;
    let cp = inp.cp;
    let seq_w = seq_width(inp.seq_max - inp.seq_base);
    let mut flags = FLAG_UNIQUE | FLAG_ALL_PLAIN;
    let mut prev: Option<&[u8]> = inp.prev_key;
    let mut kpos = cp;
    let mut vpos = 0usize;
    let mut n = 0usize;
    let mut last: &[u8] = &[];
    for (i, e) in entries.enumerate() {
        if i == 0 {
            p[lay.kheap_off..lay.kheap_off + cp].copy_from_slice(&e.key[..cp]);
        }
        let g = GROUPS_START + GROUP_BYTES * (i / 16);
        let lane = i % 16;
        let rest = &e.key[cp..];
        let valid = rest.len().min(4);
        p[g + 4 * lane..g + 4 * lane + 4].copy_from_slice(&head(rest).to_le_bytes());
        p[g + 0x40 + lane] = tag(e.hash);
        let ko = lay.kheap_off + kpos;
        p[ko..ko + rest.len()].copy_from_slice(rest);
        kpos += rest.len();
        put16(p, g + 0x50 + 2 * lane, kpos);
        let same = prev == Some(e.key);
        if same {
            if i == 0 {
                flags |= FLAG_CONT_PREV;
            } else {
                flags &= !FLAG_UNIQUE;
            }
        }
        let code = match e.kind {
            Kind::Value => 0u8,
            Kind::Tombstone => {
                flags |= FLAG_TOMBSTONE;
                1
            }
        };
        if e.kind != Kind::Value || valid < 4 {
            flags &= !FLAG_ALL_PLAIN;
        }
        p[g + 0x70 + lane] = code | ((4 - valid as u8) << 3) | (u8::from(same) << 7);
        if seq_w > 0 {
            let so = lay.seq_off + seq_w * i;
            p[so..so + seq_w].copy_from_slice(&(e.seq - inp.seq_base).to_le_bytes()[..seq_w]);
        }
        let vo = lay.vheap_off + vpos;
        p[vo..vo + e.value.len()].copy_from_slice(e.value);
        vpos += e.value.len();
        put16(p, lay.vend_off + 2 * i, vpos);
        prev = Some(e.key);
        last = e.key;
        n = i + 1;
    }
    if inp.next_key == Some(last) {
        flags |= FLAG_CONT_NEXT;
    }
    // Unused lanes of the last group.
    let groups = n.div_ceil(16);
    let g = GROUPS_START + GROUP_BYTES * (groups - 1);
    for lane in n - 16 * (groups - 1)..16 {
        p[g + 4 * lane..g + 4 * lane + 4].copy_from_slice(&HEAD_PAD.to_le_bytes());
        put16(p, g + 0x50 + 2 * lane, lay.kheap_len);
    }
    // Hints: the last head of each group.
    for j in 0..16 {
        let h = if j < groups {
            let i = (16 * j + 15).min(n - 1);
            let at = GROUPS_START + GROUP_BYTES * j + 4 * (i % 16);
            [p[at], p[at + 1], p[at + 2], p[at + 3]]
        } else {
            HEAD_PAD.to_le_bytes()
        };
        p[0x40 + 4 * j..0x44 + 4 * j].copy_from_slice(&h);
    }
    // Header.
    p[0x00] = 0x02;
    p[0x01] = 0;
    p[0x02..0x04].copy_from_slice(&flags.to_le_bytes());
    put16(p, 0x04, n);
    put16(p, 0x06, cp);
    p[0x08] = seq_w as u8;
    p[0x09] = 0;
    put16(p, 0x0A, lay.seq_off);
    put16(p, 0x0C, lay.vend_off);
    put16(p, 0x0E, lay.kheap_off);
    put16(p, 0x10, lay.kheap_len);
    put16(p, 0x12, lay.vheap_off);
    put16(p, 0x14, vpos);
    p[0x18..0x20].copy_from_slice(&inp.seq_base.to_le_bytes());
    p[0x20..0x28].copy_from_slice(&inp.seq_max.to_le_bytes());
    // Trailer.
    p[0xFE8..0xFF0].copy_from_slice(&inp.object_id.to_le_bytes());
    p[0xFF0..0xFF4].copy_from_slice(&inp.page_no.to_le_bytes());
    p[0xFF4] = PAGE_TYPE_DATA;
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[..0xFF8], inp.seed);
    p[0xFF8..].copy_from_slice(&sum.to_le_bytes());
    last
}

// ---------------------------------------------------------------------------
// Reading our own pages. They come from `build`, never from outside, so the
// fields are trusted; slicing is still bounds-checked.

fn get16(p: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([p[at], p[at + 1]]))
}

/// A view of one page built by [`build`].
#[derive(Debug, Clone, Copy)]
pub(super) struct PageView<'a> {
    p: &'a [u8],
}

impl<'a> PageView<'a> {
    pub(super) fn new(p: &'a [u8]) -> PageView<'a> {
        PageView { p }
    }

    pub(super) fn len(&self) -> usize {
        get16(self.p, 0x04)
    }

    fn cp(&self) -> usize {
        get16(self.p, 0x06)
    }

    fn kheap(&self) -> &'a [u8] {
        let off = get16(self.p, 0x0E);
        &self.p[off..off + get16(self.p, 0x10)]
    }

    fn kend(&self, i: usize) -> usize {
        get16(
            self.p,
            GROUPS_START + GROUP_BYTES * (i / 16) + 0x50 + 2 * (i % 16),
        )
    }

    /// Entry `i`'s key as (prefix, suffix).
    pub(super) fn key_parts(&self, i: usize) -> (&'a [u8], &'a [u8]) {
        let kh = self.kheap();
        let cp = self.cp();
        let start = if i == 0 { cp } else { self.kend(i - 1) };
        (&kh[..cp], &kh[start..self.kend(i)])
    }

    pub(super) fn key(&self, i: usize) -> Vec<u8> {
        let (a, b) = self.key_parts(i);
        [a, b].concat()
    }

    /// Entry `i`'s key compared with `probe`.
    pub(super) fn cmp_key(&self, i: usize, probe: &[u8]) -> Ordering {
        let (pre, suf) = self.key_parts(i);
        if probe.len() >= pre.len() {
            pre.cmp(&probe[..pre.len()])
                .then_with(|| suf.cmp(&probe[pre.len()..]))
        } else {
            match pre[..probe.len()].cmp(probe) {
                Ordering::Equal => Ordering::Greater,
                o => o,
            }
        }
    }

    pub(super) fn kind(&self, i: usize) -> Kind {
        if self.p[GROUPS_START + GROUP_BYTES * (i / 16) + 0x70 + i % 16] & 0x07 == 0 {
            Kind::Value
        } else {
            Kind::Tombstone
        }
    }

    pub(super) fn seq(&self, i: usize) -> u64 {
        let base = u64::from_le_bytes(self.p[0x18..0x20].try_into().expect("8 bytes"));
        let w = usize::from(self.p[0x08]);
        if w == 0 {
            return base;
        }
        let o = get16(self.p, 0x0A) + w * i;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&self.p[o..o + w]);
        base + u64::from_le_bytes(d)
    }

    pub(super) fn value(&self, i: usize) -> &'a [u8] {
        let vend = get16(self.p, 0x0C);
        let start = if i == 0 {
            0
        } else {
            get16(self.p, vend + 2 * (i - 1))
        };
        let end = get16(self.p, vend + 2 * i);
        let vh = get16(self.p, 0x12);
        &self.p[vh + start..vh + end]
    }
}

// ---------------------------------------------------------------------------
// Validation of pages read back from a file.

/// Checks that `p` is a data page of object `object_id` at `page_no`, with
/// a valid checksum and every field [`PageView`] reads in bounds and
/// consistent, so that reading it cannot panic. Returns the page's last
/// key. Any failure is a description, never a panic.
pub(super) fn validate(p: &[u8], object_id: u64, page_no: u32) -> Result<Vec<u8>, String> {
    if p.len() != PAGE_SIZE {
        return Err(format!("page of {} bytes", p.len()));
    }
    let le64 = |at: usize| {
        let mut a = [0u8; 8];
        a.copy_from_slice(&p[at..at + 8]);
        u64::from_le_bytes(a)
    };
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&p[..0xFF8], object_seed(object_id));
    if le64(0xFF8) != sum {
        return Err("checksum mismatch".into());
    }
    if le64(0xFE8) != object_id
        || u32::from_le_bytes([p[0xFF0], p[0xFF1], p[0xFF2], p[0xFF3]]) != page_no
        || p[0xFF4] != PAGE_TYPE_DATA
        || p[0xFF5] != 0
        || get16(p, 0xFF6) != 0
    {
        return Err("trailer names another page".into());
    }
    if p[0x00] != 0x02 || p[0x01] != 0 || p[0x09] != 0 {
        return Err("not a GB2 data page".into());
    }
    let n = get16(p, 0x04);
    if !(1..=MAX_ENTRIES).contains(&n) {
        return Err(format!("n = {n}"));
    }
    let seq_w = usize::from(p[0x08]);
    if ![0, 1, 2, 4, 8].contains(&seq_w) {
        return Err(format!("seq_w = {seq_w}"));
    }
    let (cp, kheap_len, vheap_len) = (get16(p, 0x06), get16(p, 0x10), get16(p, 0x14));
    let lay = Layout::new(n, seq_w, kheap_len, vheap_len);
    let got = [
        get16(p, 0x0A),
        get16(p, 0x0C),
        get16(p, 0x0E),
        get16(p, 0x12),
    ];
    if got != [lay.seq_off, lay.vend_off, lay.kheap_off, lay.vheap_off] || lay.end > PAYLOAD_END {
        return Err("section offsets do not match the counts".into());
    }
    if cp > kheap_len {
        return Err("cp_len past the key heap".into());
    }
    let (seq_base, seq_max) = (le64(0x18), le64(0x20));
    if seq_base > seq_max || seq_width(seq_max - seq_base) != seq_w {
        return Err("seq range and width disagree".into());
    }
    let (mut kprev, mut vprev) = (cp, 0);
    for i in 0..n {
        if seq_w > 0 {
            let o = lay.seq_off + seq_w * i;
            let mut d = [0u8; 8];
            d[..seq_w].copy_from_slice(&p[o..o + seq_w]);
            if u64::from_le_bytes(d) > seq_max - seq_base {
                return Err(format!("entry {i}: seq delta past seq_max"));
            }
        }
        let g = GROUPS_START + GROUP_BYTES * (i / 16);
        let kend = get16(p, g + 0x50 + 2 * (i % 16));
        let vend = get16(p, lay.vend_off + 2 * i);
        if kend < kprev || kend > kheap_len || vend < vprev || vend > vheap_len {
            return Err(format!("entry {i}: key or value end out of order"));
        }
        if p[g + 0x70 + i % 16] & 0x07 > 1 {
            return Err(format!("entry {i}: kind code"));
        }
        (kprev, vprev) = (kend, vend);
    }
    if kprev != kheap_len || vprev != vheap_len {
        return Err("heaps not fully used".into());
    }
    Ok(PageView::new(p).key(n - 1))
}
