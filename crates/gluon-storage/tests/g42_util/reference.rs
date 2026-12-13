//! The frozen reference verifier of slice 042: `page/view.rs`'s
//! `check_collect` as it is on `main` at `434e670`, copied rule for rule,
//! with everything it calls (the section derivation of `page/layout.rs`,
//! `check_large_bounds` of `page/parse.rs`, and K4's scalar reference
//! `validate_groups_ref` of `gluon-simd/src/page.rs`) copied with it.
//!
//! It shares no code with the engine but the format's hash functions: the
//! checksum is `xxhash-rust` (K1's normative oracle), the tag is
//! `gluon_storage::key::{key_hash, tag}`. So the implementer of slice 042
//! may rewrite the verifier and its kernels freely; this copy stays the
//! verdict, the layout and the collected keys every change must keep.
//!
//! Do not edit the rules below to follow a change of the engine: a
//! difference between this copy and the engine is the finding.

#![allow(dead_code)]

use std::cmp::Ordering;

use gluon_storage::key::{MAX_KEY_LEN, MAX_SEQ, Seq, key_hash, tag};
use gluon_storage::page::{PageBuf, TableContext};

// ───────────────────────────── page positions (layout.rs) ─────────────────────────────

const PAGE_SIZE: usize = 4096;
const PAYLOAD_END: usize = 0xFE8;
const INLINE_LIMIT: usize = 2048;
const RUN_VALUE_MAX: usize = 65_536;
const LARGE_VALUE_MAX: usize = 67_108_864;
const MAX_RUN_PAGES: usize = 64;
const MAX_RUN_BYTES: usize = MAX_RUN_PAGES * PAGE_SIZE;
const MAX_ENTRIES: usize = 256;
const SEGMENT_SIZE: u64 = 65_536;
const DIR_ENTRIES: u64 = 509;
const PAGE_TYPE_DATA: u8 = 1;
const PAGE_TYPE_INDEX: u8 = 2;

const LAYOUT_GB2: u8 = 0x02;
const KIND_KEY_PAGE: u8 = 0;
const KIND_INDEX_PAGE: u8 = 1;

pub const FLAG_UNIQUE_KEYS: u16 = 1 << 0;
pub const FLAG_ALL_PLAIN: u16 = 1 << 1;
pub const FLAG_CONT_PREV: u16 = 1 << 2;
pub const FLAG_CONT_NEXT: u16 = 1 << 3;
pub const FLAG_HAS_TOMBSTONE: u16 = 1 << 4;
pub const FLAG_HAS_LARGE: u16 = 1 << 5;
pub const FLAG_HAS_RUN: u16 = 1 << 6;
const FLAGS_KNOWN: u16 = 0x7F;

const KINDS_CODE: u8 = 0x07;
const SAME_KEY: u8 = 0x80;

const H_LAYOUT: usize = 0x00;
const H_KIND: usize = 0x01;
const H_FLAGS: usize = 0x02;
const H_N: usize = 0x04;
const H_CP_LEN: usize = 0x06;
const H_SEQ_W: usize = 0x08;
const H_ILEVEL: usize = 0x09;
const H_SEQ_OFF: usize = 0x0A;
const H_VEND_OFF: usize = 0x0C;
const H_KHEAP_OFF: usize = 0x0E;
const H_KHEAP_LEN: usize = 0x10;
const H_VHEAP_OFF: usize = 0x12;
const H_VHEAP_LEN: usize = 0x14;
const H_RUN_PAGES: usize = 0x16;
const H_SEQ_BASE: usize = 0x18;
const H_SEQ_MAX: usize = 0x20;
const H_AUX: usize = 0x28;
const H_REND_OFF: usize = 0x2C;
const H_RHASH_OFF: usize = 0x2E;
const H_PREFIX16: usize = 0x30;

const HINTS_OFF: usize = 0x40;
const GROUPS_OFF: usize = 0x80;
const GROUP_SIZE: usize = 128;
const G_TAGS: usize = 0x40;
const G_KEND: usize = 0x50;
const G_KINDS: usize = 0x70;

const T_OBJECT_ID: usize = 0xFE8;
const T_PAGE_NO: usize = 0xFF0;
const T_PAGE_TYPE: usize = 0xFF4;
const T_CODEC: usize = 0xFF5;
const T_RESERVED: usize = 0xFF6;
const T_CHECKSUM: usize = 0xFF8;

const LARGE_REF_LEN: usize = 16;
const HEAD_PAD_BYTES: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

fn head_key_bytes(stored: [u8; 4]) -> [u8; 4] {
    (u32::from_le_bytes(stored) ^ 0x8000_0000).to_be_bytes()
}

fn rd16(b: &PageBuf, at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn rd32(b: &PageBuf, at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

fn rd64(b: &PageBuf, at: usize) -> u64 {
    let mut d = [0u8; 8];
    d.copy_from_slice(&b[at..at + 8]);
    u64::from_le_bytes(d)
}

#[derive(Debug, Clone, Copy)]
struct Sections {
    seq_off: usize,
    seq_end: usize,
    vend_off: usize,
    vend_end: usize,
    rend_off: usize,
    rend_end: usize,
    kheap_off: usize,
    kheap_end: usize,
    vheap_off: usize,
    vheap_end: usize,
    rhash_off: usize,
    end: usize,
}

impl Sections {
    fn derive(
        n: usize,
        seq_w: usize,
        has_run: bool,
        kheap_len: usize,
        vheap_len: usize,
        run_pages: usize,
    ) -> Sections {
        let groups_end = GROUPS_OFF + GROUP_SIZE * n.div_ceil(16);
        let (seq_off, seq_end) = if seq_w == 0 {
            (0, groups_end)
        } else {
            (groups_end, groups_end + n * seq_w)
        };
        let vend_off = align8(seq_end);
        let vend_end = vend_off + 2 * n;
        let (rend_off, rend_end) = if has_run {
            let r = align8(vend_end);
            (r, r + 4 * n)
        } else {
            (0, vend_end)
        };
        let kheap_off = align8(rend_end);
        let kheap_end = kheap_off + kheap_len;
        let vheap_off = align8(kheap_end);
        let vheap_end = vheap_off + vheap_len;
        let (rhash_off, end) = if has_run {
            let r = align8(vheap_end);
            (r, r + 8 * run_pages)
        } else {
            (0, vheap_end)
        };
        Sections {
            seq_off,
            seq_end,
            vend_off,
            vend_end,
            rend_off,
            rend_end,
            kheap_off,
            kheap_end,
            vheap_off,
            vheap_end,
            rhash_off,
            end,
        }
    }

    fn fits(&self) -> bool {
        self.end <= PAYLOAD_END
    }

    fn gaps(&self) -> [(usize, usize); 6] {
        let rhash_start = if self.rhash_off == 0 {
            self.vheap_end
        } else {
            self.rhash_off
        };
        let rend_start = if self.rend_off == 0 {
            self.vend_end
        } else {
            self.rend_off
        };
        [
            (self.seq_end, self.vend_off),
            (self.vend_end, rend_start),
            (self.rend_end, self.kheap_off),
            (self.kheap_end, self.vheap_off),
            (self.vheap_end, rhash_start),
            (self.end, PAYLOAD_END),
        ]
    }
}

// ───────────────────────────── K4, scalar (gluon-simd page.rs) ─────────────────────────────

fn head_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + 4 * (i % 16)
}

fn tag_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_TAGS + i % 16
}

fn kend_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_KEND + 2 * (i % 16)
}

fn kinds_at(i: usize) -> usize {
    GROUPS_OFF + GROUP_SIZE * (i / 16) + G_KINDS + i % 16
}

fn hints_want(page: &PageBuf, n: usize) -> [u8; 64] {
    let mut want = [0u8; 64];
    let g = n.div_ceil(16);
    for j in 0..16 {
        let h: [u8; 4] = if j < g {
            let at = head_at((16 * j + 15).min(n - 1));
            [page[at], page[at + 1], page[at + 2], page[at + 3]]
        } else {
            HEAD_PAD_BYTES
        };
        want[4 * j..4 * j + 4].copy_from_slice(&h);
    }
    want
}

/// `GroupCheck`'s fields, as the verifier fills them (each already bounded
/// to its field's width by the header rules before K4 runs).
struct GroupCheck {
    n: u16,
    cp_len: u16,
    kheap_len: u16,
    seq_off: u16,
    seq_w: u8,
    seq_span: u64,
}

fn validate_groups(page: &PageBuf, p: &GroupCheck) -> bool {
    let n = usize::from(p.n);
    let w = usize::from(p.seq_w);
    if n == 0 || n > MAX_ENTRIES || !matches!(w, 0 | 1 | 2 | 4 | 8) {
        return false;
    }
    if w > 0 && usize::from(p.seq_off) + n * w > PAYLOAD_END {
        return false;
    }
    let kheap = usize::from(p.kheap_len);
    let delta = |i: usize| -> u64 {
        if w == 0 {
            return 0;
        }
        let at = usize::from(p.seq_off) + i * w;
        let mut d = [0u8; 8];
        d[..w].copy_from_slice(&page[at..at + w]);
        u64::from_le_bytes(d)
    };
    let mut kprev = usize::from(p.cp_len);
    let (mut dmin, mut dmax) = (u64::MAX, 0u64);
    for i in 0..n {
        let k = page[kinds_at(i)];
        let hc = usize::from((k >> 3) & 7);
        if !matches!(k & 7, 0 | 1 | 3 | 4) || k & 0x40 != 0 || hc > 4 {
            return false;
        }
        let valid = 4 - hc;
        let h = [
            page[head_at(i)],
            page[head_at(i) + 1],
            page[head_at(i) + 2],
            page[head_at(i) + 3],
        ];
        let key_bytes = (u32::from_le_bytes(h) ^ 0x8000_0000).to_be_bytes();
        if key_bytes[valid..].iter().any(|&b| b != 0) {
            return false;
        }
        let ke = usize::from(rd16(page, kend_at(i)));
        if ke < kprev || ke > kheap || (valid < 4 && ke != kprev) {
            return false;
        }
        kprev = ke;
        let d = delta(i);
        if d > p.seq_span || (i >= 1 && k & 0x80 != 0 && d >= delta(i - 1)) {
            return false;
        }
        dmin = dmin.min(d);
        dmax = dmax.max(d);
    }
    if kprev != kheap || dmin != 0 || dmax != p.seq_span {
        return false;
    }
    let g = n.div_ceil(16);
    for lane in n..16 * g {
        if page[head_at(lane)..head_at(lane) + 4] != HEAD_PAD_BYTES
            || page[tag_at(lane)] != 0
            || usize::from(rd16(page, kend_at(lane))) != kheap
            || page[kinds_at(lane)] != 0
        {
            return false;
        }
    }
    page[HINTS_OFF..HINTS_OFF + 64] == hints_want(page, n)
}

// ───────────────────────────── large bounds (parse.rs) ─────────────────────────────

fn check_large_bounds(r: &[u8], large_pages: u64) -> Result<(), &'static str> {
    let first_page = u32::from_le_bytes([r[0], r[1], r[2], r[3]]);
    let len = u32::from_le_bytes([r[4], r[5], r[6], r[7]]);
    let l = len as usize;
    if l <= RUN_VALUE_MAX || l > LARGE_VALUE_MAX {
        return Err("large len outside 65,537..=67,108,864");
    }
    let segments = u64::from(len).div_ceil(SEGMENT_SIZE);
    let pages = segments.div_ceil(DIR_ENTRIES) + u64::from(len).div_ceil(PAGE_SIZE as u64);
    if u64::from(first_page) + pages > large_pages {
        return Err("large extent passes the large region");
    }
    Ok(())
}

// ───────────────────────────── the verifier ─────────────────────────────

/// What a page is checked as (view.rs `Role`).
#[derive(Debug, Clone, Copy)]
pub enum RefRole {
    Key(TableContext),
    Index {
        object_id: u64,
        seed: u64,
        level: u8,
    },
}

/// view.rs `Layout` of an accepted page, field for field.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefLayout {
    pub page_no: u32,
    pub flags: u16,
    pub n: usize,
    pub cp: usize,
    pub seq_w: usize,
    pub seq_off: usize,
    pub vend_off: usize,
    pub rend_off: usize,
    pub rhash_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub run_pages: u32,
    pub run_len: u32,
    pub seq_base: Seq,
    pub all_run: bool,
}

/// An accepted page: its layout and the full user key of every entry, in
/// order (what `KeyCollect` receives).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RefOut {
    pub layout: RefLayout,
    pub keys: Vec<Vec<u8>>,
}

/// The verdict of `check_collect` at `434e670` on `page` at `page_no`:
/// the layout and collected keys, or the rule broken.
pub fn ref_check(page: &PageBuf, page_no: u32, role: &RefRole) -> Result<RefOut, String> {
    let b = page;
    let at = |msg: &str| format!("page {page_no}: {msg}");
    let (seed, object_id, page_type, kind_byte) = match role {
        RefRole::Key(ctx) => (ctx.seed, ctx.object_id, PAGE_TYPE_DATA, KIND_KEY_PAGE),
        RefRole::Index {
            object_id, seed, ..
        } => (*seed, *object_id, PAGE_TYPE_INDEX, KIND_INDEX_PAGE),
    };

    // Trailer.
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&b[..T_CHECKSUM], seed);
    if sum != rd64(b, T_CHECKSUM) {
        return Err(at("checksum mismatch"));
    }
    if rd64(b, T_OBJECT_ID) != object_id {
        return Err(at("wrong object_id"));
    }
    if rd32(b, T_PAGE_NO) != page_no {
        return Err(at("wrong page_no"));
    }
    if b[T_PAGE_TYPE] != page_type {
        return Err(at("wrong page_type"));
    }
    if b[T_CODEC] != 0 || rd16(b, T_RESERVED) != 0 {
        return Err(at("codec or reserved non-zero"));
    }

    // Header.
    if b[H_LAYOUT] != LAYOUT_GB2 || b[H_KIND] != kind_byte {
        return Err(at("layout or kind byte"));
    }
    let flags = rd16(b, H_FLAGS);
    if flags & !FLAGS_KNOWN != 0 {
        return Err(at("unknown flag bits"));
    }
    let n = usize::from(rd16(b, H_N));
    if n == 0 || n > MAX_ENTRIES {
        return Err(at("n outside 1..=256"));
    }
    let cp = usize::from(rd16(b, H_CP_LEN));
    let seq_w = usize::from(b[H_SEQ_W]);
    if !matches!(seq_w, 0 | 1 | 2 | 4 | 8) {
        return Err(at("seq_w"));
    }
    match role {
        RefRole::Key(_) => {
            if b[H_ILEVEL] != 0 || rd32(b, H_AUX) != 0 {
                return Err(at("ilevel or aux non-zero on a key page"));
            }
        }
        RefRole::Index { level, .. } => {
            if b[H_ILEVEL] != *level {
                return Err(at("ilevel is not the expected level"));
            }
        }
    }
    let kheap_len = usize::from(rd16(b, H_KHEAP_LEN));
    let vheap_len = usize::from(rd16(b, H_VHEAP_LEN));
    let run_pages = usize::from(rd16(b, H_RUN_PAGES));
    if run_pages > MAX_RUN_PAGES {
        return Err(at("run_pages above 64"));
    }
    if let RefRole::Key(ctx) = role
        && u64::from(page_no) + run_pages as u64 >= u64::from(ctx.group_pages)
    {
        return Err(at("the group passes group_pages"));
    }
    let has_run = flags & FLAG_HAS_RUN != 0;
    let rend_off_h = usize::from(rd16(b, H_REND_OFF));
    let rhash_off_h = usize::from(rd16(b, H_RHASH_OFF));
    if has_run != (run_pages >= 1) || has_run != (rend_off_h != 0) || has_run != (rhash_off_h != 0)
    {
        return Err(at("HAS_RUN disagreement"));
    }
    let seq_base = rd64(b, H_SEQ_BASE);
    let seq_max = rd64(b, H_SEQ_MAX);
    if seq_base > seq_max || seq_max > MAX_SEQ {
        return Err(at("seq_base > seq_max or seq_max > MAX_SEQ"));
    }
    let span = seq_max - seq_base;
    if seq_w != seq_width(span) {
        return Err(at("seq_w not minimal"));
    }

    // Sections.
    let s = Sections::derive(n, seq_w, has_run, kheap_len, vheap_len, run_pages);
    if !s.fits() {
        return Err(at("sections pass 0xFE8"));
    }
    for (field, want) in [
        (H_SEQ_OFF, s.seq_off),
        (H_VEND_OFF, s.vend_off),
        (H_KHEAP_OFF, s.kheap_off),
        (H_VHEAP_OFF, s.vheap_off),
        (H_REND_OFF, s.rend_off),
        (H_RHASH_OFF, s.rhash_off),
    ] {
        if usize::from(rd16(b, field)) != want {
            return Err(at("a section offset is not the derived one"));
        }
    }
    for (from, to) in s.gaps() {
        if from < to && b[from..to].iter().any(|&x| x != 0) {
            return Err(at("non-zero byte between sections"));
        }
    }
    if cp > kheap_len || cp > MAX_KEY_LEN {
        return Err(at("cp_len above kheap_len or 1,024"));
    }
    let kheap = &b[s.kheap_off..s.kheap_end];
    let vheap = &b[s.vheap_off..s.vheap_end];
    let prefix = &kheap[..cp];
    let p16 = cp.min(16);
    if b[H_PREFIX16..H_PREFIX16 + p16] != prefix[..p16]
        || b[H_PREFIX16 + p16..H_PREFIX16 + 16].iter().any(|&x| x != 0)
    {
        return Err(at("prefix16"));
    }

    // K4.
    let gc = GroupCheck {
        n: n as u16,
        cp_len: cp as u16,
        kheap_len: kheap_len as u16,
        seq_off: s.seq_off as u16,
        seq_w: seq_w as u8,
        seq_span: span,
    };
    if !validate_groups(b, &gc) {
        return Err(at("K4 column rule"));
    }

    // Entries.
    let mut keys: Vec<Vec<u8>> = Vec::with_capacity(n);
    let mut kprev = cp;
    let mut vprev = 0usize;
    let mut rprev = 0u64;
    let mut prev: Option<(i32, usize, &[u8])> = None;
    let mut first_byte: Option<Option<u8>> = None;
    let mut last_byte: Option<u8> = None;
    let (mut unique, mut plain, mut all_run) = (true, true, true);
    let (mut any_tomb, mut any_large, mut any_run) = (false, false, false);
    for i in 0..n {
        let go = GROUPS_OFF + GROUP_SIZE * (i / 16);
        let li = i % 16;
        let ectx = |msg: &str| at(&format!("entry {i}: {msg}"));
        let kb = b[go + G_KINDS + li];
        // 0 Inline, 1 Tombstone, 3 Large, 4 Run.
        let kind = kb & KINDS_CODE;
        if !matches!(kind, 0 | 1 | 3 | 4) {
            return Err(ectx("kind code"));
        }
        let Some(valid) = 4usize.checked_sub(usize::from((kb >> 3) & 0x07)) else {
            return Err(ectx("head-count field above 4"));
        };
        let same_key = kb & SAME_KEY != 0;
        let stored = [
            b[go + 4 * li],
            b[go + 4 * li + 1],
            b[go + 4 * li + 2],
            b[go + 4 * li + 3],
        ];
        let hb = head_key_bytes(stored);
        let kend = usize::from(rd16(b, go + G_KEND + 2 * li));
        let Some(suffix) = kheap.get(kprev..kend) else {
            return Err(ectx("kend decreases or passes the key heap"));
        };
        let key_len = cp + valid + suffix.len();
        if key_len > MAX_KEY_LEN {
            return Err(ectx("key above 1,024 bytes"));
        }
        let mut key = Vec::with_capacity(key_len);
        key.extend_from_slice(prefix);
        key.extend_from_slice(&hb[..valid]);
        key.extend_from_slice(suffix);
        if b[go + G_TAGS + li] != tag(key_hash(&key)) {
            return Err(ectx("tag does not match the key"));
        }
        keys.push(key);
        let rest0 = (valid > 0).then_some(hb[0]);
        if first_byte.is_none() {
            first_byte = Some(rest0);
        }
        last_byte = rest0;

        let h = i32::from_le_bytes(stored);
        match prev {
            None => {
                if same_key != (flags & FLAG_CONT_PREV != 0) {
                    return Err(ectx("SAME_KEY on entry 0 disagrees with CONT_PREV"));
                }
            }
            Some((ph, pv, ps)) => {
                let ok = match h.cmp(&ph).then(valid.cmp(&pv)).then_with(|| suffix.cmp(ps)) {
                    Ordering::Greater => !same_key,
                    Ordering::Equal => same_key,
                    Ordering::Less => false,
                };
                if !ok {
                    return Err(ectx("out of internal order, or SAME_KEY wrong"));
                }
            }
        }
        prev = Some((h, valid, suffix));
        kprev = kend;

        let vend = usize::from(rd16(b, s.vend_off + 2 * i));
        if vend < vprev || vend > vheap_len {
            return Err(ectx("vend decreases or passes the value heap"));
        }
        let vlen = vend - vprev;
        let run_step = if has_run {
            let r = u64::from(rd32(b, s.rend_off + 4 * i));
            let Some(step) = r.checked_sub(rprev) else {
                return Err(ectx("rend decreases"));
            };
            let ok = if kind == 4 {
                (1..=RUN_VALUE_MAX as u64).contains(&step)
            } else {
                step == 0
            };
            if !ok {
                return Err(ectx("rend step does not fit the kind"));
            }
            if r > MAX_RUN_BYTES as u64 {
                return Err(ectx("rend passes 262,144"));
            }
            rprev = r;
            step
        } else {
            0
        };

        let ctx = match role {
            RefRole::Key(ctx) => ctx,
            RefRole::Index { level, .. } => {
                if kind != 0 {
                    return Err(ectx("an index entry whose kind is not 0"));
                }
                if *level == 0 {
                    let Some(&[run, front]) = vheap.get(vprev..vend) else {
                        return Err(ectx("a level 0 index value that is not 2 bytes"));
                    };
                    if usize::from(run) > MAX_RUN_PAGES || !(1..=64).contains(&front) {
                        return Err(ectx("a level 0 run above 64 or front outside 1..=64"));
                    }
                } else if vlen != 0 {
                    return Err(ectx("a non-empty index value above level 0"));
                }
                vprev = vend;
                unique &= i == 0 || !same_key;
                plain &= valid == 4;
                all_run = false;
                continue;
            }
        };
        let limit = if same_key {
            ctx.cutoffs.old_inline_max()
        } else {
            ctx.cutoffs.inline_max()
        };
        match kind {
            0 => {
                if vlen > INLINE_LIMIT || (vlen > 0 && vlen > limit) {
                    return Err(ectx("inline value longer than the cutoff"));
                }
            }
            1 => {
                if vlen != 0 {
                    return Err(ectx("a tombstone with a value-heap slot"));
                }
                any_tomb = true;
            }
            4 => {
                if vlen != 0 {
                    return Err(ectx("a RunValue with a value-heap slot"));
                }
                if run_step as usize <= limit {
                    return Err(ectx("a RunValue short enough to be inline"));
                }
                any_run = true;
            }
            _ => {
                if vlen != LARGE_REF_LEN {
                    return Err(ectx("a large slot that is not 16 bytes"));
                }
                check_large_bounds(&vheap[vprev..vend], u64::from(ctx.large_pages))
                    .map_err(ectx)?;
                any_large = true;
            }
        }
        vprev = vend;
        unique &= i == 0 || !same_key;
        plain &= kind == 0 && valid == 4;
        all_run &= kind == 4;
    }

    // Page-wide rules.
    if kprev != kheap_len {
        return Err(at("key suffixes do not fill the key heap"));
    }
    if vprev != vheap_len {
        return Err(at("value slots do not fill the value heap"));
    }
    if let (Some(Some(f)), Some(l)) = (first_byte, last_byte)
        && f == l
    {
        return Err(at("cp_len is not the common prefix"));
    }
    for (bit, want) in [
        (FLAG_UNIQUE_KEYS, unique),
        (FLAG_ALL_PLAIN, plain),
        (FLAG_HAS_TOMBSTONE, any_tomb),
        (FLAG_HAS_LARGE, any_large),
        (FLAG_HAS_RUN, any_run),
    ] {
        if (flags & bit != 0) != want {
            return Err(at("a flag disagrees with the entries"));
        }
    }
    if rprev.div_ceil(PAGE_SIZE as u64) != run_pages as u64 {
        return Err(at("run_pages is not ceil(rend[n-1] / 4096)"));
    }

    Ok(RefOut {
        layout: RefLayout {
            page_no,
            flags,
            n,
            cp,
            seq_w,
            seq_off: s.seq_off,
            vend_off: s.vend_off,
            rend_off: s.rend_off,
            rhash_off: s.rhash_off,
            kheap_off: s.kheap_off,
            kheap_len,
            vheap_off: s.vheap_off,
            run_pages: run_pages as u32,
            run_len: rprev as u32,
            seq_base,
            all_run,
        },
        keys,
    })
}

// ───────────────────────────── reading an accepted page ─────────────────────────────

/// Entry `i`'s sequence number on a page the reference accepted.
pub fn ref_seq(page: &PageBuf, l: &RefLayout, i: usize) -> Seq {
    if l.seq_w == 0 {
        return l.seq_base;
    }
    let at = l.seq_off + i * l.seq_w;
    let mut d = [0u8; 8];
    d[..l.seq_w].copy_from_slice(&page[at..at + l.seq_w]);
    l.seq_base + u64::from_le_bytes(d)
}

/// Entry `i`'s `SAME_KEY` bit.
pub fn ref_same_key(page: &PageBuf, i: usize) -> bool {
    page[kinds_at(i)] & SAME_KEY != 0
}

/// Entry `i`'s value-heap slot, as page offsets `start..end`.
pub fn ref_slot(page: &PageBuf, l: &RefLayout, i: usize) -> (usize, usize) {
    let vend = |j: usize| usize::from(rd16(page, l.vend_off + 2 * j));
    let start = if i == 0 { 0 } else { vend(i - 1) };
    (l.vheap_off + start, l.vheap_off + vend(i))
}

/// Entry `i`'s run bytes `rend[i-1]..rend[i]` (0..0 without a run).
pub fn ref_run(page: &PageBuf, l: &RefLayout, i: usize) -> (u32, u32) {
    if l.rend_off == 0 {
        return (0, 0);
    }
    let rend = |j: usize| rd32(page, l.rend_off + 4 * j);
    (if i == 0 { 0 } else { rend(i - 1) }, rend(i))
}

/// `rhash[j]` of an accepted page with a run.
pub fn ref_rhash(page: &PageBuf, l: &RefLayout, j: usize) -> u64 {
    rd64(page, l.rhash_off + 8 * j)
}
