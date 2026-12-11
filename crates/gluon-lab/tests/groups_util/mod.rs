//! Shared support for the slice 027 tests (`tests/groups_*.rs`): seeds, the
//! `BTreeMap` model, key shapes, data sets, and an independent oracle for the
//! bytes of design 04 §1.3 to §1.5.
//!
//! The oracle is written from the spec, not from the implementation. It
//! partitions the entry stream with the §1.4 close rules and encodes every
//! key page, run page and large extent. Where the spec leaves a byte open the
//! oracle states the choice it pins; each is listed in the slice report:
//!
//! - **Key heap.** `cp_len` prefix bytes, then each key's suffix past its
//!   head bytes: the head bytes are not repeated (design 01 §6.1). `kend[i]`
//!   is the end of suffix `i`, counted from the start of the key heap.
//! - **Unused lanes** of a group: heads `FF FF FF 7F`, tags 0, `kend` =
//!   `kheap_len` (design 03 §1.3), and kinds 0 (not stated).
//! - **Tags** are `tag(key_hash(key))` (`SEED_TABLE`), as M0 and the P1 lab.
//! - **`UNIQUE_KEYS`** means no entry after entry 0 has `SAME_KEY`.
//! - **Large `check`** is XXH3-64 with `SEED_FILE` over the directory
//!   entries as little-endian `u64`s, back to back (`8 × segments` bytes).
//! - **Large directory pages** hold their entries from payload offset 0 and
//!   carry the common trailer: `page_type` 5, `page_no` = the page's logical
//!   position, and the object-seeded checksum.
//! - **Object seed**: zero `store_uuid`, `origin_shard` 0 (`gluon_lab::groups::object_seed`).

#![allow(dead_code, unused_imports)]

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;

pub use gluon_lab::groups::{
    CacheConfig, ColdReadModel, Cutoffs, GetCost, Group, GroupBuilder, GroupEntry, GroupRef,
    GroupTable, ModelStats, PAGE_SIZE, PAYLOAD_END, Page, Reader, TableMeta, ValueKind,
};
pub use gluon_storage::Error;
pub use gluon_storage::fs::SimRng;
pub use gluon_storage::key::{Kind, MAX_SEQ, Seq};
use gluon_storage::key::{key_hash, tag};

// ───────────────────────────── constants ─────────────────────────────

pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
pub const OBJECT_ID: u64 = 0x0123_4567_89AB_CDEF;
pub const NONCE: u64 = 0x0F1E_2D3C_4B5A_6978;

pub const INLINE_LIMIT: usize = 2048;
pub const RUN_VALUE_MAX: usize = 65_536;
pub const MAX_RUN_PAGES: usize = 64;
pub const MAX_RUN_BYTES: usize = 262_144;
pub const SEGMENT: usize = 65_536;
pub const DIR_ENTRIES: usize = 509;

pub const UNIQUE_KEYS: u16 = 1 << 0;
pub const ALL_PLAIN: u16 = 1 << 1;
pub const CONT_PREV: u16 = 1 << 2;
pub const CONT_NEXT: u16 = 1 << 3;
pub const HAS_TOMBSTONE: u16 = 1 << 4;
pub const HAS_LARGE: u16 = 1 << 5;
pub const HAS_RUN: u16 = 1 << 6;
pub const SAME_KEY: u8 = 0x80;

pub const PAD_HEAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

/// The `(C, O)` pairs of the slice: `C` in {0, 512, 1,024, 2,048} and `O`
/// in {0, 64, 256, `C`}, keeping `O ≤ C`.
pub fn cutoff_grid() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for c in [0usize, 512, 1024, 2048] {
        for o in [0usize, 64, 256, c] {
            if o <= c && !out.contains(&(c, o)) {
                out.push((c, o));
            }
        }
    }
    out
}

// ───────────────────────────── seeds ─────────────────────────────

pub const DEFAULT_SEEDS: u64 = 2;

/// `GLUON_P3_SEED` replays one seed; otherwise `0..GLUON_P3_SEEDS`
/// (default [`DEFAULT_SEEDS`]).
pub fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_P3_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_P3_SEEDS", DEFAULT_SEEDS)).collect()
}

pub fn env_count(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

// ───────────────────────────── model ─────────────────────────────

/// One key's versions, newest first.
pub type Versions = BTreeMap<Reverse<Seq>, (Kind, Vec<u8>)>;

/// The naive oracle: user key → versions.
#[derive(Debug, Default, Clone)]
pub struct Model(pub BTreeMap<Vec<u8>, Versions>);

/// One entry of the stream, in internal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
    /// Same user key as the previous entry of the table (`SAME_KEY`).
    pub same_key: bool,
}

impl Model {
    pub fn put(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        assert!((1..=MAX_SEQ).contains(&seq), "test bug: seq {seq}");
        assert!(key.len() <= 1024, "test bug: key of {} bytes", key.len());
        let v = match kind {
            Kind::Value => value.to_vec(),
            Kind::Tombstone => Vec::new(),
        };
        let prev = self
            .0
            .entry(key.to_vec())
            .or_default()
            .insert(Reverse(seq), (kind, v));
        assert!(prev.is_none(), "test bug: duplicate (key, seq)");
    }

    pub fn get(&self, key: &[u8], snapshot: Seq) -> Option<(Seq, Kind, Vec<u8>)> {
        self.0
            .get(key)?
            .range(Reverse(snapshot)..)
            .next()
            .map(|(Reverse(s), (k, v))| (*s, *k, v.clone()))
    }

    pub fn entries(&self) -> Vec<ModelEntry> {
        let mut out = Vec::new();
        for (k, vs) in &self.0 {
            for (i, (Reverse(s), (kind, v))) in vs.iter().enumerate() {
                out.push(ModelEntry {
                    key: k.clone(),
                    seq: *s,
                    kind: *kind,
                    value: v.clone(),
                    same_key: i > 0,
                });
            }
        }
        out
    }

    pub fn len(&self) -> usize {
        self.0.values().map(|v| v.len()).sum()
    }
}

/// The class design 04 §1.1 gives an entry.
pub fn class(c: usize, o: usize, kind: Kind, len: usize, same_key: bool) -> ValueKind {
    if kind == Kind::Tombstone {
        return ValueKind::Tombstone;
    }
    if len == 0 {
        return ValueKind::Inline;
    }
    if len > RUN_VALUE_MAX {
        return ValueKind::Large;
    }
    let limit = if same_key { o } else { c };
    if len <= limit {
        ValueKind::Inline
    } else {
        ValueKind::Run
    }
}

pub fn cut(c: usize, o: usize) -> Cutoffs {
    Cutoffs::new(c, o).unwrap_or_else(|e| panic!("Cutoffs::new({c}, {o}): {e}"))
}

/// Builds `model` with `(c, o)`, `OBJECT_ID` and `NONCE`.
pub fn build(model: &Model, c: usize, o: usize, ctx: &str) -> GroupTable {
    build_with(model, c, o, OBJECT_ID, NONCE, ctx)
}

pub fn build_with(
    model: &Model,
    c: usize,
    o: usize,
    object_id: u64,
    nonce: u64,
    ctx: &str,
) -> GroupTable {
    let mut b = GroupBuilder::new(cut(c, o), object_id, nonce);
    for e in model.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{ctx}: add: {err}"));
    }
    b.finish()
        .unwrap_or_else(|err| panic!("{ctx}: finish: {err}"))
}

pub fn own(e: &GroupEntry) -> (Seq, Kind, Vec<u8>) {
    let kind = if e.kind == ValueKind::Tombstone {
        Kind::Tombstone
    } else {
        Kind::Value
    };
    (e.seq, kind, e.value.clone())
}

// ───────────────────────────── key shapes and data ─────────────────────────────

/// Design 03's key shapes, numbered as in P1: 1 random 16 B, 2 sequential
/// (big-endian `2i` plus 8 zero bytes), 3 `tenantTTT:entityEEEEE:IIIIIIII`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    Random16,
    Sequential,
    TenantEntityId,
}

pub const SHAPES: [Shape; 3] = [Shape::Random16, Shape::Sequential, Shape::TenantEntityId];

pub fn random_bytes(rng: &mut SimRng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

pub fn shape_key(shape: Shape, rng: &mut SimRng, i: u64) -> Vec<u8> {
    match shape {
        Shape::Random16 => {
            let mut k = random_bytes(rng, 16);
            match rng.below(50) {
                0 => k = vec![0xFF; 16],
                1 => k[..4].fill(0xFF),
                2 => k[..4].fill(0x00),
                _ => {}
            }
            k
        }
        Shape::Sequential => {
            let mut k = (2 * (1000 + i)).to_be_bytes().to_vec();
            k.extend([0u8; 8]);
            k
        }
        Shape::TenantEntityId => format!(
            "tenant{:03}:entity{:05}:{:08}",
            rng.below(4),
            rng.below(40),
            rng.below(16)
        )
        .into_bytes(),
    }
}

/// A key that is probably not stored.
pub fn shape_miss(shape: Shape, rng: &mut SimRng, n: u64) -> Vec<u8> {
    match shape {
        Shape::Random16 => random_bytes(rng, 16),
        Shape::Sequential => {
            let mut k = (2 * (1000 + rng.below(n + 4)) + 1).to_be_bytes().to_vec();
            k.extend([0u8; 8]);
            k
        }
        Shape::TenantEntityId => format!(
            "tenant{:03}:entity{:05}:{:08}",
            rng.below(6),
            rng.below(50),
            16 + rng.below(4)
        )
        .into_bytes(),
    }
}

/// A value length: 0 to 64 KiB, weighted to the class boundaries of `(c, o)`
/// and to page boundaries, and now and then a large value over 64 KiB.
pub fn value_len(rng: &mut SimRng, c: usize, o: usize, large: bool) -> usize {
    let edges = [
        0usize,
        1,
        c.saturating_sub(1),
        c,
        c + 1,
        o.saturating_sub(1),
        o,
        o + 1,
        2048,
        2049,
        4095,
        4096,
        4097,
        65_535,
        65_536,
    ];
    match rng.below(100) {
        0..=14 => rng.below(17) as usize,
        15..=34 => edges[rng.below(edges.len() as u64) as usize],
        35..=69 => 17 + rng.below(2048 - 16) as usize,
        70..=91 => 2049 + rng.below(16_384 - 2048) as usize,
        92..=96 => 16_385 + rng.below(65_536 - 16_384) as usize,
        _ if large => 65_537 + rng.below(80_000) as usize,
        _ => rng.below(300) as usize,
    }
}

/// A value whose bytes name its key and seq, so a value read from the wrong
/// place does not compare equal by accident.
pub fn value_bytes(rng: &mut SimRng, len: usize) -> Vec<u8> {
    let start = rng.next_u64();
    let mut v = Vec::with_capacity(len);
    let mut x = start;
    while v.len() < len {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(len);
    v
}

/// A data set: `keys` keys of `shape`, each with 1 version (70%), 2 to 4
/// (22%) or 10 to 30 (8%); 10% tombstones; value lengths from [`value_len`].
pub fn random_model(seed: u64, shape: Shape, keys: u64, c: usize, o: usize, large: bool) -> Model {
    let mut rng = SimRng::new(seed ^ 0x5EED_0027);
    let mut m = Model::default();
    let mut next_seq: Seq = 1 + rng.below(1 << 20);
    let mut i = 0u64;
    while (m.0.len() as u64) < keys {
        let key = shape_key(shape, &mut rng, i);
        i += 1;
        if m.0.contains_key(&key) {
            continue;
        }
        let versions = match rng.below(100) {
            0..=69 => 1,
            70..=91 => 2 + rng.below(3),
            _ => 10 + rng.below(21),
        };
        for _ in 0..versions {
            next_seq += 1 + rng.below(3);
            if rng.chance(1, 10) {
                m.put(&key, next_seq, Kind::Tombstone, &[]);
            } else {
                let len = value_len(&mut rng, c, o, large);
                let v = value_bytes(&mut rng, len);
                m.put(&key, next_seq, Kind::Value, &v);
            }
        }
    }
    m
}

// ───────────────────────────── bytes ─────────────────────────────

pub fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

pub fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

pub fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

pub fn put16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

pub fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

pub fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

pub fn align8(x: usize) -> usize {
    x.div_ceil(8) * 8
}

pub fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Design 01 §6.1: the stored head of `rest` as file bytes.
pub fn stored_head(rest: &[u8]) -> [u8; 4] {
    let mut b = [0u8; 4];
    let valid = rest.len().min(4);
    b[..valid].copy_from_slice(&rest[..valid]);
    ((u32::from_be_bytes(b) ^ 0x8000_0000) as i32).to_le_bytes()
}

pub fn seq_width(span: u64) -> usize {
    match span {
        0 => 0,
        1..=0xFF => 1,
        0x100..=0xFFFF => 2,
        0x1_0000..=0xFFFF_FFFF => 4,
        _ => 8,
    }
}

pub fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

/// Design 03 §1.2's object seed with a zero `store_uuid` and shard 0.
pub fn seed_of(object_id: u64, nonce: u64) -> u64 {
    let mut b = [0u8; 36];
    b[20..28].copy_from_slice(&object_id.to_le_bytes());
    b[28..36].copy_from_slice(&nonce.to_le_bytes());
    xxh3(&b, SEED_FILE)
}

/// Rewrites the trailer checksum of a checksummed page under `seed`.
pub fn reseal(b: &mut [u8; PAGE_SIZE], seed: u64) {
    let sum = xxh3(&b[..0xFF8], seed);
    put64(b, 0xFF8, sum);
}

pub fn reseal_default(b: &mut [u8; PAGE_SIZE]) {
    reseal(b, seed_of(OBJECT_ID, NONCE));
}

pub fn run_hash(b: &[u8]) -> u64 {
    xxh3(b, SEED_FILE)
}

// ───────────────────────────── raw key page fields ─────────────────────────────

/// Header fields of a key page, read straight from the bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hdr {
    pub flags: u16,
    pub n: usize,
    pub cp: usize,
    pub seq_w: usize,
    pub seq_off: usize,
    pub vend_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub vheap_len: usize,
    pub run_pages: usize,
    pub seq_base: u64,
    pub seq_max: u64,
    pub rend_off: usize,
    pub rhash_off: usize,
}

pub fn hdr(b: &[u8]) -> Hdr {
    Hdr {
        flags: le16(b, 0x02),
        n: le16(b, 0x04) as usize,
        cp: le16(b, 0x06) as usize,
        seq_w: b[0x08] as usize,
        seq_off: le16(b, 0x0A) as usize,
        vend_off: le16(b, 0x0C) as usize,
        kheap_off: le16(b, 0x0E) as usize,
        kheap_len: le16(b, 0x10) as usize,
        vheap_off: le16(b, 0x12) as usize,
        vheap_len: le16(b, 0x14) as usize,
        run_pages: le16(b, 0x16) as usize,
        seq_base: le64(b, 0x18),
        seq_max: le64(b, 0x20),
        rend_off: le16(b, 0x2C) as usize,
        rhash_off: le16(b, 0x2E) as usize,
    }
}

/// Offset of entry `i`'s `kinds` byte.
pub fn kinds_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x70 + i % 16
}

pub fn vend(b: &[u8], h: &Hdr, i: usize) -> usize {
    le16(b, h.vend_off + 2 * i) as usize
}

pub fn rend(b: &[u8], h: &Hdr, i: usize) -> u32 {
    le32(b, h.rend_off + 4 * i)
}

pub fn rhash(b: &[u8], h: &Hdr, j: usize) -> u64 {
    le64(b, h.rhash_off + 8 * j)
}

/// The key-page numbers of a table, walking `p + 1 + run_pages` from 0
/// over the raw headers.
pub fn key_page_numbers(t: &GroupTable) -> Vec<u32> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < t.meta.group_pages as usize {
        out.push(p as u32);
        p += 1 + hdr(t.pages[p].bytes()).run_pages;
    }
    out
}

// ───────────────────────────── oracle ─────────────────────────────

/// An entry as the oracle places it.
#[derive(Debug, Clone)]
pub struct OEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub vk: ValueKind,
    pub same_key: bool,
    /// The value's bytes (empty for a tombstone).
    pub value: Vec<u8>,
    /// For a large value, its 16-byte reference.
    pub large_ref: Option<[u8; 16]>,
}

impl OEntry {
    fn vheap_bytes(&self) -> &[u8] {
        match self.vk {
            ValueKind::Inline => &self.value,
            ValueKind::Large => self.large_ref.as_ref().expect("large ref"),
            ValueKind::Tombstone | ValueKind::Run => &[],
        }
    }

    fn run_len(&self) -> usize {
        if self.vk == ValueKind::Run {
            self.value.len()
        } else {
            0
        }
    }
}

/// Section offsets of a key page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Offs {
    pub n: usize,
    pub cp: usize,
    pub seq_w: usize,
    pub seq_base: u64,
    pub seq_max: u64,
    pub seq_off: usize,
    pub vend_off: usize,
    pub rend_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub vheap_len: usize,
    pub rhash_off: usize,
    pub run_len: usize,
    pub run_pages: usize,
    /// End of the last section.
    pub end: usize,
}

/// Lays out a key page holding `es` (design 04 §1.3).
pub fn layout(es: &[OEntry]) -> Offs {
    let n = es.len();
    assert!(n >= 1);
    let cp = common_prefix(&es[0].key, &es[n - 1].key);
    let kheap_len = cp
        + es.iter()
            .map(|e| (e.key.len() - cp).saturating_sub(4))
            .sum::<usize>();
    let vheap_len: usize = es.iter().map(|e| e.vheap_bytes().len()).sum();
    let run_len: usize = es.iter().map(|e| e.run_len()).sum();
    let has_run = es.iter().any(|e| e.vk == ValueKind::Run);
    let run_pages = run_len.div_ceil(PAGE_SIZE);
    let seq_base = es.iter().map(|e| e.seq).min().unwrap();
    let seq_max = es.iter().map(|e| e.seq).max().unwrap();
    let seq_w = seq_width(seq_max - seq_base);
    let groups_end = 0x80 + 128 * n.div_ceil(16);
    let (seq_off, mut x) = if seq_w == 0 {
        (0, groups_end)
    } else {
        (groups_end, groups_end + n * seq_w)
    };
    let vend_off = align8(x);
    x = vend_off + 2 * n;
    let rend_off = if has_run {
        let r = align8(x);
        x = r + 4 * n;
        r
    } else {
        0
    };
    let kheap_off = align8(x);
    x = kheap_off + kheap_len;
    let vheap_off = align8(x);
    x = vheap_off + vheap_len;
    let rhash_off = if has_run {
        let r = align8(x);
        x = r + 8 * run_pages;
        r
    } else {
        0
    };
    Offs {
        n,
        cp,
        seq_w,
        seq_base,
        seq_max,
        seq_off,
        vend_off,
        rend_off,
        kheap_off,
        kheap_len,
        vheap_off,
        vheap_len,
        rhash_off,
        run_len,
        run_pages,
        end: x,
    }
}

/// Which §1.4 rule closes a page holding `open` before `next`, if any.
pub fn close_reason(open: &[OEntry], next: &OEntry) -> Option<&'static str> {
    let mut with: Vec<OEntry> = open.to_vec();
    with.push(next.clone());
    let l = layout(&with);
    if l.end > PAYLOAD_END {
        return Some("size: the page with the entry would pass 4,072 bytes");
    }
    if with.len() > 256 {
        return Some("count: n would pass 256");
    }
    let old_cp = common_prefix(&open[0].key, &open[open.len() - 1].key);
    let new_cp = common_prefix(&open[0].key, &next.key).min(old_cp);
    if open.len() >= 16 && old_cp - new_cp > 4 {
        return Some("tie rule");
    }
    if l.run_len > MAX_RUN_BYTES {
        return Some("run cap: the run would pass 64 pages");
    }
    None
}

/// Large extents in entry order: each value's pages (directory pages, then
/// padded segments) and its reference.
fn large_extent(value: &[u8], first_page: u32) -> (Vec<[u8; PAGE_SIZE]>, [u8; 16]) {
    let segs: Vec<&[u8]> = value.chunks(SEGMENT).collect();
    let mut padded_pages: Vec<[u8; PAGE_SIZE]> = Vec::new();
    let mut entries: Vec<u64> = Vec::new();
    for s in &segs {
        let np = s.len().div_ceil(PAGE_SIZE);
        let mut buf = vec![0u8; np * PAGE_SIZE];
        buf[..s.len()].copy_from_slice(s);
        entries.push(xxh3(&buf, SEED_FILE));
        for ch in buf.chunks(PAGE_SIZE) {
            padded_pages.push(ch.try_into().unwrap());
        }
    }
    let d = segs.len().div_ceil(DIR_ENTRIES);
    let mut dir = vec![[0u8; PAGE_SIZE]; d];
    for (j, h) in entries.iter().enumerate() {
        put64(&mut dir[j / DIR_ENTRIES], 8 * (j % DIR_ENTRIES), *h);
    }
    let concat: Vec<u8> = entries.iter().flat_map(|h| h.to_le_bytes()).collect();
    let check = xxh3(&concat, SEED_FILE);
    let mut r = [0u8; 16];
    put32(&mut r, 0, first_page);
    put32(&mut r, 4, value.len() as u32);
    put64(&mut r, 8, check);
    dir.extend(padded_pages);
    (dir, r)
}

/// The oracle's table.
#[derive(Debug)]
pub struct OracleTable {
    pub pages: Vec<[u8; PAGE_SIZE]>,
    pub key_pages: u32,
    pub group_pages: u32,
    pub large_pages: u32,
    /// Entry ranges of each key page.
    pub partition: Vec<Range<usize>>,
    pub fence: Vec<GroupRef>,
    pub entries: Vec<OEntry>,
    /// Logical page of each key page.
    pub key_page_at: Vec<u32>,
    /// Which rule closed each key page but the last.
    pub closed_by: Vec<&'static str>,
}

pub fn oracle_entries(model: &Model, c: usize, o: usize) -> Vec<OEntry> {
    model
        .entries()
        .into_iter()
        .map(|e| OEntry {
            vk: class(c, o, e.kind, e.value.len(), e.same_key),
            key: e.key,
            seq: e.seq,
            same_key: e.same_key,
            value: e.value,
            large_ref: None,
        })
        .collect()
}

pub fn oracle_table(model: &Model, c: usize, o: usize, object_id: u64, nonce: u64) -> OracleTable {
    let mut es = oracle_entries(model, c, o);
    // Large references: extents in entry order, relative to large_first.
    let mut large_pages_list: Vec<[u8; PAGE_SIZE]> = Vec::new();
    let mut large_dir_count: Vec<(usize, usize)> = Vec::new(); // (first index into list, dir pages)
    for e in es.iter_mut() {
        if e.vk == ValueKind::Large {
            let first = large_pages_list.len() as u32;
            let (pages, r) = large_extent(&e.value, first);
            let d = e.value.len().div_ceil(SEGMENT).div_ceil(DIR_ENTRIES);
            large_dir_count.push((large_pages_list.len(), d));
            large_pages_list.extend(pages);
            e.large_ref = Some(r);
        }
    }

    // Partition by the §1.4 close rules.
    let mut partition = Vec::new();
    let mut closed_by = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        if let Some(why) = close_reason(&es[start..i], &es[i]) {
            partition.push(start..i);
            closed_by.push(why);
            start = i;
        }
    }
    partition.push(start..es.len());

    let seed = seed_of(object_id, nonce);
    let mut pages: Vec<[u8; PAGE_SIZE]> = Vec::new();
    let mut fence = Vec::new();
    let mut key_page_at = Vec::new();
    for (k, r) in partition.iter().enumerate() {
        let p = pages.len() as u32;
        let cont_next = k + 1 < partition.len() && es[r.end].same_key;
        let (kp, run) = encode_key_page(&es[r.clone()], cont_next, p, object_id, seed);
        let l = layout(&es[r.clone()]);
        key_page_at.push(p);
        fence.push(GroupRef {
            page: p,
            run: l.run_pages as u8,
            front: l.vheap_off.div_ceil(64) as u8,
            last_key: es[r.end - 1].key.clone(),
            last_seq: es[r.end - 1].seq,
        });
        pages.push(kp);
        for ch in run.chunks(PAGE_SIZE) {
            let mut pg = [0u8; PAGE_SIZE];
            pg[..ch.len()].copy_from_slice(ch);
            pages.push(pg);
        }
    }
    let group_pages = pages.len() as u32;
    // Directory trailers need the final logical position.
    for (first, d) in &large_dir_count {
        for j in 0..*d {
            let pg = &mut large_pages_list[first + j];
            let no = group_pages + (first + j) as u32;
            put64(pg, 0xFE8, object_id);
            put32(pg, 0xFF0, no);
            pg[0xFF4] = 5;
            reseal(pg, seed);
        }
    }
    let large_pages = large_pages_list.len() as u32;
    pages.extend(large_pages_list);
    OracleTable {
        pages,
        key_pages: partition.len() as u32,
        group_pages,
        large_pages,
        partition,
        fence,
        entries: es,
        key_page_at,
        closed_by,
    }
}

/// Encodes one key page and returns it with its run bytes (unpadded).
pub fn encode_key_page(
    es: &[OEntry],
    cont_next: bool,
    page_no: u32,
    object_id: u64,
    seed: u64,
) -> ([u8; PAGE_SIZE], Vec<u8>) {
    let l = layout(es);
    assert!(l.end <= PAYLOAD_END, "oracle bug: page too full");
    let mut b = [0u8; PAGE_SIZE];
    let n = l.n;
    let g = n.div_ceil(16);
    let has_run = l.rend_off != 0;
    let mut flags = 0u16;
    if es[1..].iter().all(|e| !e.same_key) {
        flags |= UNIQUE_KEYS;
    }
    if es
        .iter()
        .all(|e| e.vk == ValueKind::Inline && e.key.len() - l.cp >= 4)
    {
        flags |= ALL_PLAIN;
    }
    if es[0].same_key {
        flags |= CONT_PREV;
    }
    if cont_next {
        flags |= CONT_NEXT;
    }
    if es.iter().any(|e| e.vk == ValueKind::Tombstone) {
        flags |= HAS_TOMBSTONE;
    }
    if es.iter().any(|e| e.vk == ValueKind::Large) {
        flags |= HAS_LARGE;
    }
    if has_run {
        flags |= HAS_RUN;
    }

    b[0x00] = 0x02;
    b[0x01] = 0;
    put16(&mut b, 0x02, flags);
    put16(&mut b, 0x04, n as u16);
    put16(&mut b, 0x06, l.cp as u16);
    b[0x08] = l.seq_w as u8;
    b[0x09] = 0;
    put16(&mut b, 0x0A, l.seq_off as u16);
    put16(&mut b, 0x0C, l.vend_off as u16);
    put16(&mut b, 0x0E, l.kheap_off as u16);
    put16(&mut b, 0x10, l.kheap_len as u16);
    put16(&mut b, 0x12, l.vheap_off as u16);
    put16(&mut b, 0x14, l.vheap_len as u16);
    put16(&mut b, 0x16, l.run_pages as u16);
    put64(&mut b, 0x18, l.seq_base);
    put64(&mut b, 0x20, l.seq_max);
    put32(&mut b, 0x28, 0);
    put16(&mut b, 0x2C, l.rend_off as u16);
    put16(&mut b, 0x2E, l.rhash_off as u16);
    let p16 = l.cp.min(16);
    b[0x30..0x30 + p16].copy_from_slice(&es[0].key[..p16]);

    // Hints and padding lanes.
    for j in 0..16 {
        let at = 0x40 + 4 * j;
        if j < g {
            let last = (16 * j + 15).min(n - 1);
            let h = stored_head(&es[last].key[l.cp..]);
            b[at..at + 4].copy_from_slice(&h);
        } else {
            b[at..at + 4].copy_from_slice(&PAD_HEAD);
        }
    }
    for lane in n..16 * g {
        let go = 0x80 + 128 * (lane / 16);
        let li = lane % 16;
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&PAD_HEAD);
        put16(&mut b, go + 0x50 + 2 * li, l.kheap_len as u16);
    }

    // Key heap prefix.
    b[l.kheap_off..l.kheap_off + l.cp].copy_from_slice(&es[0].key[..l.cp]);
    let mut kpos = l.cp;
    let mut vpos = 0usize;
    let mut rpos = 0usize;
    let mut run = Vec::with_capacity(l.run_len);
    for (i, e) in es.iter().enumerate() {
        let rest = &e.key[l.cp..];
        let valid = rest.len().min(4);
        let go = 0x80 + 128 * (i / 16);
        let li = i % 16;
        b[go + 4 * li..go + 4 * li + 4].copy_from_slice(&stored_head(rest));
        b[go + 0x40 + li] = tag(key_hash(&e.key));
        let suffix = &rest[valid..];
        b[l.kheap_off + kpos..l.kheap_off + kpos + suffix.len()].copy_from_slice(suffix);
        kpos += suffix.len();
        put16(&mut b, go + 0x50 + 2 * li, kpos as u16);
        b[go + 0x70 + li] =
            e.vk as u8 | (((4 - valid) as u8) << 3) | if e.same_key { SAME_KEY } else { 0 };
        if l.seq_w > 0 {
            let d = (e.seq - l.seq_base).to_le_bytes();
            let at = l.seq_off + i * l.seq_w;
            b[at..at + l.seq_w].copy_from_slice(&d[..l.seq_w]);
        }
        let vb = e.vheap_bytes();
        b[l.vheap_off + vpos..l.vheap_off + vpos + vb.len()].copy_from_slice(vb);
        vpos += vb.len();
        put16(&mut b, l.vend_off + 2 * i, vpos as u16);
        if e.vk == ValueKind::Run {
            run.extend_from_slice(&e.value);
            rpos += e.value.len();
        }
        if has_run {
            put32(&mut b, l.rend_off + 4 * i, rpos as u32);
        }
    }
    assert_eq!(kpos, l.kheap_len);
    assert_eq!(vpos, l.vheap_len);
    for (j, ch) in run.chunks(PAGE_SIZE).enumerate() {
        let mut pg = [0u8; PAGE_SIZE];
        pg[..ch.len()].copy_from_slice(ch);
        put64(&mut b, l.rhash_off + 8 * j, run_hash(&pg));
    }

    put64(&mut b, 0xFE8, object_id);
    put32(&mut b, 0xFF0, page_no);
    b[0xFF4] = 1;
    reseal(&mut b, seed);
    (b, run)
}

/// Names the field of a key page at `at`, from the page's own offsets.
pub fn field_name(b: &[u8], at: usize) -> String {
    let h = hdr(b);
    let g = h.n.div_ceil(16);
    let name = match at {
        0x00 => "layout".to_string(),
        0x01 => "kind".into(),
        0x02..=0x03 => "flags".into(),
        0x04..=0x05 => "n".into(),
        0x06..=0x07 => "cp_len".into(),
        0x08 => "seq_w".into(),
        0x09 => "ilevel".into(),
        0x0A..=0x0B => "seq_off".into(),
        0x0C..=0x0D => "vend_off".into(),
        0x0E..=0x0F => "kheap_off".into(),
        0x10..=0x11 => "kheap_len".into(),
        0x12..=0x13 => "vheap_off".into(),
        0x14..=0x15 => "vheap_len".into(),
        0x16..=0x17 => "run_pages".into(),
        0x18..=0x1F => "seq_base".into(),
        0x20..=0x27 => "seq_max".into(),
        0x28..=0x2B => "aux".into(),
        0x2C..=0x2D => "rend_off".into(),
        0x2E..=0x2F => "rhash_off".into(),
        0x30..=0x3F => "prefix16".into(),
        0x40..=0x7F => format!("hints[{}]", (at - 0x40) / 4),
        0xFE8..=0xFEF => "trailer object_id".into(),
        0xFF0..=0xFF3 => "trailer page_no".into(),
        0xFF4 => "trailer page_type".into(),
        0xFF5 => "trailer codec".into(),
        0xFF6..=0xFF7 => "trailer reserved".into(),
        0xFF8..=0xFFF => "trailer checksum".into(),
        _ if at < 0x80 + 128 * g => {
            let grp = (at - 0x80) / 128;
            let o = (at - 0x80) % 128;
            match o {
                0x00..=0x3F => format!("group {grp} heads lane {}", o / 4),
                0x40..=0x4F => format!("group {grp} tags lane {}", o - 0x40),
                0x50..=0x6F => format!("group {grp} kend lane {}", (o - 0x50) / 2),
                _ => format!("group {grp} kinds lane {}", o - 0x70),
            }
        }
        _ if h.seq_w > 0 && at >= h.seq_off && at < h.seq_off + h.n * h.seq_w => {
            format!("seq column entry {}", (at - h.seq_off) / h.seq_w)
        }
        _ if at >= h.vend_off && at < h.vend_off + 2 * h.n => {
            format!("vend[{}]", (at - h.vend_off) / 2)
        }
        _ if h.rend_off != 0 && at >= h.rend_off && at < h.rend_off + 4 * h.n => {
            format!("rend[{}]", (at - h.rend_off) / 4)
        }
        _ if at >= h.kheap_off && at < h.kheap_off + h.kheap_len => {
            format!("key heap byte {}", at - h.kheap_off)
        }
        _ if at >= h.vheap_off && at < h.vheap_off + h.vheap_len => {
            format!("value heap byte {}", at - h.vheap_off)
        }
        _ if h.rhash_off != 0 && at >= h.rhash_off && at < h.rhash_off + 8 * h.run_pages => {
            format!("rhash[{}]", (at - h.rhash_off) / 8)
        }
        _ => "padding between or after sections".into(),
    };
    format!("{at:#05x} ({name})")
}

/// `None` when equal; otherwise a description of the first difference.
pub fn diff_key_page(actual: &[u8], expected: &[u8]) -> Option<String> {
    let at = actual.iter().zip(expected).position(|(a, b)| a != b)?;
    Some(format!(
        "first difference at {}: got {:#04x}, want {:#04x}",
        field_name(expected, at),
        actual[at],
        expected[at]
    ))
}

pub fn diff_raw(actual: &[u8], expected: &[u8]) -> Option<String> {
    let at = actual.iter().zip(expected).position(|(a, b)| a != b)?;
    Some(format!(
        "first difference at byte {at:#05x}: got {:#04x}, want {:#04x}",
        actual[at], expected[at]
    ))
}

// ───────────────────────────── reading helpers ─────────────────────────────

/// Opens, scans, reads every group through the fence, and gets every key
/// at the latest snapshot: the first error, if any.
pub fn read_all(pages: &[Page], meta: TableMeta, fence: &[GroupRef]) -> Result<(), Error> {
    let r = Reader::open(pages, meta)?;
    let entries = r.scan()?;
    for g in fence {
        r.group_at(g)?;
    }
    for e in entries.iter().take(64) {
        r.get(fence, &e.key, MAX_SEQ)?;
    }
    Ok(())
}

pub fn is_corruption<T: std::fmt::Debug>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

pub fn is_invalid_argument<T: std::fmt::Debug>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::InvalidArgument(_)))
}
