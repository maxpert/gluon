//! Shared support for slice 034's tests (`tests/g1_*.rs`): the API under
//! test, seeds, the `BTreeMap` model, key shapes, and an independent oracle
//! for the bytes and the partition of design 04 §1.3 to §1.5.
//!
//! The oracle is written from the spec (it follows the lab's test oracle,
//! `gluon-lab/tests/groups_util`, which P3 checked against the spec, and adds
//! §1.4's rule 5 and the `R × 4,096` fill share, which the lab does not
//! have). It partitions the entry stream with the five close rules of §1.4
//! and encodes every key page, run page and large extent, so every test can
//! compare G1's bytes with it under any five writer numbers.
//!
//! # The API under test (`gluon_storage::page`)
//!
//! Builder: [`GroupBuilder::new`]`(`[`BuilderConfig`]`, `[`ObjectIdentity`]`)`,
//! `add(key, seq, kind, value)`, `finish() -> `[`GroupRegion`] (`pages`:
//! the group region then the large region; `key_pages`, `group_pages`,
//! `large_pages`; one [`GroupRef`] per key page).
//!
//! Parser: [`parse_key_page`]`(page, page_no, &`[`TableContext`]`) ->`
//! [`KeyPage`]; [`KeyPage::verify_run_page`]; [`read_large`];
//! [`KeyPage::check_first`], `check_last`, `check_after`, `check_ref`.
//! [`walk`] composes them into a table reader shaped like the lab's.

#![allow(dead_code, unused_imports)]

pub mod named;
pub mod walk;

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::ops::Range;

pub use gluon_storage::Error;
pub use gluon_storage::fs::SimRng;
pub use gluon_storage::key::{Kind, MAX_SEQ, Seq, key_hash, tag};
pub use gluon_storage::page::{
    BuilderConfig, Cutoffs, DIR_ENTRIES, GroupBuilder, GroupRef, GroupRegion, INLINE_LIMIT,
    KeyPage, LARGE_VALUE_MAX, LargeRef, MAX_ENTRIES, MAX_RUN_BYTES, MAX_RUN_PAGES, ObjectIdentity,
    PAGE_SIZE, PAGE_TYPE_DATA, PAGE_TYPE_LARGE_DIR, PAYLOAD_END, PageBuf, PageEntry, RUN_VALUE_MAX,
    SEGMENT_SIZE, SMALL_VALUE_LIMIT, TableContext, ValueKind, ValueLoc, parse_key_page, read_large,
};
pub use walk::{Entry, Meta, Walk, read_all, read_scan};

// ───────────────────────────── constants ─────────────────────────────

/// `SEED_FILE` of `coding.rs`.
pub const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");

/// The object every test builds unless it says otherwise: a non-zero
/// `store_uuid` and `origin_shard`, so the object seed covers all four
/// fields.
pub const ID: ObjectIdentity = ObjectIdentity {
    store_uuid: *b"gluon-g1-uuid-16",
    origin_shard: 7,
    object_id: 0x0123_4567_89AB_CDEF,
    nonce: 0x0F1E_2D3C_4B5A_6978,
};

pub const UNIQUE_KEYS: u16 = 1 << 0;
pub const ALL_PLAIN: u16 = 1 << 1;
pub const CONT_PREV: u16 = 1 << 2;
pub const CONT_NEXT: u16 = 1 << 3;
pub const HAS_TOMBSTONE: u16 = 1 << 4;
pub const HAS_LARGE: u16 = 1 << 5;
pub const HAS_RUN: u16 = 1 << 6;
/// Slice 060 (§3, §0 item 1): a key page without its `vend` column
/// (`vheap_len` = 0, written only with `BuilderConfig::lean_pages`). Bit 7
/// is reserved for design 06's `FLAG_REGION` and stays unknown until VR1.
pub const NO_VEND: u16 = 1 << 8;
pub const SAME_KEY: u8 = 0x80;
pub const PAD_HEAD: [u8; 4] = [0xFF, 0xFF, 0xFF, 0x7F];

// ───────────────────────────── seeds ─────────────────────────────

/// `GLUON_G1_SEED` replays one seed; otherwise `0..GLUON_G1_SEEDS`
/// (default `default`). Every failure message names its seed.
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G1_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G1_SEEDS", default)).collect()
}

pub fn env_count(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

// ───────────────────────────── config ─────────────────────────────

/// The five writer numbers `(C, O, tie_min_fill, S, R)`.
pub fn cfg(c: usize, o: usize, tie: u8, s: usize, r: usize) -> BuilderConfig {
    BuilderConfig {
        inline_max: c,
        old_inline_max: o,
        tie_min_fill: tie,
        small_value_max: s,
        run_cap_pages: r,
        lean_pages: false,
        value_layout: gluon_storage::page::ValueLayout::Runs,
    }
}

/// Slice 060: `c` with `lean_pages` set (`NO_VEND` on every key page with
/// an empty value heap).
pub fn lean(c: BuilderConfig) -> BuilderConfig {
    BuilderConfig {
        lean_pages: true,
        ..c
    }
}

/// `(C, O)` with §1.4's other defaults (tie 75, `S` = 128, `R` = 2).
pub fn cfg_co(c: usize, o: usize) -> BuilderConfig {
    cfg(c, o, 75, 128, 2)
}

pub fn cut(c: usize, o: usize) -> Cutoffs {
    Cutoffs::new(c, o).unwrap_or_else(|e| panic!("Cutoffs::new({c}, {o}): {e}"))
}

/// The object seed of design 03 §1.2, from the spec.
pub fn seed_of(id: &ObjectIdentity) -> u64 {
    let mut b = Vec::with_capacity(36);
    b.extend_from_slice(&id.store_uuid);
    b.extend_from_slice(&id.origin_shard.to_le_bytes());
    b.extend_from_slice(&id.object_id.to_le_bytes());
    b.extend_from_slice(&id.nonce.to_le_bytes());
    xxh3(&b, SEED_FILE)
}

/// The footer stand-in for a built region.
pub fn meta_of(r: &GroupRegion, c: &BuilderConfig, id: ObjectIdentity) -> Meta {
    Meta {
        identity: id,
        cutoffs: cut(c.inline_max, c.old_inline_max),
        key_pages: r.key_pages,
        group_pages: r.group_pages,
        large_pages: r.large_pages,
    }
}

pub fn ctx_of(r: &GroupRegion, c: &BuilderConfig, id: ObjectIdentity) -> TableContext {
    meta_of(r, c, id).context()
}

// ───────────────────────────── model ─────────────────────────────

/// One key's versions, newest first.
pub type Versions = BTreeMap<Reverse<Seq>, (Kind, Vec<u8>)>;

/// The naive model: user key → versions.
#[derive(Debug, Default, Clone)]
pub struct Model(pub BTreeMap<Vec<u8>, Versions>);

/// One entry of the stream, in internal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
    /// Same user key as the previous entry (`SAME_KEY`, object-wide).
    pub same_key: bool,
}

impl Model {
    pub fn put(&mut self, key: &[u8], seq: Seq, kind: Kind, value: &[u8]) {
        // Slice 060: seq 0 is a stored seq (a version zeroed at the
        // bottom); golden inputs pass it explicitly.
        assert!(seq <= MAX_SEQ, "test bug: seq {seq}");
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

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

/// The class design 04 §1.1 gives an entry, from the spec.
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

/// Builds `model` under `c` for `ID`.
pub fn build(model: &Model, c: &BuilderConfig, ctx: &str) -> GroupRegion {
    build_with(model, c, ID, ctx)
}

pub fn build_with(model: &Model, c: &BuilderConfig, id: ObjectIdentity, ctx: &str) -> GroupRegion {
    let mut b =
        GroupBuilder::new(*c, id).unwrap_or_else(|e| panic!("{ctx}: GroupBuilder::new: {e}"));
    for e in model.entries() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{ctx}: add: {err}"));
    }
    b.finish()
        .unwrap_or_else(|err| panic!("{ctx}: finish: {err}"))
}

/// The walk's entry as the model's `(seq, kind, value)`.
pub fn own(e: &Entry) -> (Seq, Kind, Vec<u8>) {
    let kind = if e.kind == ValueKind::Tombstone {
        Kind::Tombstone
    } else {
        Kind::Value
    };
    (e.seq, kind, e.value.clone())
}

/// Reads `r` back through the walk and checks it against `model`: the scan
/// equals the model's entries in order with the §1.1 class of each, every
/// group reads through its ref, and `get` at the latest snapshot and at
/// each entry's own seq equals the model (with `sample` random snapshots
/// and misses per key, from `rng`).
pub fn check_against_model(
    model: &Model,
    c: &BuilderConfig,
    r: &GroupRegion,
    ctx: &str,
    rng: &mut SimRng,
) {
    let meta = meta_of(r, c, ID);
    let w = Walk::open(&r.pages, meta).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    assert_eq!(
        w.key_page_numbers().len(),
        r.refs.len(),
        "{ctx}: one ref per key page"
    );
    for (p, g) in w.key_page_numbers().iter().zip(&r.refs) {
        assert_eq!(*p, g.page, "{ctx}: ref page");
        w.group_at(g)
            .unwrap_or_else(|e| panic!("{ctx}: group_at({}): {e}", g.page));
    }
    let all = w.scan().unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want = model.entries();
    assert_eq!(all.len(), want.len(), "{ctx}: entry count");
    for (i, (g, m)) in all.iter().zip(&want).enumerate() {
        assert!(
            g.key == m.key && g.seq == m.seq && own(g) == (m.seq, m.kind, m.value.clone()),
            "{ctx}: entry {i}: got ({:02x?}, {}, {:?}, {} B), want ({:02x?}, {}, {:?}, {} B)",
            &g.key[..g.key.len().min(24)],
            g.seq,
            g.kind,
            g.value.len(),
            &m.key[..m.key.len().min(24)],
            m.seq,
            m.kind,
            m.value.len()
        );
        let want_kind = class(
            c.inline_max,
            c.old_inline_max,
            m.kind,
            m.value.len(),
            m.same_key,
        );
        assert_eq!(
            g.kind,
            want_kind,
            "{ctx}: entry {i} ({} B, same_key {}): kind under (C, O) = ({}, {})",
            m.value.len(),
            m.same_key,
            c.inline_max,
            c.old_inline_max
        );
    }
    for (k, vs) in &model.0 {
        let got = w
            .get(&r.refs, k, MAX_SEQ)
            .unwrap_or_else(|e| panic!("{ctx}: get latest: {e}"));
        assert_eq!(
            got.as_ref().map(own),
            model.get(k, MAX_SEQ),
            "{ctx}: get({:02x?}) latest",
            &k[..k.len().min(24)]
        );
        for Reverse(s) in vs.keys().take(3) {
            let got = w
                .get(&r.refs, k, *s)
                .unwrap_or_else(|e| panic!("{ctx}: get at {s}: {e}"));
            assert_eq!(got.as_ref().map(own), model.get(k, *s), "{ctx}: get at {s}");
        }
        let lo = vs.keys().last().map(|Reverse(s)| *s).unwrap_or(1);
        let snap = lo + rng.below(16);
        let got = w
            .get(&r.refs, k, snap)
            .unwrap_or_else(|e| panic!("{ctx}: get at {snap}: {e}"));
        assert_eq!(
            got.as_ref().map(own),
            model.get(k, snap),
            "{ctx}: get at {snap}"
        );
        if lo > 1 {
            let got = w
                .get(&r.refs, k, lo - 1)
                .unwrap_or_else(|e| panic!("{ctx}: get below: {e}"));
            assert!(got.is_none(), "{ctx}: get below every version");
        }
    }
}

// ───────────────────────────── key shapes and data ─────────────────────────────

/// Design 03's key shapes, numbered as in P1 and P3.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// 1: random 16 B.
    Random16,
    /// 2: big-endian `2(1000 + i)`, then 8 zero bytes.
    Sequential,
    /// 3: `tenantTTT:entityEEEEE:IIIIIIII`, 30 B.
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

/// Value bytes that differ per call, so a value read from the wrong place
/// does not compare equal by accident.
pub fn value_bytes(rng: &mut SimRng, len: usize) -> Vec<u8> {
    let mut x = rng.next_u64();
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(len);
    v
}

/// A value length weighted to §1.9's lengths for `(c, o)`, to page
/// boundaries, and now and then a large value.
pub fn value_len(rng: &mut SimRng, c: usize, o: usize, large: bool) -> usize {
    let edges = [
        0usize,
        1,
        c.saturating_sub(1),
        c,
        c + 1,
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
        15..=39 => edges[rng.below(edges.len() as u64) as usize],
        40..=69 => 17 + rng.below(2048 - 16) as usize,
        70..=91 => 2049 + rng.below(16_384 - 2048) as usize,
        92..=96 => 16_385 + rng.below(65_536 - 16_384) as usize,
        _ if large => 65_537 + rng.below(80_000) as usize,
        _ => rng.below(300) as usize,
    }
}

/// `keys` keys of `shape`, each with 1 version (70%), 2 to 4 (22%) or 10 to
/// 30 (8%); 10% tombstones; lengths from [`value_len`].
pub fn random_model(seed: u64, shape: Shape, keys: u64, c: usize, o: usize, large: bool) -> Model {
    let mut rng = SimRng::new(seed ^ 0x5EED_0034);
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

/// Shape-3 keys with `per` ids per entity (ids spaced by 3), `entities`
/// entities, values of `len` bytes, one version each.
pub fn entity_model(per: u64, entities: u64, len: usize) -> Model {
    let mut rng = SimRng::new(per * 1000 + len as u64);
    let mut m = Model::default();
    let mut seq = 1;
    for e in 0..entities {
        for j in 0..per {
            let k = format!("tenant{:03}:entity{e:05}:{:08}", e / 64, 3 * j);
            seq += 1;
            m.put(k.as_bytes(), seq, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    m
}

/// `n` keys `"k00000000"`... with values of the given lengths in turn.
pub fn lens_model(lens: &[usize], seed: u64) -> Model {
    let mut rng = SimRng::new(seed);
    let mut m = Model::default();
    for (i, &len) in lens.iter().enumerate() {
        m.put(
            format!("k{i:08}").as_bytes(),
            1 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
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

/// Design 01 §6.1: the stored head of `rest` as page bytes.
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

/// Rewrites the trailer checksum of a checksummed page under `seed`.
pub fn reseal(b: &mut PageBuf, seed: u64) {
    let sum = xxh3(&b[..0xFF8], seed);
    put64(b, 0xFF8, sum);
}

pub fn reseal_id(b: &mut PageBuf) {
    reseal(b, seed_of(&ID));
}

pub fn run_hash(b: &[u8]) -> u64 {
    xxh3(b, SEED_FILE)
}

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

/// `vend[i]`; 0 on a `NO_VEND` page, which has no column (slice 060).
pub fn vend(b: &[u8], h: &Hdr, i: usize) -> usize {
    if h.flags & NO_VEND != 0 {
        return 0;
    }
    le16(b, h.vend_off + 2 * i) as usize
}

pub fn rend(b: &[u8], h: &Hdr, i: usize) -> u32 {
    le32(b, h.rend_off + 4 * i)
}

pub fn rhash(b: &[u8], h: &Hdr, j: usize) -> u64 {
    le64(b, h.rhash_off + 8 * j)
}

/// Key-page numbers of a region, walking `p + 1 + run_pages` over the raw
/// headers.
pub fn key_page_numbers(pages: &[PageBuf], group_pages: u32) -> Vec<u32> {
    let mut out = Vec::new();
    let mut p = 0usize;
    while p < group_pages as usize {
        out.push(p as u32);
        p += 1 + hdr(&pages[p]).run_pages;
    }
    out
}

/// Entries per key page, from the raw headers.
pub fn partition_of(r: &GroupRegion) -> Vec<usize> {
    key_page_numbers(&r.pages, r.group_pages)
        .iter()
        .map(|&p| hdr(&r.pages[p as usize]).n)
        .collect()
}

// ───────────────────────────── oracle ─────────────────────────────

/// An entry as the oracle places it.
#[derive(Debug, Clone)]
pub struct OEntry {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub vk: ValueKind,
    pub same_key: bool,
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
            // Slice CB: G1's models hold no packed value.
            ValueKind::PackedValue | ValueKind::PackedRun => &[],
        }
    }

    pub fn run_len(&self) -> usize {
        if self.vk == ValueKind::Run {
            self.value.len()
        } else {
            0
        }
    }
}

/// Section offsets of a key page holding some entries (§1.3).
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
    /// Slice 060: the page has no `vend` column (`NO_VEND`).
    pub no_vend: bool,
}

/// Lays out a key page holding `es` (§1.3; `es` sorted, so the common
/// prefix of the first and last key is the page's `cp_len`), with the
/// `vend` column always present: the layout before slice 060, and the one
/// `lean_pages: false` keeps.
pub fn layout(es: &[OEntry]) -> Offs {
    layout_lean(es, false)
}

/// [`layout`] under `lean_pages` = `lean` (slice 060 §3): with `lean` and
/// an empty value heap, the page has no `vend` column, `vend_off` is 0,
/// and the next section starts at the next multiple of 8 after the seq
/// column (or the groups, at `seq_w` 0).
pub fn layout_lean(es: &[OEntry], lean: bool) -> Offs {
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
    let no_vend = lean && vheap_len == 0;
    let vend_off = if no_vend {
        0
    } else {
        let v = align8(x);
        x = v + 2 * n;
        v
    };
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
        no_vend,
    }
}

/// Which share(s) of the open page's fill reach `tie_min_fill` (§1.4):
/// `[payload, run, n]`.
pub fn fill_shares(open: &[OEntry], c: &BuilderConfig) -> [bool; 3] {
    let p = usize::from(c.tie_min_fill);
    let lo = layout_lean(open, c.lean_pages);
    let capped = rule5_live(open, c);
    let run_limit = if capped {
        c.run_cap_pages * PAGE_SIZE
    } else {
        MAX_RUN_BYTES
    };
    [
        100 * lo.end >= p * PAYLOAD_END,
        100 * lo.run_len >= p * run_limit,
        100 * open.len() >= p * MAX_ENTRIES,
    ]
}

/// Whether rule 5 can still apply to the open group: `S > 0`, the group
/// has a `RunValue`, and every `RunValue` in it is at most `S` bytes.
pub fn rule5_live(open: &[OEntry], c: &BuilderConfig) -> bool {
    let s = c.small_value_max;
    let mut runs = open.iter().filter(|e| e.vk == ValueKind::Run).peekable();
    s > 0 && runs.peek().is_some() && runs.all(|e| e.value.len() <= s)
}

/// Which §1.4 rule closes a page holding `open` before `next`, if any.
pub fn close_reason(open: &[OEntry], next: &OEntry, c: &BuilderConfig) -> Option<&'static str> {
    let mut with: Vec<OEntry> = open.to_vec();
    with.push(next.clone());
    let l = layout_lean(&with, c.lean_pages);
    if l.end > PAYLOAD_END {
        return Some("rule 1: the layout would pass 0xFE8");
    }
    if with.len() > MAX_ENTRIES {
        return Some("rule 2: n would pass 256");
    }
    let old_cp = common_prefix(&open[0].key, &open[open.len() - 1].key);
    let new_cp = common_prefix(&open[0].key, &next.key).min(old_cp);
    if open.len() >= 16 && old_cp - new_cp > 4 && fill_shares(open, c).iter().any(|&x| x) {
        return Some("rule 3: the tie rule at tie_min_fill");
    }
    if l.run_len > MAX_RUN_BYTES {
        return Some("rule 4: the run would pass 64 pages");
    }
    let s = c.small_value_max;
    if s > 0
        && next.vk == ValueKind::Run
        && next.value.len() <= s
        && open
            .iter()
            .filter(|e| e.vk == ValueKind::Run)
            .all(|e| e.value.len() <= s)
        && l.run_len > c.run_cap_pages * PAGE_SIZE
    {
        return Some("rule 5: the small-value run cap");
    }
    None
}

/// Large extent of `value` at `first_page` of the large region: its pages
/// (directory pages unsealed, then padded segments) and its reference.
fn large_extent(value: &[u8], first_page: u32) -> (Vec<PageBuf>, [u8; 16]) {
    let segs: Vec<&[u8]> = value.chunks(SEGMENT_SIZE).collect();
    let mut padded_pages: Vec<PageBuf> = Vec::new();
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

/// The oracle's region.
#[derive(Debug)]
pub struct OracleRegion {
    pub pages: Vec<PageBuf>,
    pub key_pages: u32,
    pub group_pages: u32,
    pub large_pages: u32,
    /// Entry ranges of each key page.
    pub partition: Vec<Range<usize>>,
    pub refs: Vec<GroupRef>,
    pub entries: Vec<OEntry>,
    /// Which rule closed each key page but the last.
    pub closed_by: Vec<&'static str>,
}

impl OracleRegion {
    pub fn sizes(&self) -> Vec<usize> {
        self.partition.iter().map(|r| r.len()).collect()
    }
}

pub fn oracle_entries(model: &Model, c: &BuilderConfig) -> Vec<OEntry> {
    model
        .entries()
        .into_iter()
        .map(|e| OEntry {
            vk: class(
                c.inline_max,
                c.old_inline_max,
                e.kind,
                e.value.len(),
                e.same_key,
            ),
            key: e.key,
            seq: e.seq,
            same_key: e.same_key,
            value: e.value,
            large_ref: None,
        })
        .collect()
}

/// The greedy partition of §1.4 under `c`: entry ranges, and the rule that
/// closed each page but the last.
pub fn oracle_partition(
    es: &[OEntry],
    c: &BuilderConfig,
) -> (Vec<Range<usize>>, Vec<&'static str>) {
    let mut partition = Vec::new();
    let mut closed_by = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        if let Some(why) = close_reason(&es[start..i], &es[i], c) {
            partition.push(start..i);
            closed_by.push(why);
            start = i;
        }
    }
    partition.push(start..es.len());
    (partition, closed_by)
}

/// Entries per key page under `c`.
pub fn oracle_sizes(model: &Model, c: &BuilderConfig) -> Vec<usize> {
    let es = oracle_entries(model, c);
    oracle_partition(&es, c).0.iter().map(|r| r.len()).collect()
}

pub fn oracle_region(model: &Model, c: &BuilderConfig, id: ObjectIdentity) -> OracleRegion {
    let mut es = oracle_entries(model, c);
    let mut large_list: Vec<PageBuf> = Vec::new();
    let mut large_dirs: Vec<(usize, usize)> = Vec::new();
    for e in es.iter_mut() {
        if e.vk == ValueKind::Large {
            let first = large_list.len() as u32;
            let (pages, r) = large_extent(&e.value, first);
            let d = e.value.len().div_ceil(SEGMENT_SIZE).div_ceil(DIR_ENTRIES);
            large_dirs.push((large_list.len(), d));
            large_list.extend(pages);
            e.large_ref = Some(r);
        }
    }
    let (partition, closed_by) = oracle_partition(&es, c);
    let seed = seed_of(&id);
    let mut pages: Vec<PageBuf> = Vec::new();
    let mut refs = Vec::new();
    for (k, r) in partition.iter().enumerate() {
        let p = pages.len() as u32;
        let cont_next = k + 1 < partition.len() && es[r.end].same_key;
        let (kp, run) = encode_key_page_lean(
            &es[r.clone()],
            cont_next,
            p,
            id.object_id,
            seed,
            c.lean_pages,
        );
        let l = layout_lean(&es[r.clone()], c.lean_pages);
        refs.push(GroupRef {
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
    for (first, d) in &large_dirs {
        for j in 0..*d {
            let pg = &mut large_list[first + j];
            let no = group_pages + (first + j) as u32;
            put64(pg, 0xFE8, id.object_id);
            put32(pg, 0xFF0, no);
            pg[0xFF4] = PAGE_TYPE_LARGE_DIR;
            reseal(pg, seed);
        }
    }
    let large_pages = large_list.len() as u32;
    pages.extend(large_list);
    OracleRegion {
        pages,
        key_pages: partition.len() as u32,
        group_pages,
        large_pages,
        partition,
        refs,
        entries: es,
        closed_by,
    }
}

/// Encodes one key page (§1.3) and returns it with its run bytes (not
/// padded), with the `vend` column always present (`lean_pages` false).
pub fn encode_key_page(
    es: &[OEntry],
    cont_next: bool,
    page_no: u32,
    object_id: u64,
    seed: u64,
) -> (PageBuf, Vec<u8>) {
    encode_key_page_lean(es, cont_next, page_no, object_id, seed, false)
}

/// [`encode_key_page`] under `lean_pages` = `lean` (slice 060 §3): a page
/// whose value heap is empty has `NO_VEND` set and no `vend` column.
pub fn encode_key_page_lean(
    es: &[OEntry],
    cont_next: bool,
    page_no: u32,
    object_id: u64,
    seed: u64,
    lean: bool,
) -> (PageBuf, Vec<u8>) {
    let l = layout_lean(es, lean);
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
    if l.no_vend {
        flags |= NO_VEND;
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
    for j in 0..16 {
        let at = 0x40 + 4 * j;
        if j < g {
            let last = (16 * j + 15).min(n - 1);
            b[at..at + 4].copy_from_slice(&stored_head(&es[last].key[l.cp..]));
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
        if !l.no_vend {
            put16(&mut b, l.vend_off + 2 * i, vpos as u16);
        }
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
    b[0xFF4] = PAGE_TYPE_DATA;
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
        _ if h.flags & NO_VEND == 0 && at >= h.vend_off && at < h.vend_off + 2 * h.n => {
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

/// `None` when equal; otherwise where the first difference is.
pub fn diff_page(actual: &[u8], expected: &[u8], is_key_page: bool) -> Option<String> {
    let at = actual.iter().zip(expected).position(|(a, b)| a != b)?;
    let place = if is_key_page {
        field_name(expected, at)
    } else {
        format!("byte {at:#05x}")
    };
    Some(format!(
        "first difference at {place}: got {:#04x}, want {:#04x}",
        actual[at], expected[at]
    ))
}

/// Asserts that G1's region equals the oracle's, page for page and in its
/// counts and refs.
#[track_caller]
pub fn assert_region_eq(got: &GroupRegion, want: &OracleRegion, ctx: &str) {
    assert_eq!(
        partition_of(got),
        want.sizes(),
        "{ctx}: partition (entries per key page); oracle closes: {:?}",
        want.closed_by
    );
    assert_eq!(
        (got.key_pages, got.group_pages, got.large_pages),
        (want.key_pages, want.group_pages, want.large_pages),
        "{ctx}: (key_pages, group_pages, large_pages)"
    );
    assert_eq!(got.pages.len(), want.pages.len(), "{ctx}: page count");
    let keys: Vec<u32> = want.refs.iter().map(|r| r.page).collect();
    for (p, (a, b)) in got.pages.iter().zip(&want.pages).enumerate() {
        let is_key = keys.contains(&(p as u32));
        if let Some(d) = diff_page(a, b, is_key) {
            let what = if is_key {
                "key page"
            } else if p < want.group_pages as usize {
                "run page"
            } else {
                "large page"
            };
            panic!("{ctx}: {what} {p}: {d}");
        }
    }
    assert_eq!(got.refs, want.refs, "{ctx}: refs");
}

pub fn is_corruption<T: std::fmt::Debug>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

pub fn is_invalid_argument<T: std::fmt::Debug>(r: &Result<T, Error>) -> bool {
    matches!(r, Err(Error::InvalidArgument(_)))
}

pub fn panic_text(e: &(dyn std::any::Any + Send)) -> String {
    e.downcast_ref::<&str>()
        .map(|s| s.to_string())
        .or_else(|| e.downcast_ref::<String>().cloned())
        .unwrap_or_else(|| "non-string panic".into())
}
