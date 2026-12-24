//! Shared support for the interleaved (ILV) table tests: for `tests/ilv_builder.rs`,
//! `tests/ilv_builder_bytes.rs`, `tests/ilv_read_model.rs`,
//! `tests/ilv_read_corrupt.rs` and `tests/ilv_canary.rs`.
//!
//! # The interface under test
//!
//! ```text
//! gluon_storage::page
//!   ValueLayout { Runs (default), Interleaved { max_back: u8 } }   1..=16 (ILV_BACK_MAX)
//!   BuilderConfig { .., value_layout }        validate(): max_back outside 1..=16 is InvalidArgument
//! gluon_storage::Options { .., value_layout }  default Runs; checked at open (InvalidArgument)
//! gluon_storage::table2
//!   Table2Builder::page_buffer() -> PageBufferStats { len, capacity, peak }   (test hook, pages)
//!   Table2Builder under Interleaved writes an ILV table: FLAG_ILV key pages,
//!   the value stream, the get map, footer ILV_TABLE and ilv_map_pages
//! gluon_storage::budget::reserve_terms: each term + ilv_held(o) = (130 + max_back) × 4,096 B
//! ```
//!
//! # The independent reference writer ([`ref_ilv`])
//!
//! Written from the format description (FORMAT.md), calling no builder code:
//!
//! - **Placement:** a tombstone is kind 1; a value above 65,536 B raw goes to
//!   the large region, whatever else; a value of 0 B, or at most `C` (`O` for
//!   an older version of the same key), is inline; every other value goes to
//!   the stream. (Codec 0: the stored length is the raw length.)
//! - **Key-page closes:** rules 1 to 5 as the reference builder of `g1_util`
//!   states them, with rule 1's layout the ILV layout (the 8-byte head,
//!   `covered` `rhash` entries with `covered = ceil((head + rend[n−1]) /
//!   4,096)`), rule 4 as "`head + rend[n−1]` past 64 pages", and rule 5 and
//!   the tie rule's run share counted on the key page's range bytes
//!   (`rend[n−1]`, not the head).
//! - **The head a key page gets** is the stream's offset in its partial page
//!   **after** the eager `max_back` close: when a key page opens at `q` and the
//!   partial page is `c`, `q − c > max_back` closes it first, so the head is 0. The
//!   same test runs as each key page closes.
//! - The stream bytes, the key pages, the map, the filter, the index and the footer
//!   are the test encoders (`ilv_page_util::encode`, `ilv_map_util::{place,
//!   record_of, pack, seal_map, footer_payload}`) and the reference table writer
//!   (`g3a_util::reference`), with the large region written here as `g1_util`'s
//!   reference builder writes it.
//!
//! # The independent reference reader ([`ref_read`])
//!
//! Reads a whole table from its bytes alone (its own key-page decoder), and checks
//! these rules of `Db::verify`: I2 (with `p − base ≤ max_back` when the writer's
//! `max_back` is given), I4, I5 (each `rhash[j]` is the XXH3 of the page it maps
//! to), I6 (each `head > 0` continues exactly where the previous range ended,
//! mid-page), I7 (the bytes after the last range's end in a page no later range
//! continues are zero), I8 (implied by I5 on every covering key page; the covering
//! counts are returned), M7 (the records recomputed from the key pages and packed
//! greedily equal the map section, page by page), the footer's `ILV_TABLE` and
//! `ilv_map_pages`, and the level-0 tiling `p + 1 + run_pages`. It returns every
//! entry with its value.
//!
//! Seeds: `GLUON_ILV3_SEED` replays one; otherwise `0..GLUON_ILV3_SEEDS`
//! (default per test). Every failure names its seed.

#![allow(dead_code, unused_imports)]

pub mod named;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use crate::g3a_util::reference as gref;
use crate::ilv_map_util as il2;
use crate::ilv_page_util as il1;

pub use crate::ilv_page_util::{Ent, ID, Mix, PAGE, PAYLOAD_END, PageSpec, SEED_FILE, V, ent};
pub use gluon_storage::Error;
pub use gluon_storage::key::{Kind, Seq};
pub use gluon_storage::page::{
    BuilderConfig, DIR_ENTRIES, GroupRef, ObjectIdentity, PageBuf, SEGMENT_SIZE, ValueLayout,
};
pub use gluon_storage::table2::{
    DRAIN_PAGES, Footer, MemSink, PageBufferStats, PageSink, Table2Builder, Table2Options,
};

// ───────────────────────────── constants ─────────────────────────────

/// The page buffer's exact capacity.
pub fn capacity_pages(max_back: u32) -> usize {
    97 + max_back as usize
}

/// The bytes a builder reserves for its page buffer: `ilv_held(o) = (130 + max_back)
/// × 4,096 B`.
pub fn ilv_held(max_back: u32) -> u64 {
    (130 + u64::from(max_back)) * 4096
}

/// Footer offsets (FORMAT.md section 5.2).
const F_FLAGS: usize = 0x0C;
const F_KEY_PAGES: usize = 0x34;
const F_GROUP_PAGES: usize = 0x38;
const F_LARGE_FIRST: usize = 0x3C;
const F_INDEX_FIRST: usize = 0x64;
const F_ILV_MAP_PAGES: usize = 0xF4;
const RUN_VALUE_MAX: usize = 65_536;
const MAX_COVERED: usize = 64;
const MAX_ENTRIES: usize = 256;

// ───────────────────────────── seeds ─────────────────────────────

pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ILV3_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_ILV3_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

// ───────────────────────────── inputs ─────────────────────────────

/// One entry as a builder takes it, in internal order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct In {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub kind: Kind,
    pub value: Vec<u8>,
}

pub fn put(key: &[u8], seq: Seq, value: Vec<u8>) -> In {
    In {
        key: key.to_vec(),
        seq,
        kind: Kind::Value,
        value,
    }
}

pub fn del(key: &[u8], seq: Seq) -> In {
    In {
        key: key.to_vec(),
        seq,
        kind: Kind::Tombstone,
        value: Vec::new(),
    }
}

/// The writer numbers of a reference build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefCfg {
    pub c: usize,
    pub o: usize,
    pub tie: u8,
    pub s: usize,
    pub r: usize,
    pub lean: bool,
    pub max_back: u32,
}

impl RefCfg {
    /// `(C, O)` = (512, 0), tie `tie`, `S` 128, `R` 2, not lean.
    pub fn new(tie: u8, max_back: u32) -> RefCfg {
        RefCfg {
            c: 512,
            o: 0,
            tie,
            s: 128,
            r: 2,
            lean: false,
            max_back,
        }
    }

    /// The builder's configuration for the same numbers, `Interleaved`.
    pub fn builder(&self) -> BuilderConfig {
        BuilderConfig {
            inline_max: self.c,
            old_inline_max: self.o,
            tie_min_fill: self.tie,
            small_value_max: self.s,
            run_cap_pages: self.r,
            lean_pages: self.lean,
            value_layout: ValueLayout::Interleaved {
                max_back: self.max_back as u8,
            },
        }
    }

    /// The same numbers under `Runs`.
    pub fn runs(&self) -> BuilderConfig {
        BuilderConfig {
            value_layout: ValueLayout::Runs,
            ..self.builder()
        }
    }

    pub fn table_options(&self) -> Table2Options {
        Table2Options {
            groups: self.builder(),
            filter_millibits_per_key: il2::MILLIBITS,
        }
    }
}

// ───────────────────────────── placement ─────────────────────────────

/// Where an entry's value goes (the value bytes kept for large ones).
#[derive(Debug, Clone)]
pub struct Placed {
    pub ent: Ent,
    /// The raw value of a large entry (its extent is written later).
    pub large: Option<Vec<u8>>,
}

/// Decides where each entry's value goes, with `SAME_KEY` from the entry before.
pub fn place_entries(ins: &[In], rc: &RefCfg) -> Vec<Placed> {
    let mut out: Vec<Placed> = Vec::with_capacity(ins.len());
    for (i, e) in ins.iter().enumerate() {
        let same_key = i > 0 && ins[i - 1].key == e.key;
        let limit = if same_key { rc.o } else { rc.c };
        let (v, large) = if e.kind == Kind::Tombstone {
            (V::Tomb, None)
        } else if e.value.len() > RUN_VALUE_MAX {
            // Placeholder reference: filled by the large region.
            (
                V::Large {
                    first_page: 0,
                    len: e.value.len() as u32,
                    check: 0,
                },
                Some(e.value.clone()),
            )
        } else if e.value.is_empty() || e.value.len() <= limit {
            (V::Inline(e.value.clone()), None)
        } else {
            (V::Run(e.value.clone()), None)
        };
        out.push(Placed {
            ent: Ent {
                key: e.key.clone(),
                seq: e.seq,
                same_key,
                v,
            },
            large,
        });
    }
    out
}

/// The large extent of `value` at `first` of the large region: its pages (directory
/// pages unsealed, then the padded segments) and its reference `(first_page, len,
/// check)`.
fn large_extent(value: &[u8], first: u32) -> (Vec<PageBuf>, (u32, u32, u64)) {
    let segs: Vec<&[u8]> = value.chunks(SEGMENT_SIZE).collect();
    let mut padded: Vec<PageBuf> = Vec::new();
    let mut hashes: Vec<u64> = Vec::new();
    for s in &segs {
        let np = s.len().div_ceil(PAGE);
        let mut buf = vec![0u8; np * PAGE];
        buf[..s.len()].copy_from_slice(s);
        hashes.push(il1::xxh3(&buf, SEED_FILE));
        for ch in buf.chunks(PAGE) {
            padded.push(ch.try_into().unwrap());
        }
    }
    let d = segs.len().div_ceil(DIR_ENTRIES);
    let mut dir = vec![[0u8; PAGE]; d];
    for (j, h) in hashes.iter().enumerate() {
        il1::put64(&mut dir[j / DIR_ENTRIES], 8 * (j % DIR_ENTRIES), *h);
    }
    let concat: Vec<u8> = hashes.iter().flat_map(|h| h.to_le_bytes()).collect();
    let check = il1::xxh3(&concat, SEED_FILE);
    dir.extend(padded);
    (dir, (first, value.len() as u32, check))
}

// ───────────────────────────── key-page closes ─────────────────────────────

fn spec_of(es: &[Ent], head: usize, lean: bool) -> PageSpec {
    let mut s = PageSpec::new(0, es.to_vec());
    s.lean = lean;
    s.head = head as u16;
    s.base = if head > 0 { 0 } else { 1 };
    s
}

fn range_len(es: &[Ent]) -> usize {
    es.iter().map(|e| e.v.run_len()).sum()
}

fn rule5_live(open: &[Ent], rc: &RefCfg) -> bool {
    let mut runs = open.iter().filter(|e| matches!(e.v, V::Run(_))).peekable();
    rc.s > 0 && runs.peek().is_some() && runs.all(|e| e.v.run_len() <= rc.s)
}

/// Whether the open page has reached the tie rule's fill share, for each of payload,
/// run and entry count; the run share on its range bytes.
fn fill_shares(open: &[Ent], head: usize, rc: &RefCfg) -> [bool; 3] {
    let p = usize::from(rc.tie);
    let lo = il1::layout(&spec_of(open, head, rc.lean));
    let run_limit = if rule5_live(open, rc) {
        rc.r * PAGE
    } else {
        MAX_COVERED * PAGE
    };
    [
        100 * lo.end >= p * PAYLOAD_END,
        100 * range_len(open) >= p * run_limit,
        100 * open.len() >= p * MAX_ENTRIES,
    ]
}

fn common_prefix(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// The rule that closes the open key page (range head `head`) before `next`, if any.
pub fn close_reason(open: &[Ent], next: &Ent, head: usize, rc: &RefCfg) -> Option<&'static str> {
    let mut with = open.to_vec();
    with.push(next.clone());
    let total = range_len(&with);
    let has_run = total > 0;
    let head_used = if has_run { head } else { 0 };
    if head_used + total > MAX_COVERED * PAGE {
        return Some("rule 4: head + range past 64 pages");
    }
    let l = il1::layout(&spec_of(&with, head, rc.lean));
    if l.end > PAYLOAD_END {
        return Some("rule 1: the layout would pass 0xFE8");
    }
    if with.len() > MAX_ENTRIES {
        return Some("rule 2: n would pass 256");
    }
    let old_cp = common_prefix(&open[0].key, &open[open.len() - 1].key);
    let new_cp = common_prefix(&open[0].key, &next.key).min(old_cp);
    if open.len() >= 16 && old_cp - new_cp > 4 && fill_shares(open, head, rc).iter().any(|&x| x) {
        return Some("rule 3: the tie rule");
    }
    let s = rc.s;
    if s > 0
        && matches!(next.v, V::Run(_))
        && next.v.run_len() <= s
        && open
            .iter()
            .filter(|e| matches!(e.v, V::Run(_)))
            .all(|e| e.v.run_len() <= s)
        && total > rc.r * PAGE
    {
        return Some("rule 5: the small-value run cap");
    }
    None
}

/// The partition into key pages, with the stream state (the partial page and its
/// fill) followed page by page; returns each key page's entries, the head it got,
/// and the rule that closed it.
pub fn partition(es: &[Ent], rc: &RefCfg) -> Vec<(Vec<Ent>, usize, &'static str)> {
    let mb = rc.max_back;
    let mut out = Vec::new();
    let mut q = 0u32;
    // The partial page (number, bytes used).
    let mut partial: Option<(u32, usize)> = None;
    let mut open: Vec<Ent> = Vec::new();
    let mut head = 0usize;
    let eager = |partial: &mut Option<(u32, usize)>, q: u32| {
        if partial.is_some_and(|(c, _)| q - c > mb) {
            *partial = None;
        }
    };
    let close_page =
        |open: &[Ent], head: usize, q: &mut u32, partial: &mut Option<(u32, usize)>| {
            let p = *q;
            let run = range_len(open);
            if run == 0 {
                *q = p + 1;
            } else {
                let total = head + run;
                let covered = total.div_ceil(PAGE);
                let own = covered - usize::from(head > 0);
                let last = if own > 0 {
                    p + own as u32
                } else {
                    partial.expect("a head implies a partial page").0
                };
                *partial = (!total.is_multiple_of(PAGE)).then_some((last, total % PAGE));
                *q = p + 1 + own as u32;
            }
        };
    for e in es {
        if open.is_empty() {
            eager(&mut partial, q);
            head = partial.map_or(0, |(_, used)| used);
            open.push(e.clone());
            continue;
        }
        if let Some(why) = close_reason(&open, e, head, rc) {
            close_page(&open, head, &mut q, &mut partial);
            out.push((std::mem::take(&mut open), head, why));
            eager(&mut partial, q);
            head = partial.map_or(0, |(_, used)| used);
        }
        open.push(e.clone());
    }
    if !open.is_empty() {
        out.push((open, head, "table end"));
    }
    out
}

// ───────────────────────────── the reference writer ─────────────────────────────

/// A table as the reference writes it.
#[derive(Debug, Clone)]
pub struct RefIlv {
    pub pages: Vec<PageBuf>,
    pub footer: Footer,
    pub key_specs: Vec<PageSpec>,
    /// Which rule closed each key page.
    pub closed_by: Vec<&'static str>,
    pub records: Vec<il2::Rec>,
    pub map_first: u32,
    pub map_pages: u32,
}

impl RefIlv {
    /// The XXH3-64 (seed 0) of every byte of the table: the golden.
    pub fn hash(&self) -> u64 {
        hash_pages(&self.pages)
    }

    /// Key pages whose `rhash` covers logical page `v`.
    pub fn covering(&self, v: u32) -> Vec<u32> {
        self.key_specs
            .iter()
            .filter(|s| (0..s.covered()).any(|j| s.covered_page(j) == v))
            .map(|s| s.page_no)
            .collect()
    }

    /// The key page holding entry `key`'s newest version.
    pub fn key_page_of(&self, key: &[u8]) -> &PageSpec {
        self.key_specs
            .iter()
            .find(|s| s.entries.iter().any(|e| e.key == key))
            .unwrap_or_else(|| panic!("test bug: no key page holds {key:?}"))
    }
}

pub fn hash_pages(pages: &[PageBuf]) -> u64 {
    il1::xxh3(pages.as_flattened(), 0)
}

/// The reference ILV table of `ins` under `rc`, as object [`ID`].
pub fn ref_ilv(ins: &[In], rc: &RefCfg) -> RefIlv {
    assert!(!ins.is_empty(), "test bug: an empty table");
    let id = ID;
    let placed = place_entries(ins, rc);
    // The large region, in entry order.
    let mut large: Vec<PageBuf> = Vec::new();
    let mut dirs: Vec<(usize, usize)> = Vec::new();
    let mut es: Vec<Ent> = Vec::with_capacity(placed.len());
    for p in placed {
        let mut e = p.ent;
        if let Some(v) = p.large {
            let first = large.len() as u32;
            let (pages, (fp, len, check)) = large_extent(&v, first);
            let d = v.len().div_ceil(SEGMENT_SIZE).div_ceil(DIR_ENTRIES);
            dirs.push((large.len(), d));
            large.extend(pages);
            e.v = V::Large {
                first_page: fp,
                len,
                check,
            };
        }
        es.push(e);
    }
    let parts = partition(&es, rc);
    let pages_es: Vec<Vec<Ent>> = parts.iter().map(|(p, _, _)| p.clone()).collect();
    let (mut key_specs, vals, group_pages) = il2::place(&pages_es, rc.max_back);
    for (k, s) in key_specs.iter_mut().enumerate() {
        if s.has_run() {
            assert_eq!(
                usize::from(s.head),
                parts[k].1,
                "reference bug: key page {k}'s head (placement against partition)"
            );
        }
        s.lean = rc.lean;
        s.cont_next = k + 1 < pages_es.len() && pages_es[k + 1][0].same_key;
    }
    let seed = il1::seed_of(&id);
    let mut pages: Vec<Option<PageBuf>> = vec![None; group_pages as usize];
    let mut refs = Vec::with_capacity(key_specs.len());
    for s in &key_specs {
        let enc = il1::encode(s);
        let mut b = enc.page;
        for j in 0..enc.offs.rhash_count {
            let pg = s.covered_page(j);
            let v = vals
                .get(&pg)
                .unwrap_or_else(|| panic!("reference bug: covered page {pg} not placed"));
            il1::put64(&mut b, enc.offs.rhash_off + 8 * j, il1::xxh3(v, SEED_FILE));
        }
        il1::reseal(&mut b);
        let last = s.entries.last().expect("a key page has entries");
        refs.push(GroupRef {
            page: s.page_no,
            run: enc.offs.run_pages as u8,
            front: enc.offs.vheap_off.div_ceil(64) as u8,
            last_key: last.key.clone(),
            last_seq: last.seq,
        });
        pages[s.page_no as usize] = Some(b);
    }
    for (&no, b) in &vals {
        assert!(
            pages[no as usize].is_none(),
            "reference bug: page {no} twice"
        );
        pages[no as usize] = Some(*b);
    }
    let mut pages: Vec<PageBuf> = pages
        .into_iter()
        .enumerate()
        .map(|(i, p)| p.unwrap_or_else(|| panic!("reference bug: group page {i} not placed")))
        .collect();
    // The large region: directory pages sealed (page type 5).
    for (first, d) in &dirs {
        for j in 0..*d {
            let no = group_pages + (first + j) as u32;
            gref::seal_page(&mut large[first + j], &id, no, 5);
        }
    }
    let large_pages = large.len() as u32;
    pages.extend(large);

    // The filter.
    let keys: BTreeSet<Vec<u8>> = ins.iter().map(|e| e.key.clone()).collect();
    let nb = il2::default_blocks(keys.len());
    let blocks = il2::filter_blocks(&keys, nb);
    let filter_first = group_pages + large_pages;
    let fp = gref::encode_filter(&blocks, 1, filter_first, &id);
    let ppp = fp.len() as u32;
    pages.extend(fp);

    // The map.
    let records: Vec<il2::Rec> = key_specs.iter().map(il2::record_of).collect();
    let rec_bytes: Vec<Vec<u8>> = records.iter().map(il2::Rec::bytes).collect();
    let packed = il2::pack(&rec_bytes);
    let map_first = pages.len() as u32;
    let map_pages = packed.pages.len() as u32;
    pages.extend(il2::seal_map(&packed.pages, map_first, &id));

    // The index, under the writer's tie setting.
    let index_first = pages.len() as u32;
    let levels = gref::ref_index(&refs, &rc.runs(), index_first);
    for lv in &levels {
        for p in lv {
            assert_eq!(
                p.page_no as usize,
                pages.len(),
                "reference bug: index order"
            );
            pages.push(gref::encode_index_page(p, &id));
        }
    }
    let index_pages = pages.len() as u32 - index_first;

    // The footer.
    let smallest = ins[0].key.clone();
    let largest = ins[ins.len() - 1].key.clone();
    let mut run_value_bytes = 0u64;
    let mut large_value_bytes = 0u64;
    for e in &es {
        match &e.v {
            V::Run(v) => run_value_bytes += v.len() as u64,
            V::Large { len, .. } => large_value_bytes += u64::from(*len),
            _ => {}
        }
    }
    let footer = Footer {
        object_id: id.object_id,
        nonce: id.nonce,
        store_uuid: id.store_uuid,
        origin_shard: id.origin_shard,
        key_pages: key_specs.len() as u32,
        group_pages,
        large_first: group_pages,
        large_pages,
        filter_first,
        filter_pages_per_plane: ppp,
        filter_blocks: nb,
        filter_millibits_per_key: il2::MILLIBITS,
        filter_planes: 1,
        index_levels: levels.len() as u8,
        index_first,
        index_pages,
        index_root: index_first + index_pages - 1,
        entries: ins.len() as u64,
        distinct_keys: keys.len() as u64,
        tombstones: ins.iter().filter(|e| e.kind == Kind::Tombstone).count() as u64,
        min_seq: ins.iter().map(|e| e.seq).min().unwrap(),
        max_seq: ins.iter().map(|e| e.seq).max().unwrap(),
        raw_key_bytes: ins.iter().map(|e| e.key.len() as u64).sum(),
        raw_value_bytes: ins.iter().map(|e| e.value.len() as u64).sum(),
        tcp_len: common_prefix(&smallest, &largest) as u16,
        run_value_bytes,
        large_value_bytes,
        inline_max: rc.c as u16,
        old_inline_max: rc.o as u16,
        smallest,
        largest,
        rd: None,
        ilv_map_pages: map_pages,
        codec: Default::default(),
        form: Default::default(),
    };
    let raw = il2::footer_payload(&footer);
    let fno = pages.len() as u32;
    let mut fb = raw;
    gref::seal_page(&mut fb, &id, fno, il2::PAGE_TYPE_FOOTER);
    pages.push(fb);
    let _ = seed;
    RefIlv {
        pages,
        footer,
        key_specs,
        closed_by: parts.iter().map(|p| p.2).collect(),
        records,
        map_first,
        map_pages,
    }
}

// ───────────────────────────── engine builds ─────────────────────────────

/// A sink that records every `append_pages` call: `(pages in the call,
/// adds made before it)`, and whether `finish` had been called.
#[derive(Debug, Default)]
pub struct RecSink {
    pub pages: Vec<PageBuf>,
    /// `(pages, adds so far, during finish)` per call.
    pub calls: Vec<(usize, usize, bool)>,
    pub adds: Arc<Mutex<(usize, bool)>>,
}

impl PageSink for RecSink {
    fn append(&mut self, page: &PageBuf) -> gluon_storage::Result<()> {
        self.append_pages(std::slice::from_ref(page))
    }

    fn append_pages(&mut self, pages: &[PageBuf]) -> gluon_storage::Result<()> {
        let (adds, fin) = *self.adds.lock().unwrap();
        self.calls.push((pages.len(), adds, fin));
        self.pages.extend_from_slice(pages);
        Ok(())
    }

    fn finish(&mut self) -> gluon_storage::Result<()> {
        Ok(())
    }
}

/// A sink that hands pages over one at a time (the bytes must not depend
/// on the sink's write sizes).
#[derive(Debug, Default)]
pub struct OneByOne {
    pub pages: Vec<PageBuf>,
}

impl PageSink for OneByOne {
    fn append(&mut self, page: &PageBuf) -> gluon_storage::Result<()> {
        self.pages.push(*page);
        Ok(())
    }

    fn append_pages(&mut self, pages: &[PageBuf]) -> gluon_storage::Result<()> {
        for p in pages {
            self.append(p)?;
        }
        Ok(())
    }

    fn finish(&mut self) -> gluon_storage::Result<()> {
        Ok(())
    }
}

/// The engine's table of `ins` under `o`, as [`ID`], through [`MemSink`].
pub fn engine(ins: &[In], o: Table2Options, what: &str) -> Vec<PageBuf> {
    let mut b = Table2Builder::new(MemSink::default(), o, ID)
        .unwrap_or_else(|e| panic!("{what}: Table2Builder::new: {e}"));
    for (i, e) in ins.iter().enumerate() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{what}: add {i}: {err}"));
    }
    let (sink, meta) = b.finish().unwrap_or_else(|e| panic!("{what}: finish: {e}"));
    assert_eq!(sink.pages.len() as u32, meta.pages, "{what}: meta.pages");
    sink.pages
}

/// The engine's table of `ins` through a sink that takes one page per call.
pub fn engine_one_by_one(ins: &[In], o: Table2Options, what: &str) -> Vec<PageBuf> {
    let mut b = Table2Builder::new(OneByOne::default(), o, ID)
        .unwrap_or_else(|e| panic!("{what}: Table2Builder::new: {e}"));
    for (i, e) in ins.iter().enumerate() {
        b.add(&e.key, e.seq, e.kind, &e.value)
            .unwrap_or_else(|err| panic!("{what}: add {i}: {err}"));
    }
    b.finish()
        .unwrap_or_else(|e| panic!("{what}: finish: {e}"))
        .0
        .pages
}

/// Asserts the engine's pages equal the reference's, naming the first
/// differing page and byte.
#[track_caller]
pub fn assert_same(got: &[PageBuf], want: &RefIlv, what: &str) {
    let name = |p: usize| -> String {
        let p = p as u32;
        let f = &want.footer;
        if want.key_specs.iter().any(|s| s.page_no == p) {
            format!("key page {p}")
        } else if p < f.group_pages {
            format!("value page {p}")
        } else if p < f.filter_first {
            format!("large page {p}")
        } else if p < want.map_first {
            format!("filter page {p}")
        } else if p < f.index_first {
            format!("map page {p}")
        } else if p < f.index_first + f.index_pages {
            format!("index page {p}")
        } else {
            format!("footer page {p}")
        }
    };
    for (p, (a, b)) in got.iter().zip(&want.pages).enumerate() {
        if let Some(at) = a.iter().zip(b.iter()).position(|(x, y)| x != y) {
            panic!(
                "{what}: {} differs from the reference at byte {at:#05x}: got {:#04x}, want \
                 {:#04x} (reference: {} key pages, {} group pages, {} map pages; got {} pages, \
                 want {})",
                name(p),
                a[at],
                b[at],
                want.footer.key_pages,
                want.footer.group_pages,
                want.map_pages,
                got.len(),
                want.pages.len()
            );
        }
    }
    assert_eq!(
        got.len(),
        want.pages.len(),
        "{what}: page count (reference: {} key pages, {} group pages)",
        want.footer.key_pages,
        want.footer.group_pages
    );
}

// ───────────────────────────── the reference reader ─────────────────────────────

/// One entry as the reader decodes it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Got {
    pub key: Vec<u8>,
    pub seq: Seq,
    /// The kind code (0 inline, 1 tombstone, 3 large, 4 stream).
    pub code: u8,
    pub value: Vec<u8>,
    /// The logical key page holding it.
    pub page: u32,
    /// For a stream value: the logical pages its bytes lie in.
    pub value_pages: Vec<u32>,
}

/// One key page as the reader decodes it.
#[derive(Debug, Clone)]
pub struct KeyInfo {
    pub page: u32,
    pub base: u32,
    pub head: u32,
    pub covered: u32,
    pub run_pages: u32,
}

/// What the reader returns.
#[derive(Debug, Clone)]
pub struct Read {
    pub entries: Vec<Got>,
    pub keys: Vec<KeyInfo>,
    /// Value page -> the key pages that cover it.
    pub covering: BTreeMap<u32, Vec<u32>>,
    pub ilv_map_pages: u32,
    pub map_first: u32,
}

fn le16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// The footer flags and `ilv_map_pages` of a table (raw bytes).
pub fn footer_ilv(pages: &[PageBuf]) -> (u32, u32) {
    let f = pages.last().expect("a footer");
    (le32(f, F_FLAGS), le32(f, F_ILV_MAP_PAGES))
}

/// Reads every entry of the ILV table `pages` sealed under `seed`,
/// checking the rules of the module doc; `max_back` (the writer's) adds
/// the check `p − base ≤ max_back`. `Err` names the first broken rule.
pub fn ref_read(pages: &[PageBuf], seed: u64, max_back: Option<u32>) -> Result<Read, String> {
    let n_pages = pages.len();
    if n_pages < 2 {
        return Err("fewer than 2 pages".into());
    }
    let f = &pages[n_pages - 1];
    let flags = le32(f, F_FLAGS);
    let map_pages = le32(f, F_ILV_MAP_PAGES);
    if flags & 2 == 0 {
        return Err(format!("footer flags {flags:#x}: no ILV_TABLE"));
    }
    let key_pages = le32(f, F_KEY_PAGES);
    if !(1..=key_pages).contains(&map_pages) {
        return Err(format!(
            "P2: ilv_map_pages {map_pages} for {key_pages} key pages"
        ));
    }
    let group_pages = le32(f, F_GROUP_PAGES);
    let large_first = le32(f, F_LARGE_FIRST);
    let index_first = le32(f, F_INDEX_FIRST);
    let map_first = index_first - map_pages;
    let sealed = |p: usize| -> bool {
        let b = &pages[p];
        il1::xxh3(&b[..0xFF8], seed) == le64(b, 0xFF8)
    };
    let mut entries = Vec::new();
    let mut keys = Vec::new();
    let mut covering: BTreeMap<u32, Vec<u32>> = BTreeMap::new();
    let mut records: Vec<Vec<u8>> = Vec::new();
    // The end of the previous range: (last covered page, offset in it 1..=4096).
    let mut prev_end: Option<(u32, usize)> = None;
    // Value page -> (end of the last range in it, continued by a later range).
    let mut ends: BTreeMap<u32, (usize, bool)> = BTreeMap::new();
    let mut p = 0u32;
    for k in 0..key_pages {
        if p >= group_pages {
            return Err(format!(
                "tiling: key page {k} at {p}, past group_pages {group_pages}"
            ));
        }
        let pi = p as usize;
        let b = &pages[pi];
        if !sealed(pi) || b[0xFF4] != 1 || le32(b, 0xFF0) != p {
            return Err(format!("key page {p}: trailer"));
        }
        let hflags = le16(b, 0x02) as u16;
        if hflags & il1::FLAG_ILV == 0 {
            return Err(format!("I1: key page {p} without FLAG_ILV"));
        }
        let has_run = hflags & il1::HAS_RUN != 0;
        let n = le16(b, 0x04);
        let cp = le16(b, 0x06);
        let seq_w = usize::from(b[0x08]);
        let seq_off = le16(b, 0x0A);
        let vend_off = le16(b, 0x0C);
        let kheap_off = le16(b, 0x0E);
        let vheap_off = le16(b, 0x12);
        let run_pages = le16(b, 0x16) as u32;
        let seq_base = le64(b, 0x18);
        let rend_off = le16(b, 0x2C);
        let rhash_off = le16(b, 0x2E);
        let mut info = KeyInfo {
            page: p,
            base: 0,
            head: 0,
            covered: 0,
            run_pages,
        };
        // The range.
        let mut range: Vec<u8> = Vec::new();
        let mut cov_pages: Vec<u32> = Vec::new();
        if has_run {
            let ho = rend_off + 4 * n;
            let base = le32(b, ho);
            let head = le16(b, ho + 4);
            let reserved = le16(b, ho + 6);
            let rend_last = le32(b, rend_off + 4 * (n - 1)) as usize;
            if head >= PAGE || reserved != 0 {
                return Err(format!(
                    "I2: key page {p}: head {head}, reserved {reserved}"
                ));
            }
            let covered = (head + rend_last).div_ceil(PAGE);
            if !(1..=MAX_COVERED).contains(&covered) {
                return Err(format!("I2: key page {p}: covered {covered}"));
            }
            if head == 0 && base != p + 1 {
                return Err(format!("I2: key page {p}: head 0, base {base}"));
            }
            if head > 0 && !(1..=16).contains(&(p.wrapping_sub(base))) {
                return Err(format!("I2: key page {p}: head {head}, base {base}"));
            }
            if let Some(mb) = max_back
                && head > 0
                && p - base > mb
            {
                return Err(format!(
                    "max_back: key page {p} continues page {base}, more than {mb} back"
                ));
            }
            if run_pages as usize != covered - usize::from(head > 0) {
                return Err(format!(
                    "I2: key page {p}: run_pages {run_pages}, covered {covered}"
                ));
            }
            // Rule I6: the range continues where the one before it ended.
            if head > 0 {
                match prev_end {
                    Some((pg, off)) if pg == base && off == head && off < PAGE => {}
                    other => {
                        return Err(format!(
                            "I6: key page {p} continues {base}+{head}, the previous range ended at \
                             {other:?}"
                        ));
                    }
                }
                if let Some(e) = ends.get_mut(&base) {
                    e.1 = true;
                }
            }
            for j in 0..covered {
                let pg = if j == 0 {
                    base
                } else if head > 0 {
                    p + j as u32
                } else {
                    base + j as u32
                };
                if pg >= group_pages {
                    return Err(format!("I4: key page {p}: covered page {pg}"));
                }
                let want = le64(b, rhash_off + 8 * j);
                if il1::xxh3(&pages[pg as usize], SEED_FILE) != want {
                    return Err(format!("I5: key page {p}: rhash[{j}] against page {pg}"));
                }
                covering.entry(pg).or_default().push(p);
                cov_pages.push(pg);
                range.extend_from_slice(&pages[pg as usize]);
            }
            let total = head + rend_last;
            let last = cov_pages[covered - 1];
            let off = total - (covered - 1) * PAGE;
            prev_end = Some((last, off));
            ends.insert(last, (off, false));
            info.base = base;
            info.head = head as u32;
            info.covered = covered as u32;
        } else if run_pages != 0 {
            return Err(format!(
                "I2: key page {p}: run_pages {run_pages} without HAS_RUN"
            ));
        }
        // The entries.
        let head = info.head as usize;
        let mut pairs: Vec<(u8, u8)> = Vec::new();
        let own = |j: usize| if head > 0 { j } else { j + 1 };
        let mut kprev = cp;
        let mut vprev = 0usize;
        let mut rprev = 0usize;
        let prefix = b[kheap_off..kheap_off + cp].to_vec();
        for i in 0..n {
            let go = 0x80 + 128 * (i / 16);
            let li = i % 16;
            let h4 = &b[go + 4 * li..go + 4 * li + 4];
            let kb = b[go + 0x70 + li];
            let code = kb & 7;
            let valid = 4 - usize::from((kb >> 3) & 7).min(4);
            let kend = le16(b, go + 0x50 + 2 * li);
            let mut key = prefix.clone();
            // The stored head is the big-endian head with its top bit flipped, as a
            // little-endian i32.
            let h = (u32::from_le_bytes(h4.try_into().unwrap()) ^ 0x8000_0000).to_be_bytes();
            key.extend_from_slice(&h[..valid]);
            key.extend_from_slice(&b[kheap_off + kprev..kheap_off + kend]);
            kprev = kend;
            let seq = if seq_w == 0 {
                seq_base
            } else {
                let mut d = [0u8; 8];
                d[..seq_w].copy_from_slice(&b[seq_off + i * seq_w..seq_off + (i + 1) * seq_w]);
                seq_base + u64::from_le_bytes(d)
            };
            let vend = if vend_off == 0 {
                0
            } else {
                le16(b, vend_off + 2 * i)
            };
            let heap = b[vheap_off + vprev..vheap_off + vend].to_vec();
            vprev = vend;
            let rend = if has_run {
                le32(b, rend_off + 4 * i) as usize
            } else {
                0
            };
            let (value, vpages) = match code {
                0 => (heap, Vec::new()),
                1 => (Vec::new(), Vec::new()),
                3 => {
                    let first = le32(&heap, 0);
                    let len = le32(&heap, 4) as usize;
                    let segs = len.div_ceil(SEGMENT_SIZE);
                    let d = segs.div_ceil(DIR_ENTRIES) as u32;
                    // Segments are padded to whole pages: the value is
                    // contiguous only per segment.
                    let mut at = (large_first + first + d) as usize;
                    let mut v = Vec::with_capacity(len);
                    for s in 0..segs {
                        let sl = (len - s * SEGMENT_SIZE).min(SEGMENT_SIZE);
                        let np = sl.div_ceil(PAGE);
                        let bytes = pages
                            .get(at..at + np)
                            .ok_or_else(|| format!("key page {p}: large extent past the table"))?
                            .as_flattened();
                        v.extend_from_slice(&bytes[..sl]);
                        at += np;
                    }
                    (v, Vec::new())
                }
                4 => {
                    let (s, e) = (head + rprev, head + rend);
                    let vp: Vec<u32> = (s / PAGE..=(e - 1) / PAGE).map(|j| cov_pages[j]).collect();
                    let t = il1::tag_of(&key);
                    let carried = head > 0 && s / PAGE == 0;
                    let last = own((e - 1) / PAGE) as u8;
                    match pairs.iter_mut().find(|q| q.0 == t) {
                        Some(q) => {
                            q.1 = (q.1 & 0x80)
                                | if carried { 0x80 } else { 0 }
                                | (q.1 & 0x7F).max(last);
                        }
                        None => pairs.push((t, if carried { 0x80 } else { 0 } | last)),
                    }
                    (range[s..e].to_vec(), vp)
                }
                c => return Err(format!("key page {p}: entry {i} kind code {c}")),
            };
            rprev = rend;
            entries.push(Got {
                key,
                seq,
                code,
                value,
                page: p,
                value_pages: vpages,
            });
        }
        // Rule M7: the map record this key page gives.
        let rec = if !has_run {
            il2::Rec::Zero
        } else if pairs.len() > 254 {
            il2::Rec::Unlisted
        } else {
            il2::Rec::Listed {
                d: if head > 0 { (p - info.base) as u8 } else { 0 },
                pairs,
            }
        };
        records.push(rec.bytes());
        keys.push(info);
        p += 1 + run_pages;
    }
    if p != group_pages {
        return Err(format!(
            "tiling: the key pages end at {p}, group_pages {group_pages}"
        ));
    }
    // Rule I7: a page's bytes after its last value are zero.
    for (&pg, &(end, continued)) in &ends {
        if !continued && end < PAGE && pages[pg as usize][end..].iter().any(|&x| x != 0) {
            return Err(format!("I7: page {pg}: non-zero pad after byte {end}"));
        }
    }
    // Rule M7: the greedy packing of the recomputed records equals the section.
    let packed = il2::pack(&records);
    if packed.pages.len() as u32 != map_pages {
        return Err(format!(
            "M7: {} map pages recomputed, {map_pages} in the footer",
            packed.pages.len()
        ));
    }
    for (i, want) in packed.pages.iter().enumerate() {
        let at = (map_first as usize) + i;
        let got = &pages[at];
        if let Some(x) = (0..PAYLOAD_END).find(|&x| got[x] != want[x]) {
            return Err(format!(
                "M7: map page {at} differs from the recomputed one at byte {x:#x}: {:#04x}, \
                 recomputed {:#04x}",
                got[x], want[x]
            ));
        }
        if !sealed(at) || got[0xFF4] != 10 {
            return Err(format!("M7: map page {at}: trailer"));
        }
    }
    Ok(Read {
        entries,
        keys,
        covering,
        ilv_map_pages: map_pages,
        map_first,
    })
}

/// [`ref_read`] of a table sealed under [`ID`], which must pass; and its
/// entries must be `ins` exactly.
#[track_caller]
pub fn read_back(pages: &[PageBuf], ins: &[In], max_back: u32, what: &str) -> Read {
    let r = ref_read(pages, il1::seed_of(&ID), Some(max_back))
        .unwrap_or_else(|e| panic!("{what}: the reference reader refuses the table: {e}"));
    assert_eq!(r.entries.len(), ins.len(), "{what}: entry count");
    for (i, (g, w)) in r.entries.iter().zip(ins).enumerate() {
        let want_code_tomb = w.kind == Kind::Tombstone;
        assert!(
            (&g.key, g.seq, g.code == 1, &g.value) == (&w.key, w.seq, want_code_tomb, &w.value),
            "{what}: entry {i}: got key {:?} seq {} code {} value {} B, want key {:?} seq {} \
             value {} B",
            String::from_utf8_lossy(&g.key),
            g.seq,
            g.code,
            g.value.len(),
            String::from_utf8_lossy(&w.key),
            w.seq,
            w.value.len()
        );
    }
    r
}

// ───────────────────────────── fixtures ─────────────────────────────

/// Key `i` of group `g` (the tie lever: with `tie_min_fill` 0 a key page closes at
/// each group of 16 keys, whose common prefix drops by more than 4 bytes at the next
/// group).
pub fn gkey(g: usize, i: usize) -> Vec<u8> {
    format!("g{g:04}/ilv3-fixture/e{i:02}").into_bytes()
}

/// A group of 16 entries: `runs[(i, len)]` puts a stream value of `len`
/// bytes at entry `i`; every other entry has a 1-byte inline value.
pub fn group(g: usize, runs: &[(usize, usize)], seq: &mut Seq, mix: &mut Mix) -> Vec<In> {
    (0..16)
        .map(|i| {
            *seq += 1;
            let len = runs.iter().find(|r| r.0 == i).map_or(1, |r| r.1);
            put(&gkey(g, i), *seq, mix.bytes(len))
        })
        .collect()
}

/// Groups `0..` built from a list of run specs (one per group).
pub fn groups(spec: &[Vec<(usize, usize)>], seed: u64) -> Vec<In> {
    let mut seq = 1000;
    let mut mix = Mix(seed);
    spec.iter()
        .enumerate()
        .flat_map(|(g, r)| group(g, r, &mut seq, &mut mix))
        .collect()
}

/// `n` groups with no out-of-line value.
pub fn inline_groups(n: usize) -> Vec<Vec<(usize, usize)>> {
    vec![Vec::new(); n]
}

/// A golden that [`check_golden`] does not check (the canaries').
pub const SKIP_GOLDEN: u64 = u64::MAX;

/// The golden check: the reference's hash must be `want` (checked in);
/// `GLUON_ILV3_BLESS=1` prints the hash instead of failing.
#[track_caller]
pub fn check_golden(name: &str, t: &RefIlv, want: u64) {
    if want == SKIP_GOLDEN {
        return;
    }
    let got = t.hash();
    if std::env::var_os("GLUON_ILV3_BLESS").is_some() {
        eprintln!("GOLDEN {name}: {got:#018x}");
        return;
    }
    assert_eq!(
        got, want,
        "{name}: the reference table's XXH3 is {got:#018x}, the checked-in golden {want:#018x}"
    );
}
