//! The reference writer for table v2 (slice 038), written from the spec and
//! independent of the implementation.
//!
//! - **Group and large regions:** G1's oracle (`oracle_region`), which G1
//!   and G2 check the page builder against.
//! - **Filter (`GF2`, design 03 §5.3):** `n_blocks = max(1,
//!   ceil(distinct_keys × millibits / 256,000))`; a key with hash `h =
//!   XXH3-64(key, SEED_TABLE)` sets, in block `((h >> 32) × n_blocks) >>
//!   32`, bit `(h as u32).wrapping_mul(SALT[i]) >> 27` of word `i`. With `P`
//!   planes a page holds `126 P` slots of `32 / P` bytes from `0x20`; plane
//!   `p` holds words `p × 8/P ..` of each block. Plane by plane.
//! - **Index (design 04 §1.6, design 03 §1.3):** level 0 has one entry per
//!   key page, `(last key, last seq, [run, front])`; each level is cut into
//!   pages by G1's close-rule oracle (rules 1 to 3 apply: no entry is a
//!   `RunValue`); level `k + 1` has one entry per page of level `k`, `(last
//!   key, last seq)`, empty value; the level with one page is the root.
//!   Each page is G1's key-page encoding with `kind = 1`, `ilevel`, `aux`
//!   and trailer `page_type` 2. `SAME_KEY` and `CONT_PREV`/`CONT_NEXT` are
//!   level-wide.
//! - **Footer:** the offsets of [`gluon_storage::table2::Footer`].

use std::cmp::Reverse;

use super::*;

/// `SEED_TABLE` of `coding.rs`.
pub const SEED_TABLE: u64 = u64::from_le_bytes(*b"GLNTABLE");

/// The `GF1` probe salts (design §6.5, Parquet's split-block filter).
pub const SALT: [u32; 8] = [
    0x47b6_137b,
    0x4497_4d91,
    0x8824_ad5b,
    0xa2b7_289d,
    0x7054_95c7,
    0x2df1_424b,
    0x9efc_4947,
    0x5c6b_fb31,
];

// ───────────────────────────── filter ─────────────────────────────

/// `max(1, ceil(n_keys × millibits / 256,000))`.
pub fn ref_filter_blocks(n_keys: u64, millibits: u32) -> u32 {
    let bits = u128::from(n_keys) * u128::from(millibits);
    u32::try_from(bits.div_ceil(256_000).max(1)).expect("filter blocks fit u32")
}

/// The filter's blocks (8 words each) over the model's distinct keys.
pub fn ref_filter(model: &Model, millibits: u32) -> Vec<[u32; 8]> {
    let nb = ref_filter_blocks(model.0.len() as u64, millibits);
    let mut blocks = vec![[0u32; 8]; nb as usize];
    for k in model.0.keys() {
        let h = xxh3(k, SEED_TABLE);
        let b = (((h >> 32) * u64::from(nb)) >> 32) as usize;
        for (i, salt) in SALT.iter().enumerate() {
            blocks[b][i] |= 1u32 << ((h as u32).wrapping_mul(*salt) >> 27);
        }
    }
    blocks
}

/// `ceil(n_blocks / (126 × planes))`.
pub fn pages_per_plane(n_blocks: u32, planes: u8) -> u32 {
    n_blocks.div_ceil(126 * u32::from(planes))
}

/// One `GF2` page: plane `plane` of `planes`, page `q` of the plane, at
/// logical page `page_no`. Not sealed.
pub fn encode_filter_page_raw(blocks: &[[u32; 8]], planes: u8, plane: u8, q: u32) -> PageBuf {
    let n_blocks = blocks.len() as u32;
    let s = 126 * u32::from(planes);
    let first = q * s;
    let slots = s.min(n_blocks - first);
    let words = 8 / usize::from(planes);
    let mut b = [0u8; PAGE_SIZE];
    b[0] = 0x02;
    b[1] = 0x01;
    b[2] = planes;
    b[3] = plane;
    put32(&mut b, 4, n_blocks);
    put32(&mut b, 8, first);
    put16(&mut b, 0x0C, slots as u16);
    for sl in 0..slots as usize {
        let blk = &blocks[first as usize + sl];
        for w in 0..words {
            let at = 0x20 + sl * 4 * words + 4 * w;
            put32(&mut b, at, blk[usize::from(plane) * words + w]);
        }
    }
    b
}

/// Writes the common trailer and seals the page under `id`'s seed.
pub fn seal_page(b: &mut PageBuf, id: &ObjectIdentity, page_no: u32, page_type: u8) {
    put64(b, 0xFE8, id.object_id);
    put32(b, 0xFF0, page_no);
    b[0xFF4] = page_type;
    b[0xFF5] = 0;
    put16(b, 0xFF6, 0);
    reseal(b, seed_of(id));
}

/// Every filter page, plane by plane, from logical page `first`.
pub fn encode_filter(
    blocks: &[[u32; 8]],
    planes: u8,
    first: u32,
    id: &ObjectIdentity,
) -> Vec<PageBuf> {
    let ppp = pages_per_plane(blocks.len() as u32, planes);
    let mut out = Vec::new();
    for p in 0..planes {
        for q in 0..ppp {
            let mut b = encode_filter_page_raw(blocks, planes, p, q);
            let no = first + u32::from(p) * ppp + q;
            seal_page(&mut b, id, no, PAGE_TYPE_FILTER);
            out.push(b);
        }
    }
    out
}

// ───────────────────────────── index ─────────────────────────────

/// One index page as the reference lays it out.
#[derive(Debug, Clone)]
pub struct RefIndexPage {
    pub page_no: u32,
    pub level: u8,
    pub aux: u32,
    /// `vk` Inline; `value` is `[run, front]` at level 0, empty above.
    pub entries: Vec<OEntry>,
    pub cont_next: bool,
}

/// Encodes one index page (G1's key-page encoding, then `kind = 1`,
/// `ilevel`, `aux`, `page_type` 2) and seals it.
pub fn encode_index_page(p: &RefIndexPage, id: &ObjectIdentity) -> PageBuf {
    let seed = seed_of(id);
    let (mut b, run) = encode_key_page(&p.entries, p.cont_next, p.page_no, id.object_id, seed);
    assert!(run.is_empty(), "reference bug: an index page with a run");
    b[0x01] = 1;
    b[0x09] = p.level;
    put32(&mut b, 0x28, p.aux);
    seal_page(&mut b, id, p.page_no, PAGE_TYPE_INDEX);
    b
}

fn index_entry(key: &[u8], seq: Seq, same_key: bool, value: Vec<u8>) -> OEntry {
    OEntry {
        key: key.to_vec(),
        seq,
        vk: ValueKind::Inline,
        same_key,
        value,
        large_ref: None,
    }
}

/// Index level 0's entries for a group region's refs.
pub fn level0_entries(refs: &[GroupRef]) -> Vec<OEntry> {
    refs.iter()
        .enumerate()
        .map(|(i, r)| {
            let same = i > 0 && refs[i - 1].last_key == r.last_key;
            index_entry(&r.last_key, r.last_seq, same, vec![r.run, r.front])
        })
        .collect()
}

/// Every index level, from logical page `first`: level 0 first.
///
/// Slice 060: index pages never take `NO_VEND` (§3: bit 8 stays invalid on
/// them), so they are partitioned and encoded with `lean_pages` off
/// whatever `c` says.
pub fn ref_index(refs: &[GroupRef], c: &BuilderConfig, first: u32) -> Vec<Vec<RefIndexPage>> {
    let c = &BuilderConfig {
        lean_pages: false,
        ..*c
    };
    let mut entries = level0_entries(refs);
    let mut children: Vec<u32> = refs.iter().map(|r| r.page).collect();
    let mut next = first;
    let mut levels: Vec<Vec<RefIndexPage>> = Vec::new();
    loop {
        let level = levels.len() as u8;
        let (parts, _) = oracle_partition(&entries, c);
        let mut pages = Vec::new();
        for (j, r) in parts.iter().enumerate() {
            pages.push(RefIndexPage {
                page_no: next + j as u32,
                level,
                aux: children[r.start],
                entries: entries[r.clone()].to_vec(),
                cont_next: j + 1 < parts.len() && entries[r.end].same_key,
            });
        }
        next += parts.len() as u32;
        let done = pages.len() == 1;
        if !done {
            entries = pages
                .iter()
                .enumerate()
                .map(|(j, p)| {
                    let last = p.entries.last().expect("an index page has entries");
                    let same = j > 0 && pages[j - 1].entries.last().unwrap().key == last.key;
                    index_entry(&last.key, last.seq, same, Vec::new())
                })
                .collect();
            children = pages.iter().map(|p| p.page_no).collect();
        }
        levels.push(pages);
        if done {
            return levels;
        }
    }
}

// ───────────────────────────── footer ─────────────────────────────

/// Encodes `f` as the footer page at `page_no`, sealed under `id`.
pub fn encode_footer(f: &Footer, page_no: u32, id: &ObjectIdentity) -> PageBuf {
    let mut b = encode_footer_raw(f);
    seal_page(&mut b, id, page_no, PAGE_TYPE_FOOTER);
    b
}

/// The footer's payload, not sealed.
pub fn encode_footer_raw(f: &Footer) -> PageBuf {
    let mut b = [0u8; PAGE_SIZE];
    b[0..8].copy_from_slice(b"GLUONTB2");
    put32(&mut b, 0x08, 2);
    // Slice 049a: flag bit 0 and the `rd_*` fields only when `rd` is
    // `Some`, so a footer without them is byte-identical.
    put32(&mut b, 0x0C, u32::from(f.rd.is_some()));
    put64(&mut b, 0x10, f.object_id);
    put64(&mut b, 0x18, f.nonce);
    b[0x20..0x30].copy_from_slice(&f.store_uuid);
    put32(&mut b, 0x30, f.origin_shard);
    put32(&mut b, 0x34, f.key_pages);
    put32(&mut b, 0x38, f.group_pages);
    put32(&mut b, 0x3C, f.large_first);
    put32(&mut b, 0x40, f.large_pages);
    // 0x44 window_first, 0x48 window_pages, 0x4C window_keys: zero.
    put32(&mut b, 0x50, f.filter_first);
    put32(&mut b, 0x54, f.filter_pages_per_plane);
    put32(&mut b, 0x58, f.filter_blocks);
    put32(&mut b, 0x5C, f.filter_millibits_per_key);
    b[0x60] = f.filter_planes;
    b[0x61] = 1;
    b[0x62] = f.index_levels;
    put32(&mut b, 0x64, f.index_first);
    put32(&mut b, 0x68, f.index_pages);
    put32(&mut b, 0x6C, f.index_root);
    put64(&mut b, 0x70, f.entries);
    put64(&mut b, 0x78, f.distinct_keys);
    put64(&mut b, 0x80, f.tombstones);
    put64(&mut b, 0x88, f.min_seq);
    put64(&mut b, 0x90, f.max_seq);
    put64(&mut b, 0x98, f.raw_key_bytes);
    put64(&mut b, 0xA0, f.raw_value_bytes);
    put16(&mut b, 0xA8, f.smallest.len() as u16);
    put16(&mut b, 0xAA, f.largest.len() as u16);
    put16(&mut b, 0xAC, f.tcp_len);
    put64(&mut b, 0xB0, f.run_value_bytes);
    put64(&mut b, 0xB8, f.large_value_bytes);
    put16(&mut b, 0xC0, f.inline_max);
    put16(&mut b, 0xC2, f.old_inline_max);
    if let Some(rd) = &f.rd {
        put32(&mut b, 0xC4, rd.pages);
        put32(&mut b, 0xC8, rd.fragments);
        put32(&mut b, 0xCC, rd.seqs);
        put64(&mut b, 0xD0, rd.min_seq);
        put64(&mut b, 0xD8, rd.max_seq);
        put64(&mut b, 0xE0, rd.key_bytes);
    }
    b[0x100..0x100 + f.smallest.len()].copy_from_slice(&f.smallest);
    b[0x500..0x500 + f.largest.len()].copy_from_slice(&f.largest);
    b
}

// ───────────────────────────── the whole table ─────────────────────────────

/// A table as the reference writes it, with its parts.
#[derive(Debug)]
pub struct RefTable {
    pub id: ObjectIdentity,
    pub config: BuilderConfig,
    pub pages: Vec<PageBuf>,
    pub region: OracleRegion,
    pub filter: Vec<[u32; 8]>,
    pub levels: Vec<Vec<RefIndexPage>>,
    pub footer: Footer,
}

impl RefTable {
    pub fn n_pages(&self) -> u32 {
        self.pages.len() as u32
    }

    /// The footer's logical page.
    pub fn footer_page(&self) -> u32 {
        self.n_pages() - 1
    }

    /// Re-encodes every index page and the footer from the parts (after a
    /// test changed them) into `pages`.
    pub fn reencode_index_and_footer(&mut self) {
        for lv in &self.levels {
            for p in lv {
                self.pages[p.page_no as usize] = encode_index_page(p, &self.id);
            }
        }
        let fp = self.footer_page();
        self.pages[fp as usize] = encode_footer(&self.footer, fp, &self.id);
    }

    /// Reseals page `p` (any type with a trailer) after a byte change.
    pub fn reseal(&mut self, p: u32) {
        reseal(&mut self.pages[p as usize], seed_of(&self.id));
    }
}

/// The reference table for `model` under `o`, for `id`, with the filter
/// written in `planes` planes (the writer emits 1; readers accept 1, 2
/// and 4).
pub fn ref_table(model: &Model, o: &Table2Options, id: ObjectIdentity, planes: u8) -> RefTable {
    let c = o.groups;
    let region = oracle_region(model, &c, id);
    let mut pages: Vec<PageBuf> = region.pages.clone();
    let filter = ref_filter(model, o.filter_millibits_per_key);
    let filter_first = region.group_pages + region.large_pages;
    let fpages = encode_filter(&filter, planes, filter_first, &id);
    let ppp = pages_per_plane(filter.len() as u32, planes);
    pages.extend(fpages);
    let index_first = pages.len() as u32;
    let levels = ref_index(&region.refs, &c, index_first);
    for lv in &levels {
        for p in lv {
            assert_eq!(
                p.page_no as usize,
                pages.len(),
                "reference bug: index order"
            );
            pages.push(encode_index_page(p, &id));
        }
    }
    let index_pages = pages.len() as u32 - index_first;
    let es = model.entries();
    let smallest = es[0].key.clone();
    let largest = es[es.len() - 1].key.clone();
    let mut run_value_bytes = 0u64;
    let mut large_value_bytes = 0u64;
    for e in &region.entries {
        match e.vk {
            ValueKind::Run => run_value_bytes += e.value.len() as u64,
            ValueKind::Large => large_value_bytes += e.value.len() as u64,
            _ => {}
        }
    }
    let footer = Footer {
        object_id: id.object_id,
        nonce: id.nonce,
        store_uuid: id.store_uuid,
        origin_shard: id.origin_shard,
        key_pages: region.key_pages,
        group_pages: region.group_pages,
        large_first: region.group_pages,
        large_pages: region.large_pages,
        filter_first,
        filter_pages_per_plane: ppp,
        filter_blocks: filter.len() as u32,
        filter_millibits_per_key: o.filter_millibits_per_key,
        filter_planes: planes,
        index_levels: levels.len() as u8,
        index_first,
        index_pages,
        index_root: index_first + index_pages - 1,
        entries: es.len() as u64,
        distinct_keys: model.0.len() as u64,
        tombstones: es.iter().filter(|e| e.kind == Kind::Tombstone).count() as u64,
        min_seq: es.iter().map(|e| e.seq).min().unwrap(),
        max_seq: es.iter().map(|e| e.seq).max().unwrap(),
        raw_key_bytes: es.iter().map(|e| e.key.len() as u64).sum(),
        raw_value_bytes: es.iter().map(|e| e.value.len() as u64).sum(),
        tcp_len: common_prefix(&smallest, &largest) as u16,
        run_value_bytes,
        large_value_bytes,
        inline_max: c.inline_max as u16,
        old_inline_max: c.old_inline_max as u16,
        smallest,
        largest,
        rd: None,
        ilv_map_pages: 0,
        codec: Default::default(),
    };
    let fp = pages.len() as u32;
    pages.push(encode_footer(&footer, fp, &id));
    RefTable {
        id,
        config: c,
        pages,
        region,
        filter,
        levels,
        footer,
    }
}

/// Names the section of logical page `p` of `t`.
pub fn section_of(t: &RefTable, p: u32) -> String {
    let f = &t.footer;
    let key_pages: Vec<u32> = t.region.refs.iter().map(|r| r.page).collect();
    if p < f.group_pages {
        if key_pages.contains(&p) {
            format!("key page {p}")
        } else {
            format!("run page {p}")
        }
    } else if p < f.filter_first {
        format!("large page {p}")
    } else if p < f.index_first {
        format!("filter page {p}")
    } else if p < f.index_first + f.index_pages {
        format!("index page {p}")
    } else {
        format!("footer page {p}")
    }
}

/// Asserts `got` equals the reference table page for page, naming the first
/// difference.
#[track_caller]
pub fn assert_table_eq(got: &[PageBuf], want: &RefTable, ctx: &str) {
    assert_eq!(
        got.len(),
        want.pages.len(),
        "{ctx}: page count (reference: key {} group {} large {} filter {}x{} index {} levels {})",
        want.footer.key_pages,
        want.footer.group_pages,
        want.footer.large_pages,
        want.footer.filter_planes,
        want.footer.filter_pages_per_plane,
        want.footer.index_pages,
        want.footer.index_levels
    );
    for (p, (a, b)) in got.iter().zip(&want.pages).enumerate() {
        if let Some(at) = a.iter().zip(b.iter()).position(|(x, y)| x != y) {
            panic!(
                "{ctx}: {} differs from the reference at byte {at:#05x}: got {:#04x}, want {:#04x}",
                section_of(want, p as u32),
                a[at],
                b[at]
            );
        }
    }
}

/// The level 0 index page holding key page ordinal `ord`, and the entry's
/// index in it.
pub fn level0_slot(t: &RefTable, ord: usize) -> (usize, usize) {
    let mut base = 0;
    for (j, p) in t.levels[0].iter().enumerate() {
        if ord < base + p.entries.len() {
            return (j, ord - base);
        }
        base += p.entries.len();
    }
    panic!("test bug: ordinal {ord} past level 0");
}

/// The newest versions of the model, for snapshot reads: `(key, seq)` pairs.
pub fn versions_of(model: &Model) -> Vec<(Vec<u8>, Seq)> {
    model
        .0
        .iter()
        .flat_map(|(k, vs)| vs.keys().map(move |Reverse(s)| (k.clone(), *s)))
        .collect()
}
