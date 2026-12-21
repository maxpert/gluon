//! Slice 042: the fixed page corpus of the verification microbenchmarks
//! (`tests/g42_bench.rs`, `tests/g42_steps.rs`). Built deterministically
//! from fixed seeds through the table builder (`g3a_util::build_pages`), so
//! the same bytes come out at any commit that writes the same format (the
//! digest printed with each corpus shows it). It uses only APIs that exist
//! at `main` `434e670`, so `g42_bench.rs` builds the A side there.
//!
//! Corpora (design 04 pages; 16-byte keys unless noted):
//!
//! - `kp100`: key pages of random 16-byte keys with 100-byte inline values
//!   (`C` = 512, `O` = 0), one version each; and their table's index pages;
//! - `runs1500`: key-only pages whose values are 1.5 KB `RunValue`s
//!   (`C` = 512), with their run pages;
//! - `pv`: keys under a shared 19-byte prefix (`tenant007:entity00042:`
//!   then an 8-digit id), 1 to 3 versions each, 100-byte values inline at
//!   `C` = `O` = 512; and their table's index pages.

#![allow(dead_code)]

use crate::g3a_util::*;

/// One corpus: key pages (with their run pages), index pages and the
/// context to verify them under.
pub struct Corpus {
    pub name: &'static str,
    pub pages: Vec<PageBuf>,
    pub ctx: TableContext,
    /// Key page numbers.
    pub key_pages: Vec<u32>,
    /// `(page_no, level)` of every index page.
    pub index_pages: Vec<(u32, u8)>,
    /// `(key page, j)` of every run page: page `key + 1 + j`.
    pub run_pages: Vec<(u32, u32)>,
    pub footer: Footer,
    /// Every distinct user key, sorted.
    pub keys: Vec<Vec<u8>>,
}

impl Corpus {
    /// XXH3 of every page, in order: equal at A and B.
    pub fn digest(&self) -> u64 {
        let mut all = Vec::with_capacity(self.pages.len() * PAGE_SIZE);
        for p in &self.pages {
            all.extend_from_slice(p);
        }
        xxh3(&all, 0)
    }

    pub fn index_ctx(&self) -> IndexContext {
        let f = &self.footer;
        IndexContext {
            object_id: ID.object_id,
            seed: seed_of(&ID),
            group_pages: f.group_pages,
            index_first: f.index_first,
            index_pages: f.index_pages,
            index_levels: f.index_levels,
        }
    }
}

fn corpus(name: &'static str, m: &Model, c: usize, o: usize) -> Corpus {
    let (pages, meta) = build_pages(m, &topts_co(c, o), ID, scalar(), name);
    let f = meta.footer;
    let ctx = TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(c, o),
        group_pages: f.group_pages,
        large_pages: f.large_pages,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    };
    let key_pages = key_page_numbers(&pages, f.group_pages);
    let mut run_pages = Vec::new();
    for &p in &key_pages {
        for j in 0..hdr(&pages[p as usize]).run_pages as u32 {
            run_pages.push((p, j));
        }
    }
    let index_pages = (f.index_first..f.index_first + f.index_pages)
        .map(|p| (p, pages[p as usize][0x09]))
        .collect();
    let keys = m.0.keys().cloned().collect();
    Corpus {
        name,
        pages,
        ctx,
        key_pages,
        index_pages,
        run_pages,
        footer: f,
        keys,
    }
}

/// `n` random 16-byte keys, one version each, values of `len` bytes.
fn random16(seed: u64, n: usize, len: usize) -> Model {
    let mut rng = SimRng::new(seed);
    let mut m = Model::default();
    let mut seq = 1_000_000;
    while m.len() < n {
        let k = random_bytes(&mut rng, 16);
        if m.0.contains_key(&k) {
            continue;
        }
        seq += 1;
        m.put(&k, seq, Kind::Value, &value_bytes(&mut rng, len));
    }
    m
}

/// Keys under one shared prefix, 1 to 3 versions each, 100-byte values.
fn prefix_versions(seed: u64, n: usize) -> Model {
    let mut rng = SimRng::new(seed);
    let mut m = Model::default();
    let mut seq = 5_000_000;
    let mut i = 0u64;
    while m.len() < n {
        i += 1 + rng.below(5);
        let k = format!("tenant007:entity00042:{i:08}").into_bytes();
        let versions = 1 + rng.below(3);
        for _ in 0..versions {
            seq += 1;
            m.put(&k, seq, Kind::Value, &value_bytes(&mut rng, 100));
        }
    }
    m
}

pub fn kp100() -> Corpus {
    corpus("kp100", &random16(0x0042_B001, 20_000, 100), 512, 0)
}

pub fn runs1500() -> Corpus {
    corpus("runs1500", &random16(0x0042_B002, 3_000, 1500), 512, 0)
}

pub fn pv() -> Corpus {
    corpus("pv", &prefix_versions(0x0042_B003, 8_000), 512, 512)
}

pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}
