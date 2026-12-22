//! Shared support for the page-level tests `tests/g2_*.rs`. It builds on
//! `tests/g1_util` (included by each test file as `mod g1_util;`): the model,
//! the key shapes, the test oracle for the bytes (`oracle_region`) and the page
//! encoder.
//!
//! # The API under test (`gluon_storage::page`)
//!
//! ```text
//! GroupBuilder::with_kernels(BuilderConfig, ObjectIdentity, &'static Kernels)
//!     -> Result<GroupBuilder>                 the builder at one SIMD level
//! validate_key_page(&page, page_no, &TableContext, &'static Kernels) -> Result<()>
//!                                             full validation: parse_key_page's verdict
//! KeyPageView::parse_with_kernels(&page, page_no, &TableContext, &'static Kernels)
//!     -> Result<KeyPageView>                  the in-place reader
//! KeyPageView: len, page_no, flags, run_pages, run_len, all_run,
//!     entry(i) -> PageEntry, value(i) -> ValueLoc,
//!     seek(key) -> usize                      first entry with key >= needle
//!     find(key) -> Option<usize>              first entry with key == needle
//!     get(key, snapshot) -> Option<usize>     first entry with key == needle, seq <= snapshot
//!     wanted_pages(&[u64; 4]) -> u64          run pages the selected entries need
//!     verify_run_page(j, &run_page) -> Result<()>   checksum of 4,096 bytes
//! page::canary::Canary::{K2NoTieSearch, K3StopAtGroupEnd} (only under --cfg gluon_canary)
//! ```
//!
//! The oracle for every page-level answer is the scalar parser `parse_key_page`
//! and its decoded entries: a linear scan over them for the searches and the
//! wanted pages.
//!
//! Seeds: `GLUON_G2_SEED` replays one seed; otherwise `0..GLUON_G2_SEEDS`
//! (default per test). Every failure names its seed, case and level.

#![allow(dead_code, unused_imports)]

pub mod named;

use std::panic::{AssertUnwindSafe, catch_unwind};

pub use gluon_simd::{Kernels, SimdLevel};
pub use gluon_storage::page::{KeyPageView, validate_key_page};

use crate::g1_util::*;

// ───────────────────────────── levels and seeds ─────────────────────────────

/// Every level this CPU supports, scalar first.
pub fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap_or_else(|e| panic!("level {l}: {e}")))
        .collect()
}

pub fn scalar() -> &'static Kernels {
    Kernels::for_level(SimdLevel::Scalar).expect("scalar")
}

/// `GLUON_G2_SEED` replays one seed; otherwise `0..GLUON_G2_SEEDS`
/// (default `default`).
pub fn g2_seeds(default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_G2_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    (0..env_count("GLUON_G2_SEEDS", default)).collect()
}

/// Runs `f`, turning a panic into an error message (so a kernel panic is
/// reported with its context).
pub fn no_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| panic_text(e.as_ref()))
}

// ───────────────────────────── building ─────────────────────────────

/// Builds `model` under `c` for `id` with the kernels `k`.
pub fn build_at(
    model: &Model,
    c: &BuilderConfig,
    id: ObjectIdentity,
    k: &'static Kernels,
    ctx: &str,
) -> GroupRegion {
    let lv = k.level();
    let mut b = no_panic(|| GroupBuilder::with_kernels(*c, id, k))
        .unwrap_or_else(|p| panic!("{ctx}: level {lv}: with_kernels panicked: {p}"))
        .unwrap_or_else(|e| panic!("{ctx}: level {lv}: with_kernels: {e}"));
    for e in model.entries() {
        no_panic(|| b.add(&e.key, e.seq, e.kind, &e.value))
            .unwrap_or_else(|p| panic!("{ctx}: level {lv}: add panicked: {p}"))
            .unwrap_or_else(|err| panic!("{ctx}: level {lv}: add: {err}"));
    }
    no_panic(|| b.finish())
        .unwrap_or_else(|p| panic!("{ctx}: level {lv}: finish panicked: {p}"))
        .unwrap_or_else(|err| panic!("{ctx}: level {lv}: finish: {err}"))
}

/// One key page of a built region, with what the parser needs.
#[derive(Clone)]
pub struct KeyPageCase {
    pub name: String,
    pub page: PageBuf,
    pub page_no: u32,
    pub ctx: TableContext,
    /// The group's run pages, in order.
    pub run: Vec<PageBuf>,
}

/// Every key page of `r` (built under `c` for `ID`), named `name/p<page>`.
pub fn key_page_cases(name: &str, r: &GroupRegion, c: &BuilderConfig) -> Vec<KeyPageCase> {
    let ctx = ctx_of(r, c, ID);
    key_page_numbers(&r.pages, r.group_pages)
        .into_iter()
        .map(|p| {
            let rp = hdr(&r.pages[p as usize]).run_pages;
            KeyPageCase {
                name: format!("{name}/p{p}"),
                page: r.pages[p as usize],
                page_no: p,
                ctx,
                run: r.pages[p as usize + 1..p as usize + 1 + rp].to_vec(),
            }
        })
        .collect()
}

// ───────────────────────────── corpora ─────────────────────────────

/// Edge keys (as in `g1_differential.rs`): empty, `FF` bytes
/// of many lengths up to 1,024, zero bytes, shared prefixes, keys of 1 to 6
/// bytes (every head count).
pub fn edge_keys() -> Vec<Vec<u8>> {
    let mut ks: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00; 4],
        vec![0x00; 5],
        vec![0x01],
        vec![0x7F, 0xFF],
        vec![0x80],
    ];
    for n in [1usize, 2, 3, 4, 5, 8, 16, 17, 255, 1023, 1024] {
        ks.push(vec![0xFF; n]);
    }
    let mut k = vec![0xFF; 1023];
    k.push(0xFE);
    ks.push(k);
    for n in 1..=6 {
        ks.push(b"edge/abcdef"[..5 + n].to_vec());
    }
    for tail in [
        &b"a"[..],
        b"ab",
        b"abc",
        b"abcd",
        b"abcde",
        b"\xFF\xFF\xFF\xFF\xFF",
    ] {
        let mut k = b"shared/prefix/".to_vec();
        k.extend_from_slice(tail);
        ks.push(k);
    }
    for last in [0u8, 1, 0xFE, 0xFF] {
        let mut k = vec![b'L'; 1023];
        k.push(last);
        ks.push(k);
    }
    ks.sort();
    ks.dedup();
    ks
}

/// The edge lengths for `C`.
pub fn edge_lengths(c: usize) -> Vec<usize> {
    let mut v = vec![0, 1, c, c + 1, 2048, 2049, 4095, 4096, 4097, 65_536, 65_537];
    v.sort();
    v.dedup();
    v
}

/// Edge keys, each with a newest version and an older one of edge lengths,
/// and now and then a tombstone between (as `differential_edge_keys` in
/// `g1_differential.rs`).
pub fn edge_model(c: usize, o: usize) -> Model {
    let keys = edge_keys();
    let lens = edge_lengths(c);
    let mut rng = SimRng::new(0xED6E + c as u64 + o as u64);
    let mut m = Model::default();
    let mut seq = 1_000;
    for (i, k) in keys.iter().enumerate() {
        let newest = lens[i % lens.len()];
        let older = lens[(i * 7 + 3) % lens.len()];
        seq += 3;
        m.put(k, seq, Kind::Value, &value_bytes(&mut rng, newest));
        if i % 5 == 0 {
            m.put(k, seq - 1, Kind::Tombstone, &[]);
        }
        m.put(k, seq - 2, Kind::Value, &value_bytes(&mut rng, older));
    }
    m
}

/// 300 versions of one key across groups, between keys of 3 versions:
/// long `SAME_KEY` runs, `CONT_PREV` and `CONT_NEXT` pages.
pub fn versions_model(seed: u64) -> Model {
    let mut rng = SimRng::new(300 + seed);
    let mut m = Model::default();
    for k in [b"aaa".as_slice(), b"zzz"] {
        for v in 0..3u64 {
            m.put(k, 10 + v, Kind::Value, &value_bytes(&mut rng, 40));
        }
    }
    for v in 0..300u64 {
        let len = [0usize, 1, 100, 512, 513, 1500, 3000][(v % 7) as usize];
        if v % 29 == 0 {
            m.put(b"hot", 1_000 + v, Kind::Tombstone, &[]);
        } else {
            m.put(b"hot", 1_000 + v, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    m
}

/// A page whose middle keys tie on their four head bytes: `a`, then 100
/// keys `mXXX…` that differ only past the head, then `z`. `cp_len` is 0, so
/// the tie run is 100 entries over 7 groups.
pub fn long_tie_model() -> Model {
    let mut m = Model::default();
    let mut seq = 10;
    m.put(b"a", seq, Kind::Value, b"x");
    for i in 0..100u32 {
        seq += 1;
        let k = format!("mXXX{:05}", i * 7);
        m.put(k.as_bytes(), seq, Kind::Value, b"v");
        if i % 9 == 4 {
            // A few older versions inside the tie run.
            m.put(k.as_bytes(), seq - 5, Kind::Tombstone, &[]);
        }
    }
    seq += 1;
    m.put(b"z", seq, Kind::Value, b"y");
    m
}

/// A full page: 256 three-byte keys with empty values (rule 2 closes it).
pub fn dense_model() -> Model {
    let mut m = Model::default();
    for i in 0..300u32 {
        let k = [b'd', (i >> 8) as u8, i as u8];
        m.put(&k, 1 + u64::from(i), Kind::Value, &[]);
    }
    m
}

/// Values of exactly 65,536 bytes (a 64-page group) and values ending on
/// run-page boundaries.
pub fn run_edge_models() -> Vec<(String, Model)> {
    vec![
        (
            "64 run pages".into(),
            lens_model(&[65_536, 65_536, 65_536, 65_536, 1], 64),
        ),
        (
            "page boundaries".into(),
            lens_model(&[1000, 3096, 100, 3996, 8192, 0, 4096, 1], 9),
        ),
    ]
}

/// The search corpus: shape 3 at 16, 32 and 64 keys per entity at
/// `tie_min_fill` 0, 75 and 100 (`C` = 0); 300 versions of one key (`SAME_KEY`
/// runs, `CONT_PREV` and `CONT_NEXT` pages) at several `(C, O)`; a 100-entry
/// tie run; a full page of 256; edge keys; random models of each shape; run
/// edges. Each as `(name, model, config)`.
pub fn search_corpus(seed: u64) -> Vec<(String, Model, BuilderConfig)> {
    let mut out = Vec::new();
    for per in [16u64, 32, 64] {
        let m = entity_model(per, 2048 / per, 100);
        for tie in [0u8, 75, 100] {
            out.push((
                format!("entities {per}/entity tie {tie}"),
                m.clone(),
                cfg(0, 0, tie, 128, 2),
            ));
        }
    }
    for (c, o) in [(0usize, 0usize), (512, 512), (2048, 0)] {
        out.push((
            format!("300 versions (C, O) = ({c}, {o})"),
            versions_model(seed),
            cfg_co(c, o),
        ));
    }
    out.push(("long tie run".into(), long_tie_model(), cfg_co(0, 0)));
    out.push(("dense 256".into(), dense_model(), cfg_co(0, 0)));
    out.push((
        "edge keys C=1024".into(),
        edge_model(1024, 0),
        cfg_co(1024, 0),
    ));
    out.push(("edge keys C=0".into(), edge_model(0, 0), cfg_co(0, 0)));
    for shape in SHAPES {
        out.push((
            format!("random {shape:?} seed {seed}"),
            random_model(seed, shape, 300, 0, 0, false),
            cfg_co(0, 0),
        ));
        out.push((
            format!("random {shape:?} seed {seed} C=512"),
            random_model(seed + 1000, shape, 200, 512, 0, true),
            cfg_co(512, 0),
        ));
    }
    for (name, m) in run_edge_models() {
        out.push((name, m, cfg_co(0, 0)));
    }
    out
}

/// The entries `parse_key_page` decodes from a key page: the oracle.
pub fn decoded(c: &KeyPageCase) -> KeyPage {
    parse_key_page(&c.page, c.page_no, &c.ctx)
        .unwrap_or_else(|e| panic!("{}: parse_key_page rejects a built page: {e}", c.name))
}

/// The in-place view of a built page at level `k` (which must accept it).
pub fn view_at<'a>(c: &'a KeyPageCase, k: &'static Kernels) -> KeyPageView<'a> {
    no_panic(|| KeyPageView::parse_with_kernels(&c.page, c.page_no, &c.ctx, k))
        .unwrap_or_else(|p| {
            panic!(
                "{}: level {}: parse_with_kernels panicked: {p}",
                c.name,
                k.level()
            )
        })
        .unwrap_or_else(|e| {
            panic!(
                "{}: level {}: parse_with_kernels rejects a built page: {e}",
                c.name,
                k.level()
            )
        })
}

/// Probe keys for one page: every key in it, each key's neighbours (one
/// byte more, one less, the last byte stepped either way, `FF` bytes
/// appended), keys from elsewhere in the model, and the extremes (empty,
/// `00`, 1,100 bytes of `FF`).
pub fn probes(entries: &[PageEntry], others: &[Vec<u8>], rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![vec![], vec![0x00], vec![0xFF; 1100], vec![0xFF; 4]];
    let mut last: Option<&[u8]> = None;
    for e in entries {
        if last == Some(e.key.as_slice()) {
            continue;
        }
        last = Some(&e.key);
        let k = &e.key;
        out.push(k.clone());
        let mut more = k.clone();
        more.push(0x00);
        out.push(more);
        let mut ff = k.clone();
        ff.extend([0xFF; 3]);
        out.push(ff);
        if !k.is_empty() {
            out.push(k[..k.len() - 1].to_vec());
            let mut down = k.clone();
            let l = down.len() - 1;
            if down[l] > 0 {
                down[l] -= 1;
                down.extend([0xFF; 2]);
                out.push(down);
            }
            let mut up = k.clone();
            if up[l] < 0xFF {
                up[l] += 1;
                out.push(up);
            }
        }
    }
    for _ in 0..24 {
        if others.is_empty() {
            break;
        }
        out.push(others[rng.below(others.len() as u64) as usize].clone());
    }
    for _ in 0..4 {
        let n = rng.below(40) as usize;
        out.push(random_bytes(rng, n));
    }
    out
}

/// The oracle's seek: the first entry whose user key is `>= key`.
pub fn o_seek(es: &[PageEntry], key: &[u8]) -> usize {
    es.iter()
        .position(|e| e.key.as_slice() >= key)
        .unwrap_or(es.len())
}

/// The oracle's point search: the first entry whose user key equals `key`.
pub fn o_find(es: &[PageEntry], key: &[u8]) -> Option<usize> {
    es.iter().position(|e| e.key == key)
}

/// The oracle's point search at a snapshot.
pub fn o_get(es: &[PageEntry], key: &[u8], snap: Seq) -> Option<usize> {
    es.iter().position(|e| e.key == key && e.seq <= snap)
}

/// The oracle's wanted pages over decoded entries: each selected `RunValue`'s pages.
pub fn o_wanted(es: &[PageEntry], select: &[u64; 4]) -> u64 {
    let mut w = 0u64;
    for (i, e) in es.iter().enumerate() {
        if select[i / 64] >> (i % 64) & 1 == 0 {
            continue;
        }
        if let ValueLoc::Run { start, end } = e.value {
            for j in start / 4096..=(end - 1) / 4096 {
                w |= 1 << j;
            }
        }
    }
    w
}

/// Length of the longest run of equal stored heads in a page: the tie runs
/// the seek and the point search must cross.
pub fn longest_head_tie(page: &PageBuf) -> usize {
    let h = hdr(page);
    let head = |i: usize| {
        let at = 0x80 + 128 * (i / 16) + 4 * (i % 16);
        le32(page, at)
    };
    let (mut best, mut run) = (1usize, 1usize);
    for i in 1..h.n {
        if head(i) == head(i - 1) {
            run += 1;
            best = best.max(run);
        } else {
            run = 1;
        }
    }
    best
}
