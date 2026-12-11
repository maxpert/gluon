//! Spike P3: page groups (slice 027, design 04 §8 experiments V1, V2, V6;
//! results in `the design notes`).
//!
//! ```text
//! p3 [all|v1|v2|v6|tie|k1|k2|k3] [--v1-mib N] [--v2-mib N] [--v6-mib N]
//!    [--tie-mib N] [--k1-mib N] [--k2-mib N] [--k3-mib N] [--gets N]
//! ```
//!
//! Everything runs in memory over tables built by `gluon_lab::groups`: no
//! file is written. Output is Markdown tables on stdout, one per experiment,
//! then `raw` lines (one JSON object per cell).
//!
//! - **V1, space.** Useful bytes (key + value) over stored bytes (group and
//!   large regions) at values of 100 to 8,000 B, for design 03's three key
//!   shapes, at `C` = 1,024 and 2,048 (`O` = 0, every key has one version),
//!   against a computed `GB1`-style baseline: values up to 2,048 B inline,
//!   longer ones in an overflow extent padded to whole 4 KiB pages with a
//!   16-byte reference in the data page (design 03 §1.3, §1.4).
//! - **V2, reads per hit.** Cold-start uniform `get`s of 1,536-byte values
//!   over at least 1 GiB of logical data per key shape (random 24 B, design
//!   04 §1.4's model, and design 03's shapes 1 to 3), through
//!   `ColdReadModel` at budgets of 2, 5 and 10% of the logical bytes, for
//!   `C` = 1,024 and 2,048, with a sweep of the protected key-page share.
//! - **V6, old versions.** Space at `O` in {0, 64, 256, `C`} (`C` = 1,024)
//!   with 10, 30 and 50% of the entries old versions (a long snapshot pins
//!   them), and latest-snapshot reads per hit at budgets of 5, 30 and 60%
//!   as the gain proxy.
//! - **Tie sweep** (review finding 1). Shape 3 at 4 to 150 keys per entity,
//!   under each `TieMinFill` setting: V1's space at `C` = 1,024 and 0, and
//!   V2's reads per hit for 1,536-byte values.
//! - **K1-K3, key-only pages** (`C` = 0, decision "Key pages hold keys
//!   only"). Values of 16 B to 8,000 B, three key shapes. K1: space and
//!   key-page density against `C` = 1,024 and the `GB1` baseline. K2:
//!   reads per hit and key-page hits by budget and key share, against the
//!   same data inline, and the key pages fully resident. K3: scans of 10,
//!   100 and 1,000 entries with selective fetch, against reading whole
//!   groups and against `GB1`. K2 and K3 run at server NVMe's gap (1) and
//!   the M3's (4).
//!
//! Gaps follow design 03 §4.5: `g` counts the pages strictly between two
//! reads, so a cold key page and its run are one read when the run is at
//! most `g + 1` pages ([`model_gap`]).

use std::time::Instant;

use gluon_lab::groups::{
    CacheConfig, ColdReadModel, Cutoffs, FrameClass, GroupBuilder, GroupTable, Kind, PAGE_SIZE,
    PageCache, Reader, TieMinFill, ValueKind,
};
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;

const MIB: u64 = 1 << 20;
const OBJECT_ID: u64 = 0x0000_0000_0027_0001;
const NONCE: u64 = 0x5EED_0027_0000_0001;
/// The coalescing gap of the M3 (design 03 §1.7, §4.5): 4 pages.
const GAP_M3: u32 = 4;
/// The coalescing gap of server NVMe (design 03 §1.7): 1 page.
const GAP_NVME: u32 = 1;
/// The device gaps K2 and K3 report side by side.
const GAPS: [u32; 2] = [GAP_NVME, GAP_M3];

/// The model's `gap` for design 03 §4.5's device gap `g`, which counts the
/// pages strictly between two reads: a cold key page and its run are one
/// read when the run is at most `g + 1` pages (review round 2, M2).
fn model_gap(g: u32) -> u32 {
    CacheConfig::for_device_gap(0, 0, g).gap
}
/// Overflow cutoff of the baseline (design 03 §1.3).
const GB1_INLINE_MAX: usize = 2048;
/// The tie-rule setting the report recommends; K1-K3 use it.
const TIE_REC: TieMinFill = TieMinFill::AtLeast(75);
/// The tie-rule settings the review asked for.
const TIES: [TieMinFill; 4] = [
    TieMinFill::Always,
    TieMinFill::AtLeast(50),
    TieMinFill::AtLeast(75),
    TieMinFill::Off,
];
/// Keys per entity of the tie sweep.
const PERS: [u64; 12] = [4, 8, 11, 15, 16, 17, 20, 24, 32, 47, 64, 150];
/// Value sizes of K1-K3.
const K_LENS: [usize; 9] = [16, 64, 100, 256, 512, 1100, 1536, 4500, 8000];
/// Filter bits per key charged in the memory note (design 03's `GF2`
/// plane is 10 bits per key on disk).
const FILTER_BITS_PER_KEY: u64 = 10;
/// A placeholder configuration for building a model that `run_gets` resets.
const EMPTY_CACHE: CacheConfig = CacheConfig {
    budget_pages: 0,
    key_share_pages: 0,
    gap: 0,
};

fn tie_name(t: TieMinFill) -> String {
    match t {
        TieMinFill::Always => "always".to_string(),
        TieMinFill::AtLeast(p) => format!("{p}%"),
        TieMinFill::Off => "off".to_string(),
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let what = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .cloned()
        .unwrap_or_else(|| "all".to_string());
    let num = |name: &str, default: u64| -> u64 {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .map(|v| {
                v.parse()
                    .unwrap_or_else(|_| fail(&format!("{name} {v:?} is not a number")))
            })
            .unwrap_or(default)
    };
    let v1_mib = num("--v1-mib", 256);
    let v2_mib = num("--v2-mib", 1100);
    let v6_mib = num("--v6-mib", 256);
    let tie_mib = num("--tie-mib", 256);
    let k1_mib = num("--k1-mib", 128);
    let k2_mib = num("--k2-mib", 128);
    let k3_mib = num("--k3-mib", 128);
    let gets = num("--gets", 1_000_000);
    let t0 = Instant::now();
    match what.as_str() {
        "all" => {
            v1(v1_mib);
            v2(v2_mib, gets);
            v6(v6_mib, gets / 4);
            tie(tie_mib, gets / 4);
            k1(k1_mib);
            k2(k2_mib, gets / 4);
            k3(k3_mib);
        }
        "v1" => v1(v1_mib),
        "v2" => v2(v2_mib, gets),
        "v6" => v6(v6_mib, gets / 4),
        "tie" => tie(tie_mib, gets / 4),
        "k1" => k1(k1_mib),
        "k2" => k2(k2_mib, gets / 4),
        "k3" => k3(k3_mib),
        _ => fail(
            "usage: p3 [all|v1|v2|v6|tie|k1|k2|k3] [--v1-mib N] [--v2-mib N] [--v6-mib N] \
             [--tie-mib N] [--k1-mib N] [--k2-mib N] [--k3-mib N] [--gets N]",
        ),
    }
    println!("\ntotal wall time {:.1} s", t0.elapsed().as_secs_f64());
}

fn fail(msg: &str) -> ! {
    eprintln!("p3: {msg}");
    std::process::exit(2)
}

// ---------------------------------------------------------------------------
// Keys and values

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// Shape 1: random 16-byte keys.
    Random16,
    /// Shape 2: big-endian `2 (1000 + i)` and 8 zero bytes (16 B).
    Sequential,
    /// Shape 3: `tenantTTT:entityEEEEE:IIIIIIII` (30 B): 16 tenants, 1,000
    /// entities each, ids spaced by 3.
    TenantEntityId,
    /// Random 24-byte keys: design 04 §1.4's density model (24-byte keys)
    /// with no common prefix to compress, the densest-heap worst case.
    Random24,
}

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::Random16 => "1 random16",
            Shape::Sequential => "2 sequential16",
            Shape::TenantEntityId => "3 tenant30",
            Shape::Random24 => "random24",
        }
    }
}

/// `n` distinct keys of `shape`, sorted.
fn make_keys(shape: Shape, n: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut keys: Vec<Vec<u8>> = match shape {
        Shape::Random16 | Shape::Random24 => {
            let words = key_len(shape) / 8;
            let mut k = Vec::with_capacity(n + n / 64);
            while k.len() < n {
                let mut v = Vec::with_capacity(8 * words);
                for _ in 0..words {
                    v.extend_from_slice(&rng.next_u64().to_be_bytes());
                }
                k.push(v);
                if k.len() == n {
                    k.sort_unstable();
                    k.dedup();
                }
            }
            k
        }
        Shape::Sequential => (0..n as u64)
            .map(|i| {
                let mut k = (2 * (1000 + i)).to_be_bytes().to_vec();
                k.extend([0u8; 8]);
                k
            })
            .collect(),
        Shape::TenantEntityId => {
            let per = (n as u64).div_ceil(16 * 1000);
            let mut k = Vec::with_capacity(n);
            'outer: for t in 0..16u64 {
                for e in 0..1000u64 {
                    for j in 0..per {
                        if k.len() == n {
                            break 'outer;
                        }
                        k.push(format!("tenant{t:03}:entity{e:05}:{:08}", 3 * j).into_bytes());
                    }
                }
            }
            k
        }
    };
    keys.sort_unstable();
    keys
}

/// `n` shape-3 keys with `per` ids per entity (the last entity may hold
/// fewer), the entities spread evenly over 16 tenants; sorted.
fn entity_keys(n: usize, per: u64) -> Vec<Vec<u8>> {
    let entities = (n as u64).div_ceil(per);
    let per_tenant = entities.div_ceil(16);
    let mut k = Vec::with_capacity(n);
    'outer: for e in 0..entities {
        for j in 0..per {
            if k.len() == n {
                break 'outer;
            }
            k.push(
                format!(
                    "tenant{:03}:entity{:05}:{:08}",
                    e / per_tenant,
                    e % per_tenant,
                    3 * j
                )
                .into_bytes(),
            );
        }
    }
    k
}

/// Fence and filter memory of a table, in bytes: per key page its last key,
/// last seq (8), page (4), run and front (2); per entry `FILTER_BITS_PER_KEY`
/// filter bits. The cold-read model does not charge it to the budget.
fn index_bytes(t: &GroupTable, entries: u64) -> u64 {
    let fence: u64 = t.fence.iter().map(|g| g.last_key.len() as u64 + 14).sum();
    fence + entries * FILTER_BITS_PER_KEY / 8
}

fn key_len(shape: Shape) -> usize {
    match shape {
        Shape::Random16 | Shape::Sequential => 16,
        Shape::TenantEntityId => 30,
        Shape::Random24 => 24,
    }
}

/// Deterministic value bytes for `(key index, version)`.
fn fill_value(buf: &mut Vec<u8>, len: usize, i: u64, ver: u64) {
    buf.clear();
    let mut x = i
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(ver.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        | 1;
    while buf.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        buf.extend_from_slice(&x.to_le_bytes());
    }
    buf.truncate(len);
}

// ---------------------------------------------------------------------------
// Table statistics

#[derive(Debug, Clone, Copy, Default)]
struct Space {
    entries: u64,
    useful: u64,
    value_bytes: u64,
    key_pages: u64,
    group_pages: u64,
    large_pages: u64,
}

impl Space {
    fn of(t: &GroupTable, entries: u64, useful: u64, value_bytes: u64) -> Space {
        Space {
            entries,
            useful,
            value_bytes,
            key_pages: u64::from(t.meta.key_pages),
            group_pages: u64::from(t.meta.group_pages),
            large_pages: u64::from(t.meta.large_pages),
        }
    }

    fn stored(&self) -> u64 {
        (self.group_pages + self.large_pages) * PAGE_SIZE as u64
    }

    fn share(&self) -> f64 {
        self.useful as f64 / self.stored() as f64
    }

    fn run_pages(&self) -> u64 {
        self.group_pages - self.key_pages
    }
}

fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

fn cut(c: usize, o: usize) -> Cutoffs {
    Cutoffs::new(c, o).unwrap_or_else(|e| fail(&format!("Cutoffs::new({c}, {o}): {e}")))
}

/// Builds one version per key, all values of `len` bytes.
fn build_uniform(keys: &[Vec<u8>], len: usize, cutoffs: Cutoffs) -> (GroupTable, Space) {
    build_uniform_t(keys, len, cutoffs, TieMinFill::Always)
}

/// [`build_uniform`] under the tie-rule setting `tie`.
fn build_uniform_t(
    keys: &[Vec<u8>],
    len: usize,
    cutoffs: Cutoffs,
    tie: TieMinFill,
) -> (GroupTable, Space) {
    let mut b = GroupBuilder::new(cutoffs, OBJECT_ID, NONCE).with_tie_min_fill(tie);
    let mut v = Vec::with_capacity(len);
    let mut useful = 0u64;
    for (i, k) in keys.iter().enumerate() {
        fill_value(&mut v, len, i as u64, 0);
        b.add(k, 1_000_000 + i as u64, Kind::Value, &v)
            .unwrap_or_else(|e| fail(&format!("add: {e}")));
        useful += (k.len() + len) as u64;
    }
    let t = b.finish().unwrap_or_else(|e| fail(&format!("finish: {e}")));
    let s = Space::of(&t, keys.len() as u64, useful, (keys.len() * len) as u64);
    (t, s)
}

/// The `GB1`-style baseline, computed: values up to 2,048 B inline in 4 KiB
/// data pages; a longer value as a 16-byte reference in the data page plus
/// an overflow extent of `ceil(len / 4096)` pages. The data pages are packed
/// by the same builder at `C` = 2,048 (a group without a run is a design 03
/// data page, byte for byte apart from `prefix16`, which sits in reserved
/// header bytes), with each overflow value replaced by a 16-byte stand-in.
fn gb1_baseline(keys: &[Vec<u8>], len: usize) -> Space {
    let mut b = GroupBuilder::new(cut(GB1_INLINE_MAX, 0), OBJECT_ID, NONCE);
    let mut v = Vec::with_capacity(len);
    let overflow = len > GB1_INLINE_MAX;
    let mut useful = 0u64;
    for (i, k) in keys.iter().enumerate() {
        let stand_in = if overflow { 16 } else { len };
        fill_value(&mut v, stand_in, i as u64, 0);
        b.add(k, 1_000_000 + i as u64, Kind::Value, &v)
            .unwrap_or_else(|e| fail(&format!("add: {e}")));
        useful += (k.len() + len) as u64;
    }
    let t = b.finish().unwrap_or_else(|e| fail(&format!("finish: {e}")));
    let data_pages = u64::from(t.meta.group_pages);
    let overflow_pages = if overflow {
        keys.len() as u64 * len.div_ceil(PAGE_SIZE) as u64
    } else {
        0
    };
    Space {
        entries: keys.len() as u64,
        useful,
        value_bytes: (keys.len() * len) as u64,
        key_pages: data_pages,
        group_pages: data_pages,
        large_pages: overflow_pages,
    }
}

// ---------------------------------------------------------------------------
// V1

const V1_LENS: [usize; 7] = [100, 512, 1100, 1536, 2000, 4500, 8000];
const V1_SHAPES: [Shape; 3] = [Shape::Random16, Shape::Sequential, Shape::TenantEntityId];

fn v1(mib: u64) {
    let t0 = Instant::now();
    println!(
        "## V1: space, useful bytes over stored bytes ({mib} MiB of keys + values per cell)\n"
    );
    println!(
        "| value B | key shape | entries | GB1-style baseline | groups C=1,024 | groups C=2,048 | \
         entries per key page (C=1,024) | run pages per group (C=1,024) | key pages share (C=1,024) | \
         device B per value B: GB1 -> C=1,024 |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut raw = Vec::new();
    for &len in &V1_LENS {
        for &shape in &V1_SHAPES {
            let n = (mib * MIB).div_ceil((key_len(shape) + len) as u64) as usize;
            let keys = make_keys(shape, n, 0x0001_0000 + len as u64);
            let base = gb1_baseline(&keys, len);
            let (t, s1024) = build_uniform(&keys, len, cut(1024, 0));
            drop(t);
            let (t, s2048) = build_uniform(&keys, len, cut(2048, 0));
            drop(t);
            println!(
                "| {len} | {} | {} | {} | **{}** | {} | {:.1} | {:.1} | {} | {:.3} -> {:.3} |",
                shape.name(),
                s1024.entries,
                pct(base.share()),
                pct(s1024.share()),
                pct(s2048.share()),
                s1024.entries as f64 / s1024.key_pages as f64,
                s1024.run_pages() as f64 / s1024.key_pages as f64,
                pct(s1024.key_pages as f64 / (s1024.group_pages + s1024.large_pages) as f64),
                base.stored() as f64 / base.value_bytes as f64,
                s1024.stored() as f64 / s1024.value_bytes as f64,
            );
            for (name, s) in [("gb1", base), ("c1024", s1024), ("c2048", s2048)] {
                raw.push(format!(
                    "{{\"exp\":\"v1\",\"value\":{len},\"shape\":\"{}\",\"layout\":\"{name}\",\
                     \"entries\":{},\"useful\":{},\"value_bytes\":{},\"key_pages\":{},\
                     \"group_pages\":{},\"large_pages\":{},\"stored\":{},\"share\":{:.5}}}",
                    shape.name(),
                    s.entries,
                    s.useful,
                    s.value_bytes,
                    s.key_pages,
                    s.group_pages,
                    s.large_pages,
                    s.stored(),
                    s.share()
                ));
            }
        }
    }
    println!("\nV1 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

// ---------------------------------------------------------------------------
// V2

/// Checks a sample of `get`s through the reader against the generator.
fn spot_check(t: &GroupTable, keys: &[Vec<u8>], len: usize, samples: usize, seed: u64) {
    let r = Reader::open(&t.pages, t.meta).unwrap_or_else(|e| fail(&format!("open: {e}")));
    let mut rng = SimRng::new(seed);
    let mut v = Vec::new();
    for _ in 0..samples {
        let i = rng.below(keys.len() as u64) as usize;
        let got = r
            .get(&t.fence, &keys[i], MAX_SEQ)
            .unwrap_or_else(|e| fail(&format!("get: {e}")))
            .unwrap_or_else(|| fail("spot check: key missing"));
        fill_value(&mut v, len, i as u64, 0);
        if got.value != v {
            fail("spot check: wrong value");
        }
    }
}

fn v2(mib: u64, gets: u64) {
    let t0 = Instant::now();
    let len = 1536usize;
    println!(
        "## V2: device reads per hit, cold-start uniform gets of {len}-byte values\n\n\
         {mib} MiB of keys + values per key shape. Budgets are a share of those logical bytes, \
         in 4 KiB frames; the key share is a share of the budget. Gap g = {GAP_M3} pages (a cold \
         key page brings a run of up to g + 1 pages in the same read). \
         {gets} uniform gets per cell from a cold cache: \"all\" counts every get, \"steady\" \
         the second half. \"Index % of budget\": fence plus a {FILTER_BITS_PER_KEY}-bit-per-key \
         filter, which the model holds outside the budget (uncharged). C = 0 builds the same \
         table as C = 1,024 here: every 1,536-byte value is a run value under both.\n"
    );
    println!(
        "| key shape | C | table GiB | key pages | entries / key page | run pages / group | \
         budget | budget frames | key share | reads/hit (all) | reads/hit (steady) | \
         pages/hit (steady) | key-page hits (steady) | index % of budget |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut raw = Vec::new();
    for shape in [
        Shape::Random24,
        Shape::Random16,
        Shape::Sequential,
        Shape::TenantEntityId,
    ] {
        let n = (mib * MIB).div_ceil((key_len(shape) + len) as u64) as usize;
        let keys = make_keys(shape, n, 0x0002_0000);
        let logical = (n * (key_len(shape) + len)) as u64;
        for c in [1024usize, 2048] {
            let (t, s) = build_uniform(&keys, len, cut(c, 0));
            spot_check(&t, &keys, len, 2000, 0xC0FFEE + c as u64);
            let index = index_bytes(&t, s.entries);
            let mut model = ColdReadModel::new(&t, EMPTY_CACHE)
                .unwrap_or_else(|e| fail(&format!("model: {e}")));
            let table_gib = s.stored() as f64 / (1u64 << 30) as f64;
            let shares: &[u32] = if s.run_pages() == 0 {
                &[0]
            } else {
                &[0, 10, 25, 50, 75, 100]
            };
            for budget_pct in [2u64, 5, 10] {
                let budget = (logical * budget_pct / 100 / PAGE_SIZE as u64) as usize;
                for &share in shares {
                    let key_share = budget * share as usize / 100;
                    let cfg = CacheConfig {
                        budget_pages: budget,
                        key_share_pages: key_share,
                        gap: model_gap(GAP_M3),
                    };
                    let r = run_gets(&mut model, &keys, cfg, gets, 0x0002_0001 + budget_pct);
                    let index_pct = 100.0 * index as f64 / (budget * PAGE_SIZE) as f64;
                    println!(
                        "| {} | {c} | {table_gib:.2} | {} | {:.1} | {:.1} | {budget_pct}% | \
                         {budget} | {share}% | {:.3} | **{:.3}** | {:.2} | {} | {index_pct:.1}% |",
                        shape.name(),
                        s.key_pages,
                        s.entries as f64 / s.key_pages as f64,
                        s.run_pages() as f64 / s.key_pages as f64,
                        r.all_rph,
                        r.steady_rph,
                        r.steady_pph,
                        pct(r.steady_key_hits),
                    );
                    raw.push(format!(
                        "{{\"exp\":\"v2\",\"shape\":\"{}\",\"entries\":{n},\"logical\":{logical},\
                         \"c\":{c},\"budget_pct\":{budget_pct},\"budget_pages\":{budget},\
                         \"key_share_pct\":{share},\"gap\":{GAP_M3},\"gets\":{gets},\
                         \"key_pages\":{},\"group_pages\":{},\"reads_per_hit_all\":{:.5},\
                         \"reads_per_hit_steady\":{:.5},\"pages_per_hit_steady\":{:.5},\
                         \"key_page_hit_steady\":{:.5},\"index_bytes\":{index}}}",
                        shape.name(),
                        s.key_pages,
                        s.group_pages,
                        r.all_rph,
                        r.steady_rph,
                        r.steady_pph,
                        r.steady_key_hits
                    ));
                }
            }
        }
    }
    println!("\nV2 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

struct GetsResult {
    all_rph: f64,
    steady_rph: f64,
    steady_pph: f64,
    /// Share of steady-state gets whose key page was cached.
    steady_key_hits: f64,
}

/// Runs `gets` uniform gets from a cold cache of `cfg` (the model is reset
/// first, so one parse serves every cell of a table).
fn run_gets(
    m: &mut ColdReadModel<'_>,
    keys: &[Vec<u8>],
    cfg: CacheConfig,
    gets: u64,
    seed: u64,
) -> GetsResult {
    m.reset(cfg)
        .unwrap_or_else(|e| fail(&format!("model reset: {e}")));
    run_gets_warm(m, keys, gets, seed)
}

/// Runs `gets` uniform gets on the model as it is.
fn run_gets_warm(m: &mut ColdReadModel<'_>, keys: &[Vec<u8>], gets: u64, seed: u64) -> GetsResult {
    let mut rng = SimRng::new(seed);
    let half = gets / 2;
    let (mut reads, mut pages, mut hits, mut key_hits) = (0u64, 0u64, 0u64, 0u64);
    for g in 0..gets {
        let i = rng.below(keys.len() as u64) as usize;
        let before = m.key_page_cached_gets();
        let c = m
            .get(&keys[i])
            .unwrap_or_else(|e| fail(&format!("model get: {e}")));
        if g >= half {
            reads += u64::from(c.reads);
            pages += u64::from(c.pages);
            hits += u64::from(c.found);
            key_hits += m.key_page_cached_gets() - before;
        }
    }
    let s = m.stats();
    GetsResult {
        all_rph: s.reads_per_hit(),
        steady_rph: reads as f64 / hits.max(1) as f64,
        steady_pph: pages as f64 / hits.max(1) as f64,
        steady_key_hits: key_hits as f64 / (gets - half).max(1) as f64,
    }
}

// ---------------------------------------------------------------------------
// V6

#[derive(Debug, Clone, Copy)]
enum ValueMix {
    Fixed(usize),
    /// Uniform 16..=2,048 bytes.
    Mixed,
}

impl ValueMix {
    fn name(self) -> String {
        match self {
            ValueMix::Fixed(n) => format!("{n} B"),
            ValueMix::Mixed => "16-2,048 B uniform".to_string(),
        }
    }

    fn draw(self, rng: &mut SimRng) -> usize {
        match self {
            ValueMix::Fixed(n) => n,
            ValueMix::Mixed => 16 + rng.below(2048 - 16 + 1) as usize,
        }
    }

    fn mean(self) -> f64 {
        match self {
            ValueMix::Fixed(n) => n as f64,
            ValueMix::Mixed => (16.0 + 2048.0) / 2.0,
        }
    }
}

/// One key's versions: (seq, value length), newest first.
type Versions = Vec<(u64, usize)>;

/// The version mix: per key, a geometric number of old versions with mean
/// `f / (1 - f)`, so that old versions are a share `f` of the entries; old
/// versions spread over all keys, as a long snapshot under uniform updates
/// leaves them.
fn version_mix(nkeys: usize, f: f64, mix: ValueMix, seed: u64) -> Vec<Versions> {
    let mut rng = SimRng::new(seed);
    let m = f / (1.0 - f);
    let p_more = m / (1.0 + m);
    let p_ppm = (p_more * 1e6) as u64;
    (0..nkeys)
        .map(|_| {
            let mut old = 0usize;
            while rng.below(1_000_000) < p_ppm {
                old += 1;
            }
            let mut seq = 1_000_000_000 + rng.below(1 << 20);
            let mut vs = Vec::with_capacity(1 + old);
            for _ in 0..=old {
                vs.push((seq, mix.draw(&mut rng)));
                seq -= 1 + rng.below(1000);
            }
            vs
        })
        .collect()
}

fn build_versions(keys: &[Vec<u8>], vs: &[Versions], c: usize, o: usize) -> (GroupTable, Space) {
    let mut b = GroupBuilder::new(cut(c, o), OBJECT_ID, NONCE);
    let mut v = Vec::new();
    let (mut entries, mut useful, mut vbytes) = (0u64, 0u64, 0u64);
    for (i, (k, versions)) in keys.iter().zip(vs).enumerate() {
        for (j, &(seq, len)) in versions.iter().enumerate() {
            fill_value(&mut v, len, i as u64, j as u64);
            b.add(k, seq, Kind::Value, &v)
                .unwrap_or_else(|e| fail(&format!("add: {e}")));
            entries += 1;
            useful += (k.len() + len) as u64;
            vbytes += len as u64;
        }
    }
    let t = b.finish().unwrap_or_else(|e| fail(&format!("finish: {e}")));
    let s = Space::of(&t, entries, useful, vbytes);
    (t, s)
}

/// Pages a latest-snapshot scan of the whole table reads with selective
/// fetch (V5): every key page, plus each run page that holds a byte of a
/// newest version's run value. Read from the raw key pages: `n`, `rend_off`,
/// the `kinds` bytes and the `rend` column (design 04 §1.3).
fn latest_scan_pages(t: &GroupTable) -> u64 {
    let rd16 = |b: &[u8], at: usize| usize::from(u16::from_le_bytes([b[at], b[at + 1]]));
    let rd32 =
        |b: &[u8], at: usize| u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]]) as usize;
    let mut pages = 0u64;
    for g in &t.fence {
        pages += 1;
        if g.run == 0 {
            continue;
        }
        let b = t.pages[g.page as usize].bytes();
        let (n, rend_off) = (rd16(b, 0x04), rd16(b, 0x2C));
        let mut touched = 0u64;
        let mut prev = 0usize;
        for i in 0..n {
            let kb = b[0x80 + 128 * (i / 16) + 0x70 + i % 16];
            let end = rd32(b, rend_off + 4 * i);
            if kb & 0x07 == 4 && kb & 0x80 == 0 {
                for j in prev / PAGE_SIZE..=(end - 1) / PAGE_SIZE {
                    touched |= 1 << j;
                }
            }
            prev = end;
        }
        pages += u64::from(touched.count_ones());
    }
    pages
}

fn v6(mib: u64, gets: u64) {
    let t0 = Instant::now();
    let c = 1024usize;
    let shape = Shape::Random24;
    println!(
        "## V6: old versions, space at O in {{0, 64, 256, C}} with C = {c}\n\n\
         {mib} MiB of keys + values per cell (random 24-byte keys). Old versions per key are \
         geometric with mean f / (1 - f). \"Space\" is stored bytes over the O = C table's. \
         Gain proxies: pages a latest-snapshot full scan reads with selective fetch (key pages \
         plus run pages holding a newest run value), and latest-snapshot reads per hit over \
         {gets} uniform gets at budgets of 5, 30 and 60% of the logical bytes (key share 25%), \
         steady half, at gaps g = {GAP_M3} and {GAP_NVME}, and with the key page always read \
         alone (\"alone\"). A key-page miss at gap g reads and admits the whole group when its \
         run is at most g + 1 pages: a policy choice of the model (§4.5's coalescing), not of \
         the layout.\n"
    );
    println!(
        "| values | old share f | O | stored MiB | space vs O=C | key pages vs O=C | \
         groups with a run | latest-scan pages vs O=C | reads/hit 5% g=4 | 5% g=1 | 5% alone | \
         30% g=4 | 30% g=1 | 30% alone | 60% g=4 | 60% g=1 | 60% alone | pages/hit 5% g=4 |"
    );
    println!(
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    );
    let mut raw = Vec::new();
    for mix in [ValueMix::Fixed(100), ValueMix::Fixed(512), ValueMix::Mixed] {
        for f in [0.10f64, 0.30, 0.50] {
            let per_key = (key_len(shape) as f64 + mix.mean()) / (1.0 - f);
            let nkeys = ((mib * MIB) as f64 / per_key) as usize;
            let keys = make_keys(shape, nkeys, 0x0006_0000);
            let vs = version_mix(nkeys, f, mix, 0x0006_0001 + (f * 100.0) as u64);
            let mut cells = Vec::new();
            for o in [0usize, 64, 256, c] {
                let (t, s) = build_versions(&keys, &vs, c, o);
                let groups_with_run = t.fence.iter().filter(|g| g.run > 0).count() as u64;
                let scan = latest_scan_pages(&t);
                let mut model = ColdReadModel::new(&t, EMPTY_CACHE)
                    .unwrap_or_else(|e| fail(&format!("model: {e}")));
                let mut rph = [0.0f64; 9];
                let mut pph = 0.0;
                for (bi, budget_pct) in [5u64, 30, 60].into_iter().enumerate() {
                    let budget = (s.useful * budget_pct / 100 / PAGE_SIZE as u64) as usize;
                    let gaps = [model_gap(GAP_M3), model_gap(GAP_NVME), 0];
                    for (gi, gap) in gaps.into_iter().enumerate() {
                        let cfg = CacheConfig {
                            budget_pages: budget,
                            key_share_pages: budget / 4,
                            gap,
                        };
                        let r = run_gets(&mut model, &keys, cfg, gets, 0x0006_0002);
                        rph[3 * bi + gi] = r.steady_rph;
                        if bi == 0 && gi == 0 {
                            pph = r.steady_pph;
                        }
                    }
                }
                cells.push((o, s, groups_with_run, scan, rph, pph));
            }
            let (_, base, _, base_scan, _, _) = cells[cells.len() - 1];
            for (o, s, gwr, scan, rph, pph) in cells {
                println!(
                    "| {} | {:.0}% | {o} | {:.1} | **{:.3}x** | {:.3}x | {} | {:.3}x | {:.3} | {:.3} | \
                     {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {:.2} |",
                    mix.name(),
                    f * 100.0,
                    s.stored() as f64 / MIB as f64,
                    s.stored() as f64 / base.stored() as f64,
                    s.key_pages as f64 / base.key_pages as f64,
                    pct(gwr as f64 / s.key_pages as f64),
                    scan as f64 / base_scan as f64,
                    rph[0],
                    rph[1],
                    rph[2],
                    rph[3],
                    rph[4],
                    rph[5],
                    rph[6],
                    rph[7],
                    rph[8],
                    pph,
                );
                raw.push(format!(
                    "{{\"exp\":\"v6\",\"values\":\"{}\",\"old_share\":{f},\"c\":{c},\"o\":{o},\
                     \"entries\":{},\"useful\":{},\"key_pages\":{},\"group_pages\":{},\
                     \"groups_with_run\":{gwr},\"stored\":{},\"latest_scan_pages\":{scan},\
                     \"reads_per_hit_5_g4\":{:.5},\"reads_per_hit_5_g1\":{:.5},\
                     \"reads_per_hit_5_alone\":{:.5},\
                     \"reads_per_hit_30_g4\":{:.5},\"reads_per_hit_30_g1\":{:.5},\
                     \"reads_per_hit_30_alone\":{:.5},\
                     \"reads_per_hit_60_g4\":{:.5},\"reads_per_hit_60_g1\":{:.5},\
                     \"reads_per_hit_60_alone\":{:.5},\
                     \"pages_per_hit_5_g4\":{pph:.5}}}",
                    mix.name(),
                    s.entries,
                    s.useful,
                    s.key_pages,
                    s.group_pages,
                    s.stored(),
                    rph[0],
                    rph[1],
                    rph[2],
                    rph[3],
                    rph[4],
                    rph[5],
                    rph[6],
                    rph[7],
                    rph[8],
                ));
            }
        }
    }
    println!("\nV6 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

// ---------------------------------------------------------------------------
// Tie sweep (review finding 1)

/// Key pages and their entry counts, as a fingerprint of a partition.
fn partition_of(t: &GroupTable) -> Vec<u32> {
    t.fence.iter().map(|g| g.page).collect()
}

fn tie(mib: u64, gets: u64) {
    let t0 = Instant::now();
    let space_mib = 64u64;
    println!(
        "## Tie sweep: shape 3 by keys per entity, under each tie_min_fill setting\n\n\
         Space: {space_mib} MiB of keys + values per cell, useful bytes over stored bytes, and \
         entries per key page in brackets. Reads: {mib} MiB of keys + values, {gets} \
         uniform gets per cell, steady half, at gaps g = {GAP_NVME} and {GAP_M3}; a setting that \
         builds the same partition as one before it repeats its numbers.\n"
    );
    let mut raw = Vec::new();
    for (c, lens) in [(1024usize, [1100usize, 1536, 4500]), (0, [100, 1536, 4500])] {
        println!("### Space, C = {c}\n");
        print!("| value B | keys per entity |");
        for t in TIES {
            print!(" {} |", tie_name(t));
        }
        println!("\n|---:|---:|---:|---:|---:|---:|");
        for len in lens {
            let n = (space_mib * MIB).div_ceil((30 + len) as u64) as usize;
            for per in PERS {
                let keys = entity_keys(n, per);
                print!("| {len} | {per} |");
                for t in TIES {
                    let (tb, s) = build_uniform_t(&keys, len, cut(c, 0), t);
                    drop(tb);
                    print!(
                        " {} ({:.1}) |",
                        pct(s.share()),
                        s.entries as f64 / s.key_pages as f64
                    );
                    raw.push(format!(
                        "{{\"exp\":\"tie_space\",\"c\":{c},\"value\":{len},\"per\":{per},\
                         \"tie\":\"{}\",\"entries\":{},\"key_pages\":{},\"group_pages\":{},\
                         \"large_pages\":{},\"share\":{:.5}}}",
                        tie_name(t),
                        s.entries,
                        s.key_pages,
                        s.group_pages,
                        s.large_pages,
                        s.share()
                    ));
                }
                println!();
            }
        }
        println!();
    }

    let budgets = [2u64, 5, 10];
    let shares = [50u64, 100];
    for (c, len) in [(1024usize, 1536usize), (0, 100)] {
        println!(
            "### Reads per hit (steady), C = {c}, {len}-byte values\n\n\
             Cells: gap / budget / key share. Key pages as a share of the group pages. (C = 0 \
             with 1,536-byte values builds the same tables as C = 1,024.)\n"
        );
        print!("| keys per entity | tie | key pages | entries / key page |");
        for g in GAPS {
            for b in budgets {
                for sh in shares {
                    print!(" g={g} {b}% / {sh}% |");
                }
            }
        }
        println!("\n|---:|---|---:|---:|{}", "---:|".repeat(12));
        let n = (mib * MIB).div_ceil((30 + len) as u64) as usize;
        let logical = (n * (30 + len)) as u64;
        for per in PERS {
            let keys = entity_keys(n, per);
            let mut seen: Vec<(Vec<u32>, Vec<f64>)> = Vec::new();
            for t in TIES {
                let (tb, s) = build_uniform_t(&keys, len, cut(c, 0), t);
                let part = partition_of(&tb);
                let cells = if let Some((_, cells)) = seen.iter().find(|(p, _)| *p == part) {
                    cells.clone()
                } else {
                    spot_check(&tb, &keys, len, 500, 0xC0FFEE + per);
                    let mut model = ColdReadModel::new(&tb, EMPTY_CACHE)
                        .unwrap_or_else(|e| fail(&format!("model: {e}")));
                    let mut cells = Vec::new();
                    for g in GAPS {
                        for b in budgets {
                            let budget = (logical * b / 100 / PAGE_SIZE as u64) as usize;
                            for sh in shares {
                                let cfg = CacheConfig {
                                    budget_pages: budget,
                                    key_share_pages: budget * sh as usize / 100,
                                    gap: model_gap(g),
                                };
                                let r = run_gets(&mut model, &keys, cfg, gets, 0x0007_0001 + b);
                                cells.push(r.steady_rph);
                            }
                        }
                    }
                    seen.push((part, cells.clone()));
                    cells
                };
                print!(
                    "| {per} | {} | {} | {:.1} |",
                    tie_name(t),
                    pct(s.key_pages as f64 / s.group_pages as f64),
                    s.entries as f64 / s.key_pages as f64
                );
                let per_gap = budgets.len() * shares.len();
                for (i, x) in cells.iter().enumerate() {
                    print!(" {x:.3} |");
                    raw.push(format!(
                        "{{\"exp\":\"tie_reads\",\"c\":{c},\"value\":{len},\"per\":{per},\
                         \"tie\":\"{}\",\"gap\":{},\"budget_pct\":{},\"key_share_pct\":{},\
                         \"key_pages\":{},\"group_pages\":{},\"reads_per_hit_steady\":{x:.5}}}",
                        tie_name(t),
                        GAPS[i / per_gap],
                        budgets[(i % per_gap) / shares.len()],
                        shares[i % shares.len()],
                        s.key_pages,
                        s.group_pages
                    ));
                }
                println!();
            }
        }
        println!();
    }
    println!("Tie sweep wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

// ---------------------------------------------------------------------------
// K1: key-only pages, space

const K_SHAPES: [Shape; 3] = [Shape::Random16, Shape::Sequential, Shape::TenantEntityId];

/// Keys per entity of shape 3 at `n` keys (`make_keys`).
fn per_entity(shape: Shape, n: usize) -> String {
    match shape {
        Shape::TenantEntityId => format!(" ({}/entity)", (n as u64).div_ceil(16_000)),
        _ => String::new(),
    }
}

fn k1(mib: u64) {
    let t0 = Instant::now();
    println!(
        "## K1: key-only pages (C = 0), space\n\n\
         {mib} MiB of keys + values per cell, one version per key. Useful bytes over stored \
         bytes for the GB1-style baseline, C = 1,024 and C = 0 (tie rule at \
         {}). Density at C = 0: entries per key page, and key pages as a share of all \
         stored pages (and their bytes as a share of the logical bytes). \"always\": C = 0 \
         under the spec's tie rule.\n",
        tie_name(TIE_REC)
    );
    println!(
        "| value B | key shape | entries | GB1-style | C=1,024 | **C=0** | entries / key page | \
         key pages / stored pages | key-page bytes / logical | entries / key page (always) |"
    );
    println!("|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|");
    let mut raw = Vec::new();
    for len in K_LENS {
        for shape in K_SHAPES {
            let n = (mib * MIB).div_ceil((key_len(shape) + len) as u64) as usize;
            let keys = make_keys(shape, n, 0x000B_0000 + len as u64);
            let logical = (n * (key_len(shape) + len)) as u64;
            let base = gb1_baseline(&keys, len);
            let (_, s1024) = build_uniform(&keys, len, cut(1024, 0));
            let (_, s0) = build_uniform_t(&keys, len, cut(0, 0), TIE_REC);
            let (_, s0a) = build_uniform_t(&keys, len, cut(0, 0), TieMinFill::Always);
            let pages0 = s0.group_pages + s0.large_pages;
            println!(
                "| {len} | {}{} | {n} | {} | {} | **{}** | {:.1} | {} | {} | {:.1} |",
                shape.name(),
                per_entity(shape, n),
                pct(base.share()),
                pct(s1024.share()),
                pct(s0.share()),
                s0.entries as f64 / s0.key_pages as f64,
                pct(s0.key_pages as f64 / pages0 as f64),
                pct((s0.key_pages * PAGE_SIZE as u64) as f64 / logical as f64),
                s0a.entries as f64 / s0a.key_pages as f64,
            );
            for (name, s) in [
                ("gb1", base),
                ("c1024", s1024),
                ("c0", s0),
                ("c0_always", s0a),
            ] {
                raw.push(format!(
                    "{{\"exp\":\"k1\",\"value\":{len},\"shape\":\"{}\",\"layout\":\"{name}\",\
                     \"entries\":{},\"useful\":{},\"key_pages\":{},\"group_pages\":{},\
                     \"large_pages\":{},\"stored\":{},\"share\":{:.5}}}",
                    shape.name(),
                    s.entries,
                    s.useful,
                    s.key_pages,
                    s.group_pages,
                    s.large_pages,
                    s.stored(),
                    s.share()
                ));
            }
        }
    }
    println!("\nK1 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

// ---------------------------------------------------------------------------
// K2: key-only pages, point reads

fn k2(mib: u64, gets: u64) {
    let t0 = Instant::now();
    let budgets = [2u64, 5, 10];
    let shares = [0u64, 50, 100];
    println!(
        "## K2: key-only pages (C = 0), point reads\n\n\
         {mib} MiB of keys + values per cell, tie rule at {}. {gets} cold-start uniform gets \
         per cell; steady half; one row per device gap g (a cold key page brings a run of up \
         to g + 1 pages in the same read). Cells: reads per hit, then the share of gets whose \
         key page was cached, at each budget (share of the logical bytes) and key share \
         (share of the budget). \"Inline\": the same keys and values built at C = 1,024 \
         (values up to 1,024 B inline, so no runs) through the same model; from 1,100 B the \
         C = 1,024 table is the C = 0 table. \"Resident\": every key page preloaded into a \
         budget of exactly the key pages (its size as a share of the logical bytes), all of \
         it protected; the gap does not matter there. \"Index\": fence plus a \
         {FILTER_BITS_PER_KEY}-bit-per-key filter as a share of the logical bytes, held \
         outside the budget (uncharged).\n",
        tie_name(TIE_REC)
    );
    print!("| value B | key shape | g | key pages | index |");
    for b in budgets {
        for sh in shares {
            print!(" {b}%/{sh}% |");
        }
    }
    println!(
        " inline 2% | inline 5% | inline 10% | resident: budget | resident: reads/hit | \
         resident: pages/hit |"
    );
    println!("|---:|---|---:|---:|---:|{}", "---:|".repeat(15));
    let mut raw = Vec::new();
    for len in K_LENS {
        for shape in K_SHAPES {
            let n = (mib * MIB).div_ceil((key_len(shape) + len) as u64) as usize;
            let keys = make_keys(shape, n, 0x000C_0000 + len as u64);
            let logical = (n * (key_len(shape) + len)) as u64;
            let budget_of = |b: u64| (logical * b / 100 / PAGE_SIZE as u64) as usize;

            // The inline baseline (L2): same keys and values at C = 1,024.
            let mut inline = [f64::NAN; 3];
            if len <= 1024 {
                let (ti, si) = build_uniform_t(&keys, len, cut(1024, 0), TIE_REC);
                if si.run_pages() != 0 {
                    fail("K2: the inline baseline has runs");
                }
                let mut mi = ColdReadModel::new(&ti, EMPTY_CACHE)
                    .unwrap_or_else(|e| fail(&format!("model: {e}")));
                for (bi, b) in budgets.into_iter().enumerate() {
                    let cfg = CacheConfig {
                        budget_pages: budget_of(b),
                        key_share_pages: 0,
                        gap: model_gap(GAP_M3),
                    };
                    let r = run_gets(&mut mi, &keys, cfg, gets, 0x000C_0001 + b);
                    inline[bi] = r.steady_rph;
                    raw.push(format!(
                        "{{\"exp\":\"k2_inline\",\"value\":{len},\"shape\":\"{}\",\
                         \"entries\":{n},\"logical\":{logical},\"budget_pct\":{b},\
                         \"key_pages\":{},\"reads_per_hit_steady\":{:.5},\
                         \"pages_per_hit_steady\":{:.5}}}",
                        shape.name(),
                        si.key_pages,
                        r.steady_rph,
                        r.steady_pph
                    ));
                }
            }

            let (t, s) = build_uniform_t(&keys, len, cut(0, 0), TIE_REC);
            spot_check(&t, &keys, len, 500, 0xC0FFEE + len as u64);
            let index = index_bytes(&t, s.entries);
            let mut model = ColdReadModel::new(&t, EMPTY_CACHE)
                .unwrap_or_else(|e| fail(&format!("model: {e}")));

            // Key pages resident (any gap).
            let kp = s.key_pages as usize;
            let cfg = CacheConfig {
                budget_pages: kp,
                key_share_pages: kp,
                gap: model_gap(GAP_NVME),
            };
            model
                .reset(cfg)
                .unwrap_or_else(|e| fail(&format!("model reset: {e}")));
            model.preload_key_pages();
            let res = run_gets_warm(&mut model, &keys, gets, 0x000C_0009);
            let need = (s.key_pages * PAGE_SIZE as u64) as f64 / logical as f64;
            raw.push(format!(
                "{{\"exp\":\"k2_resident\",\"value\":{len},\"shape\":\"{}\",\"entries\":{n},\
                 \"logical\":{logical},\"budget_pages\":{kp},\"reads_per_hit_steady\":{:.5},\
                 \"pages_per_hit_steady\":{:.5},\"key_page_hit_steady\":{:.5}}}",
                shape.name(),
                res.steady_rph,
                res.steady_pph,
                res.steady_key_hits
            ));

            for g in GAPS {
                print!(
                    "| {len} | {}{} | {g} | {} | {} |",
                    shape.name(),
                    per_entity(shape, n),
                    s.key_pages,
                    pct(index as f64 / logical as f64)
                );
                for b in budgets {
                    let budget = budget_of(b);
                    for sh in shares {
                        let cfg = CacheConfig {
                            budget_pages: budget,
                            key_share_pages: budget * sh as usize / 100,
                            gap: model_gap(g),
                        };
                        let r = run_gets(&mut model, &keys, cfg, gets, 0x000C_0001 + b);
                        if sh == 100 && b == 5 {
                            print!(" **{:.3}** {} |", r.steady_rph, pct(r.steady_key_hits));
                        } else {
                            print!(" {:.3} {} |", r.steady_rph, pct(r.steady_key_hits));
                        }
                        raw.push(format!(
                            "{{\"exp\":\"k2\",\"value\":{len},\"shape\":\"{}\",\"entries\":{n},\
                             \"logical\":{logical},\"gap\":{g},\"budget_pct\":{b},\
                             \"budget_pages\":{budget},\"key_share_pct\":{sh},\"key_pages\":{},\
                             \"group_pages\":{},\"index_bytes\":{index},\
                             \"reads_per_hit_steady\":{:.5},\"pages_per_hit_steady\":{:.5},\
                             \"key_page_hit_steady\":{:.5}}}",
                            shape.name(),
                            s.key_pages,
                            s.group_pages,
                            r.steady_rph,
                            r.steady_pph,
                            r.steady_key_hits
                        ));
                    }
                }
                for x in inline {
                    if x.is_nan() {
                        print!(" same |");
                    } else {
                        print!(" {x:.3} |");
                    }
                }
                println!(
                    " {} | {:.3} | {:.2} |",
                    pct(need),
                    res.steady_rph,
                    res.steady_pph
                );
            }
        }
    }
    println!("\nK2 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}

// ---------------------------------------------------------------------------
// K3: key-only pages, scans with selective fetch

/// The newest version of an updated key is above this; every other version
/// is below it. A scan at `S_OLD` sees what a snapshot taken before the
/// updates sees.
const S_OLD: u64 = 2_000_000_000;

/// K3's versions: per key, a geometric number of old versions (old share
/// `f` of the entries, as V6). The newest of an updated key is above
/// `S_OLD`, the others below; a key with one version is below `S_OLD`.
fn k3_versions(nkeys: usize, f: f64, seed: u64) -> Vec<Vec<u64>> {
    let mut rng = SimRng::new(seed);
    let m = f / (1.0 - f);
    let p_ppm = (m / (1.0 + m) * 1e6) as u64;
    (0..nkeys)
        .map(|_| {
            let mut old = 0usize;
            while rng.below(1_000_000) < p_ppm {
                old += 1;
            }
            let mut vs = Vec::with_capacity(1 + old);
            if old > 0 {
                vs.push(S_OLD + 1 + rng.below(1 << 20));
            }
            let mut seq = 1_000_000_000 + rng.below(1 << 20);
            for _ in 0..old.max(1) {
                vs.push(seq);
                seq -= 1 + rng.below(1000);
            }
            vs
        })
        .collect()
}

/// What the scan simulation needs of one table pair, per entry in key
/// order (newest version first).
struct ScanTables {
    seq: Vec<u64>,
    /// Entry index of each key's newest version, and one past the last.
    key_start: Vec<u32>,
    /// C = 0: the entry's group (index into `groups`), and its value's first
    /// and last page.
    group: Vec<u32>,
    vfirst: Vec<u32>,
    vlast: Vec<u32>,
    /// C = 0 groups: key page and run pages.
    groups: Vec<(u32, u32)>,
    /// GB1: the data page of each entry, and its overflow extent's first page
    /// and page count (0 when inline).
    dpage: Vec<u32>,
    ofirst: Vec<u32>,
    opages: Vec<u32>,
}

fn build_k3(keys: &[Vec<u8>], vs: &[Vec<u64>], len: usize) -> ScanTables {
    let add_all = |b: &mut GroupBuilder, vlen: usize| {
        let mut v = Vec::with_capacity(vlen);
        for (i, (k, seqs)) in keys.iter().zip(vs).enumerate() {
            for (j, &seq) in seqs.iter().enumerate() {
                fill_value(&mut v, vlen, i as u64, j as u64);
                b.add(k, seq, Kind::Value, &v)
                    .unwrap_or_else(|e| fail(&format!("add: {e}")));
            }
        }
    };
    let entries: usize = vs.iter().map(Vec::len).sum();
    let mut st = ScanTables {
        seq: Vec::with_capacity(entries),
        key_start: Vec::with_capacity(keys.len() + 1),
        group: Vec::with_capacity(entries),
        vfirst: Vec::with_capacity(entries),
        vlast: Vec::with_capacity(entries),
        groups: Vec::new(),
        dpage: Vec::with_capacity(entries),
        ofirst: Vec::with_capacity(entries),
        opages: Vec::with_capacity(entries),
    };

    // C = 0.
    let mut b = GroupBuilder::new(cut(0, 0), OBJECT_ID, NONCE).with_tie_min_fill(TIE_REC);
    add_all(&mut b, len);
    let t = b.finish().unwrap_or_else(|e| fail(&format!("finish: {e}")));
    let r = Reader::open(&t.pages, t.meta).unwrap_or_else(|e| fail(&format!("open: {e}")));
    for (gi, g) in t.fence.iter().enumerate() {
        let (run_pages, es) = r
            .key_page_info(g.page)
            .unwrap_or_else(|e| fail(&format!("key page: {e}")));
        st.groups.push((g.page, run_pages));
        for e in es {
            if !e.same_key {
                st.key_start.push(st.seq.len() as u32);
            }
            st.seq.push(e.seq);
            st.group.push(gi as u32);
            if e.kind != ValueKind::Run {
                fail("K3: C = 0 entry not in a run");
            }
            st.vfirst.push(g.page + 1 + e.rstart / PAGE_SIZE as u32);
            st.vlast.push(g.page + 1 + (e.rend - 1) / PAGE_SIZE as u32);
        }
    }
    st.key_start.push(st.seq.len() as u32);
    if st.seq.len() != entries || st.key_start.len() != keys.len() + 1 {
        fail("K3: entry count");
    }
    drop(r);
    drop(t);

    // GB1-style: values up to 2,048 B inline (old versions too), longer ones
    // as 16-byte stand-ins with an overflow extent in key order after the
    // data pages.
    let overflow = len > GB1_INLINE_MAX;
    let mut b = GroupBuilder::new(cut(GB1_INLINE_MAX, GB1_INLINE_MAX), OBJECT_ID, NONCE);
    add_all(&mut b, if overflow { 16 } else { len });
    let t = b.finish().unwrap_or_else(|e| fail(&format!("finish: {e}")));
    let r = Reader::open(&t.pages, t.meta).unwrap_or_else(|e| fail(&format!("open: {e}")));
    let ext = if overflow {
        len.div_ceil(PAGE_SIZE) as u32
    } else {
        0
    };
    let mut next = t.meta.group_pages;
    for g in &t.fence {
        let (_, es) = r
            .key_page_info(g.page)
            .unwrap_or_else(|e| fail(&format!("key page: {e}")));
        for _ in es {
            st.dpage.push(g.page);
            st.ofirst.push(next);
            st.opages.push(ext);
            next += ext;
        }
    }
    if st.dpage.len() != entries {
        fail("K3: GB1 entry count");
    }
    st
}

/// Device cost of one layout over a set of scans.
#[derive(Debug, Clone, Copy, Default)]
struct ScanCost {
    reads: u64,
    pages: u64,
}

/// Reads `want` (ascending, distinct pages) through `cache`. The missing
/// pages are read in stretches: a new read starts when the next missing page
/// is more than `gap` pages past the previous one, and the pages in between
/// are read through (counted, not admitted: design 03 §4.5's coalescing). The
/// missing pages are admitted as their class, unless `bypass` (never cached).
fn fetch(
    cache: &mut PageCache,
    want: &[(u32, FrameClass)],
    gap: u32,
    bypass: bool,
    cost: &mut ScanCost,
) {
    let mut missing = Vec::new();
    for &(p, class) in want {
        if !bypass && cache.contains(p) {
            cache.touch(p);
        } else {
            missing.push((p, class));
        }
    }
    let mut prev: Option<u32> = None;
    for &(p, _) in &missing {
        match prev {
            Some(x) if p - x - 1 <= gap => cost.pages += u64::from(p - x),
            _ => {
                cost.reads += 1;
                cost.pages += 1;
            }
        }
        prev = Some(p);
    }
    if !bypass {
        for (p, class) in missing {
            cache.admit(p, class);
        }
    }
}

/// Appends the pages `first..=last` to `want`, skipping any already last.
fn push_range(want: &mut Vec<(u32, FrameClass)>, first: u32, last: u32, class: FrameClass) {
    let from = match want.last() {
        Some(&(p, _)) if p >= first => p + 1,
        _ => first,
    };
    for q in from..=last {
        want.push((q, class));
    }
}

/// The scan simulation's caches and costs.
struct ScanSim {
    /// One cache per layout of [`LAYOUTS`].
    caches: Vec<PageCache>,
    cost: [ScanCost; LAYOUTS.len()],
}

/// How a scan reads one layout.
#[derive(Debug, Clone, Copy)]
enum ScanLayout {
    /// `C` = 0, selective fetch at device gap `g`.
    Selective(u32),
    /// `C` = 0, every page of the spanned groups, at device gap `g`.
    Whole(u32),
    /// The `GB1`-style layout at device gap `g`.
    Gb1(u32),
}

/// K3's layouts: selective fetch coalescing adjacent ranges only (`g` = 0),
/// then each layout at server NVMe's and the M3's gap.
const LAYOUTS: [ScanLayout; 7] = [
    ScanLayout::Selective(0),
    ScanLayout::Selective(GAP_NVME),
    ScanLayout::Selective(GAP_M3),
    ScanLayout::Whole(GAP_NVME),
    ScanLayout::Whole(GAP_M3),
    ScanLayout::Gb1(GAP_NVME),
    ScanLayout::Gb1(GAP_M3),
];

fn layout_name(l: ScanLayout) -> String {
    match l {
        ScanLayout::Selective(0) => "sel_adj".to_string(),
        ScanLayout::Selective(g) => format!("sel_g{g}"),
        ScanLayout::Whole(g) => format!("whole_g{g}"),
        ScanLayout::Gb1(g) => format!("gb1_g{g}"),
    }
}

/// Selective fetch over groups `g0..=g1` at coalescing gap `gap`.
///
/// 1. The key pages: each cold one is read; a group whose run is at most
///    `gap + 1` pages is read whole with it (the gap rule of gets: at most
///    `gap` pages lie between the key page and any page of its run). Cold
///    key pages coalesce under `gap` like any pages.
/// 2. The values: the pages of the qualified visible entries (`fetched`,
///    ascending) not already read whole in step 1, coalesced under `gap`.
///
/// Step 1 precedes step 2 because the key pages say which values qualify.
fn selective(
    st: &ScanTables,
    cache: &mut PageCache,
    cost: &mut ScanCost,
    (g0, g1): (u32, u32),
    fetched: &[usize],
    gap: u32,
) {
    let mut want = Vec::new();
    let mut whole = Vec::new();
    for g in g0..=g1 {
        let (kp, run) = st.groups[g as usize];
        if cache.contains(kp) {
            want.push((kp, FrameClass::Key));
        } else if run <= gap + 1 {
            whole.push(g);
            want.push((kp, FrameClass::Key));
            for j in 0..run {
                want.push((kp + 1 + j, FrameClass::Run));
            }
        } else {
            want.push((kp, FrameClass::Key));
        }
    }
    fetch(cache, &want, gap, false, cost);
    want.clear();
    for &e in fetched {
        if whole.binary_search(&st.group[e]).is_err() {
            push_range(&mut want, st.vfirst[e], st.vlast[e], FrameClass::Run);
        }
    }
    fetch(cache, &want, gap, false, cost);
}

/// One scan: seek to key `start`, then `n` visible entries at `snap`;
/// `qualifies(key index)` says whose values are fetched.
fn scan_once(
    st: &ScanTables,
    sim: &mut ScanSim,
    start: usize,
    n: usize,
    snap: u64,
    qualifies: &dyn Fn(usize) -> bool,
) {
    // The visible entries whose values are fetched, and the span of entries
    // walked.
    let nkeys = st.key_start.len() - 1;
    let mut seen = 0usize;
    let mut fetched: Vec<usize> = Vec::with_capacity(n);
    let mut k = start;
    let first_entry = st.key_start[start] as usize;
    let mut last_entry = first_entry;
    while seen < n && k < nkeys {
        let (a, b) = (st.key_start[k] as usize, st.key_start[k + 1] as usize);
        last_entry = b - 1;
        if let Some(e) = (a..b).find(|&e| st.seq[e] <= snap) {
            seen += 1;
            if qualifies(k) {
                fetched.push(e);
            }
            if seen == n {
                last_entry = e;
            }
        }
        k += 1;
    }
    let groups = (st.group[first_entry], st.group[last_entry]);

    for (i, &layout) in LAYOUTS.iter().enumerate() {
        let (cache, cost) = (&mut sim.caches[i], &mut sim.cost[i]);
        match layout {
            ScanLayout::Selective(g) => selective(st, cache, cost, groups, &fetched, g),
            ScanLayout::Whole(g) => {
                // Every page of the touched groups, which are adjacent.
                let mut want = Vec::new();
                for grp in groups.0..=groups.1 {
                    let (kp, run) = st.groups[grp as usize];
                    want.push((kp, FrameClass::Key));
                    for j in 0..run {
                        want.push((kp + 1 + j, FrameClass::Run));
                    }
                }
                fetch(cache, &want, g, false, cost);
            }
            ScanLayout::Gb1(g) => {
                // The data pages walked, then the overflow extents of the
                // fetched values (`Bypass`: never cached, design 03 §2.4).
                let mut want = Vec::new();
                for p in st.dpage[first_entry]..=st.dpage[last_entry] {
                    want.push((p, FrameClass::Data));
                }
                fetch(cache, &want, g, false, cost);
                want.clear();
                for &e in &fetched {
                    if st.opages[e] > 0 {
                        push_range(
                            &mut want,
                            st.ofirst[e],
                            st.ofirst[e] + st.opages[e] - 1,
                            FrameClass::Run,
                        );
                    }
                }
                fetch(cache, &want, g, true, cost);
            }
        }
    }
}

fn k3(mib: u64) {
    let t0 = Instant::now();
    let f = 0.30f64;
    let share = 100u64;
    println!(
        "## K3: key-only pages (C = 0), scans with selective fetch\n\n\
         {mib} MiB of keys + values per cell; old versions are {:.0}% of the entries (as V6), \
         and a snapshot at \"old\" sees each updated key's previous version. A scan seeks to a \
         uniform key and returns N visible entries. \"20% q\": a key predicate passes one key \
         in five, and only those values are fetched. Per scan, steady half: device reads / \
         pages for selective fetch (key page, then the coalesced value pages), whole groups \
         (key page and whole run, adjacent groups in one read), and the GB1-style layout (data \
         pages, then overflow extents, which are never cached). Selective fetch reads the \
         cold key pages first, then the value pages; \"sel adj\" coalesces adjacent pages \
         only (g = 0); the others read through gaps of up to g pages (g = {GAP_NVME}, server \
         NVMe; g = {GAP_M3}, the M3), and selective fetch reads a group whose run is at most \
         g + 1 pages whole with its key page. Key share {share}% for the C = 0 layouts; budget \
         as a share of the logical bytes of all versions. Cells: reads / pages per scan.\n",
        f * 100.0
    );
    print!("| value B | key shape | N | snapshot | budget | qualify |");
    for l in LAYOUTS {
        print!(" {} |", layout_name(l));
    }
    println!(
        "\n|---:|---|---:|---|---:|---:|{}",
        "---:|".repeat(LAYOUTS.len())
    );
    let mut raw = Vec::new();
    for len in K_LENS {
        for shape in K_SHAPES {
            let per_key = (key_len(shape) + len) as f64 / (1.0 - f);
            let nkeys = ((mib * MIB) as f64 / per_key) as usize;
            let keys = make_keys(shape, nkeys, 0x000D_0000 + len as u64);
            let vs = k3_versions(nkeys, f, 0x000D_0001 + len as u64);
            let logical: u64 =
                vs.iter().map(|v| v.len() as u64).sum::<u64>() * (key_len(shape) + len) as u64;
            let st = build_k3(&keys, &vs, len);
            drop(vs);
            for n in [10usize, 100, 1000] {
                let scans = match n {
                    10 => 4000u64,
                    100 => 1000,
                    _ => 200,
                };
                for (snap_name, snap) in [("latest", MAX_SEQ), ("old", S_OLD)] {
                    for budget_pct in [5u64, 10] {
                        let budget = (logical * budget_pct / 100 / PAGE_SIZE as u64) as usize;
                        for q in [100u64, 20] {
                            // A fixed key predicate: a multiplicative hash of the
                            // key index, one key in five.
                            let qualifies = |k: usize| {
                                q == 100
                                    || ((k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40)
                                        .is_multiple_of(5)
                            };
                            let mut sim = ScanSim {
                                caches: LAYOUTS
                                    .iter()
                                    .map(|l| match l {
                                        ScanLayout::Gb1(_) => PageCache::new(budget, 0),
                                        _ => PageCache::new(budget, budget * share as usize / 100),
                                    })
                                    .collect(),
                                cost: [ScanCost::default(); LAYOUTS.len()],
                            };
                            let mut rng = SimRng::new(0x000D_0002 + n as u64 + budget_pct);
                            let mut steady = [ScanCost::default(); LAYOUTS.len()];
                            for i in 0..scans {
                                let start = rng.below(nkeys as u64) as usize;
                                if i == scans / 2 {
                                    steady = sim.cost;
                                }
                                scan_once(&st, &mut sim, start, n, snap, &qualifies);
                            }
                            let m = (scans - scans / 2) as f64;
                            let per = |i: usize| {
                                (
                                    (sim.cost[i].reads - steady[i].reads) as f64 / m,
                                    (sim.cost[i].pages - steady[i].pages) as f64 / m,
                                )
                            };
                            print!(
                                "| {len} | {}{} | {n} | {snap_name} | {budget_pct}% | {q}% |",
                                shape.name(),
                                per_entity(shape, nkeys),
                            );
                            let mut fields = String::new();
                            for (i, &l) in LAYOUTS.iter().enumerate() {
                                let (r, pg) = per(i);
                                print!(" {r:.2} / {pg:.1} |");
                                let name = layout_name(l);
                                fields.push_str(&format!(
                                    ",\"{name}_reads\":{r:.4},\"{name}_pages\":{pg:.3}"
                                ));
                            }
                            println!();
                            raw.push(format!(
                                "{{\"exp\":\"k3\",\"value\":{len},\"shape\":\"{}\",\"keys\":{nkeys},\
                                 \"entries\":{},\"n\":{n},\"snapshot\":\"{snap_name}\",\
                                 \"budget_pct\":{budget_pct},\"qualify_pct\":{q},\"scans\":{scans}\
                                 {fields}}}",
                                shape.name(),
                                st.seq.len(),
                            ));
                        }
                    }
                }
            }
        }
    }
    println!("\nK3 wall time {:.1} s\n", t0.elapsed().as_secs_f64());
    for r in raw {
        println!("raw {r}");
    }
    println!();
}
