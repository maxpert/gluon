//! Spike P3: page groups (slice 027, design 04 §8 experiments V1, V2, V6;
//! results in `the design notes`).
//!
//! ```text
//! p3 [all|v1|v2|v6] [--v1-mib N] [--v2-mib N] [--v6-mib N] [--gets N]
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
//!   them), and latest-snapshot reads per hit at a 5% budget as the gain
//!   proxy.

use std::time::Instant;

use gluon_lab::groups::{
    CacheConfig, ColdReadModel, Cutoffs, GroupBuilder, GroupTable, Kind, PAGE_SIZE, Reader,
};
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;

const MIB: u64 = 1 << 20;
const OBJECT_ID: u64 = 0x0000_0000_0027_0001;
const NONCE: u64 = 0x5EED_0027_0000_0001;
/// The coalescing gap of the M3 (design 03 §1.7, §4.5): 4 pages.
const GAP_M3: u32 = 4;
/// Overflow cutoff of the baseline (design 03 §1.3).
const GB1_INLINE_MAX: usize = 2048;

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
    let gets = num("--gets", 1_000_000);
    let t0 = Instant::now();
    match what.as_str() {
        "all" => {
            v1(v1_mib);
            v2(v2_mib, gets);
            v6(v6_mib, gets / 4);
        }
        "v1" => v1(v1_mib),
        "v2" => v2(v2_mib, gets),
        "v6" => v6(v6_mib, gets / 4),
        _ => fail("usage: p3 [all|v1|v2|v6] [--v1-mib N] [--v2-mib N] [--v6-mib N] [--gets N]"),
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
    let mut b = GroupBuilder::new(cutoffs, OBJECT_ID, NONCE);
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
         in 4 KiB frames; the key share is a share of the budget. Gap g = {GAP_M3} pages. \
         {gets} uniform gets per cell from a cold cache: \"all\" counts every get, \"steady\" \
         the second half.\n"
    );
    println!(
        "| key shape | C | table GiB | key pages | entries / key page | run pages / group | \
         budget | budget frames | key share | reads/hit (all) | reads/hit (steady) | \
         pages/hit (steady) | key-page hits (steady) |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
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
                        gap: GAP_M3,
                    };
                    let r = run_gets(&t, &keys, cfg, gets, 0x0002_0001 + budget_pct);
                    println!(
                        "| {} | {c} | {table_gib:.2} | {} | {:.1} | {:.1} | {budget_pct}% | \
                         {budget} | {share}% | {:.3} | **{:.3}** | {:.2} | {} |",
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
                         \"key_page_hit_steady\":{:.5}}}",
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

fn run_gets(
    t: &GroupTable,
    keys: &[Vec<u8>],
    cfg: CacheConfig,
    gets: u64,
    seed: u64,
) -> GetsResult {
    let mut m = ColdReadModel::new(t, cfg).unwrap_or_else(|e| fail(&format!("model: {e}")));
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
         {gets} uniform gets at a 5% budget (key share 25%), steady half, at gap {GAP_M3} and \
         at gap 0.\n"
    );
    println!(
        "| values | old share f | O | stored MiB | space vs O=C | key pages vs O=C | \
         groups with a run | latest-scan pages vs O=C | reads/hit g=4 | reads/hit g=0 | \
         pages/hit g=4 |"
    );
    println!("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|");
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
                let budget = (s.useful * 5 / 100 / PAGE_SIZE as u64) as usize;
                let mut rph = [0.0f64; 2];
                let mut pph = 0.0;
                for (slot, gap) in [(0usize, GAP_M3), (1, 0)] {
                    let cfg = CacheConfig {
                        budget_pages: budget,
                        key_share_pages: budget / 4,
                        gap,
                    };
                    let r = run_gets(&t, &keys, cfg, gets, 0x0006_0002);
                    rph[slot] = r.steady_rph;
                    if slot == 0 {
                        pph = r.steady_pph;
                    }
                }
                cells.push((o, s, groups_with_run, scan, rph, pph));
            }
            let (_, base, _, base_scan, _, _) = cells[cells.len() - 1];
            for (o, s, gwr, scan, rph, pph) in cells {
                println!(
                    "| {} | {:.0}% | {o} | {:.1} | **{:.3}x** | {:.3}x | {} | {:.3}x | {:.3} | {:.3} | {:.2} |",
                    mix.name(),
                    f * 100.0,
                    s.stored() as f64 / MIB as f64,
                    s.stored() as f64 / base.stored() as f64,
                    s.key_pages as f64 / base.key_pages as f64,
                    pct(gwr as f64 / s.key_pages as f64),
                    scan as f64 / base_scan as f64,
                    rph[0],
                    rph[1],
                    pph,
                );
                raw.push(format!(
                    "{{\"exp\":\"v6\",\"values\":\"{}\",\"old_share\":{f},\"c\":{c},\"o\":{o},\
                     \"entries\":{},\"useful\":{},\"key_pages\":{},\"group_pages\":{},\
                     \"groups_with_run\":{gwr},\"stored\":{},\"latest_scan_pages\":{scan},\
                     \"reads_per_hit_g4\":{:.5},\"reads_per_hit_g0\":{:.5},\"pages_per_hit_g4\":{pph:.5}}}",
                    mix.name(),
                    s.entries,
                    s.useful,
                    s.key_pages,
                    s.group_pages,
                    s.stored(),
                    rph[0],
                    rph[1],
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
