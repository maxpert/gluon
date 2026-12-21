//! Slice 060 §6: the speed check of zeroed seqs and `NO_VEND` pages, A/B
//! across binaries. `#[ignore]`: run only with the maintainer's
//! approval, release, on a RAM disk, nothing else heavy running.
//!
//! **The two sides.** A is `main` with this file copied in; B is the
//! branch. The file builds at `main` once every line marked
//! `SEQ0_BENCH_B_ONLY` is deleted (they set `lean_pages`, a field `main`
//! does not have); it uses no other API `main` lacks, and no test helper
//! `main`'s `tests/g1_util`, `g2_util` or `g3a_util` lacks. A writes its
//! pages and its store without the option (its only layout); B with it.
//!
//! ```sh
//! # A: main with this file copied in, the B-only lines deleted:
//! sed -i '' '/SEQ0_BENCH_B_ONLY/d' crates/gluon-storage/tests/seq0_bench.rs
//! # Build both test binaries (--release --no-run), then, per side once:
//! GLUON_SEQ0_BENCH_CELLS=load GLUON_SEQ0_BENCH_LABEL=A $A --ignored --nocapture --exact seq0_bench_cells
//! GLUON_SEQ0_BENCH_CELLS=load GLUON_SEQ0_BENCH_LABEL=B $B --ignored --nocapture --exact seq0_bench_cells
//! for pass in 1 2 3 4 5 6; do
//!   GLUON_SEQ0_BENCH_LABEL=A GLUON_SEQ0_BENCH_PASS=$pass $A --ignored --nocapture --exact seq0_bench_cells
//!   GLUON_SEQ0_BENCH_LABEL=B GLUON_SEQ0_BENCH_PASS=$pass $B --ignored --nocapture --exact seq0_bench_cells
//! done | grep 'seq0_bench row:'
//! # And the same loop with GLUON_SIMD=scalar (the page cells at scalar).
//! ```
//!
//! **Page cells** (ns per page, or per lookup for `get`), over fixed entry
//! streams built the same way on both sides (16-byte random keys):
//!
//! - store `live`: 3,000 keys, distinct seqs, 1.5 KB `RunValue`s at
//!   `C` = 0 (B: `NO_VEND` pages);
//! - store `seq0`: the same keys and values, every seq 0 (A: `seq_w` 0
//!   with the column; B: `seq_w` 0 without it);
//! - store `c2048`: 20,000 keys, distinct seqs, 100-byte inline values at
//!   `C` = 2,048 (the column on both sides: the `has_vend` branch guard).
//!
//! Cells: `parse` (`KeyPageView::parse_with_kernels`), `validate`
//! (`validate_key_page`), `get` (K3's `get` and the value location, per
//! lookup, on a view parsed outside the timing) and `scan` (`entry_into`
//! over every entry of a page). `c2048` runs `parse` and `get` only.
//! B `seq0` against A `live` is computed from the rows.
//!
//! **Engine cells** on a store of 1,000,000 keys (16-byte keys, 1.5 KB
//! values, `C` = 0) per side (`seq0-A`, `seq0-B` under
//! `$GLUON_BENCH_DIR`): the `load` cell writes it, flushes, and times
//! `compact_all` with no snapshot (row `compact_all`, ns total), then
//! reports the table bytes per key (row `bytes_per_key`). Each pass then
//! reads it through `StdFs::uncached()` with the block cache off, at 1
//! reader: `uncached_get` and `cold_seek100` (`Db::scan(key, None, 100)`).
//!
//! Knobs: `GLUON_SEQ0_BENCH_CELLS` (default every page and read cell;
//! `load` loads the store), `GLUON_SEQ0_BENCH_REPS` (passes over each page
//! corpus, default 200), `GLUON_SEQ0_BENCH_OPS` (gets per engine cell,
//! default 50,000; scans a tenth), `GLUON_SEQ0_BENCH_KEYS` (store keys,
//! default 1,000,000), `GLUON_SEQ0_BENCH_LABEL`, `GLUON_SEQ0_BENCH_PASS`.
//! Each row: `seq0_bench row: label=.. pass=.. cell=.. store=.. ns=..`.

mod g1_util;
mod g2_util;
mod g3a_util;

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use g3a_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::page::validate_key_page;
use gluon_storage::{Db, Options};

const ROW: &str = "seq0_bench row:";

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default)
}

struct Cfg {
    label: String,
    pass: u64,
    reps: usize,
    ops: u64,
    keys: u64,
    cells: Vec<String>,
}

impl Cfg {
    fn row(&self, cell: &str, store: &str, ns: f64) {
        println!(
            "{ROW} label={} pass={} cell={cell} store={store} ns={ns:.1}",
            self.label, self.pass
        );
    }

    fn wants(&self, cell: &str) -> bool {
        self.cells.iter().any(|c| c == cell)
    }
}

/// `f` once untimed, then `reps` times: ns per item over the timed reps.
fn per_item(reps: usize, items: usize, mut f: impl FnMut() -> usize) -> f64 {
    assert_eq!(f(), items, "warm-up pass");
    let t = Instant::now();
    let mut done = 0usize;
    for _ in 0..reps {
        done += f();
    }
    let ns = t.elapsed().as_nanos() as f64;
    assert_eq!(done, reps * items);
    ns / done as f64
}

// ───────────────────────────── page corpora ─────────────────────────────

/// One corpus: the pages of one table, its key pages and the keys.
struct Corpus {
    name: &'static str,
    pages: Vec<PageBuf>,
    ctx: TableContext,
    key_pages: Vec<u32>,
    keys: Vec<Vec<u8>>,
}

/// `n` distinct random 16-byte keys, sorted.
fn keys16(seed: u64, n: usize) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(seed);
    let mut ks = std::collections::BTreeSet::new();
    while ks.len() < n {
        ks.insert(random_bytes(&mut rng, 16));
    }
    ks.into_iter().collect()
}

/// A table of `keys` (one version each, seq `seq(i)`, `len`-byte values)
/// under `(C, O)` = `(c, 0)`, built at scalar; B sets `lean_pages`.
fn corpus(
    name: &'static str,
    keys: Vec<Vec<u8>>,
    seq: impl Fn(usize) -> u64,
    len: usize,
    c: usize,
) -> Corpus {
    #[allow(unused_mut)]
    let mut o = topts_co(c, 0);
    o.groups.lean_pages = true; // SEQ0_BENCH_B_ONLY
    let mut rng = SimRng::new(0x060_B00C ^ len as u64);
    let mut b = Table2Builder::with_kernels(MemSink::default(), o, ID, scalar()).unwrap();
    for (i, k) in keys.iter().enumerate() {
        b.add(k, seq(i), Kind::Value, &value_bytes(&mut rng, len))
            .unwrap();
    }
    let (sink, meta) = b.finish().unwrap();
    let f = meta.footer;
    let ctx = TableContext {
        object_id: ID.object_id,
        seed: seed_of(&ID),
        cutoffs: cut(c, 0),
        group_pages: f.group_pages,
        large_pages: f.large_pages,
        ilv: false,
        codec: gluon_storage::page::CodecContext::NONE,
    };
    let key_pages = key_page_numbers(&sink.pages, f.group_pages);
    Corpus {
        name,
        pages: sink.pages,
        ctx,
        key_pages,
        keys,
    }
}

fn corpora() -> Vec<Corpus> {
    let k0 = keys16(0x060_B001, 3_000);
    vec![
        corpus("live", k0.clone(), |i| 1_000_000 + i as u64, 1_500, 0),
        corpus("seq0", k0, |_| 0, 1_500, 0),
        corpus(
            "c2048",
            keys16(0x060_B002, 20_000),
            |i| 5_000_000 + i as u64,
            100,
            2048,
        ),
    ]
}

fn parse_cell(cfg: &Cfg, c: &Corpus) {
    let k = gluon_simd::kernels();
    let ns = per_item(cfg.reps, c.key_pages.len(), || {
        let mut ok = 0;
        for &p in &c.key_pages {
            ok += usize::from(
                KeyPageView::parse_with_kernels(black_box(&c.pages[p as usize]), p, &c.ctx, k)
                    .is_ok(),
            );
        }
        ok
    });
    cfg.row("parse", c.name, ns);
}

fn validate_cell(cfg: &Cfg, c: &Corpus) {
    let k = gluon_simd::kernels();
    let ns = per_item(cfg.reps, c.key_pages.len(), || {
        let mut ok = 0;
        for &p in &c.key_pages {
            ok += usize::from(
                validate_key_page(black_box(&c.pages[p as usize]), p, &c.ctx, k).is_ok(),
            );
        }
        ok
    });
    cfg.row("validate", c.name, ns);
}

/// The views of every key page, parsed outside the timing.
fn views(c: &Corpus) -> Vec<KeyPageView<'_>> {
    let k = gluon_simd::kernels();
    c.key_pages
        .iter()
        .map(|&p| KeyPageView::parse_with_kernels(&c.pages[p as usize], p, &c.ctx, k).unwrap())
        .collect()
}

fn get_cell(cfg: &Cfg, c: &Corpus) {
    let vs = views(c);
    // Each probe with the view that holds it.
    let mut at = Vec::with_capacity(c.keys.len());
    let mut v = 0usize;
    for key in &c.keys {
        while vs[v].find(key).is_none() {
            v += 1;
        }
        at.push(v);
    }
    let mut rng = SimRng::new(0x060_B0E7);
    let probes: Vec<(usize, &[u8])> = (0..4_000)
        .map(|_| {
            let i = rng.below(c.keys.len() as u64) as usize;
            (at[i], c.keys[i].as_slice())
        })
        .collect();
    let ns = per_item(cfg.reps / 4 + 1, probes.len(), || {
        let mut found = 0;
        for &(vi, key) in &probes {
            if let Some(i) = vs[vi].get(black_box(key), MAX_SEQ) {
                black_box(vs[vi].value(i));
                found += 1;
            }
        }
        found
    });
    cfg.row("get", c.name, ns);
}

fn scan_cell(cfg: &Cfg, c: &Corpus) {
    let vs = views(c);
    let mut e = PageEntry {
        key: Vec::new(),
        seq: 0,
        kind: ValueKind::Tombstone,
        same_key: false,
        value: ValueLoc::None,
    };
    let ns = per_item(cfg.reps, vs.len(), || {
        for v in &vs {
            for i in 0..v.len() {
                v.entry_into(i, &mut e);
                black_box(&e);
            }
        }
        vs.len()
    });
    cfg.row("scan", c.name, ns);
}

// ───────────────────────────── engine cells ─────────────────────────────

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(1_500, (i % 251) as u8);
    v
}

fn options(background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = 0;
    o.inline_value_max = 0;
    // No compaction while loading: `compact_all` does it all, timed.
    o.l0_compaction_trigger = 1_000;
    o.l0_stop_trigger = 1_000;
    o.background = background;
    o.lean_pages = true; // SEQ0_BENCH_B_ONLY
    o
}

fn store_dir(cfg: &Cfg) -> PathBuf {
    std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect("GLUON_BENCH_DIR must name a directory on a RAM disk")
        .join(format!("seq0-{}", cfg.label))
}

fn load(cfg: &Cfg) {
    let dir = store_dir(cfg);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..cfg.keys).collect();
    let mut rng = SimRng::new(0x060_10AD);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let db = Db::open(Arc::new(StdFs), &dir, options(Background::Threads)).unwrap();
    for &i in &order {
        db.put(&key(i), &value(i)).unwrap();
    }
    db.flush().unwrap();
    let t = Instant::now();
    db.compact_all().unwrap();
    let ns = t.elapsed().as_nanos() as f64;
    let shape = db.shape();
    db.close().unwrap();
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    let bytes: u64 = shape.bytes.iter().sum();
    cfg.row("compact_all", "store", ns);
    cfg.row("bytes_per_key", "store", bytes as f64 / cfg.keys as f64);
    println!(
        "loaded {}: tables per level {:?}, bytes {bytes}",
        dir.display(),
        shape.tables
    );
}

fn engine_cells(cfg: &Cfg) {
    let dir = store_dir(cfg);
    assert!(
        dir.join("LOADED").exists(),
        "no loaded store at {}: run the load cell first",
        dir.display()
    );
    let keys = cfg.keys;
    let db = Db::open(StdFs::uncached(), &dir, options(Background::Inline)).unwrap();
    if cfg.wants("uncached_get") {
        let mut rng = SimRng::new(0x060_06E7 ^ cfg.pass);
        let ops = cfg.ops;
        for _ in 0..ops / 10 {
            black_box(db.get(&key(rng.below(keys))).unwrap());
        }
        let t = Instant::now();
        for _ in 0..ops {
            let v = db.get(&key(rng.below(keys))).unwrap();
            assert_eq!(v.as_ref().map(Vec::len), Some(1_500));
            black_box(v);
        }
        cfg.row(
            "uncached_get",
            "store",
            t.elapsed().as_nanos() as f64 / ops as f64,
        );
    }
    if cfg.wants("cold_seek100") {
        let mut rng = SimRng::new(0x060_05EE ^ cfg.pass);
        let ops = cfg.ops / 10;
        for _ in 0..ops / 10 {
            black_box(db.scan(&key(rng.below(keys)), None, 100).unwrap());
        }
        let t = Instant::now();
        for _ in 0..ops {
            black_box(db.scan(&key(rng.below(keys)), None, 100).unwrap());
        }
        cfg.row(
            "cold_seek100",
            "store",
            t.elapsed().as_nanos() as f64 / ops as f64,
        );
    }
    db.close().unwrap();
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn seq0_bench_cells() {
    let cfg = Cfg {
        label: env_str("GLUON_SEQ0_BENCH_LABEL", "run"),
        pass: env_u64("GLUON_SEQ0_BENCH_PASS", 1),
        reps: env_u64("GLUON_SEQ0_BENCH_REPS", 200) as usize,
        ops: env_u64("GLUON_SEQ0_BENCH_OPS", 50_000),
        keys: env_u64("GLUON_SEQ0_BENCH_KEYS", 1_000_000),
        cells: env_str(
            "GLUON_SEQ0_BENCH_CELLS",
            "parse,validate,get,scan,uncached_get,cold_seek100",
        )
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect(),
    };
    println!("level {}", gluon_simd::kernels().level());
    if cfg.wants("load") {
        load(&cfg);
    }
    if ["parse", "validate", "get", "scan"]
        .iter()
        .any(|c| cfg.wants(c))
    {
        for c in corpora() {
            let mut d = Vec::with_capacity(c.pages.len() * PAGE_SIZE);
            for p in &c.pages {
                d.extend_from_slice(p);
            }
            println!(
                "corpus {}: digest {:016x}, {} key pages, {} pages",
                c.name,
                xxh3(&d, 0),
                c.key_pages.len(),
                c.pages.len()
            );
            let page_store = c.name != "c2048";
            if cfg.wants("parse") {
                parse_cell(&cfg, &c);
            }
            if cfg.wants("validate") && page_store {
                validate_cell(&cfg, &c);
            }
            if cfg.wants("get") {
                get_cell(&cfg, &c);
            }
            if cfg.wants("scan") && page_store {
                scan_cell(&cfg, &c);
            }
        }
    }
    if cfg.wants("uncached_get") || cfg.wants("cold_seek100") {
        engine_cells(&cfg);
    }
}
