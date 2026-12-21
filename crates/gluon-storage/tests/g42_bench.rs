//! Slice 042, acceptance 4: the page-verification microbenchmark, A/B.
//! `#[ignore]`: run only with the maintainer's approval, release, on a
//! RAM disk, nothing else heavy running.
//!
//! The file uses only APIs that exist at `main` `434e670` (with
//! `tests/g42_bench_util/` copied beside it), so the same file builds the
//! A side there; the two binaries are run alternately, pass by pass, and
//! judged by the per-pass ratios B / A.
//!
//! Page cells, at the process kernels (the best level), over the fixed
//! corpus of `g42_bench_util` (its digest is printed, equal at A and B):
//!
//! - `kp100`: ns per key page verified (`validate_key_page`), 16-byte keys,
//!   100-byte inline values;
//! - `kp_runs`: ns per key-only page with runs (1.5 KB `RunValue`s);
//! - `kp_pv`: ns per key page with a shared prefix and old versions;
//! - `rhash`: ns per run page checked against `rhash`
//!   (`KeyPageView::verify_run_page`, the view parsed outside the timing);
//! - `descend`: ns per index descent (`page::index::descend` from the
//!   root of `kp100`'s table: every index page on the path verified).
//!
//! Engine cells (the `Db` API, 1 reader, through `StdFs::uncached()` with
//! the block cache off, so every page is read and verified):
//!
//! - `uncached_get`: ns per `Db::get` of a present key (store `v1500`:
//!   500,000 keys, 1.5 KB values; or `v100`: 1,000,000 keys, 100 B);
//! - `cold_seek100`: ns per `Db::scan(random key, None, 100)`.
//!
//! The stores live under `$GLUON_BENCH_DIR/g42-<store>` (a RAM disk), are
//! loaded once by the `load` cell, and are read by both binaries (the
//! format is unchanged, so A and B read the same files).
//!
//! ```sh
//! # A: main 434e670 with this file and tests/g42_bench_util/ copied in.
//! # B: this branch. Build both test binaries (--no-run), then:
//! GLUON_G42_BENCH_CELLS=load $B --ignored --nocapture --exact g42_bench_cells
//! for pass in 1 2 3 4 5 6; do
//!   GLUON_G42_BENCH_LABEL=A GLUON_G42_BENCH_PASS=$pass $A --ignored --nocapture --exact g42_bench_cells
//!   GLUON_G42_BENCH_LABEL=B GLUON_G42_BENCH_PASS=$pass $B --ignored --nocapture --exact g42_bench_cells
//! done | grep 'g42_bench row:'
//! ```
//!
//! Knobs: `GLUON_G42_BENCH_CELLS` (default every page cell and every
//! engine cell; `load` loads the stores), `GLUON_G42_BENCH_REPS` (passes
//! over each page corpus, default 200), `GLUON_G42_BENCH_OPS` (gets per
//! engine cell, default 50,000; scans are a tenth), `GLUON_G42_BENCH_STORES`
//! (default `v1500,v100`), `GLUON_G42_BENCH_LABEL`, `GLUON_G42_BENCH_PASS`.
//! Each row: `g42_bench row: label=.. pass=.. cell=.. store=.. ns=..`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g42_bench_util;

use std::hint::black_box;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use g3a_util::*;
use g42_bench_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::page::validate_key_page;
use gluon_storage::{Db, Options};

const ROW: &str = "g42_bench row:";

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn list(name: &str, default: &str) -> Vec<String> {
    env_str(name, default)
        .split(',')
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .collect()
}

struct Cfg {
    label: String,
    pass: u64,
    reps: usize,
    ops: u64,
    cells: Vec<String>,
    stores: Vec<String>,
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

fn key_pages_cell(cfg: &Cfg, cell: &str, c: &Corpus) {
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
    cfg.row(cell, c.name, ns);
}

fn rhash_cell(cfg: &Cfg, c: &Corpus) {
    let k = gluon_simd::kernels();
    let views: Vec<KeyPageView<'_>> = c
        .key_pages
        .iter()
        .map(|&p| KeyPageView::parse_with_kernels(&c.pages[p as usize], p, &c.ctx, k).unwrap())
        .collect();
    let mut work = Vec::new();
    for (vi, &p) in c.key_pages.iter().enumerate() {
        for j in 0..views[vi].run_pages() {
            work.push((vi, j, &c.pages[p as usize + 1 + j as usize]));
        }
    }
    assert_eq!(work.len(), c.run_pages.len());
    let ns = per_item(cfg.reps, work.len(), || {
        let mut ok = 0;
        for &(vi, j, rp) in &work {
            ok += usize::from(views[vi].verify_run_page(j, black_box(rp)).is_ok());
        }
        ok
    });
    cfg.row("rhash", c.name, ns);
}

fn descend_cell(cfg: &Cfg, c: &Corpus) {
    let k = gluon_simd::kernels();
    let ictx = c.index_ctx();
    let mut rng = SimRng::new(0x0042_D001);
    let probes: Vec<&[u8]> = (0..1000)
        .map(|_| c.keys[rng.below(c.keys.len() as u64) as usize].as_slice())
        .collect();
    let ns = per_item(cfg.reps / 4 + 1, probes.len(), || {
        let mut found = 0;
        for key in &probes {
            let mut fetch = |no: u32| -> Result<&PageBuf, Error> { Ok(&c.pages[no as usize]) };
            found += usize::from(
                descend(&ictx, &mut fetch, black_box(key), MAX_SEQ, k)
                    .unwrap()
                    .is_some(),
            );
        }
        found
    });
    cfg.row("descend", c.name, ns);
}

// ───────────────────────────── engine cells ─────────────────────────────

fn store_shape(store: &str) -> (u64, usize) {
    match store {
        "v1500" => (500_000, 1500),
        "v100" => (1_000_000, 100),
        other => panic!("unknown store {other:?}"),
    }
}

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64, len: usize) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(len, (i % 251) as u8);
    v
}

fn options(cache: u64, background: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.wal_segment_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.sync_writes = false;
    o.block_cache_bytes = cache;
    o.background = background;
    o
}

fn store_dir(store: &str) -> PathBuf {
    std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect("GLUON_BENCH_DIR must name a directory on a RAM disk")
        .join(format!("g42-{store}"))
}

fn load(store: &str) {
    let (keys, vlen) = store_shape(store);
    let dir = store_dir(store);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let mut order: Vec<u64> = (0..keys).collect();
    let mut rng = SimRng::new(0x0042_10AD);
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let db = Db::open(Arc::new(StdFs), &dir, options(8 << 20, Background::Threads)).unwrap();
    for &i in &order {
        db.put(&key(i), &value(i, vlen)).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    let shape = db.shape();
    db.close().unwrap();
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    println!(
        "loaded {}: tables per level {:?}",
        dir.display(),
        shape.tables
    );
}

fn engine_cells(cfg: &Cfg, store: &str) {
    let (keys, vlen) = store_shape(store);
    let dir = store_dir(store);
    assert!(
        dir.join("LOADED").exists(),
        "no loaded store at {}: run the load cell first",
        dir.display()
    );
    let db = Db::open(StdFs::uncached(), &dir, options(0, Background::Inline)).unwrap();
    if cfg.wants("uncached_get") {
        let mut rng = SimRng::new(0x0004_26E7 ^ cfg.pass);
        let ops = cfg.ops;
        for _ in 0..ops / 10 {
            black_box(db.get(&key(rng.below(keys))).unwrap());
        }
        let t = Instant::now();
        for _ in 0..ops {
            let v = db.get(&key(rng.below(keys))).unwrap();
            assert_eq!(v.as_ref().map(Vec::len), Some(vlen));
            black_box(v);
        }
        cfg.row(
            "uncached_get",
            store,
            t.elapsed().as_nanos() as f64 / ops as f64,
        );
    }
    if cfg.wants("cold_seek100") {
        let mut rng = SimRng::new(0x0004_25EE ^ cfg.pass);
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
            store,
            t.elapsed().as_nanos() as f64 / ops as f64,
        );
    }
    db.close().unwrap();
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture and an approval token"]
fn g42_bench_cells() {
    let cfg = Cfg {
        label: env_str("GLUON_G42_BENCH_LABEL", "run"),
        pass: env_count("GLUON_G42_BENCH_PASS", 1),
        reps: env_count("GLUON_G42_BENCH_REPS", 200) as usize,
        ops: env_count("GLUON_G42_BENCH_OPS", 50_000),
        cells: list(
            "GLUON_G42_BENCH_CELLS",
            "kp100,kp_runs,kp_pv,rhash,descend,uncached_get,cold_seek100",
        ),
        stores: list("GLUON_G42_BENCH_STORES", "v1500,v100"),
    };
    if cfg.wants("load") {
        for s in &cfg.stores {
            load(s);
        }
    }
    let page_cells = ["kp100", "kp_runs", "kp_pv", "rhash", "descend"];
    if page_cells.iter().any(|c| cfg.wants(c)) {
        let (a, r, p) = (kp100(), runs1500(), pv());
        for c in [&a, &r, &p] {
            println!(
                "corpus {}: digest {:016x}, {} key pages, {} run pages, {} index pages",
                c.name,
                c.digest(),
                c.key_pages.len(),
                c.run_pages.len(),
                c.index_pages.len()
            );
        }
        if cfg.wants("kp100") {
            key_pages_cell(&cfg, "kp100", &a);
        }
        if cfg.wants("kp_runs") {
            key_pages_cell(&cfg, "kp_runs", &r);
        }
        if cfg.wants("kp_pv") {
            key_pages_cell(&cfg, "kp_pv", &p);
        }
        if cfg.wants("rhash") {
            rhash_cell(&cfg, &r);
        }
        if cfg.wants("descend") {
            descend_cell(&cfg, &a);
        }
    }
    if cfg.wants("uncached_get") || cfg.wants("cold_seek100") {
        for s in &cfg.stores {
            engine_cells(&cfg, s);
        }
    }
}
