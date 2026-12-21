//! Slice CD speed proofs (design 06 §8.3 C8 "raw-value cached get ≤ 1.02×
//! `main`", C10 "scan of raw values ≤ 1.02× `main`"; the proofs "cached
//! packed get ns against a raw get, same run" and "scan ns per entry,
//! packed against raw, same run", reported, no bar: §5.4, Q18 closed).
//! `#[ignore]`: the implementer runs it at the end, release, on a RAM disk,
//! nothing else heavy running, **once on `cade3f0` (A) and once on the
//! slice's tree (B)**, and compares the `codec0_*` rows (B / A ≤ 1.02).
//! The file uses only APIs `cade3f0` has (`Db`, `IterOptions`, and
//! `tests/cc_util`'s `packed_store` / `Spec::new` / `opts` and
//! `Fixture::model`), so it is copied into a
//! `cade3f0` worktree unchanged; there the packed cells print `n/a`
//! (packed reads are `Corruption` before C8):
//!
//! ```sh
//! GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test -p gluon-storage --release \
//!     --test cd_speed_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Stores (all on `SimFs`, every page cached: the block cache holds the
//! whole store, warmed before timing):
//!
//! - **codec 0:** `GLUON_CD_BENCH_KEYS` keys (default 50,000) of 24 B, 100 B
//!   values, every 16th 2,000 B (in a run), flushed and compacted to L1;
//!   runs layout.
//! - **packed:** `tests/cc_util`'s packed store (L1, a dictionary), runs
//!   and ILV.
//!
//! Rows (medians of `GLUON_CD_BENCH_ROUNDS` rounds, default 11, the first a
//! warm-up):
//!
//! - `cd_speed_bench row: cell=codec0_get ns=<per get>` (seeded random
//!   keys; the bar's row)
//! - `cd_speed_bench row: cell=codec0_scan ns=<per entry>` (one `DbIter`
//!   over the whole store; the bar's row)
//! - `cd_speed_bench row: cell=packed_get layout=<l> ns=<per get of a packed key>`
//! - `cd_speed_bench row: cell=packed_store_raw_get layout=<l> ns=<per get of a raw key>`
//! - `cd_speed_bench row: cell=packed_scan layout=<l> ns=<per entry>`
//! - `cd_speed_bench row: cell=raw_twin_get layout=<l> ns=<per get>`: the
//!   same packed keys, in the same order, read from the raw twin (slice CD
//!   fix round: the cost of decoding at equal value sizes)
//! - `cd_speed_bench row: cell=raw_twin_scan layout=<l> ns=<per entry>`
//! - `cd_speed_bench row: cell=packed_vs_raw_twin layout=<l> get=<x> scan=<x>`:
//!   `packed_get / raw_twin_get` and `packed_scan / raw_twin_scan`
//!   (`n/a` where a packed cell is)
//!
//! **The raw twin** here is a codec-0 store of the packed store's live
//! pairs (its model), written by the engine, flushed and compacted to L1
//! under the same layout and options, cached whole: the keys and values
//! of `cc_util::Twin::Raw`, built from the model because `cade3f0`'s
//! `cc_util` has no `Twin`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, IterOptions, Options, WriteBatch, budget};

use cc_util::{Fixture, Shape, Spec, ilv4, packed_store};

fn env(k: &str, d: usize) -> usize {
    std::env::var(k)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(d)
}

/// Raises `o.memory_budget` (never lowers it) so the shares fit: memtables
/// (`memtable_bytes × (max_imms + 1)`) + block cache + background reserve +
/// decoder pool + the metadata floor. Call after every other knob is set.
fn fit_budget(o: &mut Options) {
    let memtables = (o.memtable_bytes as u64) * (o.max_imms as u64 + 1);
    let need = memtables
        + o.block_cache_bytes
        + budget::background_reserve(o)
        + budget::decoder_pool_bytes(o)
        + budget::MIN_METADATA_BYTES;
    o.memory_budget = o.memory_budget.max(need);
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// A fixed xorshift sequence of indices below `n`.
fn order(n: usize, len: usize) -> Vec<usize> {
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % n as u64) as usize
        })
        .collect()
}

/// ns per get of `keys` in `ord`, `None` if any get fails.
fn time_gets(db: &Db, keys: &[Vec<u8>], ord: &[usize]) -> Option<f64> {
    let t0 = Instant::now();
    let mut sum = 0usize;
    for &i in ord {
        match db.get(black_box(&keys[i])) {
            Ok(v) => sum += v.map_or(0, |v| v.len()),
            Err(_) => return None,
        }
    }
    black_box(sum);
    Some(t0.elapsed().as_nanos() as f64 / ord.len() as f64)
}

/// ns per entry of one full forward scan, `None` on an error.
fn time_scan(db: &Db) -> Option<f64> {
    let t0 = Instant::now();
    let mut it = db.iter(IterOptions::default()).ok()?;
    it.seek_to_first().ok()?;
    let (mut n, mut sum) = (0usize, 0usize);
    while it.valid() {
        sum += it.value().map_or(0, <[u8]>::len);
        n += 1;
        it.next().ok()?;
    }
    black_box(sum);
    Some(t0.elapsed().as_nanos() as f64 / n.max(1) as f64)
}

/// The raw twin of `fx` (see the module docs), its block cache `cache`.
fn raw_twin(fx: &Fixture, layout: ValueLayout, cache: u64) -> Db {
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let mut o = cc_util::opts(layout);
    o.block_cache_bytes = cache;
    fit_budget(&mut o);
    let db = Db::open(fs, verify_util::dir(), o).unwrap();
    let mut b = WriteBatch::new();
    for (k, v) in &fx.model {
        if let Some(v) = v {
            b.put(k, v);
        }
    }
    db.write(&b, true).unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    db
}

fn ratio(a: &mut [f64], b: &mut [f64]) -> String {
    if a.is_empty() || b.is_empty() {
        "n/a".to_owned()
    } else {
        format!("{:.3}", median(a) / median(b))
    }
}

fn row(cell: &str, extra: &str, v: &mut [f64]) {
    if v.is_empty() {
        println!("cd_speed_bench row: cell={cell}{extra} ns=n/a");
    } else {
        println!("cd_speed_bench row: cell={cell}{extra} ns={:.1}", median(v));
    }
}

#[test]
#[ignore]
fn cd_get_and_scan_ns() {
    let rounds = env("GLUON_CD_BENCH_ROUNDS", 11).max(2);
    let n = env("GLUON_CD_BENCH_KEYS", 50_000);

    // ── codec 0 ──
    let fs = SimFs::new();
    let fs_arc: Arc<dyn Fs> = Arc::new(fs.clone());
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.table_bytes = 256 << 20;
    o.block_cache_bytes = 256 << 20;
    o.reserve_bytes = Some(0);
    o.background = Background::Inline;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    fit_budget(&mut o);
    let db = Db::open(Arc::clone(&fs_arc), verify_util::dir(), o.clone()).unwrap();
    let keys: Vec<Vec<u8>> = (0..n)
        .map(|i| format!("cd-bench/{i:016}").into_bytes())
        .collect();
    let mut x = 0x0123_4567_89AB_CDEFu64;
    for chunk in keys.chunks(4096) {
        let mut b = WriteBatch::new();
        for (j, k) in chunk.iter().enumerate() {
            let len = if j % 16 == 0 { 2000 } else { 100 };
            let v: Vec<u8> = (0..len)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    x as u8
                })
                .collect();
            b.put(k, &v);
        }
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    let ord = order(n, n.min(50_000));
    time_scan(&db);
    time_gets(&db, &keys, &ord);
    let (mut get, mut scan) = (Vec::new(), Vec::new());
    for round in 0..rounds {
        let g = time_gets(&db, &keys, &ord).expect("codec-0 get");
        let s = time_scan(&db).expect("codec-0 scan");
        if round > 0 {
            get.push(g);
            scan.push(s);
        }
    }
    row("codec0_get", "", &mut get);
    row("codec0_scan", "", &mut scan);
    db.close().unwrap();

    // ── packed ──
    for (name, layout) in [("runs", ValueLayout::Runs), ("ilv4", ilv4())] {
        let fx = packed_store(&Spec::new(Shape::L1, layout, true));
        let mut o = fx.opts.clone();
        o.block_cache_bytes = 64 << 20;
        fit_budget(&mut o);
        let db = Db::open(fx.dyn_fs(), verify_util::dir(), o).unwrap();
        let packed = fx.packed_keys();
        let raw = fx.raw_keys();
        let (op, or) = (order(packed.len(), 20_000), order(raw.len(), 20_000));
        time_scan(&db);
        time_gets(&db, &packed, &op);
        time_gets(&db, &raw, &or);
        let (mut pg, mut rg, mut ps) = (Vec::new(), Vec::new(), Vec::new());
        for round in 0..rounds {
            let p = time_gets(&db, &packed, &op);
            let r = time_gets(&db, &raw, &or).expect("raw get in the packed store");
            let s = time_scan(&db);
            if round > 0 {
                if let Some(p) = p {
                    pg.push(p);
                }
                rg.push(r);
                if let Some(s) = s {
                    ps.push(s);
                }
            }
        }
        db.close().unwrap();

        // The raw twin: the same packed keys, in the same order, and the
        // same entries scanned, with every value raw.
        let twin = raw_twin(&fx, layout, 64 << 20);
        time_scan(&twin);
        time_gets(&twin, &packed, &op);
        let (mut tg, mut ts) = (Vec::new(), Vec::new());
        for round in 0..rounds {
            let g = time_gets(&twin, &packed, &op).expect("raw twin get");
            let s = time_scan(&twin).expect("raw twin scan");
            if round > 0 {
                tg.push(g);
                ts.push(s);
            }
        }
        twin.close().unwrap();

        let l = format!(" layout={name}");
        row("packed_get", &l, &mut pg);
        row("packed_store_raw_get", &l, &mut rg);
        row("packed_scan", &l, &mut ps);
        row("raw_twin_get", &l, &mut tg);
        row("raw_twin_scan", &l, &mut ts);
        println!(
            "cd_speed_bench row: cell=packed_vs_raw_twin{l} get={} scan={}",
            ratio(&mut pg, &mut tg),
            ratio(&mut ps, &mut ts)
        );
    }
}
