//! Slice 029 review fix 2: cached gets on pinned and on unpinned tables.
//!
//! A store of 500k keys in 1 KiB blocks (8 tables) has about 7.5 MiB of
//! table metadata: between a quarter of the 16 MiB metadata share and all
//! of it, so it all stays loaded. Two copies are open at once: `roomy`,
//! with a share far larger (every table pinned), and `at floor`, with the
//! share at its floor. The same gets, on keys in the top quarter, every
//! block in the block cache, are timed in both, alternating passes, eight
//! rounds.
//!
//! Before review fix 2 the tables loaded once `live` passed a quarter of
//! the share were unpinned at floor, and a get on them read the table
//! through the handle's `ArcSwap` guard. With the reserve rule (the share
//! less `pin_reserve`'s metadata) every table is pinned there too: the
//! fixture asserts it. Wall clock here cannot resolve a 1% gap (two fully
//! pinned copies differ by up to 9% from run to run), so
//! [`one_store_for_instruction_counts`] runs one store per process for
//! instruction counts. Measured on the review fix (Apple M-series, 23
//! tables, 15 pinned at floor before the fix): before, roomy 2612.7 and at
//! floor 2722.1 instructions per get (+109.4, +4.2%); after, 2614.3 and
//! 2614.3.
//!
//! Ignored: run with
//! `scripts/heavy cargo test -p gluon-storage --release --test
//! table_cache_pin_bench -- --ignored --nocapture`.

mod table_cache_util;

use std::hint::black_box;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::TempDir;

const KEYS: u64 = 500_000;
const MIB: u64 = 1 << 20;
const CACHE: u64 = 512 * MIB;
const METADATA_FLOOR: u64 = 16 * MIB;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:013}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("value{i:013}").into_bytes();
    v.resize(100, (i % 251) as u8);
    v
}

fn options(budget: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 2 << 20;
    o.max_imms = 1;
    o.block_bytes = 1024;
    o.table_bytes = 8 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.block_cache_bytes = CACHE;
    o.background = Background::Inline;
    o.memory_budget = budget;
    o
}

/// The budget that leaves the metadata share at its floor with `CACHE`,
/// after the decoder pool (slice CC, C7, m5: taken from the metadata
/// share).
fn floor_budget(dir: &Path) -> u64 {
    let probe = options(1 << 40);
    let pool = gluon_storage::budget::decoder_pool_bytes(&probe);
    let db = Db::open(Arc::new(StdFs), dir, probe).unwrap();
    let u = db.memory_usage();
    db.close().unwrap();
    u.memtables.limit + u.background.limit + CACHE + pool + METADATA_FLOOR
}

/// Warms the block cache with one pass over `probes`.
fn warm(db: &Db, probes: &[Vec<u8>]) {
    for k in probes {
        black_box(db.get(k).unwrap());
    }
}

/// ns per get of one pass over `probes`.
fn pass(db: &Db, probes: &[Vec<u8>]) -> f64 {
    let t = Instant::now();
    let mut sum = 0usize;
    for k in probes {
        sum += db.get(black_box(k)).unwrap().map_or(0, |v| v.len());
    }
    black_box(sum);
    assert_eq!(sum, probes.len() * 100, "every probe hits");
    t.elapsed().as_nanos() as f64 / probes.len() as f64
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &to.join(e.file_name()));
        } else {
            std::fs::copy(e.path(), to.join(e.file_name())).unwrap();
        }
    }
}

const ROUNDS: usize = 8;

/// The store, built with every table pinned, compacted below L0.
fn build(dir: &Path) {
    let db = Db::open(Arc::new(StdFs), dir, options(1 << 40)).unwrap();
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
        b.put(&key(i), &value(i));
        if b.len() >= 1000 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    db.compact_all().unwrap();
    db.close().unwrap();
}

/// 1M gets on keys in the top quarter.
fn probes() -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(29);
    (0..1_000_000)
        .map(|_| key(KEYS * 3 / 4 + rng.below(KEYS / 4)))
        .collect()
}

/// For instruction counts (wall clock cannot resolve a 1% gap here: two
/// copies with every table pinned differ by up to 9%): one store per
/// process, `GLUON_PIN_BENCH_STORE=roomy|floor`, a warm-up pass then
/// `GLUON_PIN_BENCH_PASSES` timed passes (default 3; 0 for the baseline).
/// Run the test binary under `/usr/bin/time -l` (macOS: instructions
/// retired) with both and subtract the baseline: instructions per get.
#[test]
#[ignore = "benchmark: run one store per process under /usr/bin/time -l"]
fn one_store_for_instruction_counts() {
    let Some(which) = std::env::var_os("GLUON_PIN_BENCH_STORE") else {
        return;
    };
    let passes: usize = std::env::var("GLUON_PIN_BENCH_PASSES")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(3);
    let tmp = TempDir::new("pin-bench-one");
    let dir = tmp.path().join("db");
    build(&dir);
    let budget = if which == "floor" {
        floor_budget(&tmp.path().join("probe"))
    } else {
        1 << 40
    };
    let probes = probes();
    let db = Db::open(Arc::new(StdFs), &dir, options(budget)).unwrap();
    let st = db.table_cache_stats();
    let tables: usize = db.shape().tables.iter().sum();
    warm(&db, &probes);
    let ns: Vec<String> = (0..passes)
        .map(|_| format!("{:.1}", pass(&db, &probes)))
        .collect();
    println!(
        "store {which:?}: {} of {tables} tables pinned; {passes} passes of {} gets, ns/get {ns:?}",
        st.pinned,
        probes.len()
    );
    db.close().unwrap();
}

#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn cached_gets_pinned_and_unpinned() {
    let tmp = TempDir::new("pin-bench");
    let roomy_dir = tmp.path().join("roomy");
    build(&roomy_dir);
    let floor_dir = tmp.path().join("floor");
    copy_dir(&roomy_dir, &floor_dir);
    let floor = floor_budget(&tmp.path().join("probe"));
    let probes = probes();

    let roomy = Db::open(Arc::new(StdFs), &roomy_dir, options(1 << 40)).unwrap();
    let at_floor = Db::open(Arc::new(StdFs), &floor_dir, options(floor)).unwrap();
    let tables: usize = roomy.shape().tables.iter().sum();
    let (rs, fs, fu) = (
        roomy.table_cache_stats(),
        at_floor.table_cache_stats(),
        at_floor.memory_usage(),
    );
    assert_eq!(rs.pinned, tables as u64, "fixture: {rs:?}");
    assert_eq!(fu.metadata.limit, METADATA_FLOOR, "fixture: {fu:?}");
    assert!(
        fu.metadata.live > fu.metadata.limit / 4
            && fu.metadata.live <= fu.metadata.limit / 4 * 3
            && fs.evicted == 0,
        "fixture: metadata between a quarter and three quarters of the share, \
         all loaded: {fs:?} {fu:?}"
    );
    assert_eq!(
        fs.pinned, tables as u64,
        "metadata within the share less the reserve: every table pinned; {fs:?} {fu:?}"
    );
    println!(
        "{tables} tables, metadata {} B of a {} B share: roomy pins {}, at floor pins {}",
        fu.metadata.live, fu.metadata.limit, rs.pinned, fs.pinned
    );
    warm(&roomy, &probes);
    warm(&at_floor, &probes);
    let mut rows = Vec::new();
    for round in 0..ROUNDS {
        // Alternate which goes first.
        let (a, b) = if round % 2 == 0 {
            (pass(&roomy, &probes), pass(&at_floor, &probes))
        } else {
            let b = pass(&at_floor, &probes);
            (pass(&roomy, &probes), b)
        };
        rows.push([a, b]);
    }
    roomy.close().unwrap();
    at_floor.close().unwrap();
    let mean = |i: usize| rows.iter().map(|r| r[i]).sum::<f64>() / rows.len() as f64;
    let median = |i: usize| {
        let mut v: Vec<f64> = rows.iter().map(|r| r[i]).collect();
        v.sort_by(f64::total_cmp);
        (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0
    };
    println!("| round | roomy ns/get | at floor ns/get |");
    println!("|---|---|---|");
    for (i, r) in rows.iter().enumerate() {
        println!("| {i} | {:.1} | {:.1} |", r[0], r[1]);
    }
    for (name, f) in [
        ("mean", &mean as &dyn Fn(usize) -> f64),
        ("median", &median),
    ] {
        println!(
            "| {name} | {:.1} | {:.1} ({:+.1}%) |",
            f(0),
            f(1),
            (f(1) / f(0) - 1.0) * 100.0
        );
    }
}
