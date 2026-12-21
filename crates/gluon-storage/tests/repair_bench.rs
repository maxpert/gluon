//! Slice 059c §6 "Speed": repair against `compact_all` on the same store
//! (`#[ignore]`; not a red test; runs only with the maintainer's approval
//! token). Gate: repair time at most 1.5 x `compact_all` time.
//!
//! The store: `GLUON_REPAIR_BENCH_KEYS` (default 1M) keys of 16 bytes
//! (`k{i:015}`) with 100-byte values, written in a fixed shuffled order (a
//! multiplicative permutation of the index, deterministic) in batches of
//! 1,000 through `StdFs::uncached()`, with `Background::Manual`, an 8 MiB
//! memtable and L0 triggers raised so that nothing compacts during the
//! load: every flushed table stays in L0 and the tables overlap in key
//! range, so `compact_all` must merge and rewrite every byte, as repair
//! does. The store is closed without compacting. It lives in
//! `$GLUON_BENCH_DIR/repair-<keys>` (a RAM disk, the guidelines); each timed
//! cell works on a fresh copy of it, made outside the timed region.
//!
//! Cells (`GLUON_REPAIR_BENCH_CELLS`, default `load,compact,repair`); each
//! cell works alone (the store is built, untimed, if it does not exist)
//! and always prints its line(s), straight to stdout, so no `--nocapture`
//! is needed:
//!
//! - **`load`**: (re)builds the store; prints its tables per level and bytes.
//! - **`compact`**: opens a copy, times `Db::compact_all`, closes. Prints
//!   FAIL, not a time, if it did not rewrite about the input's bytes.
//! - **`repair`**: times `repair::repair` on a copy (the manifest intact),
//!   then opens the result and checks a sample of keys.
//!
//! `GLUON_REPAIR_BENCH_REPEAT` (default 1) repeats each timed cell that
//! many times, each on a fresh copy, printing every time and the median
//! (for profiling a cell long enough for `/usr/bin/sample`). MB/s is the
//! input tables' bytes over the cell's time. When `compact` and `repair`
//! both run in one process the ratio of medians is printed.

use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options, WriteBatch};

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn keys() -> u64 {
    env_u64("GLUON_REPAIR_BENCH_KEYS", 1_000_000)
}

fn root() -> PathBuf {
    std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .expect(
            "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark data never \
         touches the SSD)",
        )
}

fn base() -> PathBuf {
    root().join(format!("repair-{}", keys()))
}

fn key(i: u64) -> Vec<u8> {
    format!("k{i:015}").into_bytes()
}

fn value(i: u64) -> Vec<u8> {
    let mut v = format!("v{i:015}").into_bytes();
    v.resize(100, b'.');
    v
}

fn options() -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Manual;
    o.memory_budget = 1 << 30;
    o.memtable_bytes = 16 << 20;
    // Nothing compacts during the load; L0 holds every flushed table. The
    // background share grows with the L0 stop trigger: (stop + max_imms + 1)
    // x (block_bytes + 8.5 KiB) = (64 + 2 + 1) x 12.5 KiB = 0.8 MiB, so 64
    // fits the 1 GiB budget (a trigger of 1 << 20 needed 13 GB). 1M keys x
    // 116 B = 116 MB, about 150 MB with memtable overhead: ~10 tables of 16
    // MiB, far below 64, so no compaction is due and no write stalls. The
    // memtables share is 16 MiB x 3 = 48 MiB.
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

/// Prints one line straight to stdout (libtest's capture does not see it).
fn out(line: &str) {
    let mut o = std::io::stdout().lock();
    let _ = writeln!(o, "{line}");
    let _ = o.flush();
}

/// The `n`-th key index in the load order: `(n * a) mod keys` with `a`
/// coprime to `keys` and near the golden ratio of it, a fixed permutation.
fn shuffled(n: u64, a: u64) -> u64 {
    ((n as u128 * a as u128) % keys() as u128) as u64
}

fn multiplier() -> u64 {
    fn gcd(a: u64, b: u64) -> u64 {
        if b == 0 { a } else { gcd(b, a % b) }
    }
    let k = keys();
    let mut a = (k as f64 * 0.618_033_988_75) as u64 | 1;
    while gcd(a, k) != 1 {
        a += 2;
    }
    a
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn repeat() -> usize {
    env_u64("GLUON_REPAIR_BENCH_REPEAT", 1).max(1) as usize
}

fn copy_dir(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for e in std::fs::read_dir(from).unwrap() {
        let e = e.unwrap();
        let t = to.join(e.file_name());
        if e.file_type().unwrap().is_dir() {
            copy_dir(&e.path(), &t);
        } else {
            std::fs::copy(e.path(), &t).unwrap();
        }
    }
}

fn copy(cell: &str) -> PathBuf {
    let from = base();
    if !from.join("LOADED").exists() {
        load();
    }
    let to = root().join(format!("repair-{}-{cell}", keys()));
    let _ = std::fs::remove_dir_all(&to);
    copy_dir(&from, &to);
    std::fs::remove_file(to.join("LOADED")).unwrap();
    to
}

/// Bytes of the store's tables (the inputs both cells read).
fn table_bytes(dir: &Path) -> u64 {
    std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap())
        .filter(|e| e.file_name().to_string_lossy().ends_with(".gtb"))
        .map(|e| e.metadata().unwrap().len())
        .sum()
}

fn load() {
    let dir = base();
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let db = Db::open(StdFs::uncached(), &dir, options()).unwrap();
    let mut b = WriteBatch::new();
    let a = multiplier();
    for n in 0..keys() {
        let i = shuffled(n, a);
        b.put(&key(i), &value(i));
        if b.len() >= 1000 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
            // Manual mode: flush sealed memtables (no compaction is due).
            while db.run_background_once().unwrap() {}
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    while db.run_background_once().unwrap() {}
    db.close().unwrap();
    // The shape, from a dry run (it writes nothing).
    let mut ro = RepairOptions::new(options());
    ro.dry_run = true;
    let r = repair(StdFs::uncached(), &dir, &ro).unwrap();
    let mut per_level = std::collections::BTreeMap::<usize, usize>::new();
    for t in &r.tables {
        *per_level.entry(t.level.unwrap_or(usize::MAX)).or_default() += 1;
    }
    std::fs::write(dir.join("LOADED"), b"").unwrap();
    out(&format!(
        "cell=load keys={} table_bytes={} tables_per_level={per_level:?} outputs={}",
        keys(),
        table_bytes(&dir),
        r.output_tables.len()
    ));
}

/// One timed `compact_all` on a fresh copy; `None` if it did no real work.
fn compact_once() -> Option<f64> {
    let dir = copy("compact");
    let bytes = table_bytes(&dir);
    let db = Db::open(StdFs::uncached(), &dir, options()).unwrap();
    let t = Instant::now();
    db.compact_all().unwrap();
    let s = t.elapsed().as_secs_f64();
    db.close().unwrap();
    let after = table_bytes(&dir);
    let real = s > 0.0 && after as f64 >= 0.9 * bytes as f64 && after as f64 <= 1.1 * bytes as f64;
    if !real {
        out(&format!(
            "cell=compact FAIL: compact_all did not rewrite the store \
             (secs={s:.3} input_bytes={bytes} output_bytes={after})"
        ));
        return None;
    }
    out(&format!(
        "cell=compact secs={s:.3} input_bytes={bytes} output_bytes={after} mb_s={:.1}",
        bytes as f64 / s / 1e6
    ));
    Some(s)
}

fn repair_once() -> f64 {
    let dir = copy("repair");
    let bytes = table_bytes(&dir);
    let ro = RepairOptions::new(options());
    let t = Instant::now();
    let r = repair(StdFs::uncached(), &dir, &ro).unwrap();
    let s = t.elapsed().as_secs_f64();
    assert!(!r.lost(), "a clean store lost something: {r:?}");
    let db = Db::open(StdFs::uncached(), &dir, options()).unwrap();
    let n = keys();
    for i in (0..n).step_by((n / 1000).max(1) as usize) {
        assert_eq!(db.get(&key(i)).unwrap(), Some(value(i)), "key {i}");
    }
    db.close().unwrap();
    out(&format!(
        "cell=repair secs={s:.3} input_bytes={bytes} mb_s={:.1} outputs={}",
        bytes as f64 / s / 1e6,
        r.output_tables.len()
    ));
    s
}

/// Runs a timed cell `repeat()` times; the median, or `None` on a FAIL.
fn timed(name: &str, mut one: impl FnMut() -> Option<f64>) -> Option<f64> {
    let mut times = Vec::new();
    for _ in 0..repeat() {
        times.push(one()?);
    }
    let m = median(&mut times);
    out(&format!(
        "cell={name} repeats={} median_secs={m:.3} all={times:.3?}",
        times.len()
    ));
    Some(m)
}

#[test]
#[ignore = "slice 059c §6 speed check; needs GLUON_BENCH_DIR on a RAM disk and an approval token"]
fn repair_bench() {
    let cells =
        std::env::var("GLUON_REPAIR_BENCH_CELLS").unwrap_or_else(|_| "load,compact,repair".into());
    let (mut c, mut r) = (None, None);
    if !base().join("LOADED").exists() {
        load();
    }
    for cell in cells.split(',') {
        match cell {
            "load" => load(),
            "compact" => c = timed("compact", compact_once),
            "repair" => r = timed("repair", || Some(repair_once())),
            other => panic!("unknown cell {other}"),
        }
    }
    if let (Some(c), Some(r)) = (c, r) {
        out(&format!(
            "ratio repair/compact_all = {:.3} (gate <= 1.5): {}",
            r / c,
            if r / c <= 1.5 { "PASS" } else { "FAIL" }
        ));
    }
}
