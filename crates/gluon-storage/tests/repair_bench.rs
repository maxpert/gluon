//! Slice 059c §6 "Speed": repair against `compact_all` on the same store
//! (`#[ignore]`; not a red test; runs only with the maintainer's approval
//! token). Gate: repair time at most 1.5 × `compact_all` time.
//!
//! The store: `GLUON_REPAIR_BENCH_KEYS` (default 1M) keys of 16 bytes
//! (`k{i:015}`) with 100-byte values, written in batches of 1,000 through
//! `StdFs::uncached()` with background threads and an 8 MiB memtable, so
//! it settles into a multi-level shape (recorded by the `load` cell from a
//! dry-run repair's report), flushed, and closed without `compact_all`.
//! It lives in `$GLUON_BENCH_DIR/repair-<keys>` (a RAM disk, the guidelines);
//! each timed cell works on a fresh copy of it.
//!
//! Cells (`GLUON_REPAIR_BENCH_CELLS`, default `load,compact,repair`), each
//! one line on stdout:
//!
//! - **`load`**: builds the store; prints its tables per level and bytes.
//! - **`compact`**: opens a copy, times `Db::compact_all`, closes.
//! - **`repair`**: times `repair::repair` on a copy (the manifest intact),
//!   then opens the result and checks a sample of keys.
//!
//! MB/s is the input tables' bytes over the cell's time. When `compact`
//! and `repair` run in one process the ratio is printed. To profile one
//! cell, run the test binary with that cell alone under `/usr/bin/sample`
//! (see the slice's test plan).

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
    let mut o = Options::default();
    o.background = Background::Threads;
    o.memory_budget = 1 << 30;
    o.memtable_bytes = 8 << 20;
    o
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
    assert!(
        from.join("LOADED").exists(),
        "{}: run the `load` cell first",
        from.display()
    );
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
    for i in 0..keys() {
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
    println!(
        "cell=load keys={} table_bytes={} tables_per_level={per_level:?} outputs={}",
        keys(),
        table_bytes(&dir),
        r.output_tables.len()
    );
}

fn compact() -> f64 {
    let dir = copy("compact");
    let bytes = table_bytes(&dir);
    let db = Db::open(StdFs::uncached(), &dir, options()).unwrap();
    let t = Instant::now();
    db.compact_all().unwrap();
    let s = t.elapsed().as_secs_f64();
    db.close().unwrap();
    println!(
        "cell=compact secs={s:.3} input_bytes={bytes} mb_s={:.1}",
        bytes as f64 / s / 1e6
    );
    s
}

fn repair_cell() -> f64 {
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
    println!(
        "cell=repair secs={s:.3} input_bytes={bytes} mb_s={:.1} outputs={}",
        bytes as f64 / s / 1e6,
        r.output_tables.len()
    );
    s
}

#[test]
#[ignore = "slice 059c §6 speed check; needs GLUON_BENCH_DIR on a RAM disk and an approval token"]
fn repair_bench() {
    let cells =
        std::env::var("GLUON_REPAIR_BENCH_CELLS").unwrap_or_else(|_| "load,compact,repair".into());
    let (mut c, mut r) = (None, None);
    for cell in cells.split(',') {
        match cell {
            "load" => load(),
            "compact" => c = Some(compact()),
            "repair" => r = Some(repair_cell()),
            other => panic!("unknown cell {other}"),
        }
    }
    if let (Some(c), Some(r)) = (c, r) {
        println!(
            "ratio repair/compact_all = {:.3} (gate <= 1.5): {}",
            r / c,
            if r / c <= 1.5 { "PASS" } else { "FAIL" }
        );
    }
}
