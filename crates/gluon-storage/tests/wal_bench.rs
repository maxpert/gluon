//! Slice 033 performance gate (`the design notes`): a
//! targeted microbenchmark of the WAL, not a benchmark suite. Ignored; run
//! it alone, in release, ideally on the RAM disk:
//!
//! ```sh
//! dir=$(scripts/ramdisk create 4G)
//! GLUON_BENCH_DIR=$dir scripts/heavy cargo test -p gluon-storage --release \
//!     --test wal_bench -- --ignored --nocapture
//! ```
//!
//! It uses only the WAL API that v1 (main before slice 033) and v2 share
//! (`WalWriter::{create, append, sync}`, `wal::recover`, `StdFs`), so the
//! same file measures both. Bodies are built here (a one-put batch), not by
//! `WriteBatch`, whose body is crate-private.
//!
//! Measures, each the median of 5 runs:
//! - `append`: ns per record over 1M records, bodies of 16 B, 100 B, 1 KiB;
//! - `append` + `sync` per record: ns per record over 20k records, 100 B;
//! - recovery (`wal::recover` of one segment, reading it and checking every
//!   record): ns per MiB over a 64 MiB tail of 100-byte bodies.
//!
//! For profiling, `GLUON_WAL_BENCH_ONLY` picks one measure (`append16`,
//! `append100`, `append1024`, `sync` or `recovery`) and
//! `GLUON_WAL_BENCH_RUNS` overrides the 5 runs; unset, both leave the
//! measurements above unchanged.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::wal::{WalWriter, recover, segment_path};

const RUNS: usize = 5;

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A one-put batch body of exactly `len` bytes (an 8-byte key, the value
/// filling the rest).
fn body_of(len: usize) -> Vec<u8> {
    for vlen in (0..len).rev() {
        let mut b = 1u32.to_le_bytes().to_vec();
        b.push(1);
        put_varint(&mut b, 0);
        put_varint(&mut b, 8);
        put_varint(&mut b, vlen as u64);
        b.extend_from_slice(b"benchkey");
        b.resize(b.len() + vlen, 0x5A);
        if b.len() == len {
            return b;
        }
    }
    panic!("no body of {len} bytes");
}

fn base_dir() -> PathBuf {
    std::env::var_os("GLUON_BENCH_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
        .join("gluon-wal-bench")
}

/// A fresh store directory with a `wal/` subdirectory.
fn fresh(fs: &Arc<dyn Fs>) -> PathBuf {
    let dir = base_dir();
    let _ = std::fs::remove_dir_all(&dir);
    let wal = segment_path(&dir, 1).parent().unwrap().to_path_buf();
    fs.create_dir_all(&wal).unwrap();
    dir
}

fn runs() -> usize {
    std::env::var("GLUON_WAL_BENCH_RUNS")
        .ok()
        .and_then(|v| v.parse().ok())
        .filter(|&n| n > 0)
        .unwrap_or(RUNS)
}

/// Whether the measure `name` runs (all do unless `GLUON_WAL_BENCH_ONLY`
/// names one).
fn wanted(name: &str) -> bool {
    match std::env::var("GLUON_WAL_BENCH_ONLY") {
        Ok(only) => only == name,
        Err(_) => true,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

/// ns per record of `n` appends of `body` (with a sync after each if
/// `sync`), into one segment.
fn time_appends(fs: &Arc<dyn Fs>, body: &[u8], n: u64, sync: bool) -> f64 {
    let dir = fresh(fs);
    let mut w = WalWriter::create(fs, &dir, 1, 0, 0, 1).unwrap();
    let start = Instant::now();
    for i in 0..n {
        w.append(1 + i, body).unwrap();
        if sync {
            w.sync().unwrap();
        }
    }
    let ns = start.elapsed().as_nanos() as f64 / n as f64;
    drop(w);
    let _ = std::fs::remove_dir_all(&dir);
    ns
}

/// Writes a segment of about `bytes` of `body` records; returns its dir
/// and length.
fn tail_of(fs: &Arc<dyn Fs>, body: &[u8], bytes: u64) -> (PathBuf, u64) {
    let dir = fresh(fs);
    let mut w = WalWriter::create(fs, &dir, 1, 0, 0, 1).unwrap();
    let mut seq = 1;
    while w.len() < bytes {
        w.append(seq, body).unwrap();
        seq += 1;
    }
    w.sync().unwrap();
    let len = w.len();
    (dir, len)
}

#[test]
#[ignore = "slice 033 performance gate: run alone, in release"]
fn wal_microbench() {
    if cfg!(debug_assertions) {
        panic!("run the WAL microbenchmark with --release");
    }
    let fs: Arc<dyn Fs> = Arc::new(StdFs);
    eprintln!("wal_bench: dir {}", base_dir().display());
    eprintln!("| measure | median ns | runs |");
    eprintln!("|---|---|---|");
    let n_runs = runs();
    for len in [16usize, 100, 1024] {
        if !wanted(&format!("append{len}")) {
            continue;
        }
        let body = body_of(len);
        let runs: Vec<f64> = (0..n_runs)
            .map(|_| time_appends(&fs, &body, 1_000_000, false))
            .collect();
        eprintln!(
            "| append, {len} B body, ns/record | {:.1} | {runs:.1?} |",
            median(runs.clone())
        );
    }
    let body = body_of(100);
    if wanted("sync") {
        let runs: Vec<f64> = (0..n_runs)
            .map(|_| time_appends(&fs, &body, 20_000, true))
            .collect();
        eprintln!(
            "| append + sync, 100 B body, ns/record | {:.1} | {runs:.1?} |",
            median(runs.clone())
        );
    }
    if !wanted("recovery") {
        return;
    }

    let (dir, len) = tail_of(&fs, &body, 64 << 20);
    let mib = len as f64 / f64::from(1 << 20);
    let runs: Vec<f64> = (0..n_runs)
        .map(|_| {
            let start = Instant::now();
            let r = recover(&fs, Path::new(&dir), 0).unwrap();
            let ns = start.elapsed().as_nanos() as f64;
            assert_eq!(r.tail, Some((1, len)));
            ns / mib
        })
        .collect();
    eprintln!(
        "| recovery of a {mib:.1} MiB tail, 100 B bodies, ns/MiB | {:.0} | {runs:.0?} |",
        median(runs.clone())
    );
    let _ = std::fs::remove_dir_all(&dir);
}
