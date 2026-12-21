//! Slice CE speed proof (slice file, C9b and C9c "Proof"): the write
//! paths, flush and compaction, in MB/s of raw key and value bytes.
//! **`#[ignore]`: the maintainer runs it with a token**, release, on a
//! RAM disk, nothing else heavy running, once on `main` `1becd1d` (A, with
//! `tests/ce_bench_codec/mod.rs` swapped as that file says) and once on
//! the slice's tree (B):
//!
//! ```sh
//! GLUON_BENCH_DIR=$ram/bench GLUON_RUN_APPROVAL=<token> scripts/heavy cargo test \
//!     -p gluon-storage --release --test ce_speed_bench -- --ignored --nocapture --test-threads 1
//! ```
//!
//! Data: `GLUON_CE_BENCH_KEYS` keys (default 20,000) of 20 B with
//! compressible JSON-like values of 600-3,000 B (one in ten random), about
//! 36 MB raw; runs layout, `inline_value_max` 1,024. Each round builds a
//! fresh `SimFs` store; the times are medians of `GLUON_CE_BENCH_ROUNDS`
//! rounds (default 5, the first a warm-up dropped).
//!
//! Rows (`ce_speed_bench row: cell=<c> mbps=<MB/s> ns_per_value=<ns>`):
//!
//! - `codec0_flush`, `codec0_compaction` (`compact_all` of 4 L0 tables
//!   into L1): **the bar, B / A at most 1.02 in time** (compression off
//!   must not slow down);
//! - `codec1_flush`, `codec1_compaction`: reported, no bar;
//! - `codec1_packed_inputs_compaction`: `compact_all` of a store whose
//!   inputs are already packed (decode plus encode per value): reported,
//!   no bar (Q17; I4 measured 1.75 µs per rewritten value);
//! - `codec1_full_flush` (slice OPT1, CE fold 4): one flush of the whole
//!   data set (every pair written, then a single timed `flush`; the 64 MiB
//!   memtable holds the default 36 MB, so nothing flushes before it), the
//!   cell the 280 MB/s figure is about: reported, no bar;
//! - `codec1_threads_<n>_compaction` for `n` in 1, 2, 4: the same as
//!   `codec1_compaction` under `Background::Threads` on real files in
//!   `$GLUON_BENCH_DIR` (C9c's encode threads), reported.

mod ce_bench_codec;

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use gluon_storage::db::{Background, ValueLayout};
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::{Db, Options, WriteBatch};

const WORDS: [&str; 8] = [
    "alpha", "bravo", "charlie", "delta", "echo", "fox", "golf", "hotel",
];

fn env(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map_or(default, |s| s.trim().parse().expect(name))
}

fn value(r: &mut SimRng) -> Vec<u8> {
    let n = 600 + r.below(2_400) as usize;
    if r.chance(1, 10) {
        return (0..n).map(|_| r.next_u64() as u8).collect();
    }
    let mut v = Vec::with_capacity(n + 80);
    while v.len() < n {
        let rec = format!(
            "{{\"id\":{},\"type\":\"{}\",\"actor\":\"{}{}\",\"public\":{}}},",
            r.below(1 << 30),
            WORDS[r.below(8) as usize],
            WORDS[r.below(8) as usize],
            r.below(1_000),
            r.chance(1, 2)
        );
        v.extend_from_slice(rec.as_bytes());
    }
    v.truncate(n);
    v
}

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

fn data(n: u64) -> (Pairs, u64) {
    let mut r = SimRng::new(0xCE_BE7C);
    let pairs: Vec<_> = (0..n)
        .map(|i| (format!("bench/key{i:011}").into_bytes(), value(&mut r)))
        .collect();
    let bytes = pairs.iter().map(|(k, v)| (k.len() + v.len()) as u64).sum();
    (pairs, bytes)
}

fn opts(codec: bool, mode: Background, threads: u8) -> Option<Options> {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 20;
    o.table_bytes = 64 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 128;
    o.inline_value_max = 1_024;
    o.value_layout = ValueLayout::Runs;
    o.background = mode;
    o.reserve_bytes = Some(0);
    if !ce_bench_codec::set_codec(&mut o, codec, threads) {
        return None;
    }
    Some(o)
}

fn put_all(db: &Db, pairs: &[(Vec<u8>, Vec<u8>)]) {
    for c in pairs.chunks(500) {
        let mut b = WriteBatch::new();
        for (k, v) in c {
            b.put(k, v);
        }
        db.write(&b, false).expect("write");
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// One round: (flush seconds, compaction seconds) of `pairs` written as 4
/// flushes then a `compact_all`, on `fs` in `dir`; with `packed_inputs`,
/// the flushes run under codec 1 first and only the compaction is timed.
fn round(fs: Arc<dyn Fs>, dir: &Path, o: &Options, pairs: &[(Vec<u8>, Vec<u8>)]) -> (f64, f64) {
    let db = Db::open(fs, dir, o.clone()).expect("open");
    let mut flush = 0.0;
    for part in pairs.chunks(pairs.len().div_ceil(4)) {
        put_all(&db, part);
        let t = Instant::now();
        db.flush().expect("flush");
        flush += t.elapsed().as_secs_f64();
    }
    let t = Instant::now();
    db.compact_all().expect("compact_all");
    let compact = t.elapsed().as_secs_f64();
    db.close().expect("close");
    (flush, compact)
}

fn row(cell: &str, secs: Option<f64>, bytes: u64, n: u64) {
    match secs {
        Some(s) => println!(
            "ce_speed_bench row: cell={cell} mbps={:.1} ns_per_value={:.0}",
            bytes as f64 / s / 1e6,
            s * 1e9 / n as f64
        ),
        None => println!("ce_speed_bench row: cell={cell} mbps=n/a ns_per_value=n/a"),
    }
}

#[test]
#[ignore = "speed proof: the maintainer runs it with a token"]
fn write_path_speed() {
    let n = env("GLUON_CE_BENCH_KEYS", 20_000);
    let rounds = env("GLUON_CE_BENCH_ROUNDS", 5).max(2) as usize;
    let (pairs, bytes) = data(n);
    let dir = Path::new("/ce_speed_bench");
    for codec in [false, true] {
        let Some(o) = opts(codec, Background::Inline, 2) else {
            row("codec1_flush", None, bytes, n);
            row("codec1_compaction", None, bytes, n);
            row("codec1_packed_inputs_compaction", None, bytes, n);
            row("codec1_full_flush", None, bytes, n);
            continue;
        };
        let (mut f, mut c) = (Vec::new(), Vec::new());
        for i in 0..rounds {
            let fs = SimFs::new();
            let (a, b) = round(Arc::new(fs), dir, &o, &pairs);
            if i > 0 {
                f.push(a);
                c.push(b);
            }
        }
        let tag = if codec { "codec1" } else { "codec0" };
        row(&format!("{tag}_flush"), Some(median(f)), bytes, n);
        row(&format!("{tag}_compaction"), Some(median(c)), bytes, n);
        if codec {
            // Packed inputs: the store compacted once, then a key added so
            // the second compact_all rewrites every (packed) table.
            let mut t = Vec::new();
            for i in 0..rounds {
                let fs = SimFs::new();
                round(Arc::new(fs.clone()), dir, &o, &pairs);
                let db = Db::open(Arc::new(fs), dir, o.clone()).expect("open");
                put_all(&db, &pairs[..pairs.len() / 4]);
                db.flush().expect("flush");
                let s = Instant::now();
                db.compact_all().expect("compact_all");
                if i > 0 {
                    t.push(s.elapsed().as_secs_f64());
                }
                db.close().expect("close");
            }
            row(
                "codec1_packed_inputs_compaction",
                Some(median(t)),
                bytes + bytes / 4,
                n + n / 4,
            );
            // Slice OPT1 (CE fold 4): one flush of the whole data set.
            let mut ff = Vec::new();
            for i in 0..rounds {
                let db = Db::open(Arc::new(SimFs::new()), dir, o.clone()).expect("open");
                put_all(&db, &pairs);
                let s = Instant::now();
                db.flush().expect("flush");
                if i > 0 {
                    ff.push(s.elapsed().as_secs_f64());
                }
                db.close().expect("close");
            }
            row("codec1_full_flush", Some(median(ff)), bytes, n);
        }
    }
    let base = std::env::var("GLUON_BENCH_DIR").expect("GLUON_BENCH_DIR (the RAM disk)");
    for threads in [1u8, 2, 4] {
        let cell = format!("codec1_threads_{threads}_compaction");
        let Some(o) = opts(true, Background::Threads, threads) else {
            row(&cell, None, bytes, n);
            continue;
        };
        let mut c = Vec::new();
        for i in 0..rounds {
            let d = Path::new(&base).join(format!("ce_speed_bench_{threads}_{i}"));
            let _ = std::fs::remove_dir_all(&d);
            let (_, b) = round(Arc::new(StdFs), &d, &o, &pairs);
            let _ = std::fs::remove_dir_all(&d);
            if i > 0 {
                c.push(b);
            }
        }
        row(&cell, Some(median(c)), bytes, n);
    }
}
