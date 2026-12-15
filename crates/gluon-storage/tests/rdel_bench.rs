//! Slice 049b, §5 "Speed proof": the targeted microbenchmark of the
//! fragment library (`#[ignore]`; not a red test; runs only with the
//! maintainer's approval token). Design 05 §9, cells P2 (`cover`) and
//! P8's list half (`insert`). Later slices add their cells here.
//!
//! No store: the lists are built in memory from keys of the 1M bench
//! shape (16-byte keys, `k{i:015}` as `getpath_bench` builds them).
//! Fragment `j` is `[key(8j), key(8j + 4))`: 4 keys inside, then a gap of
//! 4 keys, so half the probes (drawn from `key(0..8n)`) fall inside
//! fragments and half in gaps.
//!
//! Cells (`GLUON_RDEL_BENCH_CELLS`, default `cover,mem_cover,insert`):
//!
//! - **`cover`**: ns per `FragList::cover` at 1, 16, 256 and 4,096
//!   fragments; the latest reader (`S = MAX_SEQ`, lists of 1) and the
//!   snapshot reader (`S` below the newest, lists of 2 and 8, answering
//!   from the middle of the list). Pass: at most 40 ns at 4,096 fragments,
//!   NEON (estimate); NEON at or below scalar at every size.
//! - **`mem_cover`**: the same for `MemFrags::cover`, at the readers of
//!   `GLUON_RDEL_BENCH_READERS` (default `1,4,8`) on one shared
//!   `ArcSwap<MemFrags>` (each op loads it). Pass: at most 40 ns at 4,096
//!   fragments, NEON, 1 reader; 4 and 8 readers reported.
//! - **`insert`**: ns per `MemFrags::insert` of a new disjoint 4-key range
//!   (inside a gap: `[key(8j + 5), key(8j + 7))`) into a value with 0, 100,
//!   1,000 and 4,000 fragments live (each insert into the same base; the
//!   result is dropped); and of one range spanning all 4,000 (`["", ∞)`).
//!   Pass: at most 1 µs at 4,000 for the disjoint insert (estimate); the
//!   spanning insert is reported, not gated.
//!
//! Every row reports allocations per op (a counting `GlobalAlloc`; 0 for
//! both `cover` cells) and the SIMD level (`GLUON_SIMD`).
//!
//! ```sh
//! # One build (`--no-run`), then interleaved passes, scalar then neon, three times:
//! for pass in 1 2 3; do for level in scalar neon; do
//!   GLUON_SIMD=$level GLUON_RDEL_BENCH_PASS=$pass $BIN --ignored --nocapture --exact rdel_bench_cells
//! done; done | grep 'rdel_bench row:'
//! ```
//!
//! Judge each cell by its median; profile each timed cell once
//! (`/usr/bin/sample` on the bench binary, `the guidelines`).
//!
//! Knobs: `GLUON_RDEL_BENCH_OPS` (cover ops per reader per cell, default
//! 2,000,000), `GLUON_RDEL_BENCH_INSERTS` (disjoint inserts per cell,
//! default 100,000; the spanning cell runs a fiftieth), `GLUON_RDEL_BENCH_READERS`,
//! `GLUON_RDEL_BENCH_CELLS`, `GLUON_RDEL_BENCH_LABEL`, `GLUON_RDEL_BENCH_PASS`
//! (echoed).
//!
//! Row: `rdel_bench row: label=.. pass=.. level=.. cell=.. fragments=..
//! list=.. reader=.. readers=.. ops=.. ns_per_op=.. allocs_per_op=..`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use arc_swap::ArcSwap;
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{FragList, FragListBuilder, MemFrags, Seq};

// ---------------------------------------------------------------------------
// Counting allocator (global, relaxed: the cover cells allocate nothing)

struct Counting;

static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter is a static
// atomic, which never allocates.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

// ---------------------------------------------------------------------------
// Configuration

fn env_str(name: &str, default: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| default.to_owned())
}

fn env_u64(name: &str, default: u64) -> u64 {
    std::env::var(name)
        .ok()
        .map(|s| {
            s.trim()
                .parse()
                .unwrap_or_else(|_| panic!("{name} must be a u64"))
        })
        .unwrap_or(default)
}

struct Cfg {
    label: String,
    pass: u64,
    ops: u64,
    inserts: u64,
    readers: Vec<usize>,
    cells: Vec<String>,
    level: &'static str,
}

impl Cfg {
    fn from_env() -> Cfg {
        Cfg {
            label: env_str("GLUON_RDEL_BENCH_LABEL", "run"),
            pass: env_u64("GLUON_RDEL_BENCH_PASS", 1),
            ops: env_u64("GLUON_RDEL_BENCH_OPS", 2_000_000),
            inserts: env_u64("GLUON_RDEL_BENCH_INSERTS", 100_000),
            readers: env_str("GLUON_RDEL_BENCH_READERS", "1,4,8")
                .split(',')
                .map(|s| {
                    s.trim()
                        .parse()
                        .expect("GLUON_RDEL_BENCH_READERS: a list of counts")
                })
                .collect(),
            cells: env_str("GLUON_RDEL_BENCH_CELLS", "cover,mem_cover,insert")
                .split(',')
                .map(|s| s.trim().to_owned())
                .filter(|s| !s.is_empty())
                .collect(),
            level: gluon_simd::kernels().level().name(),
        }
    }

    fn row(&self, cell: &str, rest: &str) {
        println!(
            "rdel_bench row: label={} pass={} level={} cell={cell} {rest}",
            self.label, self.pass, self.level
        );
    }
}

// ---------------------------------------------------------------------------
// Inputs

fn key(i: u64) -> Vec<u8> {
    format!("k{i:015}").into_bytes()
}

/// The list of fragment `j` of `n`, `len` long: `t·n + j + 1` for `t` from
/// `len − 1` down to 0 (the sequences `mem_frags` gives it).
fn list(j: u64, n: u64, len: usize) -> Vec<Seq> {
    (0..len as u64).rev().map(|t| t * n + j + 1).collect()
}

/// `n` fragments `[key(8j), key(8j + 4))` with lists of `len`.
fn frag_list(n: u64, len: usize) -> FragList {
    let mut b = FragListBuilder::with_capacity(n as usize, n as usize * len, n as usize * 32);
    for j in 0..n {
        b.push(&key(8 * j), Some(&key(8 * j + 4)), &list(j, n, len))
            .expect("push");
    }
    b.finish()
}

/// The same fragments in a `MemFrags`: `len` rounds, each inserting every
/// range once in a shuffled order, so fragment `j`'s list is `list(j, n,
/// len)` up to the order within a round.
fn mem_frags(n: u64, len: usize) -> MemFrags {
    let mut rng = SimRng::new(0xBE4C ^ n);
    let mut order: Vec<u64> = (0..n).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let mut m = MemFrags::new();
    let mut seq = 0;
    for _ in 0..len {
        for &j in &order {
            seq += 1;
            m = m
                .insert(&key(8 * j), Some(&key(8 * j + 4)), seq)
                .expect("insert");
        }
    }
    m
}

/// 4,096 probes over `key(0..8n)`: half inside fragments, half in gaps.
fn probes(n: u64) -> Vec<Vec<u8>> {
    let mut rng = SimRng::new(0x9B0B ^ n);
    (0..4096)
        .map(|i| {
            let j = rng.below(n);
            let off = rng.below(4) + if i % 2 == 0 { 0 } else { 4 };
            key(8 * j + off)
        })
        .collect()
}

/// The (reader, list length, snapshot) shapes of the `cover` cells at `n`
/// fragments.
fn shapes(n: u64) -> Vec<(&'static str, usize, Seq)> {
    vec![
        ("latest", 1, MAX_SEQ),
        // Below the newest: lists of 2 answer from their second sequence
        // (S = n, the end of the first round), lists of 8 from their fifth
        // (S = 4n).
        ("snapshot", 2, n),
        ("snapshot", 8, 4 * n),
    ]
}

// ---------------------------------------------------------------------------
// Cells

fn cell_cover(cfg: &Cfg) {
    for n in [1u64, 16, 256, 4096] {
        let probes = probes(n);
        for (reader, len, snapshot) in shapes(n) {
            let l = frag_list(n, len);
            let mut sum = 0u64;
            for k in &probes {
                sum = sum.wrapping_add(l.cover(k, snapshot));
            }
            let a0 = ALLOCS.load(Ordering::Relaxed);
            let t = Instant::now();
            for i in 0..cfg.ops {
                let k = &probes[(i & 4095) as usize];
                sum = sum.wrapping_add(l.cover(black_box(k), snapshot));
            }
            let ns = t.elapsed().as_nanos() as f64 / cfg.ops as f64;
            let allocs = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / cfg.ops as f64;
            black_box(sum);
            cfg.row(
                "cover",
                &format!(
                    "fragments={n} list={len} reader={reader} readers=1 ops={} ns_per_op={ns:.2} \
                     allocs_per_op={allocs:.4}",
                    cfg.ops
                ),
            );
        }
    }
}

fn cell_mem_cover(cfg: &Cfg) {
    for n in [1u64, 16, 256, 4096] {
        let probes = Arc::new(probes(n));
        for (reader, len, snapshot) in shapes(n) {
            let swap = Arc::new(ArcSwap::from_pointee(mem_frags(n, len)));
            for &readers in &cfg.readers {
                let barrier = Arc::new(Barrier::new(readers + 1));
                let a0 = ALLOCS.load(Ordering::Relaxed);
                let handles: Vec<_> = (0..readers)
                    .map(|r| {
                        let (swap, probes, barrier) =
                            (swap.clone(), probes.clone(), barrier.clone());
                        let ops = cfg.ops;
                        std::thread::spawn(move || {
                            let mut sum = 0u64;
                            barrier.wait();
                            let t = Instant::now();
                            for i in 0..ops {
                                let k = &probes[((i + r as u64 * 997) & 4095) as usize];
                                let m = swap.load();
                                sum = sum.wrapping_add(m.cover(black_box(k), snapshot));
                            }
                            let ns = t.elapsed().as_nanos() as f64 / ops as f64;
                            black_box(sum);
                            ns
                        })
                    })
                    .collect();
                barrier.wait();
                let ns: Vec<f64> = handles
                    .into_iter()
                    .map(|h| h.join().expect("reader"))
                    .collect();
                let allocs = (ALLOCS.load(Ordering::Relaxed) - a0) as f64
                    / (cfg.ops * readers as u64) as f64;
                let mean = ns.iter().sum::<f64>() / ns.len() as f64;
                cfg.row(
                    "mem_cover",
                    &format!(
                        "fragments={n} list={len} reader={reader} readers={readers} ops={} \
                         ns_per_op={mean:.2} allocs_per_op={allocs:.4}",
                        cfg.ops
                    ),
                );
            }
        }
    }
}

fn cell_insert(cfg: &Cfg) {
    for n in [0u64, 100, 1000, 4000] {
        let base = mem_frags(n, 1);
        let r = base.max_seq() + 1;
        let mut rng = SimRng::new(0x1A5E ^ n);
        let ranges: Vec<(Vec<u8>, Vec<u8>)> = (0..1024)
            .map(|_| {
                let j = rng.below(n.max(1));
                (key(8 * j + 5), key(8 * j + 7))
            })
            .collect();
        let a0 = ALLOCS.load(Ordering::Relaxed);
        let t = Instant::now();
        for i in 0..cfg.inserts {
            let (s, e) = &ranges[(i & 1023) as usize];
            let m = base.insert(black_box(s), Some(e), r).expect("insert");
            black_box(&m);
        }
        let ns = t.elapsed().as_nanos() as f64 / cfg.inserts as f64;
        let allocs = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / cfg.inserts as f64;
        cfg.row(
            "insert",
            &format!(
                "fragments={n} list=1 reader=disjoint readers=1 ops={} ns_per_op={ns:.1} \
                 allocs_per_op={allocs:.2}",
                cfg.inserts
            ),
        );
    }
    let base = mem_frags(4000, 1);
    let r = base.max_seq() + 1;
    let ops = (cfg.inserts / 50).max(1);
    let a0 = ALLOCS.load(Ordering::Relaxed);
    let t = Instant::now();
    for _ in 0..ops {
        let m = base
            .insert(black_box(b""), None, r)
            .expect("spanning insert");
        black_box(&m);
    }
    let ns = t.elapsed().as_nanos() as f64 / ops as f64;
    let allocs = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / ops as f64;
    cfg.row(
        "insert",
        &format!(
            "fragments=4000 list=1 reader=spanning readers=1 ops={ops} ns_per_op={ns:.1} \
             allocs_per_op={allocs:.2}"
        ),
    );
}

#[test]
#[ignore = "benchmark: run with the maintainer's approval token"]
fn rdel_bench_cells() {
    let cfg = Cfg::from_env();
    for cell in cfg.cells.clone() {
        match cell.as_str() {
            "cover" => cell_cover(&cfg),
            "mem_cover" => cell_mem_cover(&cfg),
            "insert" => cell_insert(&cfg),
            other => panic!("unknown cell {other:?} (cover, mem_cover, insert)"),
        }
    }
}
