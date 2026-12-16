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
//! Slice 049d (§5) adds the store cells. They use only `Db::write` with
//! `WriteBatch::delete_range` (no API of 049d's), so this file builds
//! unchanged on A (`main` at the base), where only `get_none_ec` runs. The
//! store is 1M × (16 + 100 B) (`GLUON_RDEL_BENCH_KEYS`), loaded once (cell
//! `load`) through `StdFs::uncached()` into `$GLUON_BENCH_DIR/rdel-<keys>`
//! (a RAM disk); a cell that writes works on a copy of it
//! (`$GLUON_BENCH_DIR/rdel-<keys>-<cell>`), made fresh per run.
//!
//! - **`get_none_ec`** (P1): a cached hot-key `get` (1,000 hot keys) with
//!   the entry cache at a 20% share, readers of `GLUON_RDEL_BENCH_READERS`.
//!   Pass: B/A <= 1.02 at every reader count.
//! - **`get_live`** (P3, B only): a cached `get` of live keys with 1,000
//!   range tombstones (in gaps, covering no key) in the memtable and 1,000
//!   in one L0 table. Pass: at most `get_none` + 2 × `mem_cover` + 2 ×
//!   `cover` at 4,096 fragments, the same pass.
//! - **`get_live0`** (P3's reference, added by 049d's speed-fix round):
//!   `get_live` with 0 fragments (no range delete; the same keys, the
//!   entry cache off), in the same binary and pass.
//! - **`get_dead`** (P4, B only): a `get` of missing keys, then one range
//!   delete over the middle half of the keys (not compacted), then a `get`
//!   of keys under it. Pass: dead at most 1.0 × missing.
//! - **`write`** (P8, B only): ns per range delete of a new disjoint range
//!   with 0, 100, 1,000 and 4,000 fragments live, against a put of the same
//!   WAL bytes (key as long as the start, value as long as the end);
//!   `sync = false`; entry cache off and on (20%); and one spanning delete
//!   over 4,000 (reported). Pass: at most put + 1 µs at 4,000.
//! - **`queue`** (P9, B only): 100,000 range deletes of consumed prefixes
//!   (`GLUON_RDEL_BENCH_QUEUE`), interleaved with appends, while readers
//!   read the head; peak `memory_usage` (the sum of the live shares) and
//!   RSS (`ps`) reported against the budget; ns per op. The caps (no list
//!   or section above its cap) are pinned by `rdel_e2e_write`'s queue test
//!   through `Db::range_del_stats`, which A lacks.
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
//! Store cells: `GLUON_RDEL_BENCH_KEYS` (default 1,000,000),
//! `GLUON_RDEL_BENCH_GETS` (gets per reader per cell, default 200,000),
//! `GLUON_RDEL_BENCH_WRITES` (writes per cell, default 1,000).
//!
//! Row: `rdel_bench row: label=.. pass=.. level=.. cell=.. fragments=..
//! list=.. reader=.. readers=.. ops=.. ns_per_op=.. allocs_per_op=..`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Barrier};
use std::time::Instant;

use arc_swap::ArcSwap;
use gluon_storage::db::Background;
use gluon_storage::fs::{SimRng, StdFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{FragList, FragListBuilder, MemFrags, Seq};
use gluon_storage::{Db, Options, WriteBatch};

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
            "load" => store::load(&cfg),
            "get_none_ec" => store::get_none_ec(&cfg),
            "get_live" => store::get_live(&cfg),
            "get_live0" => store::get_live0(&cfg),
            "get_dead" => store::get_dead(&cfg),
            "write" => store::write(&cfg),
            "queue" => store::queue(&cfg),
            other => panic!(
                "unknown cell {other:?} (cover, mem_cover, insert, load, get_none_ec, get_live, \
                 get_live0, get_dead, write, queue)"
            ),
        }
    }
}

// ---------------------------------------------------------------------------
// Slice 049d: the store cells (module docs). Only `Db::write` with
// `WriteBatch::delete_range`: this builds on A unchanged.

mod store {
    use super::*;

    pub fn keys() -> u64 {
        env_u64("GLUON_RDEL_BENCH_KEYS", 1_000_000)
    }

    fn gets() -> u64 {
        env_u64("GLUON_RDEL_BENCH_GETS", 200_000)
    }

    fn writes() -> u64 {
        env_u64("GLUON_RDEL_BENCH_WRITES", 1_000)
    }

    fn root() -> PathBuf {
        std::env::var_os("GLUON_BENCH_DIR")
            .map(PathBuf::from)
            .expect(
                "GLUON_BENCH_DIR must name a directory on a RAM disk (the guidelines: benchmark data \
             never touches the SSD)",
            )
    }

    pub fn base() -> PathBuf {
        root().join(format!("rdel-{}", keys()))
    }

    pub fn value(i: u64) -> Vec<u8> {
        let mut v = format!("v{i:015}").into_bytes();
        v.resize(100, b'.');
        v
    }

    pub fn options(entry_cache_share: u8) -> Options {
        let mut o = Options::default();
        o.background = Background::Threads;
        o.block_cache_bytes = 64 << 20;
        o.entry_cache_share = entry_cache_share;
        o.memory_budget = 1 << 30;
        o
    }

    pub fn load(cfg: &Cfg) {
        let dir = base();
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = Db::open(StdFs::uncached(), &dir, options(0)).unwrap();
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
        db.compact_all().unwrap();
        db.close().unwrap();
        std::fs::write(dir.join("LOADED"), b"").unwrap();
        cfg.row("load", &format!("keys={}", keys()));
    }

    fn loaded() -> PathBuf {
        let dir = base();
        assert!(
            dir.join("LOADED").exists(),
            "{}: run the `load` cell first",
            dir.display()
        );
        dir
    }

    /// A fresh copy of the loaded store for a cell that writes.
    fn copy(cell: &str) -> PathBuf {
        let from = loaded();
        let to = root().join(format!("rdel-{}-{cell}", keys()));
        let _ = std::fs::remove_dir_all(&to);
        copy_dir(&from, &to);
        to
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

    /// `readers` threads, each running `ops` calls of `f(reader, i)`:
    /// the mean ns per op and allocations per op.
    fn run_readers(readers: usize, ops: u64, f: &(dyn Fn(usize, u64) + Sync)) -> (f64, f64) {
        let barrier = Barrier::new(readers);
        let a0 = ALLOCS.load(Ordering::Relaxed);
        let ns: Vec<f64> = std::thread::scope(|sc| {
            let hs: Vec<_> = (0..readers)
                .map(|r| {
                    let barrier = &barrier;
                    sc.spawn(move || {
                        barrier.wait();
                        let t = Instant::now();
                        for i in 0..ops {
                            f(r, i);
                        }
                        t.elapsed().as_nanos() as f64 / ops as f64
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let allocs = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / (ops * readers as u64) as f64;
        (ns.iter().sum::<f64>() / ns.len() as f64, allocs)
    }

    fn gets_row(cfg: &Cfg, cell: &str, what: &str, db: &Db, keys: &[Vec<u8>]) {
        for &readers in &cfg.readers {
            let (ns, allocs) = run_readers(readers, gets(), &|r, i| {
                let k = &keys[((i as usize) * 7 + r * 131) % keys.len()];
                black_box(db.get(black_box(k)).unwrap());
            });
            cfg.row(
                cell,
                &format!(
                    "what={what} readers={readers} ops={} ns_per_op={ns:.1} allocs_per_op={allocs:.3}",
                    gets()
                ),
            );
        }
    }

    /// P1: a cached hot-key get, the entry cache at 20%.
    pub fn get_none_ec(cfg: &Cfg) {
        let db = Db::open(StdFs::uncached(), &loaded(), options(20)).unwrap();
        let hot: Vec<Vec<u8>> = (0..1000u64).map(|i| key(i * (keys() / 1000))).collect();
        for k in &hot {
            db.get(k).unwrap();
            db.get(k).unwrap();
        }
        gets_row(cfg, "get_none_ec", "hot", &db, &hot);
    }

    /// `n` disjoint range deletes in the gaps after `key(i)` (covering no
    /// key), from `first`, each its own write.
    fn gap_deletes(db: &Db, first: u64, n: u64, stride: u64) {
        for j in 0..n {
            let i = first + j * stride;
            let mut s = key(i);
            s.push(b'x');
            let mut e = key(i);
            e.push(b'y');
            let mut b = WriteBatch::new();
            b.delete_range(&s, Some(&e));
            db.write(&b, false).unwrap();
        }
    }

    /// P3: live keys with 1,000 tombstones in the memtable and 1,000 in
    /// one L0 table.
    pub fn get_live(cfg: &Cfg) {
        let db = Db::open(StdFs::uncached(), &copy("get_live"), options(0)).unwrap();
        let stride = keys() / 2000;
        gap_deletes(&db, 0, 1000, stride);
        db.flush().unwrap();
        gap_deletes(&db, 1, 1000, stride);
        let live: Vec<Vec<u8>> = (0..4096u64).map(|i| key(i * (keys() / 4096))).collect();
        for k in &live {
            db.get(k).unwrap();
        }
        gets_row(cfg, "get_live", "live", &db, &live);
    }

    /// P3's reference (speed-proof ruling, added by the implementer): the
    /// `get_live` cell's shape with 0 fragments: the same copy of the
    /// store, the entry cache off, the same 4,096 live keys warmed the
    /// same way, and no range delete. Run in the same binary and pass as
    /// `get_live`; gate: `get_live <= get_live0 + 2 x mem_cover + 2 x
    /// cover` (4,096 fragments) at every reader count.
    pub fn get_live0(cfg: &Cfg) {
        let db = Db::open(StdFs::uncached(), &copy("get_live0"), options(0)).unwrap();
        db.flush().unwrap();
        let live: Vec<Vec<u8>> = (0..4096u64).map(|i| key(i * (keys() / 4096))).collect();
        for k in &live {
            db.get(k).unwrap();
        }
        gets_row(cfg, "get_live0", "live", &db, &live);
    }

    /// P4: missing keys, then keys under an uncompacted range tombstone.
    pub fn get_dead(cfg: &Cfg) {
        let db = Db::open(StdFs::uncached(), &copy("get_dead"), options(0)).unwrap();
        let (a, b) = (keys() / 4, 3 * keys() / 4);
        let probe: Vec<Vec<u8>> = (0..4096u64)
            .map(|i| a + i * ((b - a) / 4096))
            .map(key)
            .collect();
        let missing: Vec<Vec<u8>> = probe
            .iter()
            .map(|k| {
                let mut m = k.clone();
                m.push(b'm');
                m
            })
            .collect();
        gets_row(cfg, "get_dead", "missing", &db, &missing);
        let mut w = WriteBatch::new();
        w.delete_range(&key(a), Some(&key(b)));
        db.write(&w, false).unwrap();
        gets_row(cfg, "get_dead", "dead", &db, &probe);
    }

    /// P8: a range delete of a new disjoint range with `n` fragments live,
    /// against a put of the same WAL bytes; the entry cache off and on.
    pub fn write(cfg: &Cfg) {
        for share in [0u8, 20] {
            for n in [0u64, 100, 1000, 4000] {
                let dir = root().join(format!("rdel-write-{share}-{n}"));
                let _ = std::fs::remove_dir_all(&dir);
                std::fs::create_dir_all(&dir).unwrap();
                let mut o = options(share);
                o.memtable_bytes = 256 << 20;
                let db = Db::open(StdFs::uncached(), &dir, o).unwrap();
                gap_deletes(&db, 0, n, 4);
                let w = writes();
                let a0 = ALLOCS.load(Ordering::Relaxed);
                let t = Instant::now();
                gap_deletes(&db, 2, w, 4);
                let del = t.elapsed().as_nanos() as f64 / w as f64;
                let da = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / w as f64;
                let a0 = ALLOCS.load(Ordering::Relaxed);
                let t = Instant::now();
                for j in 0..w {
                    let mut k = key(1_000_000 + j);
                    k.push(b'x');
                    let mut v = key(j);
                    v.push(b'y');
                    let mut b = WriteBatch::new();
                    b.put(&k, &v);
                    db.write(&b, false).unwrap();
                }
                let put = t.elapsed().as_nanos() as f64 / w as f64;
                let pa = (ALLOCS.load(Ordering::Relaxed) - a0) as f64 / w as f64;
                cfg.row(
                    "write",
                    &format!(
                        "fragments={n} entry_cache={share} ops={w} ns_per_op={del:.1} \
                         allocs_per_op={da:.2} put_ns_per_op={put:.1} put_allocs_per_op={pa:.2}"
                    ),
                );
                if n == 4000 {
                    let t = Instant::now();
                    let mut b = WriteBatch::new();
                    b.delete_range(b"", None);
                    db.write(&b, false).unwrap();
                    let span = t.elapsed().as_nanos();
                    cfg.row(
                        "write",
                        &format!("fragments=4000 entry_cache={share} reader=spanning ops=1 ns_per_op={span}"),
                    );
                }
                db.close().unwrap();
                let _ = std::fs::remove_dir_all(&dir);
            }
        }
    }

    fn rss_kib() -> u64 {
        let out = std::process::Command::new("/bin/ps")
            .args(["-o", "rss=", "-p", &std::process::id().to_string()])
            .output()
            .unwrap();
        String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse()
            .unwrap_or(0)
    }

    /// P9: the queue.
    pub fn queue(cfg: &Cfg) {
        let n = env_u64("GLUON_RDEL_BENCH_QUEUE", 100_000);
        for &readers in &cfg.readers {
            let dir = root().join(format!("rdel-queue-{readers}"));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let db = Db::open(StdFs::uncached(), &dir, options(0)).unwrap();
            let q = |i: u64| format!("q{i:012}").into_bytes();
            let head = AtomicU64::new(0);
            let tail = AtomicU64::new(0);
            let done = std::sync::atomic::AtomicBool::new(false);
            let peak = AtomicU64::new(0);
            let t = Instant::now();
            std::thread::scope(|sc| {
                for _ in 0..readers {
                    sc.spawn(|| {
                        while !done.load(Ordering::Acquire) {
                            let h = head.load(Ordering::Acquire);
                            black_box(db.scan(&q(h), None, 4).unwrap());
                        }
                    });
                }
                for i in 0..n {
                    let mut b = WriteBatch::new();
                    let t0 = tail.fetch_add(1, Ordering::AcqRel);
                    b.put(&q(t0), &value(t0));
                    db.write(&b, false).unwrap();
                    if i % 2 == 1 {
                        let h = head.fetch_add(1, Ordering::AcqRel) + 1;
                        let mut b = WriteBatch::new();
                        b.delete_range(b"q", Some(&q(h)));
                        db.write(&b, false).unwrap();
                    }
                    if i % 1000 == 0 {
                        let u = db.memory_usage();
                        let live = u.memtables.live
                            + u.block_cache.live
                            + u.background.live
                            + u.metadata.live;
                        peak.fetch_max(live, Ordering::Relaxed);
                    }
                }
                done.store(true, Ordering::Release);
            });
            let ns = t.elapsed().as_nanos() as f64 / n as f64;
            let budget = db.memory_usage().budget;
            cfg.row(
                "queue",
                &format!(
                    "readers={readers} ops={n} ns_per_op={ns:.1} peak_live={} budget={budget} \
                     rss_kib={}",
                    peak.load(Ordering::Relaxed),
                    rss_kib()
                ),
            );
            db.close().unwrap();
            let _ = std::fs::remove_dir_all(&dir);
        }
    }
}
