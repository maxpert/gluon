//! Read-cost measurement (not a correctness test; `#[ignore]`).
//!
//! Times random uncached `read_exact_at` calls at aligned offsets of a
//! 512 MiB file created through `StdFs::uncached()` (so `F_NOCACHE` on
//! macOS), for each size and thread count, plus one thread doing two
//! back-to-back 4 KiB reads against one 8 KiB read at the same place.
//!
//! Run:
//!   scripts/heavy cargo test -p gluon-storage --release --test read_cost_bench \
//!       -- --ignored --nocapture
//! `GLUON_READCOST_CELLS=4096x1,512x4` restricts the cells (size x threads);
//! `GLUON_READCOST_MIN_SECS` (default 2) is the minimum time per cell.
//! The file goes under `TMPDIR`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use gluon_storage::fs::{Fs, ReadableFile, StdFs};

const FILE_LEN: u64 = 512 << 20;
const SIZES: [usize; 8] = [512, 1024, 2048, 4096, 8192, 16384, 65536, 262144];
const THREADS: [usize; 3] = [1, 4, 8];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

struct Stats {
    p50: u64,
    mean: f64,
    rate: f64,
    gbs: f64,
}

/// Runs `f(rng, i)` per op in `threads` threads until each has done
/// `reads` ops and `min` has elapsed; returns per-op stats.
fn run_cell<F>(threads: usize, reads: usize, min: Duration, bytes_per_op: usize, f: F) -> Stats
where
    F: Fn(&mut Rng) + Send + Sync + 'static,
{
    let f = Arc::new(f);
    let start = Instant::now();
    let handles: Vec<_> = (0..threads)
        .map(|t| {
            let f = f.clone();
            std::thread::spawn(move || {
                let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ ((t as u64 + 1) * 0x1234_5678_9ABC));
                let per = reads.div_ceil(threads);
                let mut lat: Vec<u32> = Vec::with_capacity(per);
                let begin = Instant::now();
                loop {
                    let t0 = Instant::now();
                    f(&mut rng);
                    lat.push(t0.elapsed().as_nanos().min(u32::MAX as u128) as u32);
                    if lat.len() >= per && begin.elapsed() >= min {
                        break;
                    }
                }
                lat
            })
        })
        .collect();
    let mut all: Vec<u32> = Vec::new();
    for h in handles {
        all.extend(h.join().unwrap());
    }
    let wall = start.elapsed().as_secs_f64();
    all.sort_unstable();
    let n = all.len() as f64;
    let mean = all.iter().map(|&x| x as f64).sum::<f64>() / n;
    Stats {
        p50: all[all.len() / 2] as u64,
        mean,
        rate: n / wall,
        gbs: n * bytes_per_op as f64 / wall / 1e9,
    }
}

fn wanted(filter: &Option<Vec<String>>, size: usize, threads: usize) -> bool {
    match filter {
        None => true,
        Some(v) => v.iter().any(|c| *c == format!("{size}x{threads}")),
    }
}

#[test]
#[ignore]
fn read_cost() {
    let dir: PathBuf = std::env::temp_dir().join(format!("gluon-readcost-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("big.gtb");
    let fs = StdFs::uncached();
    let min = Duration::from_secs(
        std::env::var("GLUON_READCOST_MIN_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2),
    );
    let filter: Option<Vec<String>> = std::env::var("GLUON_READCOST_CELLS")
        .ok()
        .map(|s| s.split(',').map(str::to_string).collect());

    {
        let mut w = fs.create(&path).unwrap();
        let mut rng = Rng(42);
        let mut chunk = vec![0u8; 1 << 20];
        for _ in 0..(FILE_LEN >> 20) {
            for b in chunk.chunks_mut(8) {
                b.copy_from_slice(&rng.next().to_le_bytes()[..b.len()]);
            }
            w.append(&chunk).unwrap();
        }
        w.sync().unwrap();
    }
    let file: Arc<dyn ReadableFile> = fs.open(&path).unwrap();
    assert_eq!(file.len(), FILE_LEN);

    println!("cell,size_B,threads,reads,p50_ns,mean_ns,reads_per_s,GB_per_s");
    let cell = |label: &str, size: usize, threads: usize| {
        let reads = match size {
            s if s <= 16384 => 200_000,
            65536 => 100_000,
            _ => 40_000,
        };
        let file = file.clone();
        let slots = FILE_LEN / size as u64;
        let st = run_cell(threads, reads, min, size, move |rng| {
            let off = (rng.next() % slots) * size as u64;
            let mut buf = vec![0u8; size];
            file.read_exact_at(off, &mut buf).unwrap();
            std::hint::black_box(&buf);
        });
        println!(
            "{label},{size},{threads},{reads},{},{:.0},{:.0},{:.3}",
            st.p50, st.mean, st.rate, st.gbs
        );
    };
    for &size in &SIZES {
        for &t in &THREADS {
            if wanted(&filter, size, t) {
                cell("main", size, t);
            }
        }
    }
    for &t in &THREADS {
        if wanted(&filter, 4096, t) {
            cell("drift", 4096, t);
        }
    }

    // Two 4 KiB reads against one 8 KiB read, same place, one thread.
    if filter.is_none() {
        let slots = FILE_LEN / 8192;
        let f1 = file.clone();
        let two = run_cell(1, 200_000, min, 8192, move |rng| {
            let off = (rng.next() % slots) * 8192;
            let mut a = vec![0u8; 4096];
            f1.read_exact_at(off, &mut a).unwrap();
            f1.read_exact_at(off + 4096, &mut a).unwrap();
            std::hint::black_box(&a);
        });
        let f2 = file.clone();
        let one = run_cell(1, 200_000, min, 8192, move |rng| {
            let off = (rng.next() % slots) * 8192;
            let mut a = vec![0u8; 8192];
            f2.read_exact_at(off, &mut a).unwrap();
            std::hint::black_box(&a);
        });
        println!(
            "pair,2x4096,1,200000,{},{:.0},{:.0},{:.3}",
            two.p50, two.mean, two.rate, two.gbs
        );
        println!(
            "pair,1x8192,1,200000,{},{:.0},{:.0},{:.3}",
            one.p50, one.mean, one.rate, one.gbs
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
