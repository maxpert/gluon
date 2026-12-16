//! Raw 4 KiB random `pread` matrix (perf investigation 2026-12-15: why
//! Gluon gains nothing from 4 to 8 readers). Not a correctness test: the
//! matrix is `#[ignore]`; `raw_read_smoke` runs every mode on a tiny file
//! set in well under a second.
//!
//! Every read is one 4 KiB-aligned `read_exact_at` into a 4 KiB-aligned
//! buffer, through the same `ReadableFile` Gluon reads tables with
//! (`StdFs::uncached()`: `F_NOCACHE`, the aligned path that reads straight
//! into the caller's buffer), at a uniformly random page of a file set of
//! `GLUON_RAWREAD_TOTAL_MIB` (default 128, about the 1M-key store) split
//! into 1, 2 or 16 files (`*.gtb`). Groups (`GLUON_RAWREAD_GROUPS`, default
//! all of `fd,buf,proc,cached`):
//!
//! - `fd`: files x threads x {`shared`: one open per file, shared by every
//!   thread, as Gluon's table cache does; `per_thread`: each thread opens
//!   every file itself}. Buffer `isolated`.
//! - `buf`: 2 files, shared fds, the largest two thread counts, buffer
//!   `packed` (the threads' buffers adjacent, four per 16 KiB VM page),
//!   `pool` (2,048 frames, 8 MiB, any thread reads into any free one, as
//!   Gluon's recycled cache frames), `fresh` (a new 4 KiB-aligned box per
//!   read). `isolated` (each thread's own 16 KiB-aligned buffer) is in `fd`.
//! - `proc`: files x N processes of 1 thread each (this binary re-run as
//!   `raw_read_child`), each with its own fds: a per-process limit (VM map,
//!   fd table) shows as processes beating threads; a device limit does not.
//! - `cached`: 2 files, shared fds, plain `StdFs` with the files in the
//!   page cache: the syscall and VFS path without the disk driver.
//!
//! Each cell runs `GLUON_RAWREAD_SECS` (default 2) after a common start.
//! Output: one CSV line per cell with reads/s, p50/p99/mean latency, the
//! process CPU cores (user + system) over the cell, the CPU cores of the
//! `diskimages-helper` process that serves the `hdiutil` RAM disk under the
//! files (`hdiutil info` names it; a single-threaded user-space server
//! there would cap reads/s per disk whatever the file and fd layout), and
//! the 1-minute load average.
//!
//! Run (files under `TMPDIR`, which must be the RAM disk):
//!   scripts/heavy cargo test -p gluon-bench --release --test raw_read_matrix \
//!       -- --ignored --nocapture --test-threads=1 raw_read_matrix
//! `GLUON_RAWREAD_FILES=1,2,16`, `GLUON_RAWREAD_THREADS=1,4,8` restrict
//! the matrix.

use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use gluon_bench::process::{cpu_time_ns, load_average};
use gluon_storage::fs::{Fs, ReadableFile, StdFs};
use gluon_sys::AlignedBuf;

const PAGE: usize = 4096;
const POOL_FRAMES: usize = 2048;
const CHILD_ENV: &str = "GLUON_RAWREAD_CHILD";

#[repr(align(4096))]
struct Frame([u8; PAGE]);

fn new_frame() -> Box<Frame> {
    Box::new(Frame([0; PAGE]))
}

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum FdMode {
    Shared,
    PerThread,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BufMode {
    Isolated,
    Packed,
    Pool,
    Fresh,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum IoMode {
    Uncached,
    Cached,
}

struct Params {
    dir: PathBuf,
    total_mib: u64,
    secs: f64,
    /// Smoke runs stop each thread after this many reads instead of time.
    max_reads: Option<u64>,
}

fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => default.to_vec(),
    }
}

fn file_path(dir: &Path, files: usize, i: usize) -> PathBuf {
    dir.join(format!("s{files}-{i}.gtb"))
}

/// Writes the file sets (one per file count) of `total_mib` each.
fn make_sets(fs: &Arc<dyn Fs>, dir: &Path, total_mib: u64, counts: &[usize]) {
    let mut rng = Rng::new(42);
    let mut chunk = vec![0u8; 1 << 20];
    for &files in counts {
        let per = (total_mib << 20) / files as u64;
        assert!(
            per >= PAGE as u64 && per.is_multiple_of(PAGE as u64),
            "file size {per}"
        );
        for i in 0..files {
            let p = file_path(dir, files, i);
            if p.exists() {
                continue;
            }
            let mut w = fs.create(&p).unwrap();
            let mut left = per;
            while left > 0 {
                let n = left.min(chunk.len() as u64) as usize;
                for b in chunk[..n].chunks_mut(8) {
                    b.copy_from_slice(&rng.next().to_le_bytes()[..b.len()]);
                }
                w.append(&chunk[..n]).unwrap();
                left -= n as u64;
            }
            w.sync().unwrap();
        }
    }
}

fn open_set(fs: &Arc<dyn Fs>, dir: &Path, files: usize) -> Vec<Arc<dyn ReadableFile>> {
    (0..files)
        .map(|i| fs.open(&file_path(dir, files, i)).unwrap())
        .collect()
}

/// One thread's result.
#[derive(Default)]
struct Lat {
    lat: Vec<u32>,
}

struct Cell {
    /// CPU seconds the RAM disk's `diskimages-helper` used over the cell
    /// (NaN when the files are not on a `hdiutil` RAM disk).
    helper_cpu_s: f64,
    reads: u64,
    wall_s: f64,
    cpu_ns: u64,
    p50: u64,
    p99: u64,
    mean: f64,
}

fn summarize(mut all: Vec<u32>, wall_s: f64, cpu_ns: u64) -> Cell {
    all.sort_unstable();
    let n = all.len().max(1);
    let mean = all.iter().map(|&x| f64::from(x)).sum::<f64>() / n as f64;
    Cell {
        helper_cpu_s: f64::NAN,
        reads: all.len() as u64,
        wall_s,
        cpu_ns,
        p50: all.get(all.len() / 2).copied().unwrap_or(0).into(),
        p99: all.get(all.len() * 99 / 100).copied().unwrap_or(0).into(),
        mean,
    }
}

/// Reads one random page of the set into `buf`.
#[inline]
fn read_one(set: &[Arc<dyn ReadableFile>], pages_per_file: u64, rng: &mut Rng, buf: &mut [u8]) {
    let p = rng.next() % (pages_per_file * set.len() as u64);
    let f = (p / pages_per_file) as usize;
    let off = (p % pages_per_file) * PAGE as u64;
    set[f].read_exact_at(off, buf).unwrap();
}

/// The read loop of one thread: until `stop` (or `max` reads).
fn read_loop(
    set: &[Arc<dyn ReadableFile>],
    pages_per_file: u64,
    seed: u64,
    max: Option<u64>,
    stop: &AtomicBool,
    mut next_buf: impl FnMut(&mut Rng, &mut dyn FnMut(&mut [u8])),
) -> Lat {
    let mut rng = Rng::new(seed);
    let mut out = Lat {
        lat: Vec::with_capacity(1 << 18),
    };
    loop {
        if max.map_or(stop.load(Ordering::Relaxed), |m| out.lat.len() as u64 >= m) {
            break;
        }
        let t0 = Instant::now();
        let mut rrng = Rng(rng.next() | 1);
        next_buf(&mut rng, &mut |b| {
            read_one(set, pages_per_file, &mut rrng, b)
        });
        out.lat
            .push(t0.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32);
    }
    out
}

/// Runs one in-process cell.
fn run_threads(
    p: &Params,
    fs: &Arc<dyn Fs>,
    files: usize,
    threads: usize,
    fd: FdMode,
    buf: BufMode,
) -> Cell {
    let pages_per_file = ((p.total_mib << 20) / files as u64) / PAGE as u64;
    let shared = open_set(fs, &p.dir, files);
    let sets: Vec<Vec<Arc<dyn ReadableFile>>> = (0..threads)
        .map(|_| match fd {
            FdMode::Shared => shared.clone(),
            FdMode::PerThread => open_set(fs, &p.dir, files),
        })
        .collect();
    let pool: Vec<Mutex<Box<Frame>>> = if buf == BufMode::Pool {
        (0..POOL_FRAMES).map(|_| Mutex::new(new_frame())).collect()
    } else {
        Vec::new()
    };
    // `packed`: one allocation, the threads' buffers adjacent.
    let mut packed = AlignedBuf::zeroed(threads * PAGE, 16384).unwrap();
    let mut packed_parts: Vec<&mut [u8]> = packed.chunks_mut(PAGE).collect();
    let stop = AtomicBool::new(false);
    let barrier = Barrier::new(threads + 1);
    let (lats, wall_s, cpu_ns) = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (t, set) in sets.iter().enumerate() {
            let (stop, barrier, pool) = (&stop, &barrier, &pool);
            let part = if buf == BufMode::Packed {
                Some(std::mem::take(&mut packed_parts[t]))
            } else {
                None
            };
            let max = p.max_reads;
            hs.push(s.spawn(move || {
                let seed = 0x1234_5678 + t as u64 * 7919;
                barrier.wait();
                match buf {
                    BufMode::Isolated => {
                        let mut b = AlignedBuf::zeroed(PAGE, 16384).unwrap();
                        read_loop(set, pages_per_file, seed, max, stop, |_, rd| rd(&mut b))
                    }
                    BufMode::Packed => {
                        let b = part.unwrap();
                        read_loop(set, pages_per_file, seed, max, stop, |_, rd| rd(b))
                    }
                    BufMode::Fresh => read_loop(set, pages_per_file, seed, max, stop, |_, rd| {
                        let mut f = new_frame();
                        rd(&mut f.0);
                        std::hint::black_box(&f);
                    }),
                    BufMode::Pool => read_loop(set, pages_per_file, seed, max, stop, |rng, rd| {
                        loop {
                            let i = (rng.next() % POOL_FRAMES as u64) as usize;
                            if let Ok(mut f) = pool[i].try_lock() {
                                rd(&mut f.0);
                                break;
                            }
                        }
                    }),
                }
            }));
        }
        barrier.wait();
        let (t0, c0) = (Instant::now(), cpu_time_ns());
        if p.max_reads.is_none() {
            // The workers run until the deadline; this thread only waits
            // for it (a timed bench, not a test of ordering).
            std::thread::sleep(Duration::from_secs_f64(p.secs));
            stop.store(true, Ordering::Relaxed);
        }
        let lats: Vec<Lat> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        (lats, t0.elapsed().as_secs_f64(), cpu_time_ns() - c0)
    });
    let all: Vec<u32> = lats.into_iter().flat_map(|l| l.lat).collect();
    summarize(all, wall_s, cpu_ns)
}

/// Runs `procs` child processes of one thread each, own fds, `isolated`
/// buffers, started together (a byte on each child's stdin).
fn run_procs(p: &Params, files: usize, procs: usize) -> Cell {
    let exe = std::env::current_exe().unwrap();
    let mut kids = Vec::new();
    for k in 0..procs {
        let spec = format!(
            "{}|{}|{}|{}|{}|{}",
            p.dir.display(),
            files,
            p.total_mib,
            p.secs,
            p.max_reads.unwrap_or(0),
            0xABCD + k as u64 * 104_729
        );
        let child = Command::new(&exe)
            .args([
                "raw_read_child",
                "--exact",
                "--ignored",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD_ENV, spec)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        kids.push(child);
    }
    // Each child prints READY once its files are open; then all go.
    let mut outs = Vec::new();
    for c in &mut kids {
        let mut r = std::io::BufReader::new(c.stdout.take().unwrap());
        loop {
            let mut line = String::new();
            assert!(r.read_line(&mut line).unwrap() > 0, "child exited early");
            // libtest may print "test name ... " ahead of it on the line.
            if line.contains("RAWREAD_READY") {
                break;
            }
        }
        outs.push(r);
    }
    let t0 = Instant::now();
    for c in &mut kids {
        c.stdin.take().unwrap().write_all(b"g").unwrap();
    }
    let mut all = Vec::new();
    let mut cpu = 0u64;
    for (c, mut r) in kids.into_iter().zip(outs) {
        let mut rest = String::new();
        r.read_to_string(&mut rest).unwrap();
        let mut c = c;
        assert!(c.wait().unwrap().success(), "child failed: {rest}");
        let line = rest
            .lines()
            .find_map(|l| l.find("RAWREAD_CHILD").map(|i| &l[i..]))
            .unwrap_or_else(|| panic!("no child result in: {rest}"));
        let mut it = line.split_whitespace().skip(1);
        cpu += it.next().unwrap().parse::<u64>().unwrap();
        all.extend(it.map(|x| x.parse::<u32>().unwrap()));
    }
    // Reads/s over the children's common window: each ran `secs` from
    // (nearly) the same start; the slowest's end bounds the wall time.
    let wall = if p.max_reads.is_some() {
        t0.elapsed().as_secs_f64()
    } else {
        p.secs
    };
    summarize(all, wall, cpu)
}

/// The child half of `run_procs` (does nothing unless spawned by it).
#[test]
#[ignore]
fn raw_read_child() {
    let Ok(spec) = std::env::var(CHILD_ENV) else {
        return;
    };
    let f: Vec<&str> = spec.split('|').collect();
    let dir = PathBuf::from(f[0]);
    let files: usize = f[1].parse().unwrap();
    let total_mib: u64 = f[2].parse().unwrap();
    let secs: f64 = f[3].parse().unwrap();
    let max: u64 = f[4].parse().unwrap();
    let seed: u64 = f[5].parse().unwrap();
    let fs = StdFs::uncached();
    let set = open_set(&fs, &dir, files);
    let pages_per_file = ((total_mib << 20) / files as u64) / PAGE as u64;
    let mut b = AlignedBuf::zeroed(PAGE, 16384).unwrap();
    // Straight to the process's stdout: the test harness may capture
    // `println!` in a child run.
    let mut out = std::io::stdout();
    out.write_all(b"RAWREAD_READY\n").unwrap();
    out.flush().unwrap();
    let mut go = [0u8; 1];
    std::io::stdin().read_exact(&mut go).unwrap();
    let stop = AtomicBool::new(false);
    let c0 = cpu_time_ns();
    let lat = std::thread::scope(|s| {
        let h = s.spawn(|| {
            read_loop(
                &set,
                pages_per_file,
                seed,
                (max > 0).then_some(max),
                &stop,
                |_, rd| rd(&mut b),
            )
        });
        if max == 0 {
            std::thread::sleep(Duration::from_secs_f64(secs));
            stop.store(true, Ordering::Relaxed);
        }
        h.join().unwrap()
    });
    let cpu = cpu_time_ns() - c0;
    let mut line = format!("RAWREAD_CHILD {cpu}");
    for l in &lat.lat {
        line.push(' ');
        line.push_str(&l.to_string());
    }
    line.push('\n');
    out.write_all(line.as_bytes()).unwrap();
    out.flush().unwrap();
}

/// The pid of the `diskimages-helper` that serves the `hdiutil` RAM disk
/// holding `dir` (`df` names the device, `hdiutil info` its process), if
/// any. A RAM disk made by `hdiutil attach ram://` is served from that
/// user-space process's memory.
fn ram_helper(dir: &Path) -> Option<u32> {
    let df = Command::new("df").arg(dir).output().ok()?;
    let df = String::from_utf8_lossy(&df.stdout);
    let dev = df.lines().nth(1)?.split_whitespace().next()?.to_string();
    // `/dev/disk5s1` or `/dev/disk5`: the whole disk is what hdiutil lists.
    let whole: String = {
        let rest = dev.strip_prefix("/dev/disk")?;
        let n: String = rest.chars().take_while(char::is_ascii_digit).collect();
        format!("/dev/disk{n}")
    };
    let info = Command::new("hdiutil").arg("info").output().ok()?;
    let info = String::from_utf8_lossy(&info.stdout);
    let mut pid = None;
    for line in info.lines() {
        if let Some(v) = line.strip_prefix("process ID") {
            pid = v.trim_start_matches([' ', ':', '\t']).trim().parse().ok();
        }
        if line.split_whitespace().next() == Some(whole.as_str()) {
            return pid;
        }
        if line.starts_with("=====") {
            pid = None;
        }
    }
    None
}

/// CPU seconds (user + system) process `pid` has used, from `ps`.
fn proc_cpu_s(pid: u32) -> Option<f64> {
    let o = Command::new("ps")
        .args(["-o", "time=", "-p", &pid.to_string()])
        .output()
        .ok()?;
    let t = String::from_utf8_lossy(&o.stdout).trim().to_string();
    // `[[H:]M]M:SS.ss`
    let mut secs = 0.0;
    for part in t.split(':') {
        secs = secs * 60.0 + part.parse::<f64>().ok()?;
    }
    Some(secs)
}

/// Runs `f`, recording the RAM disk helper's CPU over it.
fn with_helper(helper: Option<u32>, f: impl FnOnce() -> Cell) -> Cell {
    let before = helper.and_then(proc_cpu_s);
    let mut c = f();
    if let (Some(b), Some(a)) = (before, helper.and_then(proc_cpu_s)) {
        c.helper_cpu_s = a - b;
    }
    c
}

fn print_header() {
    println!(
        "group,io,files,threads,procs,fd,buf,reads,wall_s,reads_per_s,p50_ns,p99_ns,mean_ns,cpu_cores,helper_cores,load1"
    );
}

#[allow(clippy::too_many_arguments)]
fn print_cell(
    group: &str,
    io: IoMode,
    files: usize,
    threads: usize,
    procs: usize,
    fd: &str,
    buf: &str,
    c: &Cell,
) {
    let load1 = load_average().map_or(f64::NAN, |l| l[0]);
    println!(
        "{group},{io:?},{files},{threads},{procs},{fd},{buf},{},{:.3},{:.0},{},{},{:.0},{:.2},{:.2},{load1:.2}",
        c.reads,
        c.wall_s,
        c.reads as f64 / c.wall_s,
        c.p50,
        c.p99,
        c.mean,
        c.cpu_ns as f64 / 1e9 / c.wall_s,
        c.helper_cpu_s / c.wall_s,
    );
}

fn matrix(p: &Params, file_counts: &[usize], thread_counts: &[usize], groups: &[String]) {
    let unc = StdFs::uncached();
    make_sets(&unc, &p.dir, p.total_mib, file_counts);
    let want = |g: &str| groups.iter().any(|x| x == g);
    let helper = ram_helper(&p.dir);
    println!("raw_read_matrix: RAM disk helper pid {helper:?}");
    print_header();
    if want("fd") {
        for &files in file_counts {
            for &t in thread_counts {
                for (fd, name) in [
                    (FdMode::Shared, "shared"),
                    (FdMode::PerThread, "per_thread"),
                ] {
                    let c = with_helper(helper, || {
                        run_threads(p, &unc, files, t, fd, BufMode::Isolated)
                    });
                    print_cell("fd", IoMode::Uncached, files, t, 1, name, "isolated", &c);
                }
            }
        }
    }
    let two = if file_counts.contains(&2) {
        2
    } else {
        file_counts[0]
    };
    if want("buf") {
        let mut ts: Vec<usize> = thread_counts.to_vec();
        ts.sort_unstable();
        for &t in ts.iter().rev().take(2) {
            for (b, name) in [
                (BufMode::Packed, "packed"),
                (BufMode::Pool, "pool"),
                (BufMode::Fresh, "fresh"),
            ] {
                let c = with_helper(helper, || run_threads(p, &unc, two, t, FdMode::Shared, b));
                print_cell("buf", IoMode::Uncached, two, t, 1, "shared", name, &c);
            }
        }
    }
    if want("proc") {
        for &files in file_counts {
            for &n in thread_counts.iter().filter(|&&n| n > 1) {
                let c = with_helper(helper, || run_procs(p, files, n));
                print_cell(
                    "proc",
                    IoMode::Uncached,
                    files,
                    1,
                    n,
                    "per_proc",
                    "isolated",
                    &c,
                );
            }
        }
    }
    if want("cached") {
        let cached: Arc<dyn Fs> = Arc::new(StdFs);
        // Warm the page cache: read every page once through a cached fd.
        let pages_per_file = ((p.total_mib << 20) / two as u64) / PAGE as u64;
        let mut b = AlignedBuf::zeroed(PAGE, 16384).unwrap();
        for f in open_set(&cached, &p.dir, two) {
            for pg in 0..pages_per_file {
                f.read_exact_at(pg * PAGE as u64, &mut b).unwrap();
            }
        }
        for &t in thread_counts {
            let c = with_helper(helper, || {
                run_threads(p, &cached, two, t, FdMode::Shared, BufMode::Isolated)
            });
            print_cell(
                "cached",
                IoMode::Cached,
                two,
                t,
                1,
                "shared",
                "isolated",
                &c,
            );
        }
    }
}

#[test]
#[ignore]
fn raw_read_matrix() {
    let dir = std::env::temp_dir().join(format!("gluon-rawread-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = Params {
        dir: dir.clone(),
        total_mib: std::env::var("GLUON_RAWREAD_TOTAL_MIB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(128),
        secs: std::env::var("GLUON_RAWREAD_SECS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2.0),
        max_reads: None,
    };
    let groups: Vec<String> = std::env::var("GLUON_RAWREAD_GROUPS")
        .unwrap_or_else(|_| "fd,buf,proc,cached".into())
        .split(',')
        .map(str::to_string)
        .collect();
    let files = env_list("GLUON_RAWREAD_FILES", &[1, 2, 16]);
    let threads = env_list("GLUON_RAWREAD_THREADS", &[1, 4, 8]);
    println!(
        "raw_read_matrix: total {} MiB, {} s per cell, dir {}",
        p.total_mib,
        p.secs,
        dir.display()
    );
    matrix(&p, &files, &threads, &groups);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every mode once, on 2 MiB split in 1 and 2 files, 50 reads per thread:
/// the matrix's machinery works (Small; not a measurement).
#[test]
fn raw_read_smoke() {
    let dir = std::env::temp_dir().join(format!("gluon-rawread-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = Params {
        dir: dir.clone(),
        total_mib: 2,
        secs: 0.0,
        max_reads: Some(50),
    };
    let groups: Vec<String> = ["fd", "buf", "proc", "cached"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    matrix(&p, &[1, 2], &[1, 2], &groups);
    let _ = std::fs::remove_dir_all(&dir);
}
