//! Raw 4 KiB random `pread` matrix (perf investigation 2026-12-15: why
//! Gluon gains nothing from 4 to 8 readers). Not a correctness test: the
//! matrix is `#[ignore]`; `raw_read_smoke` runs every mode on a tiny file
//! set in a few seconds.
//!
//! Every read is one 4 KiB-aligned `read_exact_at` into a 4 KiB-aligned
//! buffer, through the same `ReadableFile` Gluon reads tables with
//! (`StdFs::uncached()`: `F_NOCACHE`, the aligned path that reads straight
//! into the caller's buffer), at a uniformly random page of a file set of
//! `GLUON_RAWREAD_TOTAL_MIB` (default 128, about the 1M-key store) split
//! into 1, 2 or 16 files (`*.gtb`). Groups (`GLUON_RAWREAD_GROUPS`, default
//! all of `fd,buf,proc,cached`; `frame` is opt-in):
//!
//! - `fd`: files x threads x {`shared`: one open per file, shared by every
//!   thread, as Gluon's table cache does; `per_thread`: each thread opens
//!   every file itself}. Buffer `isolated`.
//! - `buf`: 2 files, shared fds, the largest two thread counts, buffer
//!   `packed`, `pool`, `fresh` (see the buffer modes below).
//! - `proc`: files x N processes of 1 thread each (this binary re-run as
//!   `raw_read_child`), each with its own fds: a per-process limit (VM map,
//!   fd table) shows as processes beating threads; a device limit does not.
//! - `cached`: 2 files, shared fds, plain `StdFs` with the files in the
//!   page cache: the syscall and VFS path without the disk driver.
//! - `frame` (the frame-read mechanism bench, 2026-12-15): 2 files, shared
//!   fds, every buffer mode of `GLUON_RAWREAD_BUFS` (default
//!   [`FRAME_MODES`]) at every thread count, `GLUON_RAWREAD_PASSES`
//!   (default 3) passes. Within a pass the modes of one thread count run
//!   back to back, the list rotated by one per pass, so drift (load, the
//!   RAM disk helper's core) spreads over every mode.
//!   After each read the reader reads every byte of the frame, as the
//!   engine verifies every page it reads; `GLUON_RAWREAD_VERIFY=0` drops
//!   that (the cells print as group `frame_noverify`).
//!
//! Buffer modes (the destination of each read):
//!
//! - `isolated`: each thread's own 4 KiB buffer, 16 KiB-aligned (a VM page
//!   of its own), the same buffer every read.
//! - `packed`: the threads' buffers adjacent, four per 16 KiB VM page.
//! - `fresh`: a new zeroed 4 KiB-aligned box per read (the allocator hands
//!   back the one just freed: a hot buffer the reader zeroes).
//! - `uninit`: a new uninitialised 4 KiB-aligned `AlignedBuf::for_read`
//!   per read, `pread` into it, `finish`: the read Gluon issued before
//!   slice 044a (`AlignedReadable::read_aligned`), without its copy. Uses
//!   its own `F_NOCACHE` descriptors (macOS).
//! - `pool`: 2,048 frames (8 MiB, as the 8 MiB block cache's frames), each
//!   in a `Mutex`; a read takes a random free one (`try_lock`).
//! - `ring<N>[s16][touch1|touch|pfw][mlock][copy]`: `N` frames in all,
//!   `max(1, N / threads)` per thread, each thread's in one region of its
//!   own (filled before the cell, so resident), read into in turn: the
//!   destination footprint is `N` x 4 KiB whatever the thread count, with
//!   no lock. Suffixes: `s16` puts each frame on a 16 KiB VM page of its
//!   own (else four share one); `touch1` stores one byte to the frame
//!   before the read (its page translation and one line, nothing else);
//!   `touch` zeroes the whole frame before the read (every line in the
//!   reader's cache); `pfw` hints a store prefetch of every line instead
//!   (aarch64 `prfm pstl1keep`; nothing elsewhere); `mlock` wires the
//!   regions for the cell; `copy` reads into the thread's own hot
//!   16 KiB-aligned scratch page and copies it into the frame (the read
//!   path before slice 045: the reader, not the read, writes the frame).
//! - `fifo<N>[touch1|touch|pfw][copy]`: `N` boxed frames (`Box<Frame>`, as
//!   `CachedPage` holds them) in one shared queue: a read takes the
//!   oldest, reads into it and puts it back last. The engine's steady
//!   state at an all-miss workload: a miss reads into the frame the cache
//!   just evicted, the least recently filled, whichever thread filled it.
//!
//! Each cell runs `GLUON_RAWREAD_SECS` (default 2) after a common start.
//! Output: one CSV line per cell with reads/s, p50/p99/mean latency, the
//! process CPU cores (user + system) over the cell, the CPU cores of the
//! `diskimages-helper` process that serves the `hdiutil` RAM disk under the
//! files (`hdiutil info` names it; a single-threaded user-space server
//! there would cap reads/s per disk whatever the file and fd layout), and
//! the 1-minute load average. Then, per read, from `proc_pid_rusage` over
//! the timed window (after every thread has its frames, filled)
//! (macOS; empty elsewhere): the helper's user and system nanoseconds, its
//! instructions and cycles, and this process's CPU nanoseconds,
//! instructions and cycles (all threads), and the helper's cores by
//! `proc_pid_rusage` (a cross-check of the `ps` figure).
//!
//! `GLUON_RAWREAD_SAMPLE_DIR` (with `frame`): after the passes, runs each
//! mode of `GLUON_RAWREAD_SAMPLE_MODES` (default `pool,fresh,ring8,
//! ring2048`) once more at `GLUON_RAWREAD_SAMPLE_THREADS` (default 8)
//! threads with `/usr/bin/sample` attached to the helper for the cell,
//! writing `sample-t<threads>-<mode>.txt` there. Those cells print as group
//! `sampled`: sampling suspends the helper, so they are not measurements.
//!
//! Run (files under `TMPDIR`, which must be the RAM disk):
//!   scripts/heavy cargo test -p gluon-bench --release --test raw_read_matrix \
//!       -- --ignored --nocapture --test-threads=1 raw_read_matrix
//! `GLUON_RAWREAD_FILES=1,2,16`, `GLUON_RAWREAD_THREADS=1,4,8` restrict
//! the matrix.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier, Mutex};
use std::time::{Duration, Instant};

use gluon_bench::process::{cpu_time_ns, load_average};
use gluon_storage::fs::{Fs, ReadableFile, StdFs};
use gluon_sys::AlignedBuf;

const PAGE: usize = 4096;
const VM_PAGE: usize = 16384;
const POOL_FRAMES: usize = 2048;
const CHILD_ENV: &str = "GLUON_RAWREAD_CHILD";

/// The `frame` group's default buffer modes: the hot and fresh references,
/// the old read, the pool and the engine's order, the footprint sweep, and
/// one variant per mechanism and per fix candidate, all at 8 MiB.
const FRAME_MODES: &[&str] = &[
    "isolated",
    "packed",
    "fresh",
    "uninit",
    "pool",
    "fifo2048",
    "ring8",
    "ring64",
    "ring512",
    "ring2048",
    "ring8192",
    "ring32768",
    "ring2048s16",
    "ring2048mlock",
    "ring2048touch1",
    "ring2048touch",
    "ring2048pfw",
    "ring2048copy",
    "fifo2048copy",
    "fifo2048touch",
];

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

/// Where a mode's frames come from (see the module notes).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Isolated,
    Packed,
    Pool,
    Fresh,
    Uninit,
    Ring,
    Fifo,
}

/// What a read does to its frame first.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Touch {
    None,
    Byte,
    Full,
    PrefetchW,
}

/// Applies one name suffix to a [`BufSpec`].
type SetSuffix = fn(&mut BufSpec);

/// A buffer mode, parsed from its name (see the module notes).
#[derive(Clone, PartialEq, Eq, Debug)]
struct BufSpec {
    name: String,
    kind: Kind,
    /// Frames in all (`ring`, `fifo`).
    frames: usize,
    /// Bytes from one frame to the next (`ring`).
    stride: usize,
    touch: Touch,
    mlock: bool,
    copy: bool,
    /// Read every byte of the frame after the read (`GLUON_RAWREAD_VERIFY`,
    /// `frame` group only): the engine verifies each page it reads, so
    /// the page's lines come to the reader's core either way.
    verify: bool,
}

impl BufSpec {
    fn parse(name: &str) -> BufSpec {
        let base = BufSpec {
            name: name.to_string(),
            kind: Kind::Isolated,
            frames: 0,
            stride: PAGE,
            touch: Touch::None,
            mlock: false,
            copy: false,
            verify: false,
        };
        let simple = |kind| BufSpec {
            kind,
            ..base.clone()
        };
        match name {
            "isolated" => return simple(Kind::Isolated),
            "packed" => return simple(Kind::Packed),
            "pool" => return simple(Kind::Pool),
            "fresh" => return simple(Kind::Fresh),
            "uninit" => return simple(Kind::Uninit),
            _ => {}
        }
        let (kind, rest) = if let Some(r) = name.strip_prefix("ring") {
            (Kind::Ring, r)
        } else if let Some(r) = name.strip_prefix("fifo") {
            (Kind::Fifo, r)
        } else {
            panic!("unknown buffer mode {name:?}");
        };
        let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
        let frames: usize = digits
            .parse()
            .unwrap_or_else(|_| panic!("buffer mode {name:?}: no frame count"));
        assert!(frames > 0, "buffer mode {name:?}: no frames");
        let mut spec = BufSpec {
            kind,
            frames,
            ..base
        };
        let mut rest = &rest[digits.len()..];
        // Longest first: `touch1` before `touch`.
        let tokens: [(&str, SetSuffix); 6] = [
            ("s16", |s| s.stride = VM_PAGE),
            ("touch1", |s| s.touch = Touch::Byte),
            ("touch", |s| s.touch = Touch::Full),
            ("pfw", |s| s.touch = Touch::PrefetchW),
            ("mlock", |s| s.mlock = true),
            ("copy", |s| s.copy = true),
        ];
        while !rest.is_empty() {
            let (t, set) = tokens
                .iter()
                .find(|(t, _)| rest.starts_with(t))
                .unwrap_or_else(|| panic!("buffer mode {name:?}: unknown suffix {rest:?}"));
            set(&mut spec);
            rest = &rest[t.len()..];
        }
        assert!(
            spec.kind == Kind::Ring || (spec.stride == PAGE && !spec.mlock),
            "buffer mode {name:?}: s16 and mlock are ring suffixes"
        );
        spec
    }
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
    /// The RAM disk's `diskimages-helper` ([`ram_helper`]), if any.
    helper: Option<u32>,
}

fn env_list(name: &str, default: &[usize]) -> Vec<usize> {
    match std::env::var(name) {
        Ok(s) => s.split(',').filter_map(|x| x.trim().parse().ok()).collect(),
        Err(_) => default.to_vec(),
    }
}

fn env_names(name: &str, default: &[&str]) -> Vec<String> {
    match std::env::var(name) {
        Ok(s) => s
            .split(',')
            .map(|x| x.trim().to_string())
            .filter(|x| !x.is_empty())
            .collect(),
        Err(_) => default.iter().map(|s| s.to_string()).collect(),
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

/// Plain descriptors for `uninit`, `F_NOCACHE` on macOS as `StdFs::uncached`
/// sets it (elsewhere plain cached descriptors: the mode is a macOS one).
fn open_raw(dir: &Path, files: usize) -> Vec<File> {
    (0..files)
        .map(|i| {
            let f = File::open(file_path(dir, files, i)).unwrap();
            #[cfg(target_os = "macos")]
            gluon_sys::set_nocache(std::os::fd::AsFd::as_fd(&f), true).unwrap();
            f
        })
        .collect()
}

/// One thread's result.
#[derive(Default)]
struct Lat {
    lat: Vec<u32>,
}

/// CPU use of one process over an interval, from `proc_pid_rusage`.
#[derive(Clone, Copy, Default, Debug)]
struct Ru {
    user_ns: f64,
    sys_ns: f64,
    instr: u64,
    cycles: u64,
}

impl Ru {
    fn since(self, before: Ru) -> Ru {
        Ru {
            user_ns: self.user_ns - before.user_ns,
            sys_ns: self.sys_ns - before.sys_ns,
            instr: self.instr.wrapping_sub(before.instr),
            cycles: self.cycles.wrapping_sub(before.cycles),
        }
    }
}

/// Nanoseconds per `mach_absolute_time` tick: `proc_pid_rusage` reports
/// CPU times in ticks (on Apple silicon a tick is not a nanosecond).
#[cfg(target_os = "macos")]
#[allow(deprecated)]
fn ns_per_tick() -> f64 {
    let mut tb = libc::mach_timebase_info { numer: 0, denom: 0 };
    // SAFETY: `tb` is a writable `mach_timebase_info`, which the call fills.
    let rc = unsafe { libc::mach_timebase_info(&mut tb) };
    if rc != 0 || tb.denom == 0 {
        return 1.0;
    }
    f64::from(tb.numer) / f64::from(tb.denom)
}

/// `pid`'s CPU times, instructions and cycles so far (`RUSAGE_INFO_V4`);
/// `None` if the call fails (another user's process) or off macOS.
#[cfg(target_os = "macos")]
fn rusage_of(pid: u32) -> Option<Ru> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the buffer is a writable `rusage_info_v4`, which is what
    // flavour 4 fills; the cast only changes the pointer's type to the
    // declared `rusage_info_t *`.
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if rc != 0 {
        return None;
    }
    // SAFETY: initialised by the successful call (and zeroed before).
    let i = unsafe { info.assume_init() };
    let t = ns_per_tick();
    Some(Ru {
        user_ns: i.ri_user_time as f64 * t,
        sys_ns: i.ri_system_time as f64 * t,
        instr: i.ri_instructions,
        cycles: i.ri_cycles,
    })
}

#[cfg(not(target_os = "macos"))]
fn rusage_of(_pid: u32) -> Option<Ru> {
    None
}

struct Cell {
    /// CPU seconds the RAM disk's `diskimages-helper` used over the cell
    /// (NaN when the files are not on a `hdiutil` RAM disk).
    helper_cpu_s: f64,
    /// The helper's and this process's `proc_pid_rusage` over the cell.
    helper_ru: Option<Ru>,
    self_ru: Option<Ru>,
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
        helper_ru: None,
        self_ru: None,
        reads: all.len() as u64,
        wall_s,
        cpu_ns,
        p50: all.get(all.len() / 2).copied().unwrap_or(0).into(),
        p99: all.get(all.len() * 99 / 100).copied().unwrap_or(0).into(),
        mean,
    }
}

/// The read loop of one thread: until `stop` (or `max` reads), each
/// iteration picks a random page (`file`, byte offset) and hands it to
/// `one`, which reads it into the mode's frame.
fn read_loop(
    files: usize,
    pages_per_file: u64,
    seed: u64,
    max: Option<u64>,
    stop: &AtomicBool,
    mut one: impl FnMut(&mut Rng, usize, u64),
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
        let p = rng.next() % (pages_per_file * files as u64);
        let f = (p / pages_per_file) as usize;
        let off = (p % pages_per_file) * PAGE as u64;
        one(&mut rng, f, off);
        out.lat
            .push(t0.elapsed().as_nanos().min(u128::from(u32::MAX)) as u32);
    }
    out
}

/// Does what `t` asks to `frame` before a read into it.
#[inline]
fn touch(frame: &mut [u8], t: Touch) {
    match t {
        Touch::None => {}
        // The read that follows is an opaque call given the frame, so
        // neither store is dead.
        Touch::Byte => frame[0] = 0,
        Touch::Full => frame.fill(0),
        Touch::PrefetchW => {
            #[cfg(target_arch = "aarch64")]
            for at in (0..frame.len()).step_by(64) {
                // SAFETY: `prfm` is a hint: it never faults and changes no
                // memory, register or flag; `at < frame.len()`, so the
                // address is inside the frame.
                unsafe {
                    std::arch::asm!(
                        "prfm pstl1keep, [{0}]",
                        in(reg) frame.as_ptr().add(at),
                        options(nostack, preserves_flags, readonly)
                    );
                }
            }
        }
    }
}

/// Reads every byte of `frame` (`BufSpec::verify`): an XOR of its words.
#[inline]
fn fold(frame: &[u8], on: bool) {
    if on {
        let mut x = 0u64;
        for w in frame.as_chunks::<8>().0 {
            x ^= u64::from_le_bytes(*w);
        }
        std::hint::black_box(x);
    }
}

/// Wires `[ptr, ptr + len)` (`mlock`) until dropped. A failure is printed
/// and the region left unwired.
struct Wired {
    ptr: *const u8,
    len: usize,
    ok: bool,
}

impl Wired {
    fn new(region: &[u8]) -> Wired {
        // SAFETY: `mlock` only changes the residency of the pages of a
        // live allocation of `region.len()` bytes; it reads and writes no
        // memory.
        let rc = unsafe { libc::mlock(region.as_ptr().cast(), region.len()) };
        if rc != 0 {
            eprintln!(
                "raw_read_matrix: mlock of {} B failed: {}",
                region.len(),
                std::io::Error::last_os_error()
            );
        }
        Wired {
            ptr: region.as_ptr(),
            len: region.len(),
            ok: rc == 0,
        }
    }
}

impl Drop for Wired {
    fn drop(&mut self) {
        if self.ok {
            // SAFETY: the range `new` wired, of an allocation that outlives
            // this guard (declared after it); `munlock` touches no memory.
            unsafe { libc::munlock(self.ptr.cast(), self.len) };
        }
    }
}

/// Runs one in-process cell.
fn run_threads(
    p: &Params,
    fs: &Arc<dyn Fs>,
    files: usize,
    threads: usize,
    fd: FdMode,
    spec: &BufSpec,
) -> Cell {
    let pages_per_file = ((p.total_mib << 20) / files as u64) / PAGE as u64;
    let shared = open_set(fs, &p.dir, files);
    let sets: Vec<Vec<Arc<dyn ReadableFile>>> = (0..threads)
        .map(|_| match fd {
            FdMode::Shared => shared.clone(),
            FdMode::PerThread => open_set(fs, &p.dir, files),
        })
        .collect();
    let raw: Vec<File> = if spec.kind == Kind::Uninit {
        open_raw(&p.dir, files)
    } else {
        Vec::new()
    };
    let pool: Vec<Mutex<Box<Frame>>> = if spec.kind == Kind::Pool {
        (0..POOL_FRAMES)
            .map(|_| {
                let mut f = new_frame();
                f.0.fill(0xA5);
                Mutex::new(f)
            })
            .collect()
    } else {
        Vec::new()
    };
    let fifo: Mutex<VecDeque<Box<Frame>>> = Mutex::new(if spec.kind == Kind::Fifo {
        (0..spec.frames.max(threads))
            .map(|_| {
                let mut f = new_frame();
                f.0.fill(0xA5);
                f
            })
            .collect()
    } else {
        VecDeque::new()
    });
    // `packed`: one allocation, the threads' buffers adjacent.
    let mut packed = AlignedBuf::zeroed(threads * PAGE, VM_PAGE).unwrap();
    let mut packed_parts: Vec<&mut [u8]> = packed.chunks_mut(PAGE).collect();
    let stop = AtomicBool::new(false);
    let barrier = Barrier::new(threads + 1);
    let (lats, wall_s, cpu_ns, r0, r1) = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (t, set) in sets.iter().enumerate() {
            let (stop, barrier, pool, fifo, raw) = (&stop, &barrier, &pool, &fifo, &raw);
            let part = if spec.kind == Kind::Packed {
                Some(std::mem::take(&mut packed_parts[t]))
            } else {
                None
            };
            let max = p.max_reads;
            hs.push(s.spawn(move || {
                let seed = 0x1234_5678 + t as u64 * 7919;
                let read = |f: usize, off: u64, b: &mut [u8]| set[f].read_exact_at(off, b).unwrap();
                // The thread's hot scratch page (`isolated`, and `copy`).
                let mut scratch = AlignedBuf::zeroed(PAGE, VM_PAGE).unwrap();
                match spec.kind {
                    Kind::Isolated => {
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            read(f, off, &mut scratch);
                            fold(&scratch, spec.verify);
                        })
                    }
                    Kind::Packed => {
                        let b = part.unwrap();
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            read(f, off, b);
                            fold(b, spec.verify);
                        })
                    }
                    Kind::Fresh => {
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            let mut fr = new_frame();
                            read(f, off, &mut fr.0);
                            fold(&fr.0, spec.verify);
                            std::hint::black_box(&fr);
                        })
                    }
                    Kind::Uninit => {
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            let mut rb = AlignedBuf::for_read(PAGE, PAGE).unwrap();
                            let n = rb.pread(std::os::fd::AsFd::as_fd(&raw[f]), off).unwrap();
                            assert_eq!(n, PAGE, "short read");
                            let b = rb.finish(PAGE).unwrap();
                            fold(&b, spec.verify);
                            std::hint::black_box(&b);
                        })
                    }
                    Kind::Pool => {
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |rng, f, off| {
                            loop {
                                let i = (rng.next() % POOL_FRAMES as u64) as usize;
                                if let Ok(mut fr) = pool[i].try_lock() {
                                    touch(&mut fr.0, spec.touch);
                                    read(f, off, &mut fr.0);
                                    fold(&fr.0, spec.verify);
                                    break;
                                }
                            }
                        })
                    }
                    Kind::Ring => {
                        let per = (spec.frames / threads).max(1);
                        let mut region = AlignedBuf::zeroed(per * spec.stride, VM_PAGE).unwrap();
                        // Resident before the cell (`zeroed` may map
                        // untouched zero pages).
                        region.fill(0xA5);
                        let wired = spec.mlock.then(|| Wired::new(&region));
                        let mut i = 0;
                        barrier.wait();
                        let lat = read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            let at = i * spec.stride;
                            i = if i + 1 == per { 0 } else { i + 1 };
                            let fr = &mut region[at..at + PAGE];
                            touch(fr, spec.touch);
                            if spec.copy {
                                read(f, off, &mut scratch);
                                fr.copy_from_slice(&scratch);
                            } else {
                                read(f, off, fr);
                            }
                            fold(fr, spec.verify);
                            std::hint::black_box(&*fr);
                        });
                        drop(wired);
                        lat
                    }
                    Kind::Fifo => {
                        barrier.wait();
                        read_loop(files, pages_per_file, seed, max, stop, |_, f, off| {
                            let mut fr = fifo.lock().unwrap().pop_front().unwrap();
                            touch(&mut fr.0, spec.touch);
                            if spec.copy {
                                read(f, off, &mut scratch);
                                fr.0.copy_from_slice(&scratch);
                            } else {
                                read(f, off, &mut fr.0);
                            }
                            fold(&fr.0, spec.verify);
                            fifo.lock().unwrap().push_back(fr);
                        })
                    }
                }
            }));
        }
        barrier.wait();
        // `proc_pid_rusage` over the timed window only: the frames are
        // allocated and filled before the barrier.
        let me = std::process::id();
        let r0 = (p.helper.and_then(rusage_of), rusage_of(me));
        let (t0, c0) = (Instant::now(), cpu_time_ns());
        if p.max_reads.is_none() {
            // The workers run until the deadline; this thread only waits
            // for it (a timed bench, not a test of ordering).
            std::thread::sleep(Duration::from_secs_f64(p.secs));
            stop.store(true, Ordering::Relaxed);
        }
        let lats: Vec<Lat> = hs.into_iter().map(|h| h.join().unwrap()).collect();
        let r1 = (p.helper.and_then(rusage_of), rusage_of(me));
        (lats, t0.elapsed().as_secs_f64(), cpu_time_ns() - c0, r0, r1)
    });
    let all: Vec<u32> = lats.into_iter().flat_map(|l| l.lat).collect();
    let mut c = summarize(all, wall_s, cpu_ns);
    c.helper_ru = r0.0.zip(r1.0).map(|(b, a)| a.since(b));
    c.self_ru = r0.1.zip(r1.1).map(|(b, a)| a.since(b));
    c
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
    let mut b = AlignedBuf::zeroed(PAGE, VM_PAGE).unwrap();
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
                files,
                pages_per_file,
                seed,
                (max > 0).then_some(max),
                &stop,
                |_, fi, off| set[fi].read_exact_at(off, &mut b).unwrap(),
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

/// Runs `f`, recording the RAM disk helper's CPU by `ps` over it, and by
/// `proc_pid_rusage` unless `f` recorded it over its timed window
/// (`run_threads` does; `run_procs` does not).
fn with_helper(helper: Option<u32>, f: impl FnOnce() -> Cell) -> Cell {
    let before = helper.and_then(proc_cpu_s);
    let h0 = helper.and_then(rusage_of);
    let mut c = f();
    let h1 = helper.and_then(rusage_of);
    if let (Some(b), Some(a)) = (before, helper.and_then(proc_cpu_s)) {
        c.helper_cpu_s = a - b;
    }
    if c.helper_ru.is_none() {
        c.helper_ru = h0.zip(h1).map(|(b, a)| a.since(b));
    }
    c
}

fn print_header() {
    println!(
        "group,pass,io,files,threads,procs,fd,buf,reads,wall_s,reads_per_s,p50_ns,p99_ns,mean_ns,cpu_cores,helper_cores,load1,\
         helper_ru_cores,helper_user_ns_rd,helper_sys_ns_rd,helper_instr_rd,helper_cyc_rd,proc_cpu_ns_rd,proc_instr_rd,proc_cyc_rd"
    );
}

/// `x` to one decimal, or empty for "not measured".
fn opt(x: Option<f64>) -> String {
    x.filter(|v| v.is_finite())
        .map_or(String::new(), |v| format!("{v:.1}"))
}

#[allow(clippy::too_many_arguments)]
fn print_cell(
    group: &str,
    pass: usize,
    io: IoMode,
    files: usize,
    threads: usize,
    procs: usize,
    fd: &str,
    buf: &str,
    c: &Cell,
) {
    let load1 = load_average().map_or(f64::NAN, |l| l[0]);
    let rd = c.reads.max(1) as f64;
    let h = c.helper_ru;
    // A cell whose own CPU is counted in its children has none here.
    let s = c.self_ru.filter(|_| procs == 1);
    println!(
        "{group},{pass},{io:?},{files},{threads},{procs},{fd},{buf},{},{:.3},{:.0},{},{},{:.0},{:.2},{:.2},{load1:.2},{},{},{},{},{},{},{},{}",
        c.reads,
        c.wall_s,
        c.reads as f64 / c.wall_s,
        c.p50,
        c.p99,
        c.mean,
        c.cpu_ns as f64 / 1e9 / c.wall_s,
        c.helper_cpu_s / c.wall_s,
        h.map_or(String::new(), |h| format!(
            "{:.2}",
            (h.user_ns + h.sys_ns) / 1e9 / c.wall_s
        )),
        opt(h.map(|h| h.user_ns / rd)),
        opt(h.map(|h| h.sys_ns / rd)),
        opt(h.map(|h| h.instr as f64 / rd)),
        opt(h.map(|h| h.cycles as f64 / rd)),
        opt(s.map(|s| (s.user_ns + s.sys_ns) / rd)),
        opt(s.map(|s| s.instr as f64 / rd)),
        opt(s.map(|s| s.cycles as f64 / rd)),
    );
}

/// The `frame` group (see the module notes).
fn frame_group(p: &Params, fs: &Arc<dyn Fs>, files: usize, threads: &[usize], helper: Option<u32>) {
    let verify = env_list("GLUON_RAWREAD_VERIFY", &[1]).first() != Some(&0);
    let modes: Vec<BufSpec> = env_names("GLUON_RAWREAD_BUFS", FRAME_MODES)
        .iter()
        .map(|n| BufSpec {
            verify,
            ..BufSpec::parse(n)
        })
        .collect();
    let passes = env_list("GLUON_RAWREAD_PASSES", &[3])
        .first()
        .copied()
        .unwrap_or(3);
    for pass in 0..passes {
        for &t in threads {
            for k in 0..modes.len() {
                let m = &modes[(k + pass) % modes.len()];
                let c = with_helper(helper, || run_threads(p, fs, files, t, FdMode::Shared, m));
                print_cell(
                    if verify { "frame" } else { "frame_noverify" },
                    pass,
                    IoMode::Uncached,
                    files,
                    t,
                    1,
                    "shared",
                    &m.name,
                    &c,
                );
            }
        }
    }
    let Ok(dir) = std::env::var("GLUON_RAWREAD_SAMPLE_DIR") else {
        return;
    };
    let Some(pid) = helper else {
        println!("raw_read_matrix: no RAM disk helper to sample");
        return;
    };
    std::fs::create_dir_all(&dir).unwrap();
    let st = env_list("GLUON_RAWREAD_SAMPLE_THREADS", &[8]);
    for name in env_names(
        "GLUON_RAWREAD_SAMPLE_MODES",
        &["pool", "fresh", "ring8", "ring2048"],
    ) {
        let m = BufSpec {
            verify,
            ..BufSpec::parse(&name)
        };
        for &t in &st {
            let out = Path::new(&dir).join(format!("sample-t{t}-{name}.txt"));
            // `sample <pid> <seconds> <interval ms> -file <out>`.
            let secs = (p.secs.floor() as u64).max(1);
            let mut sampler: Child = Command::new("/usr/bin/sample")
                .arg(pid.to_string())
                .arg(secs.to_string())
                .arg("1")
                .arg("-mayDie")
                .arg("-file")
                .arg(&out)
                .stdout(Stdio::null())
                .stderr(Stdio::inherit())
                .spawn()
                .unwrap();
            let c = with_helper(helper, || run_threads(p, fs, files, t, FdMode::Shared, &m));
            let st = sampler.wait().unwrap();
            print_cell(
                "sampled",
                0,
                IoMode::Uncached,
                files,
                t,
                1,
                "shared",
                &m.name,
                &c,
            );
            println!(
                "raw_read_matrix: sample {} -> {} ({st})",
                m.name,
                out.display()
            );
        }
    }
}

fn matrix(p: &Params, file_counts: &[usize], thread_counts: &[usize], groups: &[String]) {
    let unc = StdFs::uncached();
    make_sets(&unc, &p.dir, p.total_mib, file_counts);
    let want = |g: &str| groups.iter().any(|x| x == g);
    let helper = p.helper;
    println!("raw_read_matrix: RAM disk helper pid {helper:?}");
    print_header();
    let isolated = BufSpec::parse("isolated");
    if want("fd") {
        for &files in file_counts {
            for &t in thread_counts {
                for (fd, name) in [
                    (FdMode::Shared, "shared"),
                    (FdMode::PerThread, "per_thread"),
                ] {
                    let c = with_helper(helper, || run_threads(p, &unc, files, t, fd, &isolated));
                    print_cell("fd", 0, IoMode::Uncached, files, t, 1, name, "isolated", &c);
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
            for name in ["packed", "pool", "fresh"] {
                let b = BufSpec::parse(name);
                let c = with_helper(helper, || run_threads(p, &unc, two, t, FdMode::Shared, &b));
                print_cell("buf", 0, IoMode::Uncached, two, t, 1, "shared", name, &c);
            }
        }
    }
    if want("frame") {
        frame_group(p, &unc, two, thread_counts, helper);
    }
    if want("proc") {
        for &files in file_counts {
            for &n in thread_counts.iter().filter(|&&n| n > 1) {
                let c = with_helper(helper, || run_procs(p, files, n));
                print_cell(
                    "proc",
                    0,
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
        let mut b = AlignedBuf::zeroed(PAGE, VM_PAGE).unwrap();
        for f in open_set(&cached, &p.dir, two) {
            for pg in 0..pages_per_file {
                f.read_exact_at(pg * PAGE as u64, &mut b).unwrap();
            }
        }
        for &t in thread_counts {
            let c = with_helper(helper, || {
                run_threads(p, &cached, two, t, FdMode::Shared, &isolated)
            });
            print_cell(
                "cached",
                0,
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
        helper: ram_helper(&dir),
    };
    let groups: Vec<String> = env_names("GLUON_RAWREAD_GROUPS", &["fd", "buf", "proc", "cached"]);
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

/// Every group and every `frame` mode once, on 2 MiB split in 1 and 2
/// files, 50 reads per thread: the matrix's machinery works (Small; not a
/// measurement).
#[test]
fn raw_read_smoke() {
    let dir = std::env::temp_dir().join(format!("gluon-rawread-smoke-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let p = Params {
        dir: dir.clone(),
        total_mib: 2,
        secs: 0.0,
        max_reads: Some(50),
        helper: ram_helper(&dir),
    };
    let groups: Vec<String> = ["fd", "buf", "frame", "proc", "cached"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    matrix(&p, &[1, 2], &[1, 2], &groups);
    let _ = std::fs::remove_dir_all(&dir);
}

/// Buffer mode names parse to what the module notes say.
#[test]
fn buf_modes_parse() {
    for n in FRAME_MODES {
        assert_eq!(BufSpec::parse(n).name, *n);
    }
    let s = BufSpec::parse("ring2048s16touch1mlockcopy");
    assert_eq!(
        (s.kind, s.frames, s.stride, s.touch, s.mlock, s.copy),
        (Kind::Ring, 2048, VM_PAGE, Touch::Byte, true, true)
    );
    let s = BufSpec::parse("fifo64touch");
    assert_eq!((s.kind, s.frames, s.touch), (Kind::Fifo, 64, Touch::Full));
    assert_eq!(BufSpec::parse("pool").kind, Kind::Pool);
}
