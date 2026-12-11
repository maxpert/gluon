//! Spike P2 benchmark: the active buffer, seal and flush against M0
//! `Db::write` plus flush (`the design notes`,
//! "Measure"; results in `the design notes`).
//!
//! ```text
//! p2 one --system S --workload W --batch B --dir DIR [--ops N] [--budget BYTES]
//!        [--buffer BYTES] [--rep R]          one run, one JSON line on stdout
//! p2 sortbench [--ms 300]                    seal and column-sort comparison
//! p2 membw                                   memcpy bandwidth (the ceiling)
//! p2 summarize FILE...                       medians and ratios to M0
//! ```
//!
//! Run each `one` in its own process: peak RSS is per process.
//!
//! # Systems
//!
//! - `new-simd`: `Ingest` with `SealSort::Simd(best level)`.
//! - `new-simd-scalar`: `SealSort::Simd(Scalar)`: the same prefix sort with
//!   the scalar kernels.
//! - `new-fullsort`: `SealSort::Scalar`, a comparison sort on full keys.
//! - `*-onefile` variants of the three: a flush writes all its frozen runs
//!   into one file (`flush_many`: pages back to back plus a run directory),
//!   with one file sync and one `sync_dir`, as M0 writes one table per
//!   flush. Without the suffix, each run gets its own file and sync.
//! - `m0`: M0 `Db` on `StdFs`, with its WAL omitted: WAL segments are
//!   null files (appends counted, nothing written) and WAL-directory syncs
//!   do nothing. M0 still encodes each WAL record (header, XXH3 checksum,
//!   copy into its buffer); only the I/O is gone. M0 cannot switch its WAL
//!   off without an engine change.
//! - `m0-wal`: M0 with its real WAL (buffered appends, no per-write sync).
//!
//! # Equal treatment
//!
//! - Same op stream (generated outside the timed sections).
//! - **Same flush points.** Both sides flush when M0's own memtable
//!   accounting (key + value + 64 bytes per write, `memtable.rs`
//!   `ENTRY_OVERHEAD`) since the last flush reaches `--budget` (default
//!   64 MiB, M0's default `memtable_bytes`). M0 runs with
//!   `memtable_bytes` = 1 GiB so it never flushes on its own, and the
//!   driver calls `Db::flush` at those points; compaction is disabled
//!   (`l0_compaction_trigger` = 1,000,000), since P2 leaves it out.
//! - The new path seals its active buffer (`--buffer`, default 1 MiB,
//!   design 03's buffer cap) whenever it is full, inside `put`; a flush
//!   seals the partial buffer and writes every frozen run, oldest first,
//!   each to its own file with one append and one sync.
//! - Timed: each write call (`put`, or one `WriteBatch` of `--batch` ops
//!   for M0, `--batch` puts for the new path), and each flush. Seal time
//!   is the latency of the write calls during which a seal happened, plus
//!   the seals at flush.

use std::collections::{BTreeMap, HashSet};
use std::hint::black_box;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use gluon_bench::{CountingFs, LatencyHistogram, process};
use gluon_lab::ingest::{
    ActiveBuffer, Ingest, IngestError, SealSort, flush, flush_many, radix_sort_u64,
};
use gluon_simd::SimdLevel;
use gluon_storage::fs::{Fs, ReadableFile, StdFs, WritableFile};
use gluon_storage::{Db, Options, WriteBatch};

/// M0's per-entry estimate (`memtable.rs`, `ENTRY_OVERHEAD`).
const M0_ENTRY_OVERHEAD: usize = 64;
const KEY_SIZE: usize = 16;
const VALUE_SIZE: usize = 100;
const POOL: usize = 1 << 20;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let r = match args.first().map(String::as_str) {
        Some("one") => one(&args[1..]),
        Some("sortbench") => sortbench(&args[1..]),
        Some("membw") => {
            membw();
            Ok(())
        }
        Some("summarize") => summarize(&args[1..]),
        _ => Err("usage: p2 one|sortbench|membw|summarize ...".to_string()),
    };
    if let Err(e) = r {
        eprintln!("p2: {e}");
        std::process::exit(2);
    }
}

fn opt(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn opt_num(args: &[String], name: &str, default: u64) -> Result<u64, String> {
    match opt(args, name) {
        None => Ok(default),
        Some(v) => v
            .parse()
            .map_err(|_| format!("{name} {v:?} is not a number")),
    }
}

// ---------------------------------------------------------------------------
// Workloads

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Workload {
    /// 16-byte `gluon-bench` keys drawn uniformly from `key(0..ops)`.
    FillRandom,
    /// `key(0), key(1), ...`.
    FillSeq,
    /// D01 key shape 3, `tenant-tttt:entity-...:id-dddddddddd` (48 to 51
    /// bytes), 4 tenants, 3 entities, uniform ids.
    Shape3,
}

impl Workload {
    fn parse(s: &str) -> Result<Workload, String> {
        match s {
            "fillrandom" => Ok(Workload::FillRandom),
            "fillseq" => Ok(Workload::FillSeq),
            "shape3" => Ok(Workload::Shape3),
            _ => Err(format!("unknown workload {s:?}")),
        }
    }
    fn name(self) -> &'static str {
        match self {
            Workload::FillRandom => "fillrandom",
            Workload::FillSeq => "fillseq",
            Workload::Shape3 => "shape3",
        }
    }
}

const ENTITIES: [&[u8]; 3] = [
    b"entity-customer-orders",
    b"entity-customer-invoices",
    b"entity-customer-addresses",
];

/// SplitMix64, as `gluon-bench` uses.
#[derive(Debug, Clone)]
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next()) * u128::from(n)) >> 64) as u64
    }
}

fn push_digits(out: &mut Vec<u8>, mut v: u64, width: usize) {
    let start = out.len();
    out.resize(start + width, b'0');
    for i in (0..width).rev() {
        out[start + i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
}

/// The op stream: keys into a batch buffer, values as slices of a random
/// pool. Deterministic per seed.
struct Gen {
    workload: Workload,
    rng: Rng,
    key_space: u64,
    next_seq_key: u64,
    pool: Vec<u8>,
}

/// One batch: keys concatenated, with ends, and value offsets in the pool.
#[derive(Default)]
struct Batch {
    keys: Vec<u8>,
    ends: Vec<usize>,
    values: Vec<usize>,
}

impl Batch {
    fn ops(&self) -> impl Iterator<Item = (&[u8], usize)> {
        let mut start = 0;
        self.ends.iter().zip(&self.values).map(move |(&e, &v)| {
            let k = &self.keys[start..e];
            start = e;
            (k, v)
        })
    }
}

impl Gen {
    fn new(workload: Workload, key_space: u64, seed: u64) -> Gen {
        let mut rng = Rng(seed);
        let pool = (0..POOL / 8)
            .flat_map(|_| rng.next().to_le_bytes())
            .collect();
        Gen {
            workload,
            rng,
            key_space,
            next_seq_key: 0,
            pool,
        }
    }

    fn fill(&mut self, b: &mut Batch, n: usize) {
        b.keys.clear();
        b.ends.clear();
        b.values.clear();
        for _ in 0..n {
            match self.workload {
                Workload::FillRandom | Workload::FillSeq => {
                    let i = if self.workload == Workload::FillSeq {
                        self.next_seq_key += 1;
                        self.next_seq_key - 1
                    } else {
                        self.rng.below(self.key_space)
                    };
                    // gluon_bench::workload::key(i, 16).
                    b.keys.extend_from_slice(&(2 * i).to_be_bytes());
                    b.keys.extend_from_slice(&[0u8; KEY_SIZE - 8]);
                }
                Workload::Shape3 => {
                    let t = self.rng.below(4);
                    let e = ENTITIES[self.rng.below(3) as usize];
                    let id = self.rng.below(10_000_000_000);
                    b.keys.extend_from_slice(b"tenant-");
                    push_digits(&mut b.keys, t, 4);
                    b.keys.push(b':');
                    b.keys.extend_from_slice(e);
                    b.keys.extend_from_slice(b":id-");
                    push_digits(&mut b.keys, id, 10);
                }
            }
            b.ends.push(b.keys.len());
            b.values
                .push(self.rng.below((POOL - VALUE_SIZE) as u64) as usize);
        }
    }

    fn value(&self, off: usize) -> &[u8] {
        &self.pool[off..off + VALUE_SIZE]
    }
}

// ---------------------------------------------------------------------------
// M0 with its WAL omitted

/// `Fs` that turns every file under `<db>/wal/` into a null file and makes
/// syncs of that directory free. Everything else goes to `inner`.
#[derive(Debug)]
struct NullWalFs {
    inner: Arc<dyn Fs>,
    wal_dir: PathBuf,
    files: Mutex<HashSet<PathBuf>>,
}

#[derive(Debug)]
struct NullFile {
    len: u64,
}

impl WritableFile for NullFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.len += data.len() as u64;
        Ok(())
    }
    /// A no-op: `append` already reaches this file's "OS" (there is no
    /// user-space buffer to hand over).
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        Ok(())
    }
    fn len(&self) -> u64 {
        self.len
    }
}

impl NullWalFs {
    fn is_wal(&self, p: &Path) -> bool {
        p.parent() == Some(self.wal_dir.as_path())
    }
    fn files(&self) -> std::sync::MutexGuard<'_, HashSet<PathBuf>> {
        self.files.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl Fs for NullWalFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        if self.is_wal(path) {
            if !self.files().insert(path.to_path_buf()) {
                return Err(io::Error::from(io::ErrorKind::AlreadyExists));
            }
            return Ok(Box::new(NullFile { len: 0 }));
        }
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        if self.is_wal(path) {
            return Err(io::Error::other("null WAL files cannot be read"));
        }
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        if self.is_wal(from) {
            let mut f = self.files();
            f.remove(from);
            f.insert(to.to_path_buf());
            return Ok(());
        }
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        if self.is_wal(path) {
            self.files().remove(path);
            return Ok(());
        }
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        if dir == self.wal_dir {
            return Ok(());
        }
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        if self.is_wal(path) {
            return self.files().contains(path);
        }
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        if self.is_wal(path) {
            return Ok(());
        }
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// One run

#[derive(Debug, Default)]
struct Stats {
    write_ns: u64,
    flush_wall_ns: u64,
    flush_cpu_ns: u64,
    flushes: u64,
    flush_file_bytes: u64,
    flush_files: u64,
    seal_ns: u64,
    seals: u64,
    user_bytes: u64,
    hist: LatencyHistogram,
}

impl Stats {
    fn flush_timed(&mut self, fs: &CountingFs, f: impl FnOnce()) {
        let before = fs.counts().write_bytes;
        let (t, c) = (Instant::now(), process::cpu_time_ns());
        f();
        self.flush_cpu_ns += process::cpu_time_ns().saturating_sub(c);
        self.flush_wall_ns += t.elapsed().as_nanos() as u64;
        self.flushes += 1;
        self.flush_file_bytes += fs.counts().write_bytes - before;
    }
}

#[derive(Debug, Clone, Copy)]
enum System {
    /// The sort, and whether a flush writes all its runs into one file.
    New(SealSort, bool),
    M0 {
        wal: bool,
    },
}

fn system(name: &str) -> Result<System, String> {
    Ok(match name {
        "new-simd" => System::New(SealSort::Simd(SimdLevel::detect()), false),
        "new-simd-scalar" => System::New(SealSort::Simd(SimdLevel::Scalar), false),
        "new-fullsort" => System::New(SealSort::Scalar, false),
        "new-simd-onefile" => System::New(SealSort::Simd(SimdLevel::detect()), true),
        "new-simd-scalar-onefile" => System::New(SealSort::Simd(SimdLevel::Scalar), true),
        "new-fullsort-onefile" => System::New(SealSort::Scalar, true),
        "m0" => System::M0 { wal: false },
        "m0-wal" => System::M0 { wal: true },
        _ => return Err(format!("unknown system {name:?}")),
    })
}

struct RunSpec {
    workload: Workload,
    batch: usize,
    ops: u64,
    budget: usize,
    buffer: usize,
    dir: PathBuf,
}

fn one(args: &[String]) -> Result<(), String> {
    let sys_name = opt(args, "--system").ok_or("--system is required")?;
    let sys = system(&sys_name)?;
    let spec = RunSpec {
        workload: Workload::parse(&opt(args, "--workload").ok_or("--workload is required")?)?,
        batch: opt_num(args, "--batch", 1)? as usize,
        ops: opt_num(args, "--ops", 10_000_000)?,
        budget: opt_num(args, "--budget", 64 << 20)? as usize,
        buffer: opt_num(args, "--buffer", 1 << 20)? as usize,
        dir: PathBuf::from(opt(args, "--dir").ok_or("--dir is required")?),
    };
    let rep = opt_num(args, "--rep", 0)?;
    if spec.batch == 0 || !spec.ops.is_multiple_of(spec.batch as u64) {
        return Err("--ops must be a positive multiple of --batch".into());
    }
    if spec.dir.exists() {
        return Err(format!(
            "{} exists; give a fresh directory",
            spec.dir.display()
        ));
    }
    let cpu0 = process::cpu_time_ns();
    let t0 = Instant::now();
    let st = match sys {
        System::New(sort, onefile) => run_new(&spec, sort, onefile),
        System::M0 { wal } => run_m0(&spec, wal),
    }
    .map_err(|e| format!("{sys_name}: {e}"))?;
    let wall_ns = t0.elapsed().as_nanos() as u64;
    let cpu_ns = process::cpu_time_ns() - cpu0;
    let lat = st.hist.summary();
    println!(
        concat!(
            "{{\"system\":\"{}\",\"workload\":\"{}\",\"batch\":{},\"ops\":{},",
            "\"budget\":{},\"buffer\":{},\"rep\":{},\"simd\":\"{}\",",
            "\"wall_ns\":{},\"cpu_ns\":{},\"write_ns\":{},\"flush_wall_ns\":{},",
            "\"flush_cpu_ns\":{},\"flushes\":{},\"flush_file_bytes\":{},\"flush_files\":{},",
            "\"seal_ns\":{},\"seals\":{},\"user_bytes\":{},",
            "\"p50_ns\":{},\"p99_ns\":{},\"p999_ns\":{},\"p9999_ns\":{},\"max_ns\":{},",
            "\"peak_rss\":{},\"peak_footprint\":{}}}"
        ),
        sys_name,
        spec.workload.name(),
        spec.batch,
        spec.ops,
        spec.budget,
        spec.buffer,
        rep,
        SimdLevel::detect(),
        wall_ns,
        cpu_ns,
        st.write_ns,
        st.flush_wall_ns,
        st.flush_cpu_ns,
        st.flushes,
        st.flush_file_bytes,
        st.flush_files,
        st.seal_ns,
        st.seals,
        st.user_bytes,
        lat.p50_ns,
        lat.p99_ns,
        lat.p999_ns,
        st.hist.value_at_quantile(0.9999),
        st.hist.value_at_quantile(1.0),
        process::peak_rss_bytes(),
        process::peak_phys_footprint_bytes().unwrap_or(0),
    );
    Ok(())
}

fn run_new(spec: &RunSpec, sort: SealSort, onefile: bool) -> Result<Stats, String> {
    let fs = CountingFs::new(Arc::new(StdFs));
    fs.create_dir_all(&spec.dir).map_err(|e| e.to_string())?;
    let mut gen_ = Gen::new(spec.workload, spec.ops, 1);
    let mut ing = Ingest::new(spec.buffer, sort);
    let mut st = Stats::default();
    let mut batch = Batch::default();
    let mut acc = 0usize;
    let mut err: Option<String> = None;

    let mut flush_all = |ing: &mut Ingest, st: &mut Stats| {
        if !ing.active().is_empty() {
            let t = Instant::now();
            ing.seal();
            st.seal_ns += t.elapsed().as_nanos() as u64;
            st.seals += 1;
        }
        let runs = ing.take_frozen();
        let mut files = 0;
        let flush_no = st.flushes;
        st.flush_timed(&fs, || {
            if onefile {
                let p = spec.dir.join(format!("{flush_no:016x}.runs"));
                if let Err(e) = flush_many(&runs, &fs, &p) {
                    err.get_or_insert(format!("flush {}: {e}", p.display()));
                }
                files += 1;
            } else {
                for run in &runs {
                    let p = spec.dir.join(format!("{:016x}.run", run.object_id()));
                    if let Err(e) = flush(run, &fs, &p) {
                        err.get_or_insert(format!("flush {}: {e}", p.display()));
                    }
                    files += 1;
                }
            }
            drop(runs);
        });
        st.flush_files += files;
    };

    for _ in 0..spec.ops / spec.batch as u64 {
        gen_.fill(&mut batch, spec.batch);
        if acc >= spec.budget {
            flush_all(&mut ing, &mut st);
            acc = 0;
        }
        let runs_before = ing.frozen().len();
        let t = Instant::now();
        for (k, v) in batch.ops() {
            if let Err(e) = ing.put(k, gen_.value(v)) {
                return Err(format!("put: {e:?}"));
            }
        }
        let dt = t.elapsed().as_nanos() as u64;
        st.write_ns += dt;
        st.hist.record(dt);
        if ing.frozen().len() > runs_before {
            st.seal_ns += dt;
            st.seals += (ing.frozen().len() - runs_before) as u64;
        }
        for (k, _) in batch.ops() {
            acc += k.len() + VALUE_SIZE + M0_ENTRY_OVERHEAD;
            st.user_bytes += (k.len() + VALUE_SIZE) as u64;
        }
    }
    flush_all(&mut ing, &mut st);
    black_box(&ing);
    match err {
        Some(e) => Err(e),
        None => Ok(st),
    }
}

fn run_m0(spec: &RunSpec, wal: bool) -> Result<Stats, String> {
    let counting = CountingFs::new(Arc::new(StdFs));
    let fs: Arc<dyn Fs> = if wal {
        Arc::new(counting.clone())
    } else {
        Arc::new(NullWalFs {
            inner: Arc::new(counting.clone()),
            wal_dir: spec.dir.join("wal"),
            files: Mutex::default(),
        })
    };
    let opts = {
        let mut o = Options::default();
        o.memtable_bytes = 1 << 30;
        o.l0_compaction_trigger = 1_000_000;
        o.sync_writes = false;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    };
    let db = Db::open(fs, &spec.dir, opts).map_err(|e| format!("open: {e}"))?;
    let mut gen_ = Gen::new(spec.workload, spec.ops, 1);
    let mut st = Stats::default();
    let mut batch = Batch::default();
    let mut acc = 0usize;
    let mut flush_err: Option<String> = None;
    for _ in 0..spec.ops / spec.batch as u64 {
        gen_.fill(&mut batch, spec.batch);
        if acc >= spec.budget {
            st.flush_timed(&counting, || {
                if let Err(e) = db.flush() {
                    flush_err.get_or_insert(e.to_string());
                }
            });
            st.flush_files += 1;
            acc = 0;
        }
        let t = Instant::now();
        let r = if spec.batch == 1 {
            let (k, v) = batch.ops().next().expect("one op");
            db.put(k, gen_.value(v)).map(|_| ())
        } else {
            let mut wb = WriteBatch::new();
            for (k, v) in batch.ops() {
                wb.put(k, gen_.value(v));
            }
            db.write(&wb, false).map(|_| ())
        };
        let dt = t.elapsed().as_nanos() as u64;
        r.map_err(|e| format!("write: {e}"))?;
        st.write_ns += dt;
        st.hist.record(dt);
        for (k, _) in batch.ops() {
            acc += k.len() + VALUE_SIZE + M0_ENTRY_OVERHEAD;
            st.user_bytes += (k.len() + VALUE_SIZE) as u64;
        }
    }
    st.flush_timed(&counting, || {
        if let Err(e) = db.flush() {
            flush_err.get_or_insert(e.to_string());
        }
    });
    st.flush_files += 1;
    drop(db);
    match flush_err {
        Some(e) => Err(format!("flush: {e}")),
        None => Ok(st),
    }
}

// ---------------------------------------------------------------------------
// Ceiling

fn membw() {
    let n = 256 << 20;
    let src = vec![1u8; n];
    let mut dst = vec![0u8; n];
    dst.copy_from_slice(&src);
    let mut best = f64::MAX;
    for _ in 0..8 {
        let t = Instant::now();
        dst.copy_from_slice(black_box(&src));
        black_box(&dst);
        best = best.min(t.elapsed().as_secs_f64());
    }
    println!(
        "{{\"memcpy_bytes\":{n},\"memcpy_best_s\":{best},\"memcpy_gbps\":{}}}",
        n as f64 / best / 1e9
    );
}

// ---------------------------------------------------------------------------
// Sort comparison

/// Median of `f`'s duration over at least 5 calls and about `budget_ms`.
fn time_median(budget_ms: u64, mut f: impl FnMut()) -> f64 {
    let mut v = Vec::new();
    let start = Instant::now();
    while v.len() < 5 || (start.elapsed().as_millis() < u128::from(budget_ms) && v.len() < 1000) {
        let t = Instant::now();
        f();
        v.push(t.elapsed().as_nanos() as f64);
    }
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn sortbench(args: &[String]) -> Result<(), String> {
    let ms = opt_num(args, "--ms", 300)?;
    let best = SimdLevel::detect();
    println!(
        "| workload | buffer | records | user MiB | sort | seal ns/rec | sort-only ns/rec | seal ms/MiB |"
    );
    println!("|---|---:|---:|---:|---|---:|---:|---:|");
    let mut col_rows = Vec::new();
    for workload in [Workload::FillRandom, Workload::FillSeq, Workload::Shape3] {
        for cap in [1usize << 20, 8 << 20] {
            let mut g = Gen::new(workload, 10_000_000, 7);
            let mut buf = ActiveBuffer::with_capacity(cap);
            let mut b = Batch::default();
            let mut user = 0usize;
            let mut seq = 0u64;
            'fill: loop {
                g.fill(&mut b, 1);
                for (k, v) in b.ops() {
                    seq += 1;
                    match buf.put(seq, k, g.value(v)) {
                        Ok(()) => user += k.len() + VALUE_SIZE,
                        Err(IngestError::Full) => break 'fill,
                        Err(e) => return Err(format!("{e:?}")),
                    }
                }
            }
            let n = buf.len() as f64;
            let mib = user as f64 / f64::from(1u32 << 20);
            let sorts = [
                ("full-key comparison (Scalar)", SealSort::Scalar),
                (
                    "prefix + gluon-simd scalar",
                    SealSort::Simd(SimdLevel::Scalar),
                ),
                ("prefix + gluon-simd best", SealSort::Simd(best)),
                ("prefix + sort_unstable", SealSort::PrefixStd),
                ("prefix + LSD radix", SealSort::PrefixRadix),
            ];
            for (name, sort) in sorts {
                let seal = time_median(ms, || {
                    black_box(buf.seal(1, sort));
                });
                let order = time_median(ms, || {
                    black_box(buf.sort_order(sort));
                });
                println!(
                    "| {} | {} KiB | {} | {:.2} | {name} | {:.1} | {:.1} | {:.3} |",
                    workload.name(),
                    cap >> 10,
                    buf.len(),
                    mib,
                    seal / n,
                    order / n,
                    seal / 1e6 / mib
                );
            }
            // The column sort alone.
            let col = buf.prefix_column();
            let mut scratch = Vec::new();
            let names = [
                "sort_u64 scalar",
                "sort_u64 best",
                "sort_unstable",
                "LSD radix",
            ];
            for (which, name) in names.into_iter().enumerate() {
                let mut c = col.clone();
                let t = time_median(ms, || {
                    c.copy_from_slice(&col);
                    match which {
                        0 => gluon_simd::sort::sort_u64(SimdLevel::Scalar, &mut c, &mut scratch)
                            .expect("scalar is available"),
                        1 => gluon_simd::sort::sort_u64(best, &mut c, &mut scratch)
                            .expect("best is available"),
                        2 => c.sort_unstable(),
                        _ => radix_sort_u64(&mut c),
                    }
                    black_box(&c);
                });
                // Subtract the copy.
                let copy = time_median(ms / 4, || {
                    c.copy_from_slice(&col);
                    black_box(&c);
                });
                col_rows.push(format!(
                    "| {} | {} KiB | {} | {name} | {:.2} |",
                    workload.name(),
                    cap >> 10,
                    col.len(),
                    (t - copy) / n
                ));
            }
        }
    }
    println!();
    println!("| workload | buffer | values | column sort | ns/value |");
    println!("|---|---:|---:|---|---:|");
    for r in col_rows {
        println!("{r}");
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Summary

type Row = BTreeMap<String, String>;

fn parse_line(line: &str) -> Option<Row> {
    let body = line.trim().strip_prefix('{')?.strip_suffix('}')?;
    let mut row = Row::new();
    for field in body.split(',') {
        let (k, v) = field.split_once(':')?;
        row.insert(
            k.trim_matches('"').to_string(),
            v.trim_matches('"').to_string(),
        );
    }
    Some(row)
}

fn num(r: &Row, k: &str) -> f64 {
    r.get(k).and_then(|v| v.parse().ok()).unwrap_or(f64::NAN)
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() {
        f64::NAN
    } else {
        v[v.len() / 2]
    }
}

/// Derived metrics of one run.
fn metrics(r: &Row) -> [f64; 9] {
    let ops = num(r, "ops");
    let user = num(r, "user_bytes");
    let write = num(r, "write_ns");
    let flush_wall = num(r, "flush_wall_ns");
    let mib = user / f64::from(1u32 << 20);
    [
        ops / ((write + flush_wall) / 1e9), // ingest ops/s
        ops / (write / 1e9),                // write ops/s
        num(r, "seal_ns") / 1e6 / mib,      // seal ms per MiB
        num(r, "flush_cpu_ns") / user,      // flush CPU ns per user byte
        (num(r, "flush_cpu_ns") + num(r, "seal_ns")) / user, // seal + flush CPU ns per user byte
        num(r, "flush_file_bytes") / (flush_wall / 1e9) / 1e6, // flush MB/s
        num(r, "peak_rss") / f64::from(1u32 << 20), // peak RSS MiB
        num(r, "p99_ns"),                   // p99 write ns
        num(r, "flush_file_bytes") / user,  // file bytes per user byte
    ]
}

const METRICS: [&str; 9] = [
    "ingest ops/s (write + flush)",
    "write ops/s",
    "seal ms/MiB",
    "flush CPU ns/B",
    "seal+flush CPU ns/B",
    "flush MB/s",
    "peak RSS MiB",
    "p99 write ns",
    "file B / user B",
];

fn summarize(files: &[String]) -> Result<(), String> {
    let mut groups: BTreeMap<(String, String, String), Vec<[f64; 9]>> = BTreeMap::new();
    for f in files {
        let text = std::fs::read_to_string(f).map_err(|e| format!("{f}: {e}"))?;
        for line in text.lines().filter(|l| l.starts_with('{')) {
            let r = parse_line(line).ok_or_else(|| format!("{f}: bad line {line}"))?;
            let key = (
                r.get("workload").cloned().unwrap_or_default(),
                format!("{:>3}", r.get("batch").cloned().unwrap_or_default()),
                r.get("system").cloned().unwrap_or_default(),
            );
            groups.entry(key).or_default().push(metrics(&r));
        }
    }
    let med = |runs: &Vec<[f64; 9]>| -> [f64; 9] {
        core::array::from_fn(|i| median(runs.iter().map(|m| m[i]).collect()))
    };
    println!(
        "| workload | batch | system | reps | {} |",
        METRICS.join(" | ")
    );
    println!("|---|---:|---|---:|{}", "---:|".repeat(METRICS.len()));
    for ((w, b, s), runs) in &groups {
        let m = med(runs);
        let base = groups
            .get(&(w.clone(), b.clone(), "m0".to_string()))
            .map(&med);
        let cells: Vec<String> = m
            .iter()
            .enumerate()
            .map(|(i, v)| match base {
                Some(bm) if s != "m0" => format!("{} ({:.2}x)", fmt(*v), v / bm[i]),
                _ => fmt(*v),
            })
            .collect();
        println!(
            "| {w} | {} | {s} | {} | {} |",
            b.trim(),
            runs.len(),
            cells.join(" | ")
        );
    }
    Ok(())
}

fn fmt(v: f64) -> String {
    if v.is_nan() {
        "-".into()
    } else if v >= 1e5 {
        format!("{:.3e}", v)
    } else if v >= 100.0 {
        format!("{v:.0}")
    } else {
        format!("{v:.3}")
    }
}
