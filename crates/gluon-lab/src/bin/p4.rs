//! Spike P4 measurement: key-only pages (`C` = 0, every value in the
//! group's run) against inline pages, with SIMD and at scalar, timed and
//! profiled.
//!
//! ```text
//! p4 run --keys N --value V --dir DIR [--cells ABCD] [--gb1 1]
//!        [--profile-secs S] [--gets G]
//! ```
//!
//! One process is one value size at one key count. It loads each data set
//! once: per layout a `GB2` table in memory (cells A, C and D cached), then
//! the same table written to `DIR` (a RAM disk) and read back with `pread`
//! through a 5% page cache (cells B, C and D from the file); then the
//! engine's `GB1` table, built from the same entries, for cell A's
//! reference.
//!
//! Data: `gluon-bench` keys (16 bytes: big-endian `2i`, then 8 zero bytes),
//! one version per key at `seq = i + 1`, values of exactly `V` pseudo-random
//! bytes. Gets are uniform random hits at the latest snapshot.
//!
//! **P4b**: cached cells read through
//! `ViewSrc` (headers decoded once, value prefetch), scans lend their
//! values (`scan_lent`) and the op reads each returned value's length,
//! first and last byte, and file scans apply the whole-run rule. Flags pick
//! P4b's subset: `--scan-ns 10,1000`, `--bcd-levels simd`, `--gaps 1,4`.
//! `p4 calib --dir DIR` times `pread` of 1 to 64 pages on `DIR` and prints
//! the device's `g` (design 03 §4.5: pages moved in the time of one read).
//!
//! Every cell gets one timed run and one profiled run. The timed run is a
//! warm-up pass (file cells only: the cache starts cold), a pass with no
//! per-op timer (its elapsed time over its ops is the mean), and a pass
//! that times each op (its p50 and p99; on this machine `Instant` ticks at
//! 41.7 ns). The profiled run loops the same op under `/usr/bin/sample`
//! (1 ms) on this process for `S` seconds; its top frames and a breakdown
//! by stage are printed.
//!
//! Before each timed run `p4` waits until no other benchmark binary runs
//! and no other build or benchmark slot (`gluon-heavy` in the temp
//! directory) is held, and records the load average.
//! Every cell prints a `raw {json}` line.

use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::hint::black_box;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use gluon_bench::LatencyHistogram;
use gluon_bench::profile::{demangle, fold_sample_output, parse_folded, top_self_frames};
use gluon_lab::groups::fast::{
    FastIndex, Fetch, MemSrc, ScanOut, ScanSpec, ScanStats, Scratch, Src, ViewSrc, get, scan,
    scan_lent,
};
use gluon_lab::groups::frames::{FileSrc, IoStats};
use gluon_lab::groups::{
    Cutoffs, GroupBuilder, GroupTable, Kind, PAGE_SIZE, Reader, TieMinFill, ValueKind,
};
use gluon_simd::{Kernels, SimdLevel};
use gluon_storage::fs::{ReadableFile, StdFs};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::testing::{
    Table, TableBuilder, TableOptions, block_payload_len, cache_usage, open_with_cache_and_kernels,
    table_path,
};

/// One scan configuration: label, entries per scan, filter, fetch mode.
type ScanConfig = (String, usize, Option<fn(&[u8]) -> bool>, Fetch);

const KEY_LEN: usize = 16;

// ───────────────────────────── data ─────────────────────────────

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        mix(self.0)
    }
    fn below(&mut self, n: u64) -> u64 {
        ((u128::from(self.next_u64()) * u128::from(n)) >> 64) as u64
    }
}

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// `gluon_bench::workload::key(i, 16)`: big-endian `2i`, 8 zero bytes.
fn key(i: u64) -> [u8; KEY_LEN] {
    let mut k = [0u8; KEY_LEN];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

/// The key index of a key from [`key`].
fn index_of(k: &[u8]) -> Option<u64> {
    let b: [u8; 8] = k.get(..8)?.try_into().ok()?;
    Some(u64::from_be_bytes(b) / 2)
}

/// Value of key `i`: `len` pseudo-random bytes.
fn value(i: u64, len: usize, out: &mut Vec<u8>) {
    out.clear();
    let mut x = mix(i ^ 0x5034_5034);
    while out.len() < len {
        x = x.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1);
        out.extend_from_slice(&x.to_le_bytes());
    }
    out.truncate(len);
}

/// Cell D's predicate: 20% of keys (index divisible by 5), decided from
/// the key alone, so the key pages decide it without the values.
fn pred(k: &[u8]) -> bool {
    index_of(k).is_some_and(|i| i.is_multiple_of(5))
}

#[inline(always)]
fn fold(seq: u64, v: &[u8]) -> u64 {
    seq ^ (v.len() as u64) << 20
        ^ u64::from(v.first().copied().unwrap_or(0)) << 8
        ^ u64::from(v.last().copied().unwrap_or(0))
}

// ───────────────────────────── environment ─────────────────────────────

fn sh(cmd: &str, args: &[&str]) -> String {
    Command::new(cmd)
        .args(args)
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_default()
}

fn load_avg() -> String {
    sh("sysctl", &["-n", "vm.loadavg"])
        .trim_matches(|c| c == '{' || c == '}' || c == ' ')
        .to_string()
}

/// This process and its ancestors (to tell our own `gluon-heavy` slot from
/// others').
fn ancestors() -> Vec<u32> {
    let mut v = vec![std::process::id()];
    let mut p = std::os::unix::process::parent_id();
    for _ in 0..8 {
        if p <= 1 {
            break;
        }
        v.push(p);
        p = sh("ps", &["-o", "ppid=", "-p", &p.to_string()])
            .parse()
            .unwrap_or(0);
    }
    v
}

/// Whether another benchmark binary runs or another heavy slot is held.
fn busy(mine: &[u32]) -> Option<String> {
    let me = std::process::id().to_string();
    let out = sh(
        "pgrep",
        &["-f", "^[^ ]*target/release/(gluon-bench|p1|p2|p3|p4)( |$)"],
    );
    let others: Vec<&str> = out
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && *l != me)
        .collect();
    if !others.is_empty() {
        return Some(format!("benchmarks {others:?}"));
    }
    let dir = std::env::temp_dir().join("gluon-heavy");
    let mut held = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&dir) {
        for e in rd.flatten() {
            let pid: u32 = std::fs::read_to_string(e.path().join("pid"))
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or(0);
            if pid == 0 || mine.contains(&pid) {
                continue;
            }
            let alive = Command::new("kill")
                .args(["-0", &pid.to_string()])
                .stderr(Stdio::null())
                .status()
                .is_ok_and(|s| s.success());
            if alive {
                held.push(pid);
            }
        }
    }
    (!held.is_empty()).then(|| format!("heavy slots held by {held:?}"))
}

/// Waits until the machine is quiet (at most `max`); returns the seconds
/// waited and whether it was quiet at the end.
fn wait_quiet(mine: &[u32], max: Duration) -> (u64, bool) {
    let t0 = Instant::now();
    let mut said = false;
    loop {
        match busy(mine) {
            None => return (t0.elapsed().as_secs(), true),
            Some(why) => {
                if t0.elapsed() >= max {
                    eprintln!("p4: not quiet after {:?} ({why}); going on", max);
                    return (t0.elapsed().as_secs(), false);
                }
                if !said {
                    eprintln!("p4: waiting: {why}");
                    said = true;
                }
                std::thread::sleep(Duration::from_secs(3));
            }
        }
    }
}

// ───────────────────────────── measuring ─────────────────────────────

/// Counters an op updates (shared with the harness through `Cell`s).
#[derive(Default)]
struct Counters {
    reads: Cell<u64>,
    bytes: Cell<u64>,
    visible: Cell<u64>,
    returned: Cell<u64>,
    key_pages: Cell<u64>,
    run_pages: Cell<u64>,
    value_bytes: Cell<u64>,
    rule_whole: Cell<u64>,
    rule_selective: Cell<u64>,
}

#[derive(Debug, Default, Clone, Copy)]
struct Snap {
    reads: u64,
    bytes: u64,
    visible: u64,
    returned: u64,
    key_pages: u64,
    run_pages: u64,
    value_bytes: u64,
    rule_whole: u64,
    rule_selective: u64,
}

impl Counters {
    fn snap(&self) -> Snap {
        Snap {
            reads: self.reads.get(),
            bytes: self.bytes.get(),
            visible: self.visible.get(),
            returned: self.returned.get(),
            key_pages: self.key_pages.get(),
            run_pages: self.run_pages.get(),
            value_bytes: self.value_bytes.get(),
            rule_whole: self.rule_whole.get(),
            rule_selective: self.rule_selective.get(),
        }
    }
    fn add_scan(&self, st: &ScanStats, value_bytes: u64) {
        self.visible.set(self.visible.get() + st.visible);
        self.returned.set(self.returned.get() + st.returned);
        self.key_pages.set(self.key_pages.get() + st.key_pages);
        self.run_pages.set(self.run_pages.get() + st.run_pages);
        self.value_bytes.set(self.value_bytes.get() + value_bytes);
    }
    fn set_io(&self, io: &IoStats) {
        self.reads.set(io.reads);
        self.bytes.set(io.bytes);
        self.rule_whole.set(io.rule_whole);
        self.rule_selective.set(io.rule_selective);
    }
}

struct Profile {
    samples: u64,
    ns_per_op: f64,
    top: Vec<(String, u64, f64)>,
    stages: Vec<(String, u64)>,
}

struct Harness {
    mine: Vec<u32>,
    profile_secs: u64,
    scratch: PathBuf,
    rows: Vec<String>,
    timer_p50: u64,
    /// Untimed passes of each cell A; its mean is their median (P4b).
    a_reps: usize,
}

/// Stage of one profile stack: the first rule whose marker a frame holds.
const STAGES: &[(&str, &[&str])] = &[
    ("verify (xxh3)", &["FileSrc::verify"]),
    (
        "read (pread + copy in)",
        &["read_needed", "read_range", "read_block"],
    ),
    ("key hash", &["key_hash"]),
    (
        "fence",
        &["FastIndex::locate", "fence::FenceIndex", "search_get"],
    ),
    ("tag probe (match16)", &["match16"]),
    ("key compare (mismatch)", &["mismatch"]),
    ("head rank (rank16)", &["rank16"]),
    (
        "header parse",
        &[
            "KeyView::parse",
            "PageHead::decode",
            "Sections::derive",
            "DataBlock::from_cached",
            "parse_layout",
        ],
    ),
    ("value locate (vend/rend)", &["KeyView::loc"]),
    (
        "page search",
        &[
            "KeyView::search",
            "lower_bound",
            "BlockReader",
            "get_hashed",
        ],
    ),
    ("visibility", &["fast::visible"]),
    ("key write (write_key)", &["write_key"]),
    (
        "lent value resolve + consumer",
        &["ScanOut::value", "consume"],
    ),
    (
        "value copy",
        &[
            "copy_inline",
            "copy_run",
            "copy_pages",
            "emit_values",
            "copy_whole_runs",
            "memmove",
            "memcpy",
        ],
    ),
    (
        "page cache",
        &[
            "FrameCache",
            "FileSrc",
            "cached_at",
            "BlockCache",
            "Table::hit",
        ],
    ),
    ("filter", &["may_contain", "FilterReader"]),
    (
        "alloc/free",
        &["malloc", "free", "alloc::", "_xzm_", "nanov2"],
    ),
    (
        "GB1 get, block fetch (inlined index, filter, cache probe)",
        &["Table::get", "Table::block_at"],
    ),
];

impl Harness {
    /// One cell: wait for quiet, warm-up pass, untimed pass (mean),
    /// timed pass (p50, p99), then the profiled run.
    #[allow(clippy::too_many_arguments)]
    fn cell(
        &mut self,
        cell: &str,
        layout: &str,
        level: &str,
        ops: usize,
        warm: usize,
        per_op_entries: f64,
        ctr: &Counters,
        op: &mut dyn FnMut(usize) -> u64,
    ) {
        let (waited, quiet) = wait_quiet(&self.mine, Duration::from_secs(600));
        let load = load_avg();
        let mut acc = 0u64;
        for i in 0..warm {
            acc = acc.wrapping_add(op(i));
        }
        let s0 = ctr.snap();
        let t0 = Instant::now();
        for i in warm..warm + ops {
            acc = acc.wrapping_add(op(i));
        }
        let el = t0.elapsed();
        let s1 = ctr.snap();
        let mut h = LatencyHistogram::new();
        for i in warm + ops..warm + 2 * ops {
            let t = Instant::now();
            acc = acc.wrapping_add(op(black_box(i)));
            h.record(t.elapsed().as_nanos() as u64);
        }
        // Cell A: more untimed passes over the same ops; the mean reported
        // is the median of the passes' means (P4b, against machine noise).
        let mut means = vec![el.as_nanos() as f64 / ops as f64];
        if cell.starts_with("A ") {
            for _ in 1..self.a_reps {
                let t0 = Instant::now();
                for i in warm..warm + ops {
                    acc = acc.wrapping_add(op(i));
                }
                means.push(t0.elapsed().as_nanos() as f64 / ops as f64);
            }
        }
        black_box(acc);
        let pass_means = means
            .iter()
            .map(|m| format!("{m:.1}"))
            .collect::<Vec<_>>()
            .join(" ");
        means.sort_by(f64::total_cmp);
        let mean = means[means.len() / 2];
        let n = ops as f64;
        let d = |a: u64, b: u64| (b - a) as f64 / n;
        let reads = d(s0.reads, s1.reads);
        let bytes = d(s0.bytes, s1.bytes);
        let visible = d(s0.visible, s1.visible);
        let returned = d(s0.returned, s1.returned);
        let kp = d(s0.key_pages, s1.key_pages);
        let rp = d(s0.run_pages, s1.run_pages);
        let vb = d(s0.value_bytes, s1.value_bytes);
        let rw = d(s0.rule_whole, s1.rule_whole);
        let rs = d(s0.rule_selective, s1.rule_selective);
        let entries = if visible > 0.0 {
            visible
        } else {
            per_op_entries
        };
        let prof = self.profile(cell, layout, level, warm + 2 * ops, op);
        let p50 = h.value_at_quantile(0.5);
        let p99 = h.value_at_quantile(0.99);
        let mut top = String::new();
        let mut stages = String::new();
        let (psamples, pns) = match &prof {
            Some(p) => {
                for (f, s, frac) in p.top.iter().take(8) {
                    let _ = write!(
                        top,
                        "{}{f} {:.1}% ({s})",
                        if top.is_empty() { "" } else { " | " },
                        100.0 * frac
                    );
                }
                let total: u64 = p.stages.iter().map(|s| s.1).sum::<u64>().max(1);
                for (name, s) in &p.stages {
                    let _ = write!(
                        stages,
                        "{}{name} {:.1}%",
                        if stages.is_empty() { "" } else { ", " },
                        100.0 * *s as f64 / total as f64
                    );
                }
                (p.samples, p.ns_per_op)
            }
            None => (0, 0.0),
        };
        println!(
            "| {cell} | {layout} | {level} | {ops} | {mean:.0} | {p50} | {p99} | {:.1} | {reads:.3} | {:.0} | {:.1} | {:.2} / {:.2} | {load} |",
            mean / entries.max(1.0),
            bytes,
            returned,
            kp,
            rp,
        );
        println!(
            "prof {cell} {layout} {level}: {psamples} samples, {pns:.0} ns/op under sample; stages: {stages}"
        );
        println!("prof {cell} {layout} {level}: top: {top}");
        let json = format!(
            "raw {{\"cell\":\"{cell}\",\"layout\":\"{layout}\",\"level\":\"{level}\",\"ops\":{ops},\"warm\":{warm},\
\"mean_ns\":{mean:.1},\"pass_means_ns\":\"{pass_means}\",\"p50_ns\":{p50},\"p99_ns\":{p99},\"timer_p50_ns\":{},\"ns_per_entry\":{:.2},\
\"entries_per_op\":{entries:.2},\"returned_per_op\":{returned:.2},\"reads_per_op\":{reads:.4},\"bytes_read_per_op\":{bytes:.1},\
\"key_pages_per_op\":{kp:.3},\"run_pages_per_op\":{rp:.3},\"value_bytes_per_op\":{vb:.1},\
\"rule_whole_per_op\":{rw:.3},\"rule_selective_per_op\":{rs:.3},\"load\":\"{load}\",\"waited_s\":{waited},\
\"quiet\":{quiet},\"profile_samples\":{psamples},\"profile_ns_per_op\":{pns:.1},\"stages\":\"{stages}\",\"top\":\"{}\"}}",
            self.timer_p50,
            mean / entries.max(1.0),
            top.replace('"', "'"),
        );
        println!("{json}");
        self.rows.push(format!(
            "| {cell} | {layout} | {level} | {mean:.0} | {p50} | {:.1} | {reads:.3} | {:.0} |",
            mean / entries.max(1.0),
            bytes
        ));
    }

    /// Loops `op` under `/usr/bin/sample` for `profile_secs`.
    fn profile(
        &self,
        cell: &str,
        layout: &str,
        level: &str,
        start: usize,
        op: &mut dyn FnMut(usize) -> u64,
    ) -> Option<Profile> {
        if self.profile_secs == 0 {
            return None;
        }
        let file = self.scratch.join(format!(
            "sample-{}-{layout}-{level}.txt",
            cell.replace(['/', ' ', '='], "_")
        ));
        let pid = std::process::id().to_string();
        let secs = self.profile_secs.to_string();
        let mut child = Command::new("/usr/bin/sample")
            .args([pid.as_str(), secs.as_str(), "1", "-mayDie", "-file"])
            .arg(&file)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .ok()?;
        // Give `sample` a moment to attach, then loop until it is done
        // sampling (it symbolicates after).
        std::thread::sleep(Duration::from_millis(150));
        let t0 = Instant::now();
        let mut acc = 0u64;
        let mut ops = 0u64;
        let until = Duration::from_millis(1000 * self.profile_secs + 300);
        while t0.elapsed() < until {
            for _ in 0..64 {
                acc = acc.wrapping_add(op(start + ops as usize));
                ops += 1;
            }
        }
        let el = t0.elapsed();
        black_box(acc);
        let _ = child.wait();
        let text = std::fs::read_to_string(&file).ok()?;
        let _ = std::fs::remove_file(&file);
        let folded = fold_sample_output(&text).ok()?;
        let stacks = parse_folded(&folded).ok()?;
        // Only this thread's stacks matter; `sample` sees one busy thread.
        let total: u64 = stacks.iter().map(|s| s.samples).sum();
        let top = top_self_frames(&folded, 12)
            .ok()?
            .into_iter()
            .map(|f| (short(&demangle(&f.frame)), f.self_samples, f.self_fraction))
            .collect();
        let mut by: BTreeMap<usize, u64> = BTreeMap::new();
        for s in &stacks {
            let frames: Vec<String> = s.frames.iter().map(|f| demangle(f)).collect();
            let stage = STAGES
                .iter()
                .position(|(_, marks)| frames.iter().any(|f| marks.iter().any(|m| f.contains(m))))
                .unwrap_or(STAGES.len());
            *by.entry(stage).or_insert(0) += s.samples;
        }
        let stages = by
            .into_iter()
            .map(|(i, s)| {
                let name = STAGES
                    .get(i)
                    .map_or("other (get body: key hash, loop)", |s| s.0);
                (name.to_string(), s)
            })
            .collect();
        Some(Profile {
            samples: total,
            ns_per_op: el.as_nanos() as f64 / ops.max(1) as f64,
            top,
            stages,
        })
    }
}

/// A frame name without its `(in image)` part and hash suffix.
fn short(f: &str) -> String {
    let f = f.split("  (in ").next().unwrap_or(f);
    let f = f.split(" (in ").next().unwrap_or(f);
    let mut s = f.trim().to_string();
    if let Some(at) = s.rfind("::h")
        && s[at + 3..].chars().all(|c| c.is_ascii_hexdigit())
    {
        s.truncate(at);
    }
    s.replace('|', "/")
}

// ───────────────────────────── args ─────────────────────────────

struct Args(BTreeMap<String, String>);

impl Args {
    fn parse(rest: &[String]) -> Args {
        let mut m = BTreeMap::new();
        let mut it = rest.iter();
        while let Some(a) = it.next() {
            let k = a.trim_start_matches("--").to_string();
            m.insert(k, it.next().cloned().unwrap_or_default());
        }
        Args(m)
    }
    fn get(&self, k: &str, d: &str) -> String {
        self.0.get(k).cloned().unwrap_or_else(|| d.to_string())
    }
    fn num(&self, k: &str, d: u64) -> u64 {
        self.0
            .get(k)
            .map(|v| v.replace('_', "").parse().expect("number"))
            .unwrap_or(d)
    }
}

// ───────────────────────────── build ─────────────────────────────

fn build_gb2(n: u64, vlen: usize, c: usize) -> GroupTable {
    let t0 = Instant::now();
    let cut = Cutoffs::new(c, 0).expect("cutoffs");
    // P3's recommended tie_min_fill (75%); sequential keys rarely meet it.
    let mut b =
        GroupBuilder::new(cut, 0x5034, 0x4E4F_4E43).with_tie_min_fill(TieMinFill::AtLeast(75));
    let logical = n as usize * (KEY_LEN + vlen);
    b.reserve_pages(logical / PAGE_SIZE + logical / (PAGE_SIZE * 8) + 64);
    let mut v = Vec::with_capacity(vlen);
    for i in 0..n {
        value(i, vlen, &mut v);
        b.add(&key(i), i + 1, Kind::Value, &v).expect("GB2 add");
    }
    let t = b.finish().expect("GB2 finish");
    eprintln!(
        "p4: GB2 C={c}: {} pages ({} key pages) in {:.1?}",
        t.pages.len(),
        t.fence.len(),
        t0.elapsed()
    );
    t
}

/// Checks the fast path against P3's `Reader::get` and the data, and scans
/// against the data, on a sample of keys. Panics on any difference.
fn verify_gb2(t: &GroupTable, idx: &FastIndex, n: u64, vlen: usize, levels: &[&'static Kernels]) {
    let t0 = Instant::now();
    let r = Reader::open(&t.pages, t.meta).expect("Reader::open");
    let mut vs = ViewSrc::new(&t.pages, idx).expect("views");
    let mut rng = Rng(0xD1FF);
    let mut out = Vec::new();
    let mut want = Vec::new();
    for j in 0..4000u64 {
        let i = rng.below(n);
        let k = key(i);
        let miss = {
            let mut m = k;
            m[7] |= 1;
            m
        };
        let probe = if j % 5 == 0 { miss } else { k };
        let oracle = r.get(&t.fence, &probe, MAX_SEQ).expect("Reader::get");
        for kl in levels {
            let mut src = MemSrc { pages: &t.pages };
            let got = get(&mut src, idx, &probe, MAX_SEQ, kl, &mut out).expect("fast get");
            let mut viewed = Vec::new();
            let got_v = get(&mut vs, idx, &probe, MAX_SEQ, kl, &mut viewed).expect("view get");
            assert_eq!((got, &out), (got_v, &viewed), "views and P4 path differ");
            match (&oracle, got) {
                (None, None) => {}
                (Some(e), Some(h)) => {
                    assert_eq!((e.seq, e.kind, &e.value), (h.seq, h.kind, &out), "get {i}");
                    value(i, vlen, &mut want);
                    assert_eq!(out, want, "value of {i}");
                    assert_eq!(h.seq, i + 1);
                }
                _ => panic!("fast get and Reader::get differ at {probe:02x?}"),
            }
        }
    }
    let mut sc = Scratch::default();
    let mut so = ScanOut::default();
    for j in 0..60u64 {
        let s = rng.below(n);
        let limit = [1usize, 10, 100, 1000][j as usize % 4];
        for fetch in [Fetch::Selective, Fetch::WholeGroup] {
            for filter in [None, Some(pred as fn(&[u8]) -> bool)] {
                for (li, kl) in levels.iter().enumerate() {
                    let spec = ScanSpec {
                        start: &key(s),
                        snapshot: MAX_SEQ,
                        limit,
                        filter,
                        fetch,
                        simd: li == 0,
                    };
                    let mut src = MemSrc { pages: &t.pages };
                    scan(&mut src, idx, &spec, kl, &mut sc, &mut so).expect("scan");
                    check_scan(&so, s, n, limit, filter, vlen);
                    scan_lent(&mut vs, idx, &spec, kl, &mut sc, &mut so).expect("lent scan");
                    check_lent(&so, &vs, s, n, limit, filter, vlen);
                }
            }
        }
    }
    eprintln!(
        "p4: verified gets and scans against the oracle in {:.1?}",
        t0.elapsed()
    );
}

fn check_scan(
    so: &ScanOut,
    s: u64,
    n: u64,
    limit: usize,
    filter: Option<fn(&[u8]) -> bool>,
    vlen: usize,
) {
    let mut want = Vec::new();
    let mut got_i = 0;
    for i in s..(s + limit as u64).min(n) {
        let k = key(i);
        if filter.is_some_and(|f| !f(&k)) {
            continue;
        }
        let (gk, gv) = so.entry(got_i).expect("scan returned too few");
        assert_eq!(gk, &k, "scan key");
        value(i, vlen, &mut want);
        assert_eq!(gv, &want[..], "scan value of {i}");
        got_i += 1;
    }
    assert_eq!(got_i, so.len(), "scan returned too many");
}

/// [`check_scan`] for a lent scan: values resolved through `src`.
fn check_lent<S: Src>(
    so: &ScanOut,
    src: &S,
    s: u64,
    n: u64,
    limit: usize,
    filter: Option<fn(&[u8]) -> bool>,
    vlen: usize,
) {
    let mut copy = ScanOut::default();
    for i in 0..so.len() {
        copy.keys.extend_from_slice(so.key(i).expect("lent key"));
        copy.kends.push(copy.keys.len() as u32);
        copy.vals
            .extend_from_slice(so.value(src, i).expect("lent value"));
        copy.vends.push(copy.vals.len() as u32);
    }
    check_scan(&copy, s, n, limit, filter, vlen);
}

/// The scan's consumer: reads every returned value's length, first and
/// last byte through its lent reference (P4 copied every value instead).
/// Returns a fold and the value bytes returned.
#[inline(never)]
fn consume<S: Src>(so: &ScanOut, src: &S) -> (u64, u64) {
    let (mut acc, mut bytes) = (so.keys.len() as u64, 0u64);
    for i in 0..so.len() {
        let v = so.value(src, i).expect("lent value");
        acc = acc.rotate_left(5) ^ fold(i as u64, v);
        bytes += v.len() as u64;
    }
    (acc, bytes)
}

fn write_table(t: &GroupTable, path: &Path) -> Arc<dyn ReadableFile> {
    let t0 = Instant::now();
    let fs = StdFs::uncached();
    let _ = std::fs::remove_file(path);
    let mut w = fs.create(path).expect("create table file");
    for p in &t.pages {
        w.append(p.bytes()).expect("write");
    }
    w.sync().expect("sync");
    drop(w);
    eprintln!(
        "p4: wrote {} MiB to {} in {:.1?}",
        (t.pages.len() * PAGE_SIZE) >> 20,
        path.display(),
        t0.elapsed()
    );
    fs.open(path).expect("open table file")
}

// ───────────────────────────── run ─────────────────────────────

fn main() {
    let argv: Vec<String> = std::env::args().collect();
    match argv.get(1).map(String::as_str) {
        Some("run") => run(&Args::parse(argv.get(2..).unwrap_or_default())),
        Some("calib") => calib(&Args::parse(argv.get(2..).unwrap_or_default())),
        _ => {
            eprintln!(
                "usage: p4 run --keys N --value V --dir DIR [--cells ABCD] [--gb1 1] [--profile-secs S]"
            );
            std::process::exit(2);
        }
    }
}

/// `p4 calib --dir DIR [--mib 512] [--reads 3000]`: the device's `g`
/// (design 03 §4.5). Times `pread` of 1 to 64 pages at random page-aligned
/// offsets of a file on `DIR` opened with `F_NOCACHE`, fits
/// `t(k) = a + b × k` by least squares over the mean times, and prints
/// `g = a / b`: the pages the device moves in the time one more read costs.
fn calib(a: &Args) {
    let dir = PathBuf::from(a.get("dir", "/tmp/p4"));
    let mib = a.num("mib", 512) as usize;
    let reads = a.num("reads", 3000) as usize;
    std::fs::create_dir_all(&dir).expect("create --dir");
    // `*.gtb`: StdFs::uncached bypasses the page cache for table files
    // only. (A first P4b calibration used another name and timed the
    // buffer cache: see P4b.md.)
    let path = dir.join("p4-calib.gtb");
    let fs = StdFs::uncached();
    let _ = std::fs::remove_file(&path);
    let pages = mib * 256;
    {
        let mut w = fs.create(&path).expect("create calib file");
        let mut chunk = vec![0u8; 1 << 20];
        let mut x = 0x5EEDu64;
        for _ in 0..mib {
            for b in chunk.as_chunks_mut::<8>().0 {
                x = mix(x);
                *b = x.to_le_bytes();
            }
            w.append(&chunk).expect("write calib file");
        }
        w.sync().expect("sync calib file");
    }
    let file = fs.open(&path).expect("open calib file");
    let mut rng = Rng(0xCA1B);
    let mut spare = None;
    let (_, quiet) = wait_quiet(&ancestors(), Duration::from_secs(600));
    println!(
        "p4 calib: {} MiB file on {}, F_NOCACHE, {reads} reads per size, quiet {quiet}, load {}",
        mib,
        dir.display(),
        load_avg()
    );
    println!("| pages per read | mean µs | p50 µs |");
    println!("|---:|---:|---:|");
    let mut pts = Vec::new();
    for k in [1usize, 2, 4, 8, 16, 32, 64] {
        // Warm-up, then the timed reads.
        let mut h = LatencyHistogram::new();
        let mut total = Duration::ZERO;
        for j in 0..reads + reads / 10 {
            let first = rng.below((pages - k) as u64);
            let t = Instant::now();
            let buf = file
                .read_block(first * PAGE_SIZE as u64, k * PAGE_SIZE, spare.take())
                .expect("calib read");
            let el = t.elapsed();
            black_box(buf.first());
            spare = Some(buf);
            if j >= reads / 10 {
                total += el;
                h.record(el.as_nanos() as u64);
            }
        }
        let mean = total.as_nanos() as f64 / reads as f64 / 1000.0;
        let p50 = h.value_at_quantile(0.5) as f64 / 1000.0;
        println!("| {k} | {mean:.2} | {p50:.2} |");
        pts.push((k as f64, mean));
    }
    let n = pts.len() as f64;
    let (sx, sy) = pts
        .iter()
        .fold((0.0, 0.0), |(sx, sy), &(x, y)| (sx + x, sy + y));
    let (mx, my) = (sx / n, sy / n);
    let sxy: f64 = pts.iter().map(|&(x, y)| (x - mx) * (y - my)).sum();
    let sxx: f64 = pts.iter().map(|&(x, _)| (x - mx) * (x - mx)).sum();
    let b = sxy / sxx;
    let a0 = my - b * mx;
    println!(
        "p4 calib: t(k) = {a0:.2} µs + {b:.3} µs × k; g = a / b = {:.1} pages",
        a0 / b
    );
    println!(
        "raw {{\"calib\":true,\"a_us\":{a0:.3},\"b_us_per_page\":{b:.4},\"g\":{:.2},\"points\":\"{}\"}}",
        a0 / b,
        pts.iter()
            .map(|(k, t)| format!("{k}:{t:.3}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    drop(file);
    let _ = std::fs::remove_file(&path);
}

fn level_name(k: &Kernels) -> &'static str {
    if k.level() == SimdLevel::Scalar {
        "scalar"
    } else {
        "simd"
    }
}

fn timer_p50() -> u64 {
    let mut h = LatencyHistogram::new();
    for _ in 0..200_000 {
        let t = Instant::now();
        h.record(black_box(t).elapsed().as_nanos() as u64);
    }
    h.value_at_quantile(0.5)
}

#[allow(clippy::too_many_lines)]
fn run(a: &Args) {
    let n = a.num("keys", 1_000_000);
    let vlen = a.num("value", 100) as usize;
    let dir = PathBuf::from(a.get("dir", "/tmp/p4"));
    let cells = a.get("cells", "ABCD");
    let gb1 = a.num("gb1", 1) != 0;
    let gets = a.num("gets", 1_000_000) as usize;
    let list = |k: &str, d: &str| -> Vec<u64> {
        a.get(k, d)
            .split(',')
            .filter(|x| !x.is_empty())
            .map(|x| x.trim().parse().expect("number list"))
            .collect()
    };
    let scan_ns: Vec<usize> = list("scan-ns", "10,100,1000")
        .into_iter()
        .map(|x| x as usize)
        .collect();
    let key_gaps: Vec<u32> = list("gaps", "1,4").into_iter().map(|x| x as u32).collect();
    let bcd_both = a.get("bcd-levels", "both") == "both";
    // Cell A's source: the decoded views (P4b), MemSrc's parse per get
    // (an ablation of the header decode alone), or both.
    let a_srcs: Vec<bool> = match a.get("a-src", "view").as_str() {
        "mem" => vec![true],
        "both" => vec![false, true],
        _ => vec![false],
    };
    std::fs::create_dir_all(&dir).expect("create --dir");
    let simd = Kernels::for_level(SimdLevel::detect()).expect("detected level");
    let scalar = Kernels::for_level(SimdLevel::Scalar).expect("scalar");
    let levels: [&'static Kernels; 2] = [simd, scalar];
    let bcd_levels: &[&'static Kernels] = if bcd_both { &levels } else { &levels[..1] };
    let mut h = Harness {
        mine: ancestors(),
        profile_secs: a.num("profile-secs", 2),
        scratch: dir.clone(),
        rows: Vec::new(),
        timer_p50: timer_p50(),
        a_reps: a.num("a-reps", 1).max(1) as usize,
    };
    println!(
        "p4: keys {n}, value {vlen} B, SIMD level {:?}, dir {}, cells {cells}, Instant p50 {} ns, load {}",
        simd.level(),
        dir.display(),
        h.timer_p50,
        load_avg()
    );
    println!(
        "| cell | layout | level | ops | mean ns/op | p50 | p99 | ns/entry | reads/op | bytes read/op | returned/op | key / run pages per op | load |"
    );
    println!("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|");

    // Uniform random hits and scan starts, the same for every layout.
    let mut rng = Rng(0x5034);
    let probes: Vec<[u8; KEY_LEN]> = (0..gets).map(|_| key(rng.below(n))).collect();
    let logical = n as usize * (KEY_LEN + vlen);
    let budget = (logical / 20).div_ceil(PAGE_SIZE);
    let tag = format!("n={}M v={vlen}", n as f64 / 1e6);

    let mut layouts: Vec<(&str, usize)> = vec![("keyonly", 0)];
    if vlen <= 1024 {
        layouts.push(("inline", 1024));
    } else if vlen <= 2048 {
        layouts.push(("inline", 2048));
    }

    // Op counts: about 1 s per pass where the op cost allows.
    let scan_count = |nn: usize, file: bool| -> usize {
        let entries: usize = match (vlen, file) {
            (0..=512, false) => 2_000_000,
            (0..=2048, false) => 800_000,
            (_, false) => 300_000,
            (0..=512, true) => 400_000,
            (0..=2048, true) => 150_000,
            (_, true) => 60_000,
        };
        (entries / nn).max(100)
    };
    let mut starts_rng = Rng(0x5CA7);
    let starts: Vec<u64> = (0..2_000_000)
        .map(|_| starts_rng.below(n.saturating_sub(1000).max(1)))
        .collect();

    for &(lname, c) in &layouts {
        let label = format!("{lname} C={c}");
        let t = build_gb2(n, vlen, c);
        let idx = FastIndex::build(&t).expect("index");
        println!(
            "p4: {label}: {} pages, {} key pages ({:.1}%), index {} KiB, budget {budget} frames (5% of {} MiB logical)",
            t.pages.len(),
            idx.key_pages(),
            100.0 * idx.key_pages() as f64 / t.pages.len() as f64,
            idx.memory_bytes() >> 10,
            logical >> 20
        );
        verify_gb2(&t, &idx, n, vlen, &levels);
        let mut views = ViewSrc::new(&t.pages, &idx).expect("views");
        println!(
            "p4: {label}: decoded views {} KiB (128 B per key page)",
            views.memory_bytes() >> 10
        );

        // ── A: cached point get ──
        if cells.contains('A') {
            for k in levels {
                for &mem in &a_srcs {
                    let ctr = Counters::default();
                    let mut out = Vec::with_capacity(vlen);
                    let mut msrc = MemSrc { pages: &t.pages };
                    let vsrc = &mut views;
                    let mut op = |i: usize| -> u64 {
                        let key = &probes[i % probes.len()];
                        let r = if mem {
                            get(&mut msrc, &idx, key, MAX_SEQ, k, &mut out)
                        } else {
                            get(vsrc, &idx, key, MAX_SEQ, k, &mut out)
                        };
                        match r {
                            Ok(Some(hit)) => fold(hit.seq, &out),
                            other => panic!("cached get: {other:?}"),
                        }
                    };
                    let ops = gets / 2;
                    let lay = if mem {
                        format!("{label} parse-per-get")
                    } else {
                        label.clone()
                    };
                    h.cell(
                        &format!("A {tag}"),
                        &lay,
                        level_name(k),
                        ops,
                        0,
                        1.0,
                        &ctr,
                        &mut op,
                    );
                }
            }
        }

        // ── C and D cached ──
        if cells.contains('C') || cells.contains('D') {
            let mut configs: Vec<ScanConfig> = Vec::new();
            if cells.contains('C') {
                for &nn in &scan_ns {
                    configs.push((format!("C N={nn}"), nn, None, Fetch::Selective));
                }
            }
            if cells.contains('D') {
                configs.push((
                    "D N=1000 20%".to_string(),
                    1000,
                    Some(pred),
                    Fetch::Selective,
                ));
                if c == 0 {
                    configs.push((
                        "D N=1000 20%".to_string(),
                        1000,
                        Some(pred),
                        Fetch::WholeGroup,
                    ));
                }
            }
            for (name, nn, filter, fetch) in &configs {
                for (li, k) in bcd_levels.iter().enumerate() {
                    let ctr = Counters::default();
                    let src = &mut views;
                    let mut sc = Scratch::default();
                    let mut so = ScanOut::default();
                    let mut op = |i: usize| -> u64 {
                        let s = starts[i % starts.len()];
                        let spec = ScanSpec {
                            start: &key(s),
                            snapshot: MAX_SEQ,
                            limit: *nn,
                            filter: *filter,
                            fetch: *fetch,
                            simd: li == 0,
                        };
                        let st = scan_lent(src, &idx, &spec, k, &mut sc, &mut so).expect("scan");
                        let (acc, vb) = consume(&so, &*src);
                        ctr.add_scan(&st, vb);
                        acc
                    };
                    let ops = scan_count(*nn, false);
                    let lay = format!("{label} {}", fetch_name(*fetch, c));
                    h.cell(
                        &format!("{name} cached {tag}"),
                        &lay,
                        level_name(k),
                        ops,
                        0,
                        *nn as f64,
                        &ctr,
                        &mut op,
                    );
                }
            }
        }

        // ── The table on the RAM disk ──
        let on_file = cells.contains('B') || cells.contains('C') || cells.contains('D');
        if !on_file {
            continue;
        }
        let path = dir.join(format!("p4-{lname}-{vlen}.gtb"));
        let file = write_table(&t, &path);
        let meta = t.meta;
        let total_pages = t.pages.len();
        {
            // Gets through the file source, checked against the data.
            let mut src = FileSrc::new(Arc::clone(&file), &meta, total_pages, budget, budget, 1);
            let mut out = Vec::new();
            let mut want = Vec::new();
            for j in 0..2000 {
                let i = mix(j) % n;
                let hit = get(&mut src, &idx, &key(i), MAX_SEQ, simd, &mut out)
                    .expect("file get")
                    .expect("file hit");
                value(i, vlen, &mut want);
                assert!(hit.seq == i + 1 && hit.kind != ValueKind::Tombstone && out == want);
            }
        }
        drop(views);
        drop(t);

        // g matters only where groups have runs.
        let gaps: Vec<u32> = if c == 0 { key_gaps.clone() } else { vec![1] };

        // ── B: cold-ish point get ──
        if cells.contains('B') {
            for &g in &gaps {
                for k in bcd_levels {
                    let ctr = Counters::default();
                    let mut src =
                        FileSrc::new(Arc::clone(&file), &meta, total_pages, budget, budget, g);
                    let mut out = Vec::with_capacity(vlen);
                    let mut op = |i: usize| -> u64 {
                        let key = &probes[i % probes.len()];
                        let r = match get(&mut src, &idx, key, MAX_SEQ, k, &mut out) {
                            Ok(Some(hit)) => fold(hit.seq, &out),
                            other => panic!("file get: {other:?}"),
                        };
                        ctr.set_io(&src.io);
                        r
                    };
                    let ops = 250_000.min(gets / 4);
                    let lay = format!(
                        "{label} g={}",
                        if c == 0 { g.to_string() } else { "any".into() }
                    );
                    h.cell(
                        &format!("B {tag} cache 5%"),
                        &lay,
                        level_name(k),
                        ops,
                        ops,
                        1.0,
                        &ctr,
                        &mut op,
                    );
                }
            }
        }

        // ── C and D from the file ──
        if cells.contains('C') || cells.contains('D') {
            let mut configs: Vec<ScanConfig> = Vec::new();
            if cells.contains('C') {
                for &nn in &scan_ns {
                    configs.push((format!("C N={nn}"), nn, None, Fetch::Selective));
                }
            }
            if cells.contains('D') {
                configs.push((
                    "D N=1000 20%".to_string(),
                    1000,
                    Some(pred),
                    Fetch::Selective,
                ));
                if c == 0 {
                    configs.push((
                        "D N=1000 20%".to_string(),
                        1000,
                        Some(pred),
                        Fetch::WholeGroup,
                    ));
                }
            }
            for (name, nn, filter, fetch) in &configs {
                for &g in &gaps {
                    for (li, k) in bcd_levels.iter().enumerate() {
                        let ctr = Counters::default();
                        let mut src =
                            FileSrc::new(Arc::clone(&file), &meta, total_pages, budget, budget, g);
                        let mut sc = Scratch::default();
                        let mut so = ScanOut::default();
                        let mut op = |i: usize| -> u64 {
                            let s = starts[i % starts.len()];
                            let spec = ScanSpec {
                                start: &key(s),
                                snapshot: MAX_SEQ,
                                limit: *nn,
                                filter: *filter,
                                fetch: *fetch,
                                simd: li == 0,
                            };
                            let st = scan_lent(&mut src, &idx, &spec, k, &mut sc, &mut so)
                                .expect("file scan");
                            let (acc, vb) = consume(&so, &src);
                            ctr.add_scan(&st, vb);
                            ctr.set_io(&src.io);
                            acc
                        };
                        let ops = scan_count(*nn, true);
                        let lay = format!(
                            "{label} {} g={}",
                            fetch_name(*fetch, c),
                            if c == 0 { g.to_string() } else { "any".into() }
                        );
                        h.cell(
                            &format!("{name} file {tag} cache 5%"),
                            &lay,
                            level_name(k),
                            ops,
                            ops / 2,
                            *nn as f64,
                            &ctr,
                            &mut op,
                        );
                    }
                }
            }
        }
        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    // ── A: the engine's GB1 cached get, same entries ──
    if gb1 && cells.contains('A') {
        let t0 = Instant::now();
        let fs = StdFs::uncached();
        let path = table_path(&dir, 1);
        let _ = std::fs::remove_file(&path);
        let opts = TableOptions {
            block_bytes: 4096,
            ..TableOptions::default()
        };
        let mut tb = TableBuilder::new(&fs, &path, 1, opts).expect("GB1 builder");
        let mut v = Vec::with_capacity(vlen);
        for i in 0..n {
            value(i, vlen, &mut v);
            tb.add(&key(i), i + 1, Kind::Value, &v).expect("GB1 add");
        }
        tb.finish().expect("GB1 finish");
        let size = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
        eprintln!(
            "p4: GB1 table of {} MiB in {:.1?}",
            size >> 20,
            t0.elapsed()
        );
        for k in levels {
            let table: Arc<Table> =
                open_with_cache_and_kernels(&fs, &path, 1, size * 2, k).expect("GB1 open");
            for b in 0..table.block_count() {
                block_payload_len(&table, b).expect("GB1 warm");
            }
            let usage = cache_usage(&table);
            let mut want = Vec::new();
            for j in 0..2000 {
                let i = mix(j) % n;
                let (s, kind, got) = table
                    .get(&key(i), MAX_SEQ)
                    .expect("GB1 get")
                    .expect("GB1 hit");
                value(i, vlen, &mut want);
                assert!(s == i + 1 && kind == Kind::Value && got == want);
            }
            let ctr = Counters::default();
            let mut op = |i: usize| -> u64 {
                let key = &probes[i % probes.len()];
                match table.get(key, MAX_SEQ) {
                    Ok(Some((s, _, v))) => fold(s, &v),
                    other => panic!("GB1 get: {other:?}"),
                }
            };
            h.cell(
                &format!("A {tag}"),
                "GB1 4 KiB blocks, cached",
                level_name(k),
                gets / 2,
                0,
                1.0,
                &ctr,
                &mut op,
            );
            assert_eq!(
                cache_usage(&table),
                usage,
                "GB1: timed gets filled the cache"
            );
        }
        let _ = std::fs::remove_file(&path);
    }

    println!();
    println!("| cell | layout | level | mean ns/op | p50 | ns/entry | reads/op | bytes read/op |");
    println!("|---|---|---|---:|---:|---:|---:|---:|");
    for r in &h.rows {
        println!("{r}");
    }
}

fn fetch_name(f: Fetch, c: usize) -> &'static str {
    match (f, c) {
        (_, c) if c > 0 => "inline",
        (Fetch::Selective, _) => "selective",
        (Fetch::WholeGroup, _) => "whole-group",
    }
}
