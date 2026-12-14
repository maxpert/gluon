//! Test bodies shared by the `aio_*` tests and the canaries
//! (`aio_canary.rs`), which run them by name with a bug planted.
//!
//! Each body panics with a message naming what failed; the canary runner
//! catches that.

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::db::Background;
use gluon_storage::fs::control::IoMode;
use gluon_storage::fs::gate::{ControlConfig, GatedFs, IoClass, with_class};
use gluon_storage::fs::{Fs, SimDevice, SimFs, SimOp, SimRng};

use super::des::{ClientSpec, Curve, Des, Knee, Policy, adaptive, fg_clients, knee};
use super::*;

// ---------------------------------------------------------------------------
// §8.1: convergence

/// Where a run converged.
#[derive(Debug, Clone, Copy)]
pub struct Conv {
    /// Index into `Des::rounds`.
    pub at: usize,
    /// Its `T`.
    pub t: u32,
    /// Completions at its end.
    pub completions: u64,
}

pub fn in_band(t: u32, k: &Knee) -> bool {
    t >= k.knee && t <= 2 * k.knee
}

/// The last rounds of a run, one per line, for failure messages.
pub fn tail<P: Policy>(des: &Des<P>, n: usize) -> String {
    let rs = des.rounds();
    rs[rs.len().saturating_sub(n)..]
        .iter()
        .map(|r| {
            format!(
                "  round {} {:?} T={} B={} g={} W={:.0} r_fg={:.3} done={} fg={} bg={}",
                r.round.round,
                r.round.mode,
                r.round.target,
                r.round.bg_cap,
                r.round.gap,
                r.round.work_rate,
                r.round.r_fg,
                r.completions,
                r.fg,
                r.bg
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Runs round by round until a Steady round ends with `T` in `[knee, 2 ×
/// knee]` (§8.1 "Converges"); fails if that takes more than `budget`
/// completions.
pub fn converge<P: Policy>(des: &mut Des<P>, k: &Knee, budget: u64, ctx: &str) -> Conv {
    loop {
        des.run_rounds(1);
        let r = des.last_round().expect("a round");
        if r.round.mode == IoMode::Steady && in_band(r.round.target, k) {
            assert!(
                r.completions <= budget,
                "{ctx}: T reached [{}, {}] only after {} completions, above the budget of \
                 {budget}\n{}",
                k.knee,
                2 * k.knee,
                r.completions,
                tail(des, 40)
            );
            return Conv {
                at: des.rounds().len() - 1,
                t: r.round.target,
                completions: r.completions,
            };
        }
        assert!(
            r.completions <= budget,
            "{ctx}: T did not reach [{}, {}] (the knee {} and twice it) within {budget} \
             completions\n{}",
            k.knee,
            2 * k.knee,
            k.knee,
            tail(des, 40)
        );
    }
}

/// §8.1 "Holds": over the next `rounds` rounds, `T` stays within ±25% of
/// its value at convergence (rounded outward; ProbeMin rounds excluded,
/// and at most one round in eight outside, for ProbeBW), throughput is at
/// least 95% of the sweep's best, and mean latency at most 1.25 × the
/// latency at the knee.
///
/// Throughput and latency are over the window's rounds other than
/// ProbeMin's, of which there are at most 2: a ProbeMin round runs at
/// foreground limit 1 for 256 completions, which on the knee-96 curve
/// (80 µs a read) is 9% of a 64-round window's time. §3's "under 0.1%"
/// counts completions, not time.
pub fn hold<P: Policy>(des: &mut Des<P>, k: &Knee, c: &Conv, rounds: u64, ctx: &str) {
    let start = des.rounds().len();
    des.run_rounds(rounds);
    let lo = (0.75 * f64::from(c.t)).floor() as u32;
    let hi = (1.25 * f64::from(c.t)).ceil() as u32;
    let rs = &des.rounds()[start - 1..];
    let out: Vec<_> = rs[1..]
        .iter()
        .filter(|r| r.round.mode != IoMode::ProbeMin)
        .filter(|r| r.round.target < lo || r.round.target > hi)
        .map(|r| (r.round.round, r.round.target))
        .collect();
    let allowed = rounds as usize / 8 + 1;
    assert!(
        out.len() <= allowed,
        "{ctx}: T left [{lo}, {hi}] (±25% of {} at convergence) in {} rounds, more than \
         {allowed}: {out:?}\n{}",
        c.t,
        out.len(),
        tail(des, rounds as usize)
    );
    let probe_min = rs[1..]
        .iter()
        .filter(|r| r.round.mode == IoMode::ProbeMin)
        .count();
    assert!(
        probe_min <= 2,
        "{ctx}: {probe_min} ProbeMin rounds in {rounds}, more than 2 (one per 64 rounds)\n{}",
        tail(des, rounds as usize)
    );
    let (mut n, mut span, mut lat) = (0u64, 0u64, 0u128);
    for w in rs.windows(2) {
        if w[1].round.mode == IoMode::ProbeMin {
            continue;
        }
        n += w[1].completions - w[0].completions;
        span += w[1].end_ns - w[0].end_ns;
        lat += w[1].latency_sum_ns;
    }
    let tput = n as f64 * 1e9 / span.max(1) as f64;
    let mean = lat as f64 / n.max(1) as f64;
    assert!(
        tput >= 0.95 * k.best,
        "{ctx}: throughput {tput:.0}/s below 95% of the sweep's best {:.0}/s\n{}",
        k.best,
        tail(des, 16)
    );
    assert!(
        mean <= 1.25 * k.latency,
        "{ctx}: mean latency {mean:.0} ns above 1.25 × the knee's {:.0} ns\n{}",
        k.latency,
        tail(des, 16)
    );
}

/// The convergence and holding test on one curve.
pub fn converges_and_holds(curve: Curve, clients: usize, max_depth: u32, budget: u64, ctx: &str) {
    let k = knee(curve, max_depth);
    assert!(
        clients as u32 > 2 * k.knee,
        "{ctx}: fixture: {clients} clients, not more than twice the knee {}",
        k.knee
    );
    let mut des = Des::new(curve, adaptive(), fg_clients(clients));
    let c = converge(&mut des, &k, budget, ctx);
    hold(&mut des, &k, &c, 64, ctx);
}

/// Canary target (`LminMean`): the Mac fit with 10% jitter, 8 clients.
pub fn converges_and_holds_mac_with_jitter() {
    for seed in seeds(2) {
        let ctx = format!("Mac fit, 10% jitter, seed {seed} (replay with GLUON_AIO_SEED={seed})");
        converges_and_holds(Curve::mac().with_jitter(10, seed), 8, 16, 68_000, &ctx);
    }
}

// ---------------------------------------------------------------------------
// §8.2: foreground protection

/// What one run of the §8.2 setup measured, after the warm-up.
#[derive(Debug, Clone, Copy)]
pub struct Protection {
    pub fg_p99: u64,
    pub fg_throughput: f64,
    pub bg_throughput: f64,
    /// Throughput of clients 8 and 9 (the 64-page clients).
    pub big_throughput: f64,
}

pub const WARM: u64 = 120_000;
pub const MEASURE: u64 = 262_144;

/// 8 foreground 1-page clients, and if `big` 2 clients of 64-page reads,
/// background unless `big_as_fg`. Mac fit.
pub fn protection_clients(big: bool, big_as_fg: bool) -> Vec<ClientSpec> {
    let mut c = fg_clients(8);
    if big {
        for _ in 0..2 {
            c.push(if big_as_fg {
                ClientSpec::fg(64)
            } else {
                ClientSpec::bg(64)
            });
        }
    }
    c
}

pub fn measure<P: Policy>(des: &mut Des<P>) -> Protection {
    des.run_completions(WARM);
    des.reset_window();
    des.run_completions(MEASURE);
    let w = des.window();
    let big: Vec<usize> = (8..w.per_client.len()).collect();
    Protection {
        fg_p99: w.fg_p99(),
        fg_throughput: w.fg_throughput(),
        bg_throughput: w.bg_throughput(),
        big_throughput: w.clients_throughput(big),
    }
}

/// Foreground alone under the controller: the baseline.
pub fn foreground_alone() -> Protection {
    measure(&mut Des::new(
        Curve::mac(),
        adaptive(),
        protection_clients(false, false),
    ))
}

/// Canary target (`GateFifo`): with background load, foreground p99 at
/// most 1.5 × and throughput at least 0.85 × foreground alone.
pub fn foreground_protection() {
    let alone = foreground_alone();
    let mut des = Des::new(Curve::mac(), adaptive(), protection_clients(true, false));
    let with = measure(&mut des);
    let ctx =
        format!("8 fg 1-page + 2 bg 64-page clients, Mac fit: alone {alone:?}, with {with:?}");
    assert!(
        with.fg_p99 as f64 <= 1.5 * alone.fg_p99 as f64,
        "{ctx}: foreground p99 {} ns above 1.5 × alone ({} ns)\n{}",
        with.fg_p99,
        alone.fg_p99,
        tail(&des, 16)
    );
    assert!(
        with.fg_throughput >= 0.85 * alone.fg_throughput,
        "{ctx}: foreground throughput {:.0}/s below 0.85 × alone ({:.0}/s)\n{}",
        with.fg_throughput,
        alone.fg_throughput,
        tail(&des, 16)
    );
}

/// Canary target (`NoBackgroundFloor`): background has an op in flight
/// whenever it has demand, and completes ops in every round.
pub fn background_progress() {
    let mut des = Des::new(Curve::mac(), adaptive(), protection_clients(true, false));
    des.run_completions(WARM + MEASURE);
    assert_eq!(
        des.bg_starved_events,
        0,
        "background waited with nothing in flight at {} events\n{}",
        des.bg_starved_events,
        tail(&des, 16)
    );
    let rounds = des.rounds();
    assert!(rounds.len() >= 16, "fixture: only {} rounds", rounds.len());
    let idle: Vec<u64> = rounds
        .iter()
        .filter(|r| r.bg == 0)
        .map(|r| r.round.round)
        .collect();
    assert!(
        idle.is_empty(),
        "background completed nothing in rounds {idle:?}\n{}",
        tail(&des, 16)
    );
}

// ---------------------------------------------------------------------------
// §8.4: a permit is released on `Err`

/// A `GatedFs` over a `SimFs` with the Mac device, at `T` = `B` = 1, and a
/// 16-page table file at `/t/000001.gtb`.
pub fn gated_sim() -> (SimFs, Arc<GatedFs>, std::path::PathBuf) {
    let fs = sim_with(SimDevice::mac());
    let path = Path::new("/t/000001.gtb").to_path_buf();
    write_table_file(&fs, &path, 16);
    let g = Arc::new(GatedFs::new(Arc::new(fs.clone()), ControlConfig::default()));
    g.force_limits(Some((1, 1)));
    (fs, g, path)
}

/// Canary target (`LeakPermitOnErr`): a gated read or write hand-over that
/// fails releases its permit, in each class. The failing op runs on this
/// thread; the next one runs under the hang guard.
pub fn gated_err_releases_permit() {
    let (fs, g, path) = gated_sim();
    for class in [IoClass::Foreground, IoClass::Background] {
        let ctx = format!("{class:?}");
        fs.fail_next(SimOp::Read, is_table, io::ErrorKind::Other, 1);
        let before = fs.faults_fired();
        let f = g.open(&path).unwrap();
        let mut buf = vec![0u8; PAGE as usize];
        let r = with_class(class, || f.read_exact_at(0, &mut buf));
        assert!(r.is_err(), "{ctx}: the armed read failure did not fire");
        assert_eq!(fs.faults_fired(), before + 1, "{ctx}: fixture");
        let s = g.stats();
        assert_eq!(
            (s.fg.in_flight, s.bg.in_flight),
            (0, 0),
            "{ctx}: a failed read kept its permit: {s:?}"
        );
        let (g2, p2) = (Arc::clone(&g), path.clone());
        within(&format!("{ctx}: a read after a failed read"), move || {
            let f = g2.open(&p2).unwrap();
            let mut buf = vec![0u8; PAGE as usize];
            for _ in 0..4 {
                with_class(class, || f.read_exact_at(PAGE, &mut buf)).unwrap();
            }
        });
    }
    // A table sync that fails (a background write hand-over).
    fs.fail_next(SimOp::Sync, is_table, io::ErrorKind::Other, 1);
    let wpath = Path::new("/t/000002.gtb");
    let mut w = with_class(IoClass::Background, || g.create(wpath)).unwrap();
    w.append(&[7u8; 100]).unwrap();
    let r = with_class(IoClass::Background, || w.sync());
    assert!(r.is_err(), "the armed sync failure did not fire");
    let s = g.stats();
    assert_eq!(s.bg.in_flight, 0, "a failed sync kept its permit: {s:?}");
    let (g2, p2) = (Arc::clone(&g), path.clone());
    within("a read after a failed sync", move || {
        let f = g2.open(&p2).unwrap();
        let mut buf = vec![0u8; PAGE as usize];
        with_class(IoClass::Background, || f.read_exact_at(0, &mut buf)).unwrap();
    });
}

/// A store on a `SimFs` with the Mac device, `Manual` background, no
/// block cache, and `n` A keys flushed to tables.
pub fn manual_store(n: usize) -> (SimFs, Arc<Db>, Model) {
    let fs = sim_with(SimDevice::mac());
    let db = Db::open(
        Arc::new(fs.clone()),
        Path::new(DIR),
        small_opts(Background::Manual),
    )
    .unwrap();
    let m = load_a_manual(&db, n);
    (fs, Arc::new(db), m)
}

/// Canary target (`LeakPermitOnErr`), engine: a `get` whose table read
/// fails releases the permit; later gets work, at `T` = `B` = 1.
pub fn db_get_err_releases_permit() {
    let (fs, db, m) = manual_store(400);
    db.force_io_limits(Some((1, 1)));
    fs.fail_next(SimOp::Read, is_table, io::ErrorKind::Other, 1);
    let r = db.get(&a_key(5));
    assert_eq!(fs.faults_fired(), 1, "fixture: the get read no table");
    assert!(r.is_err(), "a get whose table read failed returned {r:?}");
    let s = db.io_stats();
    assert_eq!(
        (s.fg.in_flight, s.bg.in_flight),
        (0, 0),
        "a failed get kept its permit: {s:?}"
    );
    within("gets after a failed get", move || {
        for (k, v) in m.iter().take(50) {
            assert_eq!(db.get(k).unwrap().as_ref(), Some(v));
        }
    });
}

// ---------------------------------------------------------------------------
// §8.5: bytes

/// One deterministic run on `SimFs` (`Manual`): loads, reads, overwrites,
/// compacts; returns every table file's bytes, and the live gap at the
/// end if `want_gap`.
pub struct BytesRun {
    pub device: Option<SimDevice>,
    pub adaptive: bool,
    pub read_gap_pages: u8,
    pub forced_gap: Option<u8>,
}

/// The bytes workload's values. Rule 5 (`R`) closes a key page only for
/// run values of at most `S` = 128 B, so the store keeps values above 16 B
/// in runs (`inline_value_max` 16) and most values are 17 to 128 B; one
/// in 401 is 3,000 B (a group holding one escapes rule 5, so they are
/// rare). Reads of key pages with whole groups vary in size for the fit.
pub fn bytes_val(i: usize, tag: usize) -> Vec<u8> {
    let len = if i % 401 == 3 {
        3_000
    } else {
        17 + (i * 31 + tag * 7) % 112
    };
    let mut v = format!("S{i:07}{tag}").into_bytes();
    let mut x = (i as u64 ^ (tag as u64) << 40).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.push(b'a' + (x % 26) as u8);
    }
    v.truncate(len);
    v
}

impl BytesRun {
    pub fn run(&self, want_gap: bool) -> (BTreeMap<String, Vec<u8>>, Option<u8>) {
        let fs = SimFs::new();
        if let Some(d) = self.device {
            fs.set_device(Some(d));
        }
        let mut o = small_opts(Background::Manual);
        o.adaptive_io = self.adaptive;
        o.read_gap_pages = self.read_gap_pages;
        o.inline_value_max = 16;
        let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), o).unwrap();
        if let Some(g) = self.forced_gap {
            db.force_io_gap(Some(g));
        }
        let n = 6_000;
        for i in 0..n {
            put_manual(&db, &a_key(i), &bytes_val(i, 0));
        }
        let mut rng = SimRng::new(46);
        // Slice 047 (G): Steady rounds count samples, and a thread's
        // foreground reads are sampled 1 in 8, so 8 times slice 046's
        // 12,000 gets complete the Steady rounds the `g` vote needs.
        for _ in 0..96_000 {
            let i = pick(&mut rng, n);
            assert_eq!(db.get(&a_key(i)).unwrap(), Some(bytes_val(i, 0)), "get {i}");
        }
        for _ in 0..1_000 {
            let i = pick(&mut rng, n);
            db.scan(&a_key(i), None, 20).unwrap();
        }
        for i in (0..n).step_by(3) {
            put_manual(&db, &a_key(i), &bytes_val(i, 1));
        }
        db.compact_all().unwrap();
        let gap = want_gap.then(|| db.io_stats().gap);
        let files = table_files(&fs, Path::new(DIR));
        db.close().unwrap();
        (files, gap)
    }
}

/// A report of how two sets of table files differ.
pub fn diff_tables(a: &BTreeMap<String, Vec<u8>>, b: &BTreeMap<String, Vec<u8>>) -> String {
    let names_a: Vec<_> = a.keys().collect();
    let names_b: Vec<_> = b.keys().collect();
    if names_a != names_b {
        return format!("different table files: {names_a:?} against {names_b:?}");
    }
    for (n, x) in a {
        let y = &b[n];
        if x != y {
            let at = x.iter().zip(y.iter()).position(|(p, q)| p != q);
            return format!(
                "{n}: {} B against {} B, first difference at {at:?}",
                x.len(),
                y.len()
            );
        }
    }
    "equal".to_string()
}

/// Canary target (`RFollowsGap`): with the live gap forced to 32, the
/// tables written are byte-identical to a static run's at the option's
/// `g` = 1 (`R` = 2).
pub fn forced_gap_writes_identical_tables() {
    let base = BytesRun {
        device: Some(SimDevice::mac()),
        adaptive: false,
        read_gap_pages: 1,
        forced_gap: None,
    };
    let forced = BytesRun {
        adaptive: true,
        forced_gap: Some(32),
        ..base
    };
    let (want, _) = base.run(false);
    let (got, gap) = forced.run(true);
    assert_eq!(gap, Some(32), "fixture: the forced gap did not hold");
    assert!(
        got == want,
        "a live gap of 32 changed the tables written: {}",
        diff_tables(&got, &want)
    );
}

/// Canary target (`RFollowsGap`): the same workload in adaptive mode (on
/// the Mac device, whose fitted `g` is about 32) and in static mode writes
/// byte-identical tables.
pub fn adaptive_and_static_write_identical_tables() {
    let base = BytesRun {
        device: Some(SimDevice::mac()),
        adaptive: false,
        read_gap_pages: 1,
        forced_gap: None,
    };
    let adaptive = BytesRun {
        adaptive: true,
        ..base
    };
    let (want, _) = base.run(false);
    let (got, gap) = adaptive.run(true);
    assert!(
        got == want,
        "adaptive mode (live g {gap:?} at the end) wrote other tables than static mode: {}",
        diff_tables(&got, &want)
    );
}
