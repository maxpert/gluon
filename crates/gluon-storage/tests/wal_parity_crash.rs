//! Slice 014 (WAL parity), acceptance 1, over `SimFs`:
//!
//! - with `sync = false`, every acknowledged write survives a `Process`
//!   crash, across seeds and several crash and recover cycles;
//! - a power loss recovers a valid prefix, holding at least every synced
//!   write (the existing invariant);
//! - a write cut by a power cut and then a process crash is either fully
//!   present or absent, and every write acknowledged before it is present.
//!
//! These rely on `SimFs` modelling bytes that are still in the process
//! (`wal_parity_sim.rs`): with today's WAL, which never flushes an unsynced
//! record, a process crash loses acknowledged writes. Until `SimFs` models
//! that state, `append` reaches the OS at once and these tests pass.
//!
//! Seeds: `GLUON_PARITY_SEEDS` (default 24), `GLUON_PARITY_SEED=n` replays
//! one. Every failure names its seed.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`; slice 031),
//! all off by default, honoured by the seeded harness (`cycles`):
//!
//! - `tears`: zero extension on power loss, partial process writes and
//!   counted `create_dir_all` (G5, G6, G9);
//! - `open-cut`: a reopen may be cut anywhere in the open, crashed and
//!   retried (`audit_util::cut_opens`); after a cut open the life is
//!   checked as after a power loss (a valid prefix holding `lo`);
//! - `reorder`, `stale`, `torn-sector`: device models on every `SimFs` of
//!   the run (G3, G4, G14);
//!
//! Slice 031 (maintainer ruling 1): a paranoid open's refusal of a
//! damaged WAL tail is accepted only as a WAL v1 tail refusal
//! (`audit_util::open_tolerating_v1_tail`): every byte the crash image
//! changed in that segment lies at or past its synced length, and the same
//! image then opens with `paranoid_checks` off and is checked against the
//! model as always. Counted as `v1_tail_refusals`. WAL v2's synced-length
//! watermark removes the need (format track).
//!
//! Not honoured: `evict`: no sync fails in this suite, so a process image
//! never holds a lost write to evict (its firing counter stays 0).
//!
//! Not honoured: `faults`, `rot`, `full`. This suite's oracle is exact for
//! process crashes (every acknowledged write, or that plus the cut write);
//! a one-off fault, a flipped bit or a full disk changes what is owed, and
//! `crash.rs` carries those oracles for the same write path.

use std::collections::BTreeMap;
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

mod audit_util;

use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;
type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

const DIR: &str = "/db";
const LIVES: u32 = 5;
const MAX_OPS: u64 = 120;

// ---------------------------------------------------------------------------
// Seeds

fn seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_PARITY_SEED") {
        return vec![s.trim().parse().expect("GLUON_PARITY_SEED must be a u64")];
    }
    let n = env::var("GLUON_PARITY_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_PARITY_SEEDS must be a u64")
        })
        .unwrap_or(24);
    (0..n).collect()
}

fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

fn for_each_seed<T>(test: &str, f: impl Fn(u64) -> T) -> Vec<T> {
    let mut out = Vec::new();
    for seed in seeds() {
        match catch_unwind(AssertUnwindSafe(|| f(seed))) {
            Ok(t) => out.push(t),
            Err(p) => panic!(
                "{test}: seed {seed} failed (replay with GLUON_PARITY_SEED={seed}): {}",
                panic_text(&*p)
            ),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Data

fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"a".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ];
    for i in 0..30 {
        u.push(format!("key{i:03}").into_bytes());
    }
    u
}

fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(16) {
        0 => 0,
        1 => 300 + rng.below(1500),
        _ => 1 + rng.below(40),
    };
    rand_bytes(rng, n)
}

fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    u[rng.below(u.len() as u64) as usize].clone()
}

/// A batch of 1 to 8 ops (duplicates likely) and the model after it.
fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> (WriteBatch, Model) {
    let mut b = WriteBatch::new();
    let mut after = m.clone();
    for _ in 0..1 + rng.below(8) {
        let k = rand_key(rng, u);
        if rng.chance(7, 10) {
            let v = rand_value(rng);
            b.put(&k, &v);
            after.insert(k, v);
        } else {
            b.delete(&k);
            after.remove(&k);
        }
    }
    (b, after)
}

/// Small sizes, varied per seed, so that WAL rollover, flush and
/// compaction happen between unsynced writes. Never `sync_writes`.
fn options(seed: u64) -> Options {
    let mut r = SimRng::new(seed ^ 0x0140_0140);
    {
        let mut o = Options::default();
        o.memtable_bytes = 2048 + r.below(6144) as usize;
        o.wal_segment_bytes = 1024 + r.below(6144);
        o.block_bytes = 128 + r.below(512) as usize;
        o.table_bytes = 2048 + r.below(4096);
        o.l0_compaction_trigger = 2 + r.below(3) as usize;
        o.level_base_bytes = 8192 + r.below(8192);
        o.level_multiplier = 2 + r.below(3);
        o.sync_writes = false;
        o
    }
}

fn open_on(fs: &SimFs, opts: Options) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts)
}

fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

fn diff(got: &Pairs, want: &Pairs) -> String {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!("got {} pairs, want {}", got.len(), want.len())
}

/// The store's whole content, by scan, checked against `get` for every key
/// of the universe.
fn contents(db: &Db, u: &[Vec<u8>], ctx: &str) -> Pairs {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let m: Model = got.iter().cloned().collect();
    for k in u {
        let g = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(
            g.as_ref(),
            m.get(k),
            "{ctx}: get {} disagrees with scan",
            show(k)
        );
    }
    got
}

// ---------------------------------------------------------------------------
// The cycles

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum End {
    /// One process crash.
    Process,
    /// Two process crashes back to back (the second image's own crash).
    ProcessTwice,
    /// A power cut aimed at a write, then a process crash.
    CutWriteThenProcess,
    PowerLoss,
    ProcessThenPowerLoss,
}

impl End {
    fn pick(rng: &mut SimRng) -> End {
        match rng.below(10) {
            0..=3 => End::Process,
            4 => End::ProcessTwice,
            5..=6 => End::CutWriteThenProcess,
            7..=8 => End::PowerLoss,
            _ => End::ProcessThenPowerLoss,
        }
    }

    /// Whether only process crashes happen: then every acknowledged write
    /// must survive.
    fn process_only(self) -> bool {
        matches!(
            self,
            End::Process | End::ProcessTwice | End::CutWriteThenProcess
        )
    }
}

/// One seed: `LIVES` lives, each a run of random ops ended by a crash, then
/// a reopen that is checked against the model. Returns how many process
/// crashes came after unsynced acknowledged writes.
fn cycles(seed: u64) -> u64 {
    let mut rng = SimRng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x014);
    let u = universe();
    let opts = options(seed);
    let knobs = audit_util::Knobs::from_env();
    let mut fs = knobs.sim();
    let mut db = open_on(&fs, opts.clone()).unwrap_or_else(|e| panic!("first open: {e}"));
    // The store's content when the life began: durable, since an open seals
    // what it recovered.
    let mut base = Model::new();
    let mut unsynced_acks_checked = 0u64;

    for life in 0..LIVES {
        let end = End::pick(&mut rng);
        // states[i]: after the i-th attempted write of this life.
        let mut states = vec![base.clone()];
        // The last state a synced write, flush or sync_wal made durable.
        let mut lo = 0;
        // The last state an acknowledged write produced.
        let mut acked = 0;
        let mut trail: Vec<String> = Vec::new();
        let n_ops = rng.below(MAX_OPS);
        for _ in 0..n_ops {
            let m = states.last().unwrap().clone();
            match rng.below(100) {
                0..=39 => {
                    let k = rand_key(&mut rng, &u);
                    let v = rand_value(&mut rng);
                    let mut after = m;
                    after.insert(k.clone(), v.clone());
                    db.put(&k, &v)
                        .unwrap_or_else(|e| panic!("life {life}: put {}: {e}", show(&k)));
                    trail.push("put".into());
                    states.push(after);
                    acked = states.len() - 1;
                }
                40..=49 => {
                    let k = rand_key(&mut rng, &u);
                    let mut after = m;
                    after.remove(&k);
                    db.delete(&k)
                        .unwrap_or_else(|e| panic!("life {life}: delete {}: {e}", show(&k)));
                    trail.push("delete".into());
                    states.push(after);
                    acked = states.len() - 1;
                }
                50..=84 => {
                    let (b, after) = rand_batch(&mut rng, &u, &m);
                    let sync = rng.chance(1, 8);
                    db.write(&b, sync)
                        .unwrap_or_else(|e| panic!("life {life}: write sync={sync}: {e}"));
                    trail.push(format!("write {} sync={sync}", b.len()));
                    states.push(after);
                    acked = states.len() - 1;
                    if sync {
                        lo = acked;
                    }
                }
                85..=89 => {
                    db.flush()
                        .unwrap_or_else(|e| panic!("life {life}: flush: {e}"));
                    trail.push("flush".into());
                    lo = states.len() - 1;
                }
                90..=92 => {
                    db.compact()
                        .unwrap_or_else(|e| panic!("life {life}: compact: {e}"));
                    trail.push("compact".into());
                }
                93..=94 => {
                    db.sync_wal()
                        .unwrap_or_else(|e| panic!("life {life}: sync_wal: {e}"));
                    trail.push("sync_wal".into());
                    lo = states.len() - 1;
                }
                _ => {
                    let got = contents(&db, &u, &format!("life {life}"));
                    let want = pairs(states.last().unwrap());
                    assert!(got == want, "life {life}: read: {}", diff(&got, &want));
                }
            }
        }

        // A write cut by power: it may or may not survive, but nothing
        // acknowledged before it may be lost.
        let mut cut_write = None;
        if end == End::CutWriteThenProcess {
            let (b, after) = rand_batch(&mut rng, &u, states.last().unwrap());
            let sync = rng.chance(1, 4);
            let n = rng.below(3);
            fs.cut_power_after(n);
            let r = db.write(&b, sync);
            trail.push(format!(
                "cut after {n}, write {} sync={sync}: {r:?}",
                b.len()
            ));
            states.push(after);
            match r {
                Ok(_) => {
                    acked = states.len() - 1;
                    if sync {
                        lo = acked;
                    }
                }
                Err(_) => cut_write = Some(states.len() - 1),
            }
        }

        let ctx = format!(
            "life {life}, {end:?} after {} ops (acked {acked}, lo {lo}, hi {}; recent: {})",
            trail.len(),
            states.len() - 1,
            trail[trail.len().saturating_sub(8)..].join(", ")
        );
        let mut img = match end {
            End::Process | End::CutWriteThenProcess => fs.crash(CrashKind::Process, &mut rng),
            End::ProcessTwice => fs
                .crash(CrashKind::Process, &mut rng)
                .crash(CrashKind::Process, &mut rng),
            End::PowerLoss => fs.crash(CrashKind::PowerLoss, &mut rng),
            End::ProcessThenPowerLoss => fs
                .crash(CrashKind::Process, &mut rng)
                .crash(CrashKind::PowerLoss, &mut rng),
        };
        drop(db);

        // Slice 031 (`open-cut`): the open may be cut and crashed first.
        let cuts = audit_util::cut_opens(&knobs, &mut img, &mut rng, |f| open_on(f, opts.clone()));
        let ctx = if cuts > 0 {
            format!("{ctx}; {cuts} cut opens")
        } else {
            ctx
        };
        // Slice 031 (ruling 1): a WAL v1 tail refusal is accepted.
        db = audit_util::open_tolerating_v1_tail(&knobs, &img, Path::new(DIR), |p| {
            open_on(&img, audit_util::paranoid(opts.clone(), p))
        })
        .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        fs = img;
        let got = contents(&db, &u, &ctx);
        let hi = states.len() - 1;
        let k = if end.process_only() && cuts == 0 {
            if acked > lo {
                unsynced_acks_checked += 1;
            }
            // Every acknowledged write is present; at most the cut write
            // beyond it.
            let allowed: Vec<usize> = std::iter::once(acked).chain(cut_write).collect();
            let Some(&k) = allowed.iter().find(|&&k| pairs(&states[k]) == got) else {
                panic!(
                    "{ctx}: a process crash lost acknowledged unsynced writes: \
                     the recovered store is not the state after write {acked}{}: {}",
                    cut_write.map_or(String::new(), |c| format!(" or {c}")),
                    diff(&got, &pairs(&states[acked]))
                );
            };
            k
        } else {
            let Some(k) = (lo..=hi).find(|&k| pairs(&states[k]) == got) else {
                panic!(
                    "{ctx}: recovered state is no prefix in [{lo}, {hi}]: against lo: {}; \
                     against hi: {}",
                    diff(&got, &pairs(&states[lo])),
                    diff(&got, &pairs(&states[hi]))
                );
            };
            k
        };
        base = states[k].clone();
    }
    drop(db);
    unsynced_acks_checked
}

/// Acceptance 1: unsynced acknowledged writes survive process crashes, and
/// power losses recover a valid prefix, over many seeds and lives.
#[test]
fn unsynced_acknowledged_writes_survive_process_crashes() {
    let checked = for_each_seed(
        "unsynced_acknowledged_writes_survive_process_crashes",
        cycles,
    );
    let total: u64 = checked.iter().sum();
    eprintln!(
        "unsynced_acknowledged_writes_survive_process_crashes: {} seeds, {total} process \
         crashes after unsynced acknowledged writes, v1_tail_refusals: {}",
        checked.len(),
        audit_util::v1_tail_refusals()
    );
    // Slice 031 (review L5, M2): what the new knobs changed; no v1
    // tail refusal accepted with torn-sector and stale off.
    eprintln!(
        "wal_parity_crash: knob firings: {}",
        audit_util::knob_firings()
    );
    audit_util::check_no_v1_tail_refusals(&audit_util::Knobs::from_env());
    if checked.len() >= 8 {
        assert!(
            total > 0,
            "no process crash came after an unsynced acknowledged write"
        );
    }
}

/// The plainest form of acceptance 1, deterministic: unsynced puts and
/// batches, a process crash, and every one of them is back.
#[test]
fn every_unsynced_write_is_back_after_a_process_crash() {
    for (writes, roomy) in [(1usize, true), (2, true), (50, true), (400, false)] {
        let ctx = format!("{writes} writes, roomy {roomy}");
        let opts = if roomy {
            {
                let mut o = Options::default();
                o.sync_writes = false;
                o
            }
        } else {
            {
                let mut o = Options::default();
                o.memtable_bytes = 4096;
                o.wal_segment_bytes = 2048;
                o.block_bytes = 256;
                o.table_bytes = 4096;
                o.l0_compaction_trigger = 2;
                o.level_base_bytes = 16 << 10;
                o.level_multiplier = 2;
                o.sync_writes = false;
                o
            }
        };
        let fs = SimFs::new();
        let db = open_on(&fs, opts.clone()).unwrap();
        let mut m = Model::new();
        for i in 0..writes {
            let k = format!("k{i:05}").into_bytes();
            let v = format!("v{i}-{}", "x".repeat(i % 37)).into_bytes();
            if i % 3 == 2 {
                let mut b = WriteBatch::new();
                b.put(&k, &v).delete(format!("k{:05}", i - 1).as_bytes());
                db.write(&b, false).unwrap();
                m.remove(format!("k{:05}", i - 1).as_bytes());
            } else {
                db.put(&k, &v).unwrap();
            }
            m.insert(k, v);
        }
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(writes as u64));
        drop(db);
        let db = open_on(&img, opts).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert!(
            got == pairs(&m),
            "{ctx}: a process crash lost acknowledged unsynced writes: {}",
            diff(&got, &pairs(&m))
        );
    }
}

/// After a process crash and a reopen, the recovered unsynced writes are
/// durable: a power loss right after the reopen keeps them (the reopen
/// seals what it recovered).
#[test]
fn recovered_unsynced_writes_are_durable_after_the_reopen() {
    for_each_seed(
        "recovered_unsynced_writes_are_durable_after_the_reopen",
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x0014_D0D0);
            let u = universe();
            let opts = options(seed);
            let fs = SimFs::new();
            let db = open_on(&fs, opts.clone()).unwrap();
            let mut m = Model::new();
            for _ in 0..1 + rng.below(60) {
                let (b, after) = rand_batch(&mut rng, &u, &m);
                db.write(&b, false).unwrap();
                m = after;
            }
            let img = fs.crash(CrashKind::Process, &mut rng);
            drop(db);
            let db = open_on(&img, opts.clone()).unwrap();
            let got = contents(&db, &u, "process crash");
            assert!(
                got == pairs(&m),
                "process crash lost acknowledged unsynced writes: {}",
                diff(&got, &pairs(&m))
            );
            let img2 = img.crash(CrashKind::PowerLoss, &mut rng);
            drop(db);
            let db = open_on(&img2, opts).unwrap();
            let got = contents(&db, &u, "power loss after the reopen");
            assert!(
                got == pairs(&m),
                "power loss after the reopen: {}",
                diff(&got, &pairs(&m))
            );
        },
    );
}

/// Requirement 3: a synced write is durable at once, as before.
#[test]
fn synced_writes_survive_a_power_loss() {
    for_each_seed("synced_writes_survive_a_power_loss", |seed| {
        let mut rng = SimRng::new(seed ^ 0x5EC0_0014);
        let u = universe();
        let opts = options(seed);
        let fs = SimFs::new();
        let db = open_on(&fs, opts.clone()).unwrap();
        let mut m = Model::new();
        for _ in 0..rng.below(30) {
            let (b, after) = rand_batch(&mut rng, &u, &m);
            db.write(&b, false).unwrap();
            m = after;
        }
        let (b, after) = rand_batch(&mut rng, &u, &m);
        db.write(&b, true).unwrap();
        m = after;
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        drop(db);
        let db = open_on(&img, opts).unwrap();
        let got = contents(&db, &u, "power loss after a synced write");
        assert!(
            got == pairs(&m),
            "power loss after a synced write: {}",
            diff(&got, &pairs(&m))
        );
    });
}
