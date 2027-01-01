//! The fence index at the engine level: it does not change what `Db` returns. A seeded workload of
//! puts, deletes, flushes, compactions and snapshots over keys that stress the fence
//! (`tenantTTT:entityEEEEE:IIIIIIII` keys, `FF` runs, zero tails, a long shared prefix, hot keys
//! with many versions) is checked against a `BTreeMap` model per snapshot: `get`, `multi_get`,
//! `scan`, `get_at` and `scan_at`.
//!
//! The same run also opens every table the engine wrote and checks each key it holds, and keys
//! between them, against its rows: the index finds the right frame for all of them.
//!
//! Run with `GLUON_SIMD=scalar` too: `Db` uses the process-wide kernels.
//!
//! Seeds: `GLUON_FENCE_SEEDS` (default 4 here), `GLUON_FENCE_SEED=n`
//! replays one. Every failure prints its seed.

mod g3c_util;

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table::Reader;
use gluon_storage::{Db, Options, Snapshot};

use g3c_util::format::{Frame, answer, check_all};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const DIR: &str = "/db";
const DEFAULT_SEEDS: u64 = 4;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

fn seeds() -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_FENCE_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_FENCE_SEEDS").unwrap_or(DEFAULT_SEEDS)).collect()
}

fn show(k: &[u8]) -> String {
    let mut s = String::new();
    for b in &k[..k.len().min(40)] {
        let _ = write!(s, "{b:02x}");
    }
    if k.len() > 40 {
        let _ = write!(s, "..({} B)", k.len());
    }
    if s.is_empty() {
        s.push_str("<empty>");
    }
    s
}

/// Tiny tables, so that flushes and compactions are frequent
/// and every table has many index entries.
fn opts() -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 3000;
        o.wal_segment_bytes = 8192;
        o.table_bytes = 6000;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 12_000;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 64 << 10;
        o
    }
}

/// Keys that stress the fence index.
fn universe(rng: &mut SimRng) -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![vec![], vec![0x00], vec![0xFF; 4], vec![0xFF; 8]];
    for t in 0..3 {
        for e in 0..4 {
            for id in 0..8 {
                u.push(format!("tenant{t:03}:entity{e:05}:{:08}", 2 * id).into_bytes());
            }
        }
    }
    for n in 0..10 {
        let mut k = vec![0xFF; n];
        k.push([0x00, 0x01, 0xFE][n % 3]);
        u.push(k);
    }
    for base in [&b"ab"[..], b"abcdefgh"] {
        for n in 0..6 {
            let mut k = base.to_vec();
            k.extend(std::iter::repeat_n(0u8, n));
            u.push(k);
        }
    }
    let prefix: Vec<u8> = (0..40).map(|_| rng.next_u64() as u8).collect();
    for i in 0..30u16 {
        let mut k = prefix.clone();
        k.extend_from_slice(&i.to_be_bytes());
        u.push(k);
    }
    u.sort();
    u.dedup();
    u
}

/// The universe plus keys between and around its members.
fn probe_keys(u: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut p = u.to_vec();
    for k in u {
        let mut a = k.clone();
        a.push(0);
        p.push(a);
        let mut b = k.clone();
        b.extend_from_slice(&[0xFF; 9]);
        p.push(b);
        if let Some((&last, init)) = k.split_last() {
            p.push(init.to_vec());
            if last > 0 {
                let mut c = init.to_vec();
                c.push(last - 1);
                p.push(c);
            }
        }
    }
    p.sort();
    p.dedup();
    p
}

fn check_latest(db: &Db, m: &Model, probes: &[Vec<u8>], ctx: &str) {
    for k in probes {
        let got = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(got.as_ref(), m.get(k), "{ctx}: get {}", show(k));
    }
    let refs: Vec<&[u8]> = probes.iter().map(Vec::as_slice).collect();
    let got = db
        .multi_get(&refs)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    for (k, g) in probes.iter().zip(got) {
        assert_eq!(g.as_ref(), m.get(k), "{ctx}: multi_get {}", show(k));
    }
    let all = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert!(all == want, "{ctx}: full scan differs from the model");
    for start in probes.iter().step_by(7) {
        let got = db
            .scan(start, None, 5)
            .unwrap_or_else(|e| panic!("{ctx}: scan from {}: {e}", show(start)));
        let want: Vec<(Vec<u8>, Vec<u8>)> = m
            .range(start.clone()..)
            .take(5)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        assert_eq!(got, want, "{ctx}: scan from {}", show(start));
    }
}

fn check_snapshot(db: &Db, snap: &Snapshot, m: &Model, probes: &[Vec<u8>], ctx: &str) {
    for k in probes {
        let got = db
            .get_at(snap, k)
            .unwrap_or_else(|e| panic!("{ctx}: get_at {}: {e}", show(k)));
        assert_eq!(got.as_ref(), m.get(k), "{ctx}: get_at {}", show(k));
    }
    let all = db
        .scan_at(snap, b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan_at: {e}"));
    let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    assert!(all == want, "{ctx}: scan_at differs from the model");
}

/// Every live table of the store answers each of its keys, at its own sequence numbers and
/// beside them, and each probe key as its rows say. Returns the number of tables, and of those
/// whose index holds one user key at several seqs.
fn check_tables(sim: &SimFs, probes: &[Vec<u8>], ctx: &str) -> (usize, usize) {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let live = g3c_util::assert_store(&fs, ctx);
    let mut n_spanning = 0;
    for t in &live {
        let rows: Vec<_> = t.table.rows().cloned().collect();
        check_all(&t.open, &rows);
        let (mut r, mut out) = (Reader::default(), Vec::new());
        for k in probes {
            for snap in [0, 1, MAX_SEQ] {
                let got = t.open.get(k, snap, &mut r, &mut out).unwrap();
                let (want, value) = answer(&rows, k, snap);
                assert_eq!(
                    got,
                    want,
                    "{ctx}: table {}: {} at {snap}",
                    t.meta.number,
                    show(k)
                );
                assert!(out == value, "{ctx}: table {}: {}", t.meta.number, show(k));
            }
        }
        let last = |f: &Frame| f.rows.last().unwrap().key.clone();
        let mut lasts = t.table.frames.windows(2);
        n_spanning += usize::from(lasts.any(|w| last(&w[0]) == last(&w[1])));
    }
    (live.len(), n_spanning)
}

/// The differential workload.
#[test]
fn db_results_unchanged() {
    for seed in seeds() {
        run(seed);
    }
}

fn run(seed: u64) {
    let ctx0 = format!("seed {seed}");
    let mut rng = SimRng::new(seed ^ 0xD8_E017);
    let u = universe(&mut rng);
    let probes = probe_keys(&u);
    // A few hot keys take most writes, so their versions span blocks.
    let hot: Vec<Vec<u8>> = (0..4)
        .map(|_| u[rng.below(u.len() as u64) as usize].clone())
        .collect();

    let sim = SimFs::new();
    let mut db = Db::open(Arc::new(sim.clone()), Path::new(DIR), opts())
        .unwrap_or_else(|e| panic!("{ctx0}: open: {e}"));
    let mut m = Model::new();
    let mut snaps: Vec<(Snapshot, Model)> = Vec::new();

    let ops = 1500;
    for op in 0..ops {
        let k = if rng.chance(1, 2) {
            hot[rng.below(hot.len() as u64) as usize].clone()
        } else {
            u[rng.below(u.len() as u64) as usize].clone()
        };
        let ctx = format!("{ctx0}, op {op}");
        match rng.below(100) {
            0..=69 => {
                let v: Vec<u8> = (0..1 + rng.below(24))
                    .map(|_| rng.next_u64() as u8)
                    .collect();
                db.put(&k, &v)
                    .unwrap_or_else(|e| panic!("{ctx}: put {}: {e}", show(&k)));
                m.insert(k, v);
            }
            70..=84 => {
                db.delete(&k)
                    .unwrap_or_else(|e| panic!("{ctx}: delete {}: {e}", show(&k)));
                m.remove(&k);
            }
            85..=89 => {
                if snaps.len() >= 4 {
                    let i = rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
                snaps.push((db.snapshot(), m.clone()));
            }
            90..=93 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            94..=95 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            _ => {
                check_latest(&db, &m, &probes, &ctx);
                for (i, (s, sm)) in snaps.iter().enumerate() {
                    check_snapshot(&db, s, sm, &probes, &format!("{ctx}, snapshot {i}"));
                }
            }
        }
    }

    let mut spanning = 0;
    for phase in ["end", "after flush", "after compact", "after reopen"] {
        let ctx = format!("{ctx0}, {phase}");
        match phase {
            "after flush" => db.flush().unwrap(),
            "after compact" => db.compact().unwrap(),
            "after reopen" => {
                // Snapshots belong to the old handle; their reads were
                // checked above.
                snaps.clear();
                drop(db);
                db = Db::open(Arc::new(sim.clone()), Path::new(DIR), opts())
                    .unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
            }
            _ => {}
        }
        check_latest(&db, &m, &probes, &ctx);
        for (i, (s, sm)) in snaps.iter().enumerate() {
            check_snapshot(&db, s, sm, &probes, &format!("{ctx}, snapshot {i}"));
        }
        let (n, s) = check_tables(&sim, &probes, &ctx);
        spanning += s;
        if phase == "after compact" {
            assert!(n > 0, "{ctx}: the workload wrote no table");
        }
    }
    // A hot key's versions span frames only if they pass a page; `tests/frame_scan.rs` covers that
    // case.
    // Reported, not required.
    if spanning == 0 {
        eprintln!("{ctx0}: no table indexed one user key at several seqs");
    }
}
