//! Slice CE (C9b, C9e; design 06 §I.4.5, rule 3): crash cycles
//! over packed writes with per-table dictionaries.
//!
//! The crash harnesses (`crash`, `bg_crash`, `compact_all_crash`) run with
//! `GLUON_CRASH_CODEC`, but their tables are a few KiB, so they never
//! train a dictionary. Here each cycle writes about 5 MiB of compressible
//! values (synced batches: every write is durable before the job starts),
//! then runs a flush or a `compact_all` with the power cut after a seeded
//! number of mutating operations (or not at all), and ends in a
//! `PowerLoss`, a `Process` crash or a `Process` crash then a `PowerLoss`.
//! The reopened store must equal the model exactly (full scan, gets of a
//! sample, `multi_get`), and verify clean (every packed value decoded,
//! every dictionary checked against its `dict_id`). Three cycles per seed,
//! runs and ILV alternating by seed; one cycle in three runs with
//! compression off, so stores mix raw and packed tables.
//!
//! Over all seeds, some recovered store must hold packed values and some
//! a table with a dictionary (else the harness tested nothing).
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 6; Small is at most 20),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test ce_crash`.

mod audit_util;
mod cc_util;
mod cd_util;
mod ce_util;
mod verify_util;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::compress::Codec;
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

use ce_util::*;

fn crash_seeds() -> Vec<u64> {
    if let Ok(s) = std::env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = std::env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(6);
    (0..n).collect()
}

static PACKED: AtomicU64 = AtomicU64::new(0);
static DICT_TABLES: AtomicU64 = AtomicU64::new(0);
static CUT_IN_JOB: AtomicU64 = AtomicU64::new(0);

fn options(seed: u64, cycle: u32) -> Options {
    let layout = if seed.is_multiple_of(2) {
        ValueLayout::Runs
    } else {
        cc_util::ilv4()
    };
    let mut o = if cycle % 3 == 2 {
        off(layout)
    } else {
        on(layout)
    };
    o.wal_segment_bytes = 2 << 20;
    o
}

fn reopen(fs: &SimFs, o: &Options, ctx: &str) -> Db {
    match cc_util::no_panic(|| Db::open(verify_util::arc(fs), verify_util::dir(), o.clone())) {
        Err(p) => panic!("{ctx}: reopen panicked: {p}"),
        Ok(Err(e)) => panic!("{ctx}: reopen: {e}"),
        Ok(Ok(db)) => db,
    }
}

fn check(db: &Db, m: &BTreeMap<Vec<u8>, Vec<u8>>, ctx: &str) {
    let want: Vec<_> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let scan = cd_util::scan_all(db).unwrap_or_else(|e| panic!("{ctx}: scan after recovery: {e}"));
    assert!(
        scan == want,
        "{ctx}: the recovered store ({} pairs) is not the model ({} pairs)",
        scan.len(),
        want.len()
    );
    let keys: Vec<&[u8]> = m.keys().step_by(29).map(Vec::as_slice).collect();
    for k in &keys {
        cc_util::check_get(db, k, m.get(*k), false, ctx);
    }
    let got = db
        .multi_get(&keys)
        .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
    assert!(
        got.iter().zip(&keys).all(|(g, k)| g.as_ref() == m.get(*k)),
        "{ctx}: multi_get after recovery"
    );
    let r = db
        .verify()
        .unwrap_or_else(|e| panic!("{ctx}: verify after recovery: {e}"));
    assert!(
        r.is_clean(),
        "{ctx}: verify after recovery: {}",
        verify_util::show(&r)
    );
    PACKED.fetch_add(
        r.table_reports.iter().map(|t| t.packed_values).sum::<u64>(),
        Ordering::Relaxed,
    );
}

fn one_seed(seed: u64) {
    let mut rng = SimRng::new(0xCE_C4A5 ^ seed);
    let mut fs = SimFs::new();
    let mut m: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    for cycle in 0..3u32 {
        let o = options(seed, cycle);
        let ctx = format!(
            "seed {seed} cycle {cycle} ({:?}, codec {:?})",
            o.value_layout, o.compression.codec
        );
        let db = reopen(&fs, &o, &ctx);
        // About 5 MiB of writes, synced: one key in four overwritten from
        // earlier cycles, one in 40 deleted.
        let mut b = WriteBatch::new();
        let mut bytes = 0usize;
        for j in 0..2_600u64 {
            let k = if rng.chance(1, 4) && !m.is_empty() {
                key(rng.below(2_600 * u64::from(cycle) + 1))
            } else {
                key(2_600 * u64::from(cycle) + j)
            };
            if rng.chance(1, 40) {
                b.delete(&k);
                m.remove(&k);
            } else {
                let n = 1_000 + rng.below(2_000) as usize;
                let v = if rng.chance(1, 10) {
                    noise(&mut rng, n)
                } else {
                    text(&mut rng, n)
                };
                bytes += k.len() + v.len();
                b.put(&k, &v);
                m.insert(k, v);
            }
            if bytes >= 256 << 10 {
                db.write(&b, true)
                    .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
                b = WriteBatch::new();
                bytes = 0;
            }
        }
        if !b.is_empty() {
            db.write(&b, true)
                .unwrap_or_else(|e| panic!("{ctx}: write: {e}"));
        }
        // The job, cut (or not) after a seeded number of mutating ops.
        let cut = rng.below(600);
        if cut < 500 {
            fs.cut_power_after(cut);
        }
        let job = if rng.chance(1, 2) {
            "flush"
        } else {
            "compact_all"
        };
        let r = if job == "flush" {
            db.flush()
        } else {
            db.compact_all()
        };
        if r.is_err() {
            CUT_IN_JOB.fetch_add(1, Ordering::Relaxed);
        }
        drop(db);
        let end = rng.below(3);
        fs = match end {
            0 => fs.crash(CrashKind::PowerLoss, &mut rng),
            1 => fs.crash(CrashKind::Process, &mut rng),
            _ => fs
                .crash(CrashKind::Process, &mut rng)
                .crash(CrashKind::PowerLoss, &mut rng),
        };
        let ctx = format!("{ctx}: {job} cut after {cut} ops ({r:?}), end {end}");
        let db = reopen(&fs, &o, &ctx);
        check(&db, &m, &ctx);
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
        let dicts = tables(&fs)
            .iter()
            .filter(|t| !t.footer.codec.dicts.is_empty())
            .count();
        DICT_TABLES.fetch_add(dicts as u64, Ordering::Relaxed);
    }
}

#[test]
fn packed_writes_survive_crash_cycles() {
    let seeds = crash_seeds();
    for &seed in &seeds {
        if let Err(p) = cc_util::no_panic(|| one_seed(seed)) {
            panic!(
                "packed_writes_survive_crash_cycles: seed {seed} failed (replay with \
                 GLUON_CRASH_SEED={seed}): {p}"
            );
        }
    }
    let (p, d, c) = (
        PACKED.load(Ordering::Relaxed),
        DICT_TABLES.load(Ordering::Relaxed),
        CUT_IN_JOB.load(Ordering::Relaxed),
    );
    eprintln!(
        "{} seeds: {p} packed values verified, {d} dictionary tables, {c} jobs cut",
        seeds.len()
    );
    assert!(
        p > 0 && d > 0,
        "over {} seeds no recovered store held a packed value ({p}) or a table with a \
         dictionary ({d})",
        seeds.len()
    );
    if seeds.len() >= 6 {
        assert!(c > 0, "fixture: no job was cut in {} seeds", seeds.len());
    }
    let _ = Codec::None;
}
