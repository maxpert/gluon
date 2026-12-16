//! Slice 049d §4.2's new functions in `iter_diff.rs` and `rev_diff.rs`:
//! `DbIter` against the model with range deletes in the workload.
//!
//! - [`parked_iterators`] (`iter_diff`): iterators opened at random
//!   points, at the latest sequence or at a live snapshot, with random
//!   bounds; up to three are parked across later writes (range deletes
//!   among them), flushes and compactions (whose inputs carry fragments),
//!   and stepped between them by random positioning and stepping calls in
//!   both directions. Every observation equals the model at the
//!   iterator's sequence. A `Db::iter` refused with `OverBudget` (048a's
//!   reader cap, ruling B2) drops the oldest parked iterator and retries.
//! - [`reverse_walks`] (`rev_diff`): at checkpoints, whole forward and
//!   reverse walks with random bounds at the latest sequence and at every
//!   live snapshot, each equal to the model, and reverse equal to
//!   reversed forward (§5.6); plus random walks with direction switches.

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, DbIter, Error, IterOptions, Options, Snapshot};

use super::check::{self, At, Cursor, Step};
use super::model::{Model, show};
use super::{open_ok, ops, relieve, small, write};

fn options(seed: u64, rng: &mut SimRng) -> Options {
    let mut o = small(if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    });
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 8 << 10;
    o.level_base_bytes = 32 << 10;
    o.l0_compaction_trigger = 2;
    o.max_open_files = Some(4);
    o.block_cache_bytes = match rng.below(3) {
        0 => 0,
        1 => 8 * 4096,
        _ => 8 << 20,
    };
    o
}

/// One step of the shared workload; returns a short name.
#[allow(clippy::too_many_arguments)]
fn churn(
    db: &Db,
    o: &Options,
    m: &mut Model,
    u: &[Vec<u8>],
    snaps: &mut Vec<Snapshot>,
    rng: &mut SimRng,
    i: u64,
    ctx: &str,
) -> &'static str {
    let manual = o.background == Background::Manual;
    relieve(db, o, ctx);
    match rng.below(100) {
        0..=54 => {
            let b = ops::batch(rng, u, m, 30, 4, i);
            write(db, m, &b, false, ctx);
            "batch"
        }
        55..=64 => {
            let r = ops::range(rng, u, m);
            write(db, m, &[r], false, ctx);
            "range"
        }
        65..=72 => {
            if snaps.len() >= 3 || (!snaps.is_empty() && rng.chance(1, 3)) {
                let j = rng.below(snaps.len() as u64) as usize;
                snaps.remove(j);
                "drop snapshot"
            } else {
                snaps.push(db.snapshot());
                "snapshot"
            }
        }
        73..=80 => {
            db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            "flush"
        }
        81..=88 => {
            if manual {
                db.run_background_once()
                    .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"));
                "background step"
            } else {
                db.compact()
                    .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
                "compact"
            }
        }
        89..=91 => {
            db.compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            "compact_all"
        }
        _ => {
            // A hot key under the snapshots: versions span key pages.
            for j in 0..30 {
                let v = ops::value(rng, i * 64 + j);
                write(db, m, &[super::Op::Put(b"hot".to_vec(), v)], false, ctx);
                relieve(db, o, ctx);
            }
            "hot key"
        }
    }
}

struct Parked<'a> {
    it: DbIter<'a>,
    c: Cursor,
    what: String,
    steps: u64,
}

fn open_iter<'a>(
    db: &'a Db,
    io: IterOptions<'_>,
    parked: &mut Vec<Parked<'a>>,
    ctx: &str,
) -> DbIter<'a> {
    loop {
        match db.iter(io) {
            Ok(it) => return it,
            Err(Error::OverBudget(msg)) if !parked.is_empty() => {
                eprintln!("{ctx}: OverBudget with {} parked: {msg}", parked.len());
                drop(parked.remove(0));
            }
            Err(Error::OverBudget(msg)) if db.shape().imms > 0 => {
                eprintln!("{ctx}: OverBudget with sealed memtables: {msg}");
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                while db.run_background_once().unwrap_or(false) {}
            }
            Err(e) => panic!("{ctx}: Db::iter: {e}"),
        }
    }
}

fn rand_step(rng: &mut SimRng, pool: &[Vec<u8>]) -> Step {
    match rng.below(12) {
        0 => Step::Seek(check::probe(rng, pool)),
        1 => Step::SeekForPrev(check::probe(rng, pool)),
        2 => Step::SeekToFirst,
        3 => Step::SeekToLast,
        4..=7 => Step::Next,
        _ => Step::Prev,
    }
}

/// `iter_diff`'s new function: parked iterators across range deletes,
/// flushes and compactions.
pub fn parked_iterators(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049d_17e0);
    let o = options(seed, &mut rng);
    let db = open_ok(&SimFs::new(), &o, &format!("seed {seed}"));
    let u = ops::universe(&mut rng);
    let mut m = Model::default();
    let mut snaps: Vec<Snapshot> = Vec::new();
    let mut parked: Vec<Parked<'_>> = Vec::new();
    let mut opened = 0u64;
    for i in 0..400u64 {
        let ctx = format!("seed {seed} op {i}");
        let what = churn(&db, &o, &mut m, &u, &mut snaps, &mut rng, i, &ctx);
        let ctx = format!("{ctx} ({what})");
        // Open one.
        if parked.len() < 3 && rng.chance(1, 3) {
            let snap = (!snaps.is_empty() && rng.chance(1, 2))
                .then(|| &snaps[rng.below(snaps.len() as u64) as usize]);
            let at = match snap {
                Some(s) => At::snap(s),
                None => At::latest(&db),
            };
            let (lo, hi) = check::rand_bounds(&mut rng, &u);
            let mut io = IterOptions::default();
            if let Some(s) = snap {
                io = io.snapshot(s);
            }
            io.lower_bound = lo.as_deref();
            io.upper_bound = hi.as_deref();
            let it = open_iter(&db, io, &mut parked, &ctx);
            let w = format!(
                "iterator #{opened} [{}, {}) at S={} (opened at op {i})",
                lo.as_deref().map_or_else(|| "-inf".into(), show),
                hi.as_deref().map_or_else(|| "inf".into(), show),
                at.seq
            );
            opened += 1;
            parked.push(Parked {
                it,
                c: Cursor::new(m.bounded(at.seq, lo.as_deref(), hi.as_deref()), lo.clone()),
                what: w,
                steps: 0,
            });
        }
        // Step each a few times.
        for p in &mut parked {
            for _ in 0..1 + rng.below(4) {
                let st = rand_step(&mut rng, &u);
                let c = format!("{ctx}: {} step {}", p.what, p.steps);
                p.steps += 1;
                st.apply(&mut p.it, &mut p.c, &c);
            }
        }
        // Retire one.
        if !parked.is_empty() && rng.chance(1, 5) {
            let j = rng.below(parked.len() as u64) as usize;
            parked.remove(j);
        }
    }
    drop(parked);
    check::walks(
        &db,
        &m,
        At::latest(&db),
        None,
        None,
        &format!("seed {seed}: end"),
    );
}

/// `rev_diff`'s new function: reverse equals reversed forward with range
/// deletes, at the latest sequence and every live snapshot.
pub fn reverse_walks(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x049d_4e70);
    let o = options(seed, &mut rng);
    let db = open_ok(&SimFs::new(), &o, &format!("seed {seed}"));
    let u = ops::universe(&mut rng);
    let mut m = Model::default();
    let mut snaps: Vec<Snapshot> = Vec::new();
    for i in 0..400u64 {
        let ctx = format!("seed {seed} op {i}");
        let what = churn(&db, &o, &mut m, &u, &mut snaps, &mut rng, i, &ctx);
        if i % 4 != 3 {
            continue;
        }
        let ctx = format!("{ctx} ({what})");
        let mut ats = vec![At::latest(&db)];
        ats.extend(snaps.iter().map(At::snap));
        for at in ats {
            for _ in 0..2 {
                let (lo, hi) = check::rand_bounds(&mut rng, &u);
                check::walks(&db, &m, at, lo.as_deref(), hi.as_deref(), &ctx);
            }
            check::random_walk(&db, &m, at, &u, &mut rng, 16, &ctx);
        }
    }
}
