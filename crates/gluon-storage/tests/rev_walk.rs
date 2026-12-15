//! Slice 048b, acceptance §4.2: **random walks with direction switches**
//! (`the design notes`), plus the fixed
//! behaviour of §2 in reverse.
//!
//! Each seed runs a random workload of puts, deletes, batches, flushes,
//! compactions (`compact`, `compact_all`, `Manual` steps), snapshots
//! opened and closed, and memtable switches (a 32 KiB memtable).
//! Iterators are opened at random points, at the latest seq or at a live
//! snapshot, with random bounds, and up to three are parked across later
//! writes, flushes and compactions. Each is walked by random sequences of
//! `seek`, `seek_for_prev`, `seek_to_first`, `seek_to_last`, `next` and
//! `prev`, and every observation (`valid`, `key`, `value`) must equal a
//! model cursor over the visible sorted map at the iterator's seq
//! (`rev_util::ModelCursor`).
//!
//! The walks are weighted to switch direction (each step after the first
//! goes the other way two times in three):
//!
//! - at the first and the last key in bounds (`seek_to_first` then
//!   `prev`, `seek_to_last` then `next`, and one step in before the
//!   switch);
//! - right after each seek kind;
//! - on a key with versions in three sources (`tri`: written, compacted to
//!   a deeper level, written and flushed to L0, written again into the
//!   memtable);
//! - on a key whose newest version is a tombstone in a newer source
//!   (`tomb`: written and compacted, then deleted in the memtable or in a
//!   flushed L0 table).
//!
//! Variations per seed: `Inline` or `Manual`; the block cache off, 8 MiB
//! or 8 pages; the 048a key universe (empty key, `00`/`FF` keys, 8- and
//! 16-byte prefix ties, `FF` runs, 1,024-byte keys) and its values
//! (inline, run and large).
//!
//! **The reader cap (048a ruling B2)** is handled as in `iter_diff`: on
//! `OverBudget`, the oldest parked iterator is dropped (or the pending
//! `Manual` work runs) and the call is retried.
//!
//! Seeds: `GLUON_REV_WALK_SEEDS` (default 50; Medium 1,000),
//! `GLUON_REV_WALK_SEED=n` replays one. A failure names its seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_walk`.

mod bg_util;
mod iter_util;
mod rev_util;

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, DbIter, Error, IterOptions, Options, Snapshot, WriteBatch};

use bg_util::{panic_text, seeds};
use iter_util::*;
use rev_util::*;

const OPS: u64 = 800;
const MAX_PARKED: usize = 3;
const MAX_SNAPSHOTS: usize = 4;

fn for_each_seed(default: u64, f: impl Fn(u64)) {
    for seed in seeds("GLUON_REV_WALK_SEEDS", "GLUON_REV_WALK_SEED", default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_REV_WALK_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

const TRI: &[u8] = b"m/tri";
const TOMB: &[u8] = b"m/tomb";

struct Parked<'a> {
    it: DbIter<'a>,
    m: ModelCursor,
    seq: Seq,
    name: String,
}

/// `Db::iter(io)`, handling the reader cap as `iter_diff` does.
fn open_iter<'a>(
    db: &'a Db,
    io: IterOptions<'_>,
    parked: &mut Vec<Parked<'a>>,
    mode: Background,
    ctx: &str,
) -> DbIter<'a> {
    loop {
        match db.iter(io) {
            Ok(it) => return it,
            Err(Error::OverBudget(msg)) => {
                let imms = db.shape().imms;
                if !parked.is_empty() {
                    drop(parked.remove(0));
                } else if mode == Background::Manual && imms > 0 {
                    drain(db, ctx);
                } else {
                    panic!("{ctx}: Db::iter: OverBudget with nothing parked ({mode:?}): {msg}");
                }
            }
            Err(e) => panic!("{ctx}: Db::iter: {e}"),
        }
    }
}

fn options(seed: u64, rng: &mut SimRng) -> (Options, Background, u64) {
    let mode = if seed.is_multiple_of(2) {
        Background::Inline
    } else {
        Background::Manual
    };
    let cache = [0u64, 8 << 20, 8 * 4096][(seed / 2 % 3) as usize];
    let mut o = pin_opts(mode);
    o.memtable_bytes = 32 << 10;
    o.table_bytes = 64 << 10;
    o.l0_compaction_trigger = 2 + rng.below(3) as usize;
    o.level_base_bytes = 128 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = cache;
    o.max_imms = 2;
    o.l0_stop_trigger = 64;
    (o, mode, cache)
}

/// One walk: a start chosen to set up a switch, then up to six steps that
/// switch direction two times in three.
fn walk_plan(rng: &mut SimRng, u: &[Vec<u8>], m: &ModelCursor) -> Vec<Step> {
    let mut steps = Vec::new();
    let special = |rng: &mut SimRng| -> Vec<u8> {
        match rng.below(4) {
            0 => TRI.to_vec(),
            1 => TOMB.to_vec(),
            2 => m.want.first().map_or_else(Vec::new, |p| p.0.clone()),
            _ => m.want.last().map_or_else(|| vec![0xFF], |p| p.0.clone()),
        }
    };
    let mut forward = match rng.below(8) {
        0 => {
            steps.push(Step::SeekToFirst);
            if rng.chance(1, 2) {
                steps.push(Step::Next);
            }
            false
        }
        1 => {
            steps.push(Step::SeekToLast);
            if rng.chance(1, 2) {
                steps.push(Step::Prev);
            }
            true
        }
        2 => {
            steps.push(Step::Seek(probe(rng, u)));
            false
        }
        3 => {
            steps.push(Step::SeekForPrev(probe(rng, u)));
            true
        }
        4 => {
            steps.push(Step::Seek(special(rng)));
            rng.chance(1, 3)
        }
        5 => {
            steps.push(Step::SeekForPrev(special(rng)));
            !rng.chance(1, 3)
        }
        6 => {
            // A run one way, then the switch.
            steps.push(Step::Seek(probe(rng, u)));
            for _ in 0..1 + rng.below(12) {
                steps.push(Step::Next);
            }
            false
        }
        _ => {
            steps.push(Step::SeekForPrev(probe(rng, u)));
            for _ in 0..1 + rng.below(12) {
                steps.push(Step::Prev);
            }
            true
        }
    };
    for _ in 0..1 + rng.below(6) {
        if !rng.chance(1, 3) {
            forward = !forward;
        }
        steps.push(if forward { Step::Next } else { Step::Prev });
    }
    steps
}

fn run_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x048B_3A1C);
    let (o, mode, cache) = options(seed, &mut rng);
    let mut u = universe(&mut rng);
    u.extend([TRI.to_vec(), TOMB.to_vec()]);
    u.sort();
    u.dedup();
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &o, &format!("seed {seed}"));
    let mut vm = VModel::default();
    let mut last: Seq = 0;
    let mut snaps: Vec<Snapshot> = Vec::new();
    let mut parked: Vec<Parked<'_>> = Vec::new();
    let mut opened = 0u64;
    let key = |rng: &mut SimRng| u[rng.below(u.len() as u64) as usize].clone();
    for op in 0..OPS {
        let ctx = format!("seed {seed} ({mode:?}, cache {cache}), op {op}");
        if mode == Background::Manual && db.shape().imms >= 1 {
            drain(&db, &ctx);
        }
        match rng.below(100) {
            0..=24 => {
                let (k, v) = (key(&mut rng), rand_value(&mut rng));
                last = db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                vm.put(&k, &v, last);
            }
            25..=32 => {
                let k = key(&mut rng);
                last = db
                    .delete(&k)
                    .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
                vm.del(&k, last);
            }
            33..=36 => {
                let mut b = WriteBatch::new();
                let mut ops = Vec::new();
                for _ in 0..1 + rng.below(8) {
                    let k = key(&mut rng);
                    if rng.chance(1, 4) {
                        b.delete(&k);
                        ops.push((k, None));
                    } else {
                        let v = rand_value(&mut rng);
                        b.put(&k, &v);
                        ops.push((k, Some(v)));
                    }
                }
                last = db
                    .write(&b, false)
                    .unwrap_or_else(|e| panic!("{ctx}: batch: {e}"));
                let first = last + 1 - ops.len() as u64;
                for (i, (k, v)) in ops.iter().enumerate() {
                    match v {
                        Some(v) => vm.put(k, v, first + i as u64),
                        None => vm.del(k, first + i as u64),
                    }
                }
            }
            37 => {
                // The hot key under a snapshot: its versions span key pages.
                if snaps.len() < MAX_SNAPSHOTS {
                    snaps.push(db.snapshot());
                }
                for i in 0..300 {
                    let v = format!("hot-{op}-{i:04}").into_bytes();
                    last = db.put(&hot_key(), &v).unwrap();
                    vm.put(&hot_key(), &v, last);
                    if mode == Background::Manual && db.shape().imms >= 1 {
                        drain(&db, &ctx);
                    }
                }
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            38..=39 => {
                // `tri` in three sources: a deeper level, L0, the memtable.
                for (i, step) in ["compact_all", "flush", "memtable"].iter().enumerate() {
                    let v = format!("tri-{op}-{i}").into_bytes();
                    last = db.put(TRI, &v).unwrap();
                    vm.put(TRI, &v, last);
                    match *step {
                        "compact_all" => db
                            .compact_all()
                            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}")),
                        "flush" => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
                        _ => {}
                    }
                    if mode == Background::Manual {
                        drain(&db, &ctx);
                    }
                }
            }
            40..=41 => {
                // `tomb`: a value in an older source, its tombstone newer.
                let v = format!("tomb-{op}").into_bytes();
                last = db.put(TOMB, &v).unwrap();
                vm.put(TOMB, &v, last);
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                if rng.chance(1, 2) {
                    db.compact()
                        .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
                }
                last = db.delete(TOMB).unwrap();
                vm.del(TOMB, last);
                if rng.chance(1, 2) {
                    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
                }
                if mode == Background::Manual {
                    drain(&db, &ctx);
                }
            }
            42..=45 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            46..=47 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            48 => db
                .compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}")),
            49..=50 => {
                if mode == Background::Manual {
                    drain(&db, &ctx);
                }
            }
            51..=53 => {
                if snaps.len() < MAX_SNAPSHOTS {
                    snaps.push(db.snapshot());
                }
            }
            54..=55 => {
                if !snaps.is_empty() {
                    let i = rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
            }
            56..=65 => {
                let snap = (!snaps.is_empty() && rng.chance(1, 2))
                    .then(|| &snaps[rng.below(snaps.len() as u64) as usize]);
                let seq = snap.map_or(last, Snapshot::seq);
                let (lo, hi) = rand_bounds(&mut rng, &u);
                let mut io = IterOptions::default();
                if let Some(s) = snap {
                    io = io.snapshot(s);
                }
                if let Some(l) = &lo {
                    io = io.lower_bound(l);
                }
                if let Some(h) = &hi {
                    io = io.upper_bound(h);
                }
                let it = open_iter(&db, io, &mut parked, mode, &ctx);
                opened += 1;
                let want = bounded(&vm, seq, lo.as_deref(), hi.as_deref());
                let name = format!(
                    "{ctx}: iterator {opened} (seq {seq}, bounds [{}, {}))",
                    p_show(&lo),
                    p_show(&hi)
                );
                let mut p = Parked {
                    it,
                    m: ModelCursor::new(want, lo.clone()),
                    seq,
                    name,
                };
                p.m.check(&p.it, &format!("{}: at creation", p.name));
                let plan = walk_plan(&mut rng, &u, &p.m);
                for (i, s) in plan.iter().enumerate() {
                    s.apply(&mut p.it, &mut p.m, &format!("{}: step {i}", p.name));
                }
                if parked.len() < MAX_PARKED && rng.chance(2, 3) {
                    parked.push(p);
                }
            }
            66..=89 => {
                // Walk a parked iterator (it was parked across the ops since).
                if !parked.is_empty() {
                    let i = rng.below(parked.len() as u64) as usize;
                    let p = &mut parked[i];
                    p.m.check(&p.it, &format!("{}: parked, at {op}", p.name));
                    for w in 0..1 + rng.below(3) {
                        let plan = walk_plan(&mut rng, &u, &p.m);
                        for (j, s) in plan.iter().enumerate() {
                            s.apply(
                                &mut p.it,
                                &mut p.m,
                                &format!("{}: at op {op}, walk {w}, step {j}", p.name),
                            );
                        }
                    }
                }
            }
            90..=93 => {
                if !parked.is_empty() {
                    let i = rng.below(parked.len() as u64) as usize;
                    let mut p = parked.swap_remove(i);
                    let got = walk_rev_all(&mut p.it)
                        .unwrap_or_else(|e| panic!("{}: reverse walk: {e}", p.name));
                    assert_pairs(
                        &got,
                        &reversed(&p.m.want),
                        &format!("{}: reverse walk before drop", p.name),
                    );
                }
            }
            _ => {
                if !parked.is_empty() {
                    let i = rng.below(parked.len() as u64) as usize;
                    let p = &mut parked[i];
                    let got = walk_all(&mut p.it)
                        .unwrap_or_else(|e| panic!("{}: forward walk: {e}", p.name));
                    assert_pairs(&got, &p.m.want, &format!("{}: forward walk", p.name));
                    p.m.pos = MPos::Invalid;
                }
            }
        }
    }
    for mut p in parked.drain(..) {
        let got = walk_rev_all(&mut p.it).unwrap_or_else(|e| panic!("{}: final walk: {e}", p.name));
        assert_pairs(
            &got,
            &reversed(&p.m.want),
            &format!("{}: final walk", p.name),
        );
        let _ = p.seq;
    }
    drop(snaps);
    db.close().unwrap();
}

fn p_show(k: &Option<Vec<u8>>) -> String {
    k.as_deref().map_or_else(|| "-".to_owned(), show)
}

// ---------------------------------------------------------------------------
// Tests

/// The random walks (see the module docs).
#[test]
fn walks_with_direction_switches_match_the_model() {
    for_each_seed(50, run_seed);
}

/// Direction switches move exactly one key (named; canary
/// `RevSwitchNoSkip`).
#[test]
fn switch_moves_one_key() {
    rev_util::named::switch_moves_one_key();
}

/// The newest visible version wins in reverse (named; canary
/// `RevKeepsOldest`).
#[test]
fn newest_visible_version_wins() {
    rev_util::named::newest_visible_version_wins();
}

/// A key in three sources (named; canary `RevMergeIgnoresSeq`).
#[test]
fn versions_in_three_sources() {
    rev_util::named::versions_in_three_sources();
}

/// A memtable-only reverse walk across refills (named; canary
/// `MemRevInclusive` at the engine level).
#[test]
fn memtable_reverse_walk_across_refills() {
    rev_util::named::memtable_reverse_walk_across_refills();
}

/// A lower and an upper bound.
type Bounds = (Option<Vec<u8>>, Option<Vec<u8>>);

// ---------------------------------------------------------------------------
// Fixed behaviour (§2)

fn small_store(cache: u64, ctx: &str) -> (Db, VModel, Seq) {
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim), &rev_util::named::opts(cache), ctx);
    let mut vm = VModel::default();
    let mut last = 0;
    let keys: Vec<Vec<u8>> = vec![
        Vec::new(),
        b"b".to_vec(),
        b"d".to_vec(),
        vec![b'L'; 1024],
        b"f".to_vec(),
        vec![0xFF; 8],
    ];
    for (i, k) in keys.iter().enumerate() {
        let v = format!("v{i}").into_bytes();
        last = db.put(k, &v).unwrap();
        vm.put(k, &v, last);
        if i == 2 {
            db.flush().unwrap();
        }
    }
    (db, vm, last)
}

/// An empty store; `prev` on an unpositioned iterator; `prev` from the
/// first key; `next` and `prev` on an exhausted iterator (either end);
/// `key` and `value` are `None` when invalid.
#[test]
fn reverse_basics() {
    for cache in [0, 8 << 20] {
        let ctx = format!("basics, cache {cache}");
        let db = open_on(Arc::new(SimFs::new()), &rev_util::named::opts(cache), &ctx);
        let mut it = db.iter(IterOptions::default()).unwrap();
        it.prev().expect("prev on an unpositioned iterator is Ok");
        assert!(!it.valid(), "{ctx}: prev on an unpositioned iterator");
        it.seek_to_last().unwrap();
        assert!(!it.valid(), "{ctx}: seek_to_last on an empty store");
        it.seek_for_prev(&[0xFF; 8]).unwrap();
        assert!(!it.valid(), "{ctx}: seek_for_prev on an empty store");
        it.prev().unwrap();
        assert!(!it.valid());
        drop(it);
        db.close().unwrap();

        let (db, vm, last) = small_store(cache, &ctx);
        let want = bounded(&vm, last, None, None);
        use Step::*;
        let plans: Vec<(&str, Vec<Step>)> = vec![
            ("unpositioned prev", vec![Prev, Prev, Next]),
            ("prev from the first", vec![SeekToFirst, Prev, Prev, Next]),
            ("next from the last", vec![SeekToLast, Next, Next, Prev]),
            (
                "seek_for_prev past all",
                vec![SeekForPrev(vec![0xFF; 9]), Prev, Next, Next],
            ),
            (
                "seek_for_prev before all",
                vec![SeekForPrev(Vec::new()), Prev, Next],
            ),
            (
                "seek_for_prev between",
                vec![SeekForPrev(b"c".to_vec()), Prev, Next, Next],
            ),
            (
                "seek_for_prev on a key",
                vec![SeekForPrev(b"d".to_vec()), Prev, Prev, Prev],
            ),
            (
                "seek_for_prev a 1,024-byte key",
                vec![SeekForPrev(vec![b'L'; 1024]), Prev, Next, Next],
            ),
            (
                "seek_for_prev the empty key",
                vec![SeekForPrev(Vec::new()), Next, Prev],
            ),
            (
                "seek_for_prev just below a 1,024-byte key",
                vec![SeekForPrev(vec![b'L'; 1023]), Next, Prev],
            ),
        ];
        for (name, steps) in plans {
            let mut it = db.iter(IterOptions::default()).unwrap();
            let mut m = ModelCursor::new(want.clone(), None);
            for (i, s) in steps.iter().enumerate() {
                s.apply(&mut it, &mut m, &format!("{ctx}, {name}, step {i}"));
            }
        }
        db.close().unwrap();
    }
}

/// Bounds in reverse: `seek_for_prev(k)` with `k >= upper_bound` lands on
/// the last key `< upper_bound`; a key equal to `upper_bound` is
/// excluded; `seek_to_last` the same; a result below `lower_bound` is
/// invalid; `prev` from the first key in bounds is invalid; the empty key
/// and 1,024-byte keys as bounds.
#[test]
fn reverse_bounds() {
    for cache in [0, 8 << 20] {
        let ctx = format!("bounds, cache {cache}");
        let (db, vm, last) = small_store(cache, &ctx);
        let bounds: Vec<Bounds> = vec![
            (None, Some(b"d".to_vec())),
            (Some(b"b".to_vec()), Some(b"f".to_vec())),
            (Some(b"c".to_vec()), None),
            (Some(Vec::new()), Some(vec![b'L'; 1024])),
            (Some(vec![b'L'; 1024]), Some(vec![0xFF; 8])),
            (None, Some(vec![0x00])),
            (Some(b"e".to_vec()), Some(b"e\x00".to_vec())),
        ];
        for (lo, hi) in &bounds {
            let name = format!("{ctx}, [{}, {})", p_show(lo), p_show(hi));
            let want = bounded(&vm, last, lo.as_deref(), hi.as_deref());
            let mut io = IterOptions::default();
            if let Some(l) = lo {
                io = io.lower_bound(l);
            }
            if let Some(h) = hi {
                io = io.upper_bound(h);
            }
            use Step::*;
            let mut probes: Vec<Vec<u8>> = vec![
                Vec::new(),
                b"a".to_vec(),
                b"b".to_vec(),
                b"d".to_vec(),
                b"e".to_vec(),
                vec![0xFF; 9],
            ];
            probes.extend(lo.iter().cloned());
            probes.extend(hi.iter().cloned());
            let mut it = db.iter(io).unwrap();
            let mut m = ModelCursor::new(want.clone(), lo.clone());
            SeekToLast.apply(&mut it, &mut m, &name);
            let got = rest_rev(&mut it).unwrap();
            assert_pairs(
                &got,
                &reversed(&want),
                &format!("{name}: seek_to_last then prev"),
            );
            for p in probes {
                let mut m = ModelCursor::new(want.clone(), lo.clone());
                for s in [SeekForPrev(p.clone()), Prev, Next, Next, Prev] {
                    s.apply(&mut it, &mut m, &format!("{name}, probe {}", show(&p)));
                }
                for s in [Seek(p.clone()), Prev, Prev, Next] {
                    s.apply(&mut it, &mut m, &format!("{name}, probe {}", show(&p)));
                }
            }
        }
        db.close().unwrap();
    }
}

/// An iterator created before a put, delete, flush, `compact_all` and
/// manifest-free churn returns its creation-time model in reverse; two
/// iterators at different seqs interleave in opposite directions.
#[test]
fn reverse_is_snapshot_consistent() {
    for cache in [0, 8 << 20] {
        let ctx = format!("snapshot consistency, cache {cache}");
        let (db, mut vm, last) = small_store(cache, &ctx);
        let before = bounded(&vm, last, None, None);
        let mut old = db.iter(IterOptions::default()).unwrap();
        old.seek_to_last().unwrap();
        let s = db.put(b"c", b"new").unwrap();
        vm.put(b"c", b"new", s);
        let s = db.delete(b"d").unwrap();
        vm.del(b"d", s);
        db.flush().unwrap();
        db.compact_all().unwrap();
        let s2 = db.put(b"g", b"newer").unwrap();
        vm.put(b"g", b"newer", s2);
        let after = bounded(&vm, s2, None, None);
        let mut new = db.iter(IterOptions::default()).unwrap();
        new.seek_to_first().unwrap();
        let (mut mo, mut mn) = (
            ModelCursor::new(before.clone(), None),
            ModelCursor::new(after.clone(), None),
        );
        mo.seek_to_last();
        mn.seek_to_first();
        for i in 0..before.len().max(after.len()) + 1 {
            Step::Prev.apply(&mut old, &mut mo, &format!("{ctx}: old, step {i}"));
            Step::Next.apply(&mut new, &mut mn, &format!("{ctx}: new, step {i}"));
        }
        let got = walk_rev_all(&mut old).unwrap();
        assert_pairs(&got, &reversed(&before), &format!("{ctx}: old iterator"));
        let got = walk_rev_all(&mut new).unwrap();
        assert_pairs(&got, &reversed(&after), &format!("{ctx}: new iterator"));
        drop((old, new));
        db.close().unwrap();
    }
}

/// An iterator moved to another thread mid reverse walk continues.
#[test]
fn a_reverse_walk_continues_on_another_thread() {
    let (db, vm, last) = small_store(8 << 20, "send");
    let want = bounded(&vm, last, None, None);
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_last().unwrap();
    it.prev().unwrap();
    let got = std::thread::scope(|s| s.spawn(move || rest_rev(&mut it).unwrap()).join().unwrap());
    let mut w = reversed(&want);
    w.remove(0);
    assert_pairs(&got, &w, "the rest of a reverse walk on another thread");
    db.close().unwrap();
}
