//! Slice 048a, acceptance §6.3: **differential** test of `Db::iter`
//! against a versioned `BTreeMap` model.
//!
//! Each seed runs a random workload of puts, deletes, batches, flushes,
//! compactions (`compact`, `compact_all`, `Manual` steps), snapshots
//! opened and closed, and memtable switches (a 32 KiB memtable). Iterators
//! are opened at random points, at the latest seq or at a live snapshot,
//! with random bounds, and walked by random `seek` / `seek_to_first` /
//! `next` sequences; up to three are parked across later writes, flushes
//! and compactions (and the snapshot they read at may be dropped while
//! they live: an iterator registers none). Every observation (`valid`,
//! `key`, `value`) must equal the model at the iterator's seq.
//!
//! Variations, drawn per seed: `Inline` or `Manual`; the block cache off,
//! 8 MiB, or 8 pages; key lengths 0..=24 and 1,024, keys that tie on their
//! first 8 and 16 bytes, `FF` runs; a hot key written hundreds of times
//! under a snapshot, so its versions span key pages (`CONT_NEXT` chains);
//! tombstones at every level (deletes before flushes and compactions).
//! `GLUON_SIMD=scalar` runs in a child process
//! ([`scalar_simd_child`]); this process runs the native level.
//!
//! **The reader cap (ruling B2):** parked iterators hold retired
//! memtables (32 KiB memtables, `max_imms` 2), so `Db::iter` may refuse
//! with `OverBudget` once what readers hold reaches the memtables share.
//! Every `Db::iter` here goes through [`open_iter`]: on `OverBudget` at
//! least one iterator must be parked (or, in `Manual`, sealed memtables be
//! held); it drops the oldest parked iterator (or, with none parked, runs
//! the pending `Manual` work) and retries. Once nothing is parked the
//! retry must succeed. The events are counted and printed per seed; any
//! other error fails the seed.
//!
//! **`scan` equals the iterator:** at random points, `Db::scan_at(snap,
//! start, end, n)` equals the first `n` pairs of `iter(lower = start,
//! upper = end)` at the same snapshot after `seek_to_first`.
//!
//! Seeds: `GLUON_ITER_DIFF_SEEDS` (default 50; Medium 1,000),
//! `GLUON_ITER_DIFF_SEED=n` replays one. A failure names its seed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test iter_diff`.

mod bg_util;
mod iter_util;
mod rdel_e2e_util;

use std::ops::Bound;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, DbIter, Error, IterOptions, Options, Snapshot, WriteBatch};

use bg_util::{panic_text, seeds};
use iter_util::*;

const OPS: u64 = 1000;
const MAX_PARKED: usize = 3;
const MAX_SNAPSHOTS: usize = 4;

fn for_each_seed(default: u64, f: impl Fn(u64)) {
    for seed in seeds("GLUON_ITER_DIFF_SEEDS", "GLUON_ITER_DIFF_SEED", default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_ITER_DIFF_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Keys and values

fn rand_bytes(rng: &mut SimRng, n: usize, alphabet: &[u8]) -> Vec<u8> {
    (0..n)
        .map(|_| alphabet[rng.below(alphabet.len() as u64) as usize])
        .collect()
}

/// The keys a seed draws from: the empty key; short keys over a small
/// alphabet with `00` and `FF`; families that tie on 8 and 16 bytes;
/// `FF` runs; 1,024-byte keys; the hot key.
fn universe(rng: &mut SimRng) -> Vec<Vec<u8>> {
    const ALPHA: &[u8] = &[0x00, 0x01, b'a', b'b', b'm', 0xFE, 0xFF];
    let mut u = vec![
        Vec::new(),
        vec![0x00],
        vec![0xFF],
        vec![0xFF; 8],
        vec![0xFF; 24],
    ];
    for _ in 0..60 {
        let n = 1 + rng.below(24) as usize;
        u.push(rand_bytes(rng, n, ALPHA));
    }
    for tie in [8usize, 16] {
        let head = rand_bytes(rng, tie, ALPHA);
        for _ in 0..12 {
            let mut k = head.clone();
            let n = rng.below(9) as usize;
            k.extend(rand_bytes(rng, n, ALPHA));
            u.push(k);
        }
    }
    for last in [0x00u8, 0x7F, 0xFE, 0xFF] {
        let mut k = vec![0xFF; 1024];
        k[1023] = last;
        u.push(k);
        let mut k = vec![b'L'; 1024];
        k[1023] = last;
        u.push(k);
    }
    u.push(hot_key());
    u.sort();
    u.dedup();
    u
}

fn hot_key() -> Vec<u8> {
    b"hot/key/with/many/versions".to_vec()
}

fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(40) {
        0 => 0,
        1 => 65_537,
        2..=6 => 300 + rng.below(1500) as usize,
        _ => 1 + rng.below(100) as usize,
    };
    let b = rng.next_u64() as u8;
    (0..n).map(|i| b.wrapping_add(i as u8)).collect()
}

// ---------------------------------------------------------------------------
// Parked iterators

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pos {
    Unpositioned,
    At(usize),
    End,
}

struct Parked<'a> {
    it: DbIter<'a>,
    /// The model at the iterator's seq, within its bounds.
    want: Pairs,
    lo: Option<Vec<u8>>,
    seq: Seq,
    pos: Pos,
    name: String,
}

impl Parked<'_> {
    fn check(&self, after: &str) {
        let ctx = format!("{} (seq {}), after {after}", self.name, self.seq);
        match self.pos {
            Pos::At(i) => {
                let (k, v) = &self.want[i];
                assert!(
                    self.it.valid(),
                    "{ctx}: invalid, want {} (pair {i} of {})",
                    show(k),
                    self.want.len()
                );
                assert_eq!(
                    self.it.key(),
                    Some(k.as_slice()),
                    "{ctx}: key {:?}, want {} (pair {i})",
                    self.it.key().map(show),
                    show(k)
                );
                assert!(
                    self.it.value() == Some(v.as_slice()),
                    "{ctx}: value of {} is {:?} B, want {} B",
                    show(k),
                    self.it.value().map(<[u8]>::len),
                    v.len()
                );
            }
            Pos::Unpositioned | Pos::End => {
                assert!(
                    !self.it.valid(),
                    "{ctx}: valid at {:?}, want invalid ({:?})",
                    self.it.key().map(show),
                    self.pos
                );
                assert_eq!(self.it.key(), None, "{ctx}");
                assert_eq!(self.it.value(), None, "{ctx}");
            }
        }
    }

    fn seek(&mut self, k: &[u8]) {
        self.it
            .seek(k)
            .unwrap_or_else(|e| panic!("{}: seek {}: {e}", self.name, show(k)));
        let target = match &self.lo {
            Some(lo) if lo.as_slice() > k => lo.as_slice(),
            _ => k,
        };
        let i = self.want.partition_point(|(wk, _)| wk.as_slice() < target);
        self.pos = if i < self.want.len() {
            Pos::At(i)
        } else {
            Pos::End
        };
        self.check(&format!("seek {}", show(k)));
    }

    fn seek_to_first(&mut self) {
        self.it
            .seek_to_first()
            .unwrap_or_else(|e| panic!("{}: seek_to_first: {e}", self.name));
        self.pos = if self.want.is_empty() {
            Pos::End
        } else {
            Pos::At(0)
        };
        self.check("seek_to_first");
    }

    fn next(&mut self) {
        self.it
            .next()
            .unwrap_or_else(|e| panic!("{}: next: {e}", self.name));
        self.pos = match self.pos {
            Pos::At(i) if i + 1 < self.want.len() => Pos::At(i + 1),
            Pos::At(_) | Pos::End => Pos::End,
            Pos::Unpositioned => Pos::Unpositioned,
        };
        self.check("next");
    }
}

/// The model at `seq` with `lo <= key < hi`.
fn bounded(vm: &VModel, seq: Seq, lo: Option<&[u8]>, hi: Option<&[u8]>) -> Pairs {
    let lo_b = lo.map_or(Bound::Unbounded, Bound::Included);
    let hi_b = hi.map_or(Bound::Unbounded, Bound::Excluded);
    vm.at(seq)
        .range::<[u8], _>((lo_b, hi_b))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

// ---------------------------------------------------------------------------
// The reader cap

/// `Db::iter(io)`, handling the reader cap (ruling B2). On `OverBudget`:
/// at least one iterator is parked, or (`Manual`) sealed memtables are
/// held; the oldest parked iterator is dropped (or, with none parked, the
/// pending `Manual` work runs) and the call is retried. With nothing
/// parked and nothing sealed, `OverBudget` fails the seed, as does any
/// other error. `hits` counts the refusals.
fn open_iter<'a>(
    db: &'a Db,
    io: IterOptions<'_>,
    parked: &mut Vec<Parked<'a>>,
    mode: Background,
    hits: &mut u64,
    ctx: &str,
) -> DbIter<'a> {
    loop {
        match db.iter(io) {
            Ok(it) => return it,
            Err(Error::OverBudget(msg)) => {
                *hits += 1;
                let imms = db.shape().imms;
                eprintln!(
                    "{ctx}: OverBudget #{hits} with {} parked, {imms} sealed: {msg}",
                    parked.len()
                );
                if !parked.is_empty() {
                    // Pushed in creation order: index 0 is the oldest.
                    drop(parked.remove(0));
                } else if mode == Background::Manual && imms > 0 {
                    drain(db, ctx);
                    assert_eq!(
                        db.shape().imms,
                        0,
                        "{ctx}: OverBudget: draining left sealed memtables"
                    );
                } else {
                    panic!(
                        "{ctx}: Db::iter: OverBudget with no iterator parked and no sealed                          memtable held ({mode:?}): {msg}"
                    );
                }
            }
            Err(e) => panic!("{ctx}: Db::iter: {e}"),
        }
    }
}

// ---------------------------------------------------------------------------
// One seed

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

fn run_seed(seed: u64) {
    let mut rng = SimRng::new(seed ^ 0x048A_D1FF);
    let (o, mode, cache) = options(seed, &mut rng);
    let u = universe(&mut rng);
    let sim = SimFs::new();
    let db = open_on(Arc::new(sim.clone()), &o, &format!("seed {seed}"));
    let mut vm = VModel::default();
    let mut last: Seq = 0;
    let mut snaps: Vec<Snapshot> = Vec::new();
    let mut parked: Vec<Parked<'_>> = Vec::new();
    let mut opened = 0u64;
    let mut over_budget = 0u64;
    let key = |rng: &mut SimRng| u[rng.below(u.len() as u64) as usize].clone();
    for op in 0..OPS {
        let ctx = format!("seed {seed} ({mode:?}, cache {cache}), op {op}");
        if mode == Background::Manual && db.shape().imms >= 1 {
            drain(&db, &ctx);
        }
        match rng.below(100) {
            0..=29 => {
                let (k, v) = (key(&mut rng), rand_value(&mut rng));
                last = db.put(&k, &v).unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
                vm.put(&k, &v, last);
            }
            30..=39 => {
                let k = key(&mut rng);
                last = db
                    .delete(&k)
                    .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
                vm.del(&k, last);
            }
            40..=44 => {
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
            45..=46 => {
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
            47..=51 => db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}")),
            52..=54 => db
                .compact()
                .unwrap_or_else(|e| panic!("{ctx}: compact: {e}")),
            55 => db
                .compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}")),
            56..=57 => {
                if mode == Background::Manual {
                    drain(&db, &ctx);
                }
            }
            58..=60 => {
                if snaps.len() < MAX_SNAPSHOTS {
                    snaps.push(db.snapshot());
                }
            }
            61..=63 => {
                if !snaps.is_empty() {
                    let i = rng.below(snaps.len() as u64) as usize;
                    snaps.swap_remove(i);
                }
            }
            64..=73 => {
                // Open an iterator; park it, or walk it whole and drop it.
                let snap = (!snaps.is_empty() && rng.chance(1, 2))
                    .then(|| &snaps[rng.below(snaps.len() as u64) as usize]);
                let seq = snap.map_or(last, Snapshot::seq);
                let mut lo = rng.chance(1, 3).then(|| key(&mut rng));
                let mut hi = rng.chance(1, 3).then(|| key(&mut rng));
                if let (Some(l), Some(h)) = (&lo, &hi)
                    && l >= h
                {
                    if rng.chance(1, 2) {
                        lo = None;
                    } else {
                        hi = None;
                    }
                }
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
                let it = open_iter(&db, io, &mut parked, mode, &mut over_budget, &ctx);
                let want = bounded(&vm, seq, lo.as_deref(), hi.as_deref());
                opened += 1;
                let mut p = Parked {
                    it,
                    want,
                    lo,
                    seq,
                    pos: Pos::Unpositioned,
                    name: format!("{ctx}: iterator {opened}"),
                };
                p.check("creation");
                if parked.len() < MAX_PARKED && rng.chance(2, 3) {
                    parked.push(p);
                } else {
                    let got =
                        walk_all(&mut p.it).unwrap_or_else(|e| panic!("{}: walk: {e}", p.name));
                    assert_pairs(&got, &p.want, &format!("{}: full walk", p.name));
                }
            }
            74..=89 => {
                // Step a parked iterator.
                if !parked.is_empty() {
                    let i = rng.below(parked.len() as u64) as usize;
                    let p = &mut parked[i];
                    for _ in 0..1 + rng.below(6) {
                        match rng.below(10) {
                            0..=2 => {
                                let k = if rng.chance(1, 4) {
                                    let n = rng.below(26) as usize;
                                    rand_bytes(&mut rng, n, &[0x00, b'a', b'h', 0xFF])
                                } else {
                                    key(&mut rng)
                                };
                                p.seek(&k);
                            }
                            3 => p.seek_to_first(),
                            _ => {
                                for _ in 0..1 + rng.below(20) {
                                    p.next();
                                }
                            }
                        }
                    }
                }
            }
            90..=93 => {
                if !parked.is_empty() {
                    let i = rng.below(parked.len() as u64) as usize;
                    let mut p = parked.swap_remove(i);
                    if rng.chance(1, 2) {
                        let got =
                            walk_all(&mut p.it).unwrap_or_else(|e| panic!("{}: walk: {e}", p.name));
                        assert_pairs(&got, &p.want, &format!("{}: walk before drop", p.name));
                    }
                }
            }
            _ => scan_equals_iter(
                &db,
                &vm,
                &snaps,
                &mut parked,
                mode,
                &mut over_budget,
                &u,
                &mut rng,
                &ctx,
            ),
        }
    }
    for mut p in parked.drain(..) {
        let got = walk_all(&mut p.it).unwrap_or_else(|e| panic!("{}: final walk: {e}", p.name));
        assert_pairs(&got, &p.want, &format!("{}: final walk", p.name));
    }
    drop(snaps);
    let ctx = format!("seed {seed} ({mode:?}, cache {cache}): final state");
    let mut it = open_iter(
        &db,
        IterOptions::default(),
        &mut parked,
        mode,
        &mut over_budget,
        &ctx,
    );
    let got = walk_all(&mut it).unwrap_or_else(|e| panic!("{ctx}: walk: {e}"));
    drop(it);
    drop(parked);
    eprintln!("seed {seed} ({mode:?}, cache {cache}): {over_budget} OverBudget events");
    assert_pairs(
        &got,
        &pairs(&vm.at(last)),
        &format!("seed {seed}: final state"),
    );
    db.close().unwrap();
}

/// `Db::scan_at(snap, start, end, n)` equals the first `n` pairs of an
/// iterator with `lower = start`, `upper = end` at the same snapshot.
#[allow(clippy::too_many_arguments)]
fn scan_equals_iter<'a>(
    db: &'a Db,
    vm: &VModel,
    snaps: &[Snapshot],
    parked: &mut Vec<Parked<'a>>,
    mode: Background,
    hits: &mut u64,
    u: &[Vec<u8>],
    rng: &mut SimRng,
    ctx: &str,
) {
    let own;
    let snap = if snaps.is_empty() || rng.chance(1, 3) {
        own = db.snapshot();
        &own
    } else {
        &snaps[rng.below(snaps.len() as u64) as usize]
    };
    let start = if rng.chance(1, 4) {
        Vec::new()
    } else {
        u[rng.below(u.len() as u64) as usize].clone()
    };
    let end = rng
        .chance(1, 2)
        .then(|| u[rng.below(u.len() as u64) as usize].clone())
        .filter(|e| e > &start);
    let n = [1usize, 2, 10, 100, usize::MAX][rng.below(5) as usize];
    let ctx = format!(
        "{ctx}: scan_at(seq {}, {}, {:?}, {n})",
        snap.seq(),
        show(&start),
        end.as_deref().map(show)
    );
    let scanned = db
        .scan_at(snap, &start, end.as_deref(), n)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let mut io = IterOptions::default().snapshot(snap).lower_bound(&start);
    if let Some(e) = &end {
        io = io.upper_bound(e);
    }
    let mut it = open_iter(db, io, parked, mode, hits, &ctx);
    it.seek_to_first().unwrap();
    let mut got = Pairs::new();
    while it.valid() && got.len() < n {
        got.push((it.key().unwrap().to_vec(), it.value().unwrap().to_vec()));
        it.next().unwrap();
    }
    assert_pairs(&got, &scanned, &format!("{ctx}: the iterator against scan"));
    let want: Pairs = bounded(vm, snap.seq(), Some(&start), end.as_deref())
        .into_iter()
        .take(n)
        .collect();
    assert_pairs(&scanned, &want, &format!("{ctx}: scan against the model"));
}

// ---------------------------------------------------------------------------
// Tests

/// The differential in this process's SIMD level (native unless
/// `GLUON_SIMD` says otherwise).
#[test]
fn iterator_matches_the_model() {
    for_each_seed(50, run_seed);
}

/// Runs [`iterator_matches_the_model`] in a child process with
/// `GLUON_SIMD=scalar`, at 10 seeds (`GLUON_ITER_DIFF_CHILD_SEEDS`).
#[test]
fn scalar_simd_child() {
    if std::env::var("GLUON_SIMD").is_ok() {
        return; // Already a child (or a run pinned to one level).
    }
    let n = std::env::var("GLUON_ITER_DIFF_CHILD_SEEDS").unwrap_or_else(|_| "10".into());
    let exe = std::env::current_exe().unwrap();
    let out = Command::new(exe)
        .args([
            "iterator_matches_the_model",
            "--exact",
            "--nocapture",
            "--test-threads=1",
        ])
        .env("GLUON_SIMD", "scalar")
        .env("GLUON_ITER_DIFF_SEEDS", &n)
        .env_remove("GLUON_ITER_DIFF_SEED")
        .output()
        .unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "the GLUON_SIMD=scalar child failed ({}):\n{text}",
        out.status
    );
}

// ---------------------------------------------------------------------------
// Slice 049d §4.2: range deletes (new function only; the workload lives in
// `rdel_e2e_util::iters`).

/// §4.2: parked iterators across range deletes, flushes and compactions
/// whose inputs carry fragments, stepped both ways; every observation
/// equals the model at the iterator's sequence. Seeds as
/// [`iterator_matches_the_model`].
#[test]
fn iterator_with_range_deletes_matches_the_model() {
    for_each_seed(50, rdel_e2e_util::iters::parked_iterators);
}
