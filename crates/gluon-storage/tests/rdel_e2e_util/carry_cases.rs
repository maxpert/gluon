//! Range tombstones through a flush and through a compaction, which
//! carries them into its outputs: the named tests of
//! `tests/rdel_e2e_carry.rs`, shared with `tests/rdel_e2e_canary.rs`
//! (`ClipDropsPiece`, `CarryDropsFragments`, `BoundsIgnoreFragments`,
//! `FlushPruneIgnoresSnapshot`).
//!
//! Included by path beside `built.rs` and the range-delete format
//! utilities:
//!
//! ```ignore
//! #[path = "rdel_e2e_util/carry_cases.rs"]
//! mod carry_cases;
//! ```
//!
//! **The expected sections** are computed on plain data by the oracle
//! `rdel_util::oracle`, not by `range_del`: every input fragment's every
//! sequence is a raw tombstone; `Raw::fragments` is their canonical merge;
//! [`prune`] keeps per fragment every sequence above `oldest` and the
//! newest at or below it; [`canon`] joins touching equal lists; and
//! [`clip`] cuts at the outputs' cuts. Pruning composes with merging and
//! clipping with canonical joining, so a chain of compactions that ends in
//! one level gives the same union as one merge.
//!
//! **The bottom level.** A compaction into the bottom drops every
//! tombstone at or below `oldest` (nothing lies beneath it) and every
//! version a tombstone covers. [`expected_bottom`] is the list that
//! remains: per fragment, only the sequences above `oldest`. `carry_case`
//! compares with it (its snapshot half carries the deletes written above
//! the snapshot); `outputs_are_tag8_with_extended_bounds` and
//! `section_cap` hold a snapshot from the open, so every sequence is above
//! `oldest`; `entry_free_outputs` writes its fragments through the engine
//! above a snapshot. The refusal store ([`refusal_fixture`]) has its
//! snapshot below every delete, so nothing is dropped there and the carry
//! is refused.

#![allow(dead_code)]

use std::sync::Arc;
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::{Db, Error, Options};

use crate::built::{self, Spec, spec};
use crate::rdel_e2e_util::check::{self, At};
use crate::rdel_e2e_util::disk;
use crate::rdel_e2e_util::model::{Model, Op, show};
use crate::rdel_e2e_util::{open_ok, small, write};
use crate::rdel_fmt_util::section::extended;
use crate::rdel_fmt_util::store;
use crate::rdel_util::oracle::{Frag, Raw, Tomb, canon};

// ---------------------------------------------------------------------------
// Plain-data expectations

/// Every sequence of every fragment of `specs` as a raw tombstone.
pub fn tombs_of(specs: &[Spec]) -> Vec<Tomb> {
    let mut v = Vec::new();
    for s in specs {
        for f in &s.frags {
            for &q in &f.seqs {
                v.push(Tomb {
                    start: f.start.clone(),
                    end: f.end.clone(),
                    seq: q,
                });
            }
        }
    }
    v
}

/// The range ops of `m` above `after` as raw tombstones.
pub fn model_tombs(m: &Model, after: Seq) -> Vec<Tomb> {
    m.ranges()
        .iter()
        .filter(|r| r.seq > after)
        .map(|r| Tomb {
            start: r.start.clone(),
            end: r.end.clone(),
            seq: r.seq,
        })
        .collect()
}

/// Prune on plain data: per fragment, every sequence above `oldest` and
/// the newest at or below it.
pub fn prune(frags: &[Frag], oldest: Seq) -> Vec<Frag> {
    frags
        .iter()
        .filter_map(|f| {
            let above = f.seqs.iter().take_while(|&&q| q > oldest).count();
            let keep = if above < f.seqs.len() {
                above + 1
            } else {
                above
            };
            (keep > 0).then(|| Frag {
                start: f.start.clone(),
                end: f.end.clone(),
                seqs: f.seqs[..keep].to_vec(),
            })
        })
        .collect()
}

/// Clip on plain data: the parts of the fragments within `[lo, hi)`.
pub fn clip(frags: &[Frag], lo: Option<&[u8]>, hi: Option<&[u8]>) -> Vec<Frag> {
    frags
        .iter()
        .filter_map(|f| {
            let s = match lo {
                Some(l) if l > f.start.as_slice() => l.to_vec(),
                _ => f.start.clone(),
            };
            let e = match (f.end.as_deref(), hi) {
                (None, h) => h.map(<[u8]>::to_vec),
                (Some(e), None) => Some(e.to_vec()),
                (Some(e), Some(h)) => Some(e.min(h).to_vec()),
            };
            e.as_ref().is_none_or(|e| s < *e).then_some(Frag {
                start: s,
                end: e,
                seqs: f.seqs.clone(),
            })
        })
        .collect()
}

/// `canonical(prune(merge(tombs), oldest))`.
pub fn expected(tombs: &[Tomb], oldest: Seq) -> Vec<Frag> {
    let mut merged = Raw::new(tombs.to_vec()).fragments();
    for f in &mut merged {
        f.seqs.dedup();
    }
    canon(prune(&merged, oldest))
}

/// `canonical(prune(merge(tombs), oldest))` at the bottom, where nothing
/// lies beneath any fragment: per fragment, only the sequences above
/// `oldest`; a fragment left with none goes.
pub fn expected_bottom(tombs: &[Tomb], oldest: Seq) -> Vec<Frag> {
    let mut merged = Raw::new(tombs.to_vec()).fragments();
    for f in &mut merged {
        f.seqs.dedup();
        f.seqs.retain(|&q| q > oldest);
    }
    merged.retain(|f| !f.seqs.is_empty());
    canon(merged)
}

fn plain(d: Vec<disk::Frag>) -> Vec<Frag> {
    d.into_iter()
        .map(|f| Frag {
            start: f.start,
            end: f.end,
            seqs: f.seqs,
        })
        .collect()
}

/// One output as read back.
#[derive(Debug, Clone)]
pub struct Out {
    pub meta: TableMeta,
    pub frags: Vec<Frag>,
}

/// The output checks for the tables of `level` (which must hold every
/// table of the store), against `want` (the canonical, pruned merge):
///
/// - each output's section is `clip(want, cut[i-1], cut[i])` (the first
///   open below, the last open above; `cut[i]` is output `i+1`'s
///   smallest), and an output without a section has nothing there;
/// - the outputs' sections joined are `want` (so their `cover` equals the
///   inputs' at every key and every `S >= oldest`);
/// - each output with fragments is tag 8 with extended bounds (the
///   reference `extended`), its `rd_*` fields matching its section, and
///   `rd_covered = 0`; one without has `rd: None` and its point bounds;
/// - the bounds are disjoint (an exclusive `largest = c` and the next
///   `smallest >= c`);
/// - no output has neither entries nor fragments.
#[track_caller]
pub fn check_outputs(fs: &SimFs, level: usize, want: &[Frag], ctx: &str) -> Vec<Out> {
    let all = disk::tables(fs);
    assert!(
        all.iter().all(|(l, _)| *l == level),
        "{ctx}: every table at L{level}: {:?}",
        all.iter().map(|(l, t)| (*l, t.number)).collect::<Vec<_>>()
    );
    let outs: Vec<Out> = all
        .into_iter()
        .map(|(_, t)| {
            let frags = plain(disk::table_frags(fs, &t));
            Out { meta: t, frags }
        })
        .collect();
    let n = outs.len();
    let mut joined = Vec::new();
    for (i, o) in outs.iter().enumerate() {
        let t = &o.meta;
        let what = format!("{ctx}: output {i} of {n} (table {})", t.number);
        let lo = (i > 0).then(|| outs[i].meta.smallest.as_slice());
        let hi = outs.get(i + 1).map(|x| x.meta.smallest.as_slice());
        let piece = clip(want, lo, hi);
        assert!(
            o.frags == piece,
            "{what}: section\n  got  {:?}\n  want {:?} (clip of the pruned merge at [{}, {}))",
            o.frags,
            piece,
            lo.map_or_else(|| "-inf".into(), show),
            hi.map_or_else(|| "inf".into(), show)
        );
        joined.extend(o.frags.iter().cloned());
        assert!(
            t.entries > 0 || !o.frags.is_empty(),
            "{what}: an output with neither entries nor fragments"
        );
        let footer = disk::open_table(fs, t).footer().clone();
        assert_eq!(
            footer.entries, t.entries,
            "{what}: entries in the record and the footer"
        );
        match &t.rd {
            None => {
                assert!(o.frags.is_empty(), "{what}: a section, but a tag 7 record");
                assert_eq!(
                    (&t.smallest, &t.largest),
                    (&footer.smallest, &footer.largest),
                    "{what}: tag 7 with point bounds"
                );
            }
            Some(rd) => {
                assert!(!o.frags.is_empty(), "{what}: tag 8 with no section");
                let pts = (footer.entries > 0)
                    .then_some((footer.smallest.as_slice(), footer.largest.as_slice()));
                let (s, l, flags) = extended(pts, &o.frags);
                assert_eq!(
                    (show(&t.smallest), show(&t.largest), rd.bound_flags),
                    (show(&s), show(&l), flags),
                    "{what}: tag 8 extended bounds"
                );
                let seqs: Vec<Seq> = o
                    .frags
                    .iter()
                    .flat_map(|f| f.seqs.iter().copied())
                    .collect();
                assert_eq!(rd.fragments as usize, o.frags.len(), "{what}: rd_fragments");
                assert_eq!(
                    rd.min_seq,
                    *seqs.iter().min().unwrap(),
                    "{what}: rd_min_seq"
                );
                assert_eq!(
                    rd.max_seq,
                    *seqs.iter().max().unwrap(),
                    "{what}: rd_max_seq"
                );
                assert_eq!(rd.covered, 0, "{what}: rd_covered is 0");
            }
        }
        if let Some(next) = outs.get(i + 1) {
            let flags = t.rd.map_or(0, |r| r.bound_flags);
            let (l, s) = (&t.largest, &next.meta.smallest);
            let ok = match flags {
                0 => l < s,
                1 => l <= s,
                _ => false,
            };
            assert!(
                ok,
                "{what}: bounds not disjoint from the next output's: largest {} (flags {flags}), \
                 next smallest {}",
                show(l),
                show(s)
            );
        }
    }
    assert!(
        canon(joined.clone()) == want,
        "{ctx}: the outputs' sections joined\n  got  {:?}\n  want {want:?}",
        canon(joined)
    );
    outs
}

/// Options for the carry stores: `store::opts()` (no triggered compaction:
/// `compact_all` moves everything into L1 in one step) with small tables,
/// so the outputs are cut.
pub fn carry_opts(table_bytes: u64) -> Options {
    let mut o = store::opts();
    o.table_bytes = table_bytes;
    o
}

fn kk(n: u64) -> Vec<u8> {
    format!("k{n:04}").into_bytes()
}

fn vv(rng: &mut SimRng, n: u64) -> Vec<u8> {
    let len = 40 + rng.below(80) as usize;
    let mut v = format!("v{n:04}-").into_bytes();
    v.resize(len, b'.');
    v
}

/// 300 to 399 letters that hardly pack, so that a store of some hundred rows is cut
/// into outputs of 4 KiB.
fn noise(rng: &mut SimRng) -> Vec<u8> {
    let len = 300 + rng.below(100) as usize;
    (0..len).map(|_| b'!' + rng.below(90) as u8).collect()
}

/// Canonical fragments of `tombs`.
fn frags(tombs: &[Tomb]) -> Vec<crate::rdel_fmt_util::Frag> {
    Raw::new(tombs.to_vec()).fragments()
}

/// A random tombstone inside `[lo, hi)` (key numbers), or unbounded above
/// when `open`.
fn rand_tomb(rng: &mut SimRng, lo: u64, hi: u64, open: bool, seq: Seq) -> Tomb {
    let a = lo + rng.below(hi - lo);
    let b = a + 1 + rng.below(hi - a);
    let start = if a == lo && rng.chance(1, 8) && lo == 0 {
        Vec::new()
    } else {
        kk(a)
    };
    Tomb {
        start,
        end: if open && rng.chance(1, 3) {
            None
        } else {
            Some(kk(b))
        },
        seq,
    }
}

/// A seeded store: 2 to 4 disjoint L1 tables (older) and 1 to 3 L0
/// tables (newer, overlapping everything), each with entries and
/// fragments, the L0 fragments spanning the L1 tables' bounds. Keys
/// `k0000..k0999`.
pub fn rand_specs(rng: &mut SimRng) -> (Vec<Spec>, Seq) {
    let mut q: Seq = 1;
    let mut specs = Vec::new();
    let n1 = 2 + rng.below(3);
    let mut cuts: Vec<u64> = (0..n1 - 1).map(|_| 1 + rng.below(998)).collect();
    cuts.sort_unstable();
    cuts.dedup();
    let mut bounds = vec![0];
    bounds.extend(cuts);
    bounds.push(1000);
    for j in 0..bounds.len() - 1 {
        let (lo, hi) = (bounds[j], bounds[j + 1]);
        let last = j + 2 == bounds.len();
        let mut s = spec(1, 10 + j as u64);
        let mut keys: Vec<u64> = (0..5 + rng.below(30))
            .map(|_| lo + rng.below(hi - lo))
            .collect();
        keys.sort_unstable();
        keys.dedup();
        for k in keys {
            let v = noise(rng);
            s = s.put(&kk(k), q, &v);
            q += 1;
        }
        let mut tombs = Vec::new();
        for _ in 0..rng.below(4) {
            let t = rand_tomb(rng, lo, hi, last, q);
            q += 1;
            // Inside the slot: an end above `hi` is cut there.
            let t = match &t.end {
                Some(e) if *e > kk(hi) && !last => Tomb {
                    end: Some(kk(hi)),
                    ..t
                },
                _ => t,
            };
            tombs.push(t);
        }
        s.frags = frags(&tombs);
        specs.push(s);
    }
    for i in 0..1 + rng.below(3) {
        let mut s = spec(0, 50 + i);
        let mut keys: Vec<u64> = (0..5 + rng.below(30)).map(|_| rng.below(1000)).collect();
        keys.sort_unstable();
        keys.dedup();
        for k in keys {
            let v = noise(rng);
            s = s.put(&kk(k), q, &v);
            q += 1;
        }
        let mut tombs = Vec::new();
        for _ in 0..1 + rng.below(4) {
            tombs.push(rand_tomb(rng, 0, 1000, true, q));
            q += 1;
        }
        s.frags = frags(&tombs);
        specs.push(s);
    }
    (specs, q - 1)
}

/// The fixed store: two L1 tables and two L0 tables; an L0 fragment spans
/// every output cut; an unbounded one starts in the last L1 table.
pub fn fixed_specs(rng: &mut SimRng) -> (Vec<Spec>, Seq) {
    let mut q: Seq = 1;
    let mut l1a = spec(1, 10);
    for k in (0..500).step_by(5) {
        let v = noise(rng);
        l1a = l1a.put(&kk(k), q, &v);
        q += 1;
    }
    l1a = l1a.frag(&kk(100), Some(&kk(150)), &[q]);
    q += 1;
    let mut l1b = spec(1, 11);
    for k in (500..1000).step_by(5) {
        let v = noise(rng);
        l1b = l1b.put(&kk(k), q, &v);
        q += 1;
    }
    l1b = l1b.frag(&kk(600), Some(&kk(700)), &[q + 1, q]);
    q += 2;
    let mut l0a = spec(0, 50);
    for k in (2..1000).step_by(50) {
        let v = noise(rng);
        l0a = l0a.put(&kk(k), q, &v);
        q += 1;
    }
    l0a.frags = frags(&[
        Tomb {
            start: kk(50),
            end: Some(kk(950)),
            seq: q,
        },
        Tomb {
            start: kk(120),
            end: Some(kk(130)),
            seq: q + 1,
        },
    ]);
    q += 2;
    let mut l0b = spec(0, 51).put(&kk(3), q, b"l0b");
    q += 1;
    l0b.frags = frags(&[
        Tomb {
            start: kk(900),
            end: None,
            seq: q,
        },
        Tomb {
            start: kk(10),
            end: Some(kk(20)),
            seq: q + 1,
        },
    ]);
    q += 2;
    (vec![l1a, l1b, l0a, l0b], q - 1)
}

/// One carry case: opens the built store, optionally holds a snapshot
/// and writes range deletes and puts after it, runs `compact_all`, and
/// checks the outputs, the reads before and after, and a reopen. Returns how many
/// outputs start inside a fragment that the one before them ends with.
pub fn carry_case(
    specs: &[Spec],
    last: Seq,
    rng: &mut SimRng,
    with_snapshot: bool,
    ctx: &str,
) -> usize {
    let o = carry_opts(4096);
    let (fs, _) = built::store(specs, last);
    let db = store::open(&fs, o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut m = built::model(specs);
    let mut tombs = tombs_of(specs);
    let snap = with_snapshot.then(|| db.snapshot());
    if snap.is_some() {
        for i in 0..6u64 {
            let op = if i.is_multiple_of(2) {
                let t = rand_tomb(rng, 0, 1000, true, 0);
                Op::Range(t.start, t.end)
            } else {
                let k = rng.below(1000);
                Op::Put(kk(k), vv(rng, k))
            };
            write(&db, &mut m, &[op], false, ctx);
        }
        tombs.extend(model_tombs(&m, last));
    }
    let oldest = snap.as_ref().map_or(m.last, |s| s.seq());
    // The sections are checked first; the reads come after.
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    // The bottom, with nothing beneath: every tombstone at or below
    // `oldest` goes.
    let want = expected_bottom(&tombs, oldest);
    let outs = check_outputs(&fs, 1, &want, &format!("{ctx} (oldest {oldest})"));
    // A range delete over every key may leave nothing to write.
    let rows =
        !m.live(m.last).is_empty() || snap.as_ref().is_some_and(|s| !m.live(s.seq()).is_empty());
    assert_eq!(
        outs.is_empty(),
        !rows && want.is_empty(),
        "{ctx}: {} outputs, for rows: {rows}, for {} fragments",
        outs.len(),
        want.len()
    );
    check::full(
        &db,
        &m,
        At::latest(&db),
        &format!("{ctx}: after compact_all"),
    );
    if let Some(s) = &snap {
        check::full(
            &db,
            &m,
            At::snap(s),
            &format!("{ctx}: at the snapshot after compact_all"),
        );
    }
    drop(snap);
    drop(db);
    let db = store::open(&fs, o).unwrap_or_else(|e| panic!("{ctx}: reopen (check_version): {e}"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: reopened"));
    let ends = |w: &&[Out]| match (w[0].frags.last(), w[1].frags.first()) {
        (Some(a), Some(b)) => a.end.as_ref() == Some(&b.start) && a.seqs == b.seqs,
        _ => false,
    };
    outs.windows(2).filter(ends).count()
}

/// Test-made tag 8 tables at L0 and L1, compacted (`compact_all`, outputs
/// cut at 4 KiB); each output section is
/// `clip(canonical(prune(merge(inputs), oldest)), cut[i-1], cut[i])` with
/// every tombstone at or below `oldest` dropped at the bottom
/// ([`expected_bottom`]), and the union equals the inputs' (structurally,
/// hence `cover` at every key and `S >= oldest`). The fixed store, then
/// seeded ones (`GLUON_RDEL_SEEDS`, default 20), half of them with a
/// snapshot held and range deletes written above it.
pub fn compaction_carries_fragments() {
    let mut rng = SimRng::new(0x049d_ca00);
    let (specs, last) = fixed_specs(&mut rng);
    carry_case(&specs, last, &mut rng, false, "fixed store");
    let (specs, last) = fixed_specs(&mut rng);
    let held = carry_case(&specs, last, &mut rng, true, "fixed store, snapshot held");
    let cut = std::cell::Cell::new(held);
    let seeds = crate::rdel_e2e_util::seeds_or(20);
    crate::rdel_e2e_util::for_each_seed(
        "compaction_carries_fragments",
        "GLUON_RDEL_SEED",
        &seeds,
        |seed| {
            let mut rng = SimRng::new(seed ^ 0x049d_ca11);
            let (specs, last) = rand_specs(&mut rng);
            let held = seed % 2 == 1;
            cut.set(cut.get() + carry_case(&specs, last, &mut rng, held, &format!("seed {seed}")));
        },
    );
    assert!(
        seeds.len() < 20 || cut.get() >= 5,
        "fixture: only {} outputs start inside a fragment",
        cut.get()
    );
}

/// The outputs' records (the `BoundsIgnoreFragments` canary's case):
/// engine-made tables (flushes of puts and range deletes, one of them
/// tombstone-only) compacted; every output is tag 8 with extended bounds
/// where it has fragments, the bounds disjoint where a cut clips a
/// fragment, and the store reopens (`check_version`).
pub fn outputs_are_tag8_with_extended_bounds() {
    let mut o = carry_opts(4096);
    o.memtable_bytes = 1 << 20;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    // A snapshot from the open keeps every sequence above `oldest`, so the
    // outputs carry every fragment.
    let snap = db.snapshot();
    let mut m = Model::default();
    let mut rng = SimRng::new(0x049d_0b0b);
    for round in 0..3u64 {
        for i in 0..60u64 {
            let k = (i * 17 + round * 5) % 1000;
            write(
                &db,
                &mut m,
                &[Op::Put(kk(k), vv(&mut rng, k))],
                false,
                "put",
            );
        }
        let (a, b) = (round * 300, round * 300 + 250);
        write(
            &db,
            &mut m,
            &[Op::Range(kk(a), Some(kk(b)))],
            false,
            "range",
        );
        db.flush().unwrap();
    }
    // A tombstone-only flush; its fragment ends past every key.
    write(
        &db,
        &mut m,
        &[Op::Range(kk(990), Some(b"z".to_vec()))],
        false,
        "range",
    );
    db.flush().unwrap();
    for (l, t) in disk::tables(&fs) {
        assert_eq!(l, 0, "flushes only");
        assert!(
            t.rd.is_some(),
            "flushed table {} with a range delete is tag 8",
            t.number
        );
    }
    db.compact_all().unwrap();
    let want = expected(&model_tombs(&m, 0), snap.seq());
    let outs = check_outputs(&fs, 1, &want, "engine-made");
    assert!(
        outs.len() >= 2,
        "fixture: the outputs are cut: {}",
        outs.len()
    );
    assert_eq!(
        outs.last().unwrap().meta.largest,
        b"z".to_vec(),
        "the last output's largest is the fragment's end"
    );
    check::full(&db, &m, At::latest(&db), "after compact_all");
    check::full(
        &db,
        &m,
        At::snap(&snap),
        "after compact_all, at the snapshot",
    );
    drop(snap);
    drop(db);
    let db = open_ok(&fs, &o, "reopen");
    check::full(&db, &m, At::latest(&db), "reopened");
}

/// Entry-free outputs: (1) when every entry is dropped (point deletes over
/// older versions, at the bottom, below the snapshot) the one fragment
/// left is an entry-free tag 8 output; (2) when nothing at all is left, no
/// output is written; (3) a run of fragments between two point keys
/// passing `table_range_del_bytes` is written as entry-free outputs. The
/// fragments of (1) and (3) are written through the engine above a
/// snapshot taken at the open, so they stay at the bottom (a tombstone at
/// or below `oldest` would go).
pub fn entry_free_outputs() {
    // (1)
    let mut l1 = spec(1, 10);
    let mut l0 = spec(0, 50);
    for i in 0..10u64 {
        l1 = l1.put(&kk(i), 1 + i, b"old");
        l0 = l0.del(&kk(i), 20 + i);
    }
    let specs = [l1.clone(), l0];
    let (fs, _) = built::store(&specs, 120);
    let db = store::open(&fs, carry_opts(4096)).unwrap();
    let mut m = built::model(&specs);
    let snap = db.snapshot();
    write(
        &db,
        &mut m,
        &[Op::Range(b"x".to_vec(), Some(b"y".to_vec()))],
        false,
        "every entry dropped",
    );
    db.compact_all().unwrap();
    let outs = check_outputs(
        &fs,
        1,
        &expected(&model_tombs(&m, 0), snap.seq()),
        "every entry dropped",
    );
    assert_eq!(outs.len(), 1, "every entry dropped: one output");
    assert_eq!(
        outs[0].meta.entries, 0,
        "every entry dropped: the output is entry-free"
    );
    check::full(&db, &m, At::latest(&db), "every entry dropped");
    check::full(
        &db,
        &m,
        At::snap(&snap),
        "every entry dropped, at the snapshot",
    );
    drop(snap);
    drop(db);
    // (2)
    let mut l0 = spec(0, 50);
    for i in 0..10u64 {
        l0 = l0.del(&kk(i), 20 + i);
    }
    let specs = [l1, l0];
    let (fs, _) = built::store(&specs, 120);
    let db = store::open(&fs, carry_opts(4096)).unwrap();
    db.compact_all().unwrap();
    assert!(
        disk::tables(&fs).is_empty(),
        "nothing left: no output: {:?}",
        disk::tables(&fs)
    );
    drop(db);
    // (3)
    let l0 = spec(0, 50).put(b"a", 1, b"a").put(b"z", 2, b"z");
    let specs = [l0];
    let (fs, _) = built::store(&specs, 1000);
    let mut o = carry_opts(4096);
    o.table_range_del_bytes = 4096;
    let db = store::open(&fs, o).unwrap();
    let mut m = built::model(&specs);
    let snap = db.snapshot();
    for i in 0..400u64 {
        write(
            &db,
            &mut m,
            &[Op::Range(
                format!("m{i:04}a").into_bytes(),
                Some(format!("m{i:04}b").into_bytes()),
            )],
            false,
            "a run past the cap",
        );
    }
    let tombs = model_tombs(&m, 0);
    db.compact_all().unwrap();
    let outs = check_outputs(&fs, 1, &expected(&tombs, snap.seq()), "a run past the cap");
    assert!(
        outs.iter()
            .any(|o| o.meta.entries == 0 && !o.frags.is_empty()),
        "a run of fragments past the cap between a and z: entry-free outputs: {:?}",
        outs.iter()
            .map(|o| (o.meta.number, o.meta.entries, o.frags.len()))
            .collect::<Vec<_>>()
    );
    check::full(&db, &m, At::latest(&db), "a run past the cap");
    check::full(
        &db,
        &m,
        At::snap(&snap),
        "a run past the cap, at the snapshot",
    );
}

/// The section cap: with `table_range_del_bytes = 4 KiB`, no output
/// section's stream passes it, except one holding a single fragment whose
/// own record does (here a fragment of two 1,024-byte bounds and 300
/// sequences kept by a snapshot; reported, not split). The snapshot is
/// held from the open (so every sequence is above `oldest`).
/// `range_del_stats` reports each table's section bytes as on disk.
pub fn section_cap() {
    let mut o = carry_opts(64 << 10);
    o.table_range_del_bytes = 4096;
    o.memtable_bytes = 1 << 20;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    // The snapshot from the open, so every fragment stays at the bottom (a
    // tombstone at or below `oldest` would go).
    let snap = db.snapshot();
    let mut m = Model::default();
    let mut rng = SimRng::new(0x049d_cab0);
    for i in 0..300u64 {
        write(
            &db,
            &mut m,
            &[Op::Put(kk(i * 3), vv(&mut rng, i))],
            false,
            "put",
        );
        write(
            &db,
            &mut m,
            &[Op::Range(kk(i * 3 + 1), Some(kk(i * 3 + 2)))],
            false,
            "range",
        );
    }
    let big_s = vec![b'q'; 1024];
    let mut big_e = vec![b'q'; 1024];
    big_e[1023] = b'r';
    for _ in 0..300 {
        write(
            &db,
            &mut m,
            &[Op::Range(big_s.clone(), Some(big_e.clone()))],
            false,
            "big range",
        );
    }
    db.compact_all().unwrap();
    let oldest = snap.seq();
    let want = expected(&model_tombs(&m, 0), oldest);
    let outs = check_outputs(&fs, 1, &want, "section cap");
    let mut over = 0;
    for o in &outs {
        let bytes = disk::stream_bytes(
            &o.frags
                .iter()
                .map(|f| disk::Frag {
                    start: f.start.clone(),
                    end: f.end.clone(),
                    seqs: f.seqs.clone(),
                })
                .collect::<Vec<_>>(),
        );
        if bytes > 4096 {
            over += 1;
            assert_eq!(
                o.frags.len(),
                1,
                "table {}: section of {bytes} B over the 4 KiB cap with {} fragments",
                o.meta.number,
                o.frags.len()
            );
            eprintln!(
                "section cap: table {} holds one fragment of {bytes} B (over the cap alone)",
                o.meta.number
            );
        }
    }
    assert_eq!(
        over, 1,
        "fixture: the 300-sequence fragment is over the cap alone"
    );
    let stats = db.range_del_stats();
    for o in &outs {
        let s = stats
            .tables
            .iter()
            .find(|t| t.number == o.meta.number)
            .unwrap_or_else(|| panic!("range_del_stats lacks table {}", o.meta.number));
        let d: Vec<disk::Frag> = o
            .frags
            .iter()
            .map(|f| disk::Frag {
                start: f.start.clone(),
                end: f.end.clone(),
                seqs: f.seqs.clone(),
            })
            .collect();
        assert_eq!(
            s.section_bytes,
            disk::stream_bytes(&d),
            "table {}: section bytes",
            o.meta.number
        );
        assert_eq!(
            s.rd_fragments as usize,
            o.frags.len(),
            "table {}: rd_fragments",
            o.meta.number
        );
    }
    check::full(&db, &m, At::snap(&snap), "section cap, at the snapshot");
    check::full(&db, &m, At::latest(&db), "section cap");
}

fn check_all(
    db: &Db,
    m: &Model,
    s1: &gluon_storage::Snapshot,
    s2: &gluon_storage::Snapshot,
    what: &str,
) {
    let k3 = b"k03".as_slice();
    check::full(db, m, At::snap(s1), &format!("{what}: at S1"));
    check::full(db, m, At::snap(s2), &format!("{what}: at S2"));
    check::full(db, m, At::latest(db), &format!("{what}: latest"));
    assert_eq!(
        db.get_at(s2, k3).unwrap(),
        None,
        "{what}: k03 at S2 is dead by r1"
    );
    assert_eq!(
        db.get_at(s1, k3).unwrap().as_deref(),
        Some(&b"v3"[..]),
        "{what}: k03 at S1"
    );
}

/// Snapshots (the `FlushPruneIgnoresSnapshot` canary's case): a live
/// snapshot below a range delete keeps the lists it needs at flush and at
/// compaction, and reads its model before and after. `S1` sees every key;
/// `[k00, k10) @ r1` then `[k03, k06) @ r2` (nested); `S2` sits between
/// them, so at `S2` the keys of `[k03, k06)` are dead by `r1`, which a
/// flush pruning to the newest sequence would lose.
pub fn snapshots_keep_lists() {
    let mut o = small(Background::Inline);
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.memtable_bytes = 1 << 20;
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, "open");
    let mut m = Model::default();
    let k = |i: u64| format!("k{i:02}").into_bytes();
    for i in 0..10 {
        write(
            &db,
            &mut m,
            &[Op::Put(k(i), format!("v{i}").into_bytes())],
            false,
            "put",
        );
    }
    let s1 = db.snapshot();
    write(&db, &mut m, &[Op::Range(k(0), Some(k(10)))], false, "r1");
    let s2 = db.snapshot();
    write(&db, &mut m, &[Op::Range(k(3), Some(k(6)))], false, "r2");
    write(&db, &mut m, &[Op::Put(k(4), b"new".to_vec())], false, "put");
    check_all(&db, &m, &s1, &s2, "memtable");
    db.flush().unwrap();
    let want = expected(&model_tombs(&m, 0), s1.seq());
    let l0: Vec<_> = disk::tables(&fs);
    assert_eq!(l0.len(), 1, "one L0 table");
    let got = plain(disk::table_frags(&fs, &l0[0].1));
    assert!(
        got == want,
        "the flushed section keeps what S1 needs\n  got  {got:?}\n  want {want:?}"
    );
    check_all(&db, &m, &s1, &s2, "after the flush");
    // A second memtable with a range delete, then a compaction of both.
    write(&db, &mut m, &[Op::Range(k(5), Some(k(8)))], false, "r3");
    db.flush().unwrap();
    db.compact_all().unwrap();
    let want = expected(&model_tombs(&m, 0), s1.seq());
    check_outputs(&fs, 1, &want, "after compact_all with S1 held");
    check_all(&db, &m, &s1, &s2, "after compact_all");
    drop(db);
}

// `rdel_gc_drop::gc_drops_covered_versions` checks what a compaction drops
// from this fixture.

// ---------------------------------------------------------------------------
// The carry's `TooLarge`

/// The hang guard of a call that must not block.
pub const WATCHDOG: Duration = Duration::from_secs(60);

/// Runs `f` on its own thread and waits for its result at most
/// [`WATCHDOG`] (a condition wait, not a sleep): a call that blocks fails
/// the test with `what`.
pub fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = channel();
    // `()` without the cfg: nothing to carry.
    #[allow(clippy::let_unit_value)]
    let p = crate::rdel_e2e_util::ec::planted();
    std::thread::Builder::new()
        .name(format!("watched: {what}"))
        .spawn(move || {
            crate::rdel_e2e_util::ec::plant(p);
            let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)));
        })
        .unwrap();
    match rx.recv_timeout(WATCHDOG) {
        Ok(Ok(v)) => v,
        Ok(Err(e)) => panic!("{what}: {}", crate::rdel_e2e_util::panic_text(&*e)),
        Err(RecvTimeoutError::Timeout) => panic!("{what}: blocked for {WATCHDOG:?} (a hang)"),
        Err(RecvTimeoutError::Disconnected) => panic!("{what}: the thread vanished"),
    }
}

/// The refusal's store: a snapshot held; `F` identical deletes of
/// `[a, z)` and `M` single-key deletes inside it flushed to one L0 table,
/// about `2·F·M` sequences (1.8 MB); one more delete of `[a, z)` flushed
/// to a second. A compaction has room for 2.9 MB (the background share less
/// its reserves; the metadata share lends nothing):
/// - while the snapshot, which is below every delete, is held, all sequences
///   stay. The first table alone needs its list and an output piece as large,
///   so merging L0 in parts, oldest first, does not help `compact()` either;
/// - once it drops, the first step prunes that list, which it has room for,
///   to one sequence per fragment, and the merge fits.
pub const F: u64 = 750;
pub const M: u64 = 150;

pub fn refusal_opts(mode: Background) -> Options {
    let mut o = small(mode);
    // One memtable holds the first table's deletes (the cap on their list is
    // at most an eighth of it).
    o.memtable_bytes = 16 << 20;
    o.memtable_range_del_bytes = 2 << 20;
    o.wal_segment_bytes = 16 << 20;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 2;
    // Nothing to borrow.
    o.metadata_limit = Some(1);
    o
}

pub fn is_over_budget<T: std::fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::OverBudget(_)))
}

/// Builds the refusal's two L0 tables; the second `flush` may already be
/// refused (its triggered compaction). Returns the snapshot.
pub fn refusal_fixture(db: &Arc<Db>, m: &mut Model, ctx: &str) -> gluon_storage::Snapshot {
    for i in 0..20u64 {
        write(
            db,
            m,
            &[Op::Put(format!("b{i:03}").into_bytes(), b"old".to_vec())],
            false,
            ctx,
        );
    }
    let snap = db.snapshot();
    for _ in 0..F {
        write(
            db,
            m,
            &[Op::Range(b"a".to_vec(), Some(b"z".to_vec()))],
            false,
            ctx,
        );
    }
    for i in 0..M {
        let k = format!("b{i:05}").into_bytes();
        let mut e = k.clone();
        e.push(0);
        write(db, m, &[Op::Range(k, Some(e))], false, ctx);
    }
    let d = Arc::clone(db);
    let r = within(&format!("{ctx}: first flush"), move || d.flush());
    r.unwrap_or_else(|e| panic!("{ctx}: first flush: {e}"));
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(1),
        "{ctx}: fixture: one L0 table holds the first deletes"
    );
    write(
        db,
        m,
        &[Op::Range(b"a".to_vec(), Some(b"z".to_vec()))],
        false,
        ctx,
    );
    let d = Arc::clone(db);
    let r = within(&format!("{ctx}: second flush"), move || d.flush());
    assert!(
        r.is_ok() || is_over_budget(&r),
        "{ctx}: the second flush (its triggered compaction refused): {r:?}"
    );
    snap
}

fn gtb_files(fs: &SimFs) -> Vec<String> {
    use gluon_storage::fs::Fs;
    fs.list(crate::rdel_e2e_util::dir())
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect()
}

/// The carry's `TooLarge` (a merged charge that does not fit the
/// background share) ends the job before any output, with `OverBudget`,
/// and does not poison: `compact()` and `compact_all()` return it, as not
/// even L0's oldest table fits alone ([`refusal_fixture`]); no
/// table file is written; writes and reads go on; the refusal counter
/// (`memory_usage().carry_refusals`) counts it. The scheduler does not
/// retry the pick while `oldest` and the version are unchanged
/// (`run_background_once` finds nothing to do, and the counter stays),
/// however often it is asked: no loop. Once the snapshot drops, `oldest`
/// rises and the pick runs. `Manual`, so every step is on this thread.
pub fn carry_refusal_does_not_poison_or_loop() {
    let ctx = "carry refusal (Manual)";
    let fs = SimFs::new();
    let db = Arc::new(open_ok(&fs, &refusal_opts(Background::Manual), ctx));
    let mut m = Model::default();
    let snap = refusal_fixture(&db, &mut m, ctx);
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(2),
        "{ctx}: two L0 tables"
    );
    let files = gtb_files(&fs);
    let d = Arc::clone(&db);
    let r = within(&format!("{ctx}: compact"), move || d.compact());
    assert!(
        is_over_budget(&r),
        "{ctx}: compact() returns the refusal: {r:?}"
    );
    let d = Arc::clone(&db);
    let r = within(&format!("{ctx}: compact_all"), move || d.compact_all());
    assert!(
        is_over_budget(&r),
        "{ctx}: compact_all() returns the refusal: {r:?}"
    );
    assert_eq!(
        gtb_files(&fs),
        files,
        "{ctx}: the refused jobs wrote no table file"
    );
    assert_eq!(
        db.shape().tables.first().copied(),
        Some(2),
        "{ctx}: L0 unchanged"
    );
    let refusals = db.memory_usage().carry_refusals;
    assert!(
        refusals >= 2,
        "{ctx}: carry_refusals counts the refusals: {refusals}"
    );
    // Not poisoned.
    write(
        &db,
        &mut m,
        &[Op::Put(b"after".to_vec(), b"x".to_vec())],
        false,
        ctx,
    );
    check::full(&db, &m, At::latest(&db), ctx);
    check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at the snapshot"));
    // No loop: nothing changed `oldest` or the version.
    for i in 0..5 {
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: run_background_once {i}"), move || {
            d.run_background_once()
        });
        assert!(
            matches!(r, Ok(false)),
            "{ctx}: run_background_once {i} with the pick refused and nothing changed: {r:?} \
             (want Ok(false): no retry)"
        );
    }
    assert_eq!(
        db.memory_usage().carry_refusals,
        refusals,
        "{ctx}: the scheduler retried the refused pick"
    );
    assert_eq!(
        gtb_files(&fs),
        files,
        "{ctx}: no table file after the polls"
    );
    // The snapshot drops: `oldest` rises, the pick runs.
    drop(snap);
    let d = Arc::clone(&db);
    let r = within(
        &format!("{ctx}: run_background_once after the drop"),
        move || d.run_background_once(),
    );
    assert!(
        matches!(r, Ok(true)),
        "{ctx}: the pick runs once oldest rose: {r:?}"
    );
    // The compaction may leave no table at all (an empty `tables`), which
    // also means L0 is empty.
    assert_eq!(
        db.shape().tables.first().copied().unwrap_or(0),
        0,
        "{ctx}: L0 compacted: {:?}",
        db.shape()
    );
    assert_eq!(
        db.memory_usage().carry_refusals,
        refusals,
        "{ctx}: no new refusal"
    );
    check::full(
        &db,
        &m,
        At::latest(&db),
        &format!("{ctx}: after the compaction"),
    );
}

/// Writes never hang: the refused pick is L0's, and L0 reaches its stop
/// threshold (`l0_stop_trigger` 4); a write then returns `OverBudget`
/// instead of waiting, in `Manual` and in `Threads` (every call under a
/// watchdog). Reads go on; the store is not poisoned: once the snapshot
/// drops, `compact()` succeeds and writes go in again.
pub fn refused_l0_pick_write_returns_over_budget() {
    for mode in [Background::Manual, Background::Threads] {
        let ctx = format!("refused L0 pick at the stop threshold ({mode:?})");
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &refusal_opts(mode), &ctx));
        let mut m = Model::default();
        let snap = refusal_fixture(&db, &mut m, &ctx);
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: compact"), move || d.compact());
        assert!(
            is_over_budget(&r),
            "{ctx}: compact() returns the refusal: {r:?}"
        );
        // Two more L0 tables: L0 at its stop threshold.
        for j in 0..2u64 {
            write(
                &db,
                &mut m,
                &[Op::Put(format!("c{j}").into_bytes(), b"v".to_vec())],
                false,
                &ctx,
            );
            let d = Arc::clone(&db);
            let r = within(&format!("{ctx}: flush {j}"), move || d.flush());
            assert!(r.is_ok() || is_over_budget(&r), "{ctx}: flush {j}: {r:?}");
        }
        assert_eq!(
            db.shape().tables.first().copied(),
            Some(4),
            "{ctx}: L0 at its stop threshold"
        );
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: a write with L0 stopped"), move || {
            d.put(b"stalled", b"v")
        });
        assert!(
            is_over_budget(&r),
            "{ctx}: a write behind the refused L0 pick returns OverBudget: {r:?}"
        );
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: reads go on"));
        drop(snap);
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: compact after the drop"), move || {
            d.compact()
        });
        r.unwrap_or_else(|e| panic!("{ctx}: compact after the snapshot dropped: {e}"));
        let d = Arc::clone(&db);
        let r = within(&format!("{ctx}: a write after"), move || {
            d.put(b"after", b"v")
        });
        let s = r.unwrap_or_else(|e| panic!("{ctx}: a write after the compaction: {e}"));
        m.apply(&Op::Put(b"after".to_vec(), b"v".to_vec()), s);
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: after"));
    }
}
