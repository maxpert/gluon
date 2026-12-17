//! Slice 049e §5.1 to §5.3 (`the design notes`):
//! the named cases of `tests/rdel_gc_drop.rs`, `tests/rdel_gc_beneath.rs`
//! and `tests/rdel_gc_skip.rs`, shared with `tests/rdel_gc_canary.rs`.
//!
//! Included by path beside `built.rs`, 049a's utilities, `rdel_e2e_util`,
//! `rdel_util` and `rdel_gc_util`:
//!
//! ```ignore
//! #[path = "rdel_gc_util/cases.rs"]
//! mod cases;
//! ```
//!
//! Every store here runs on the test's thread (`Background::Inline` or
//! `Manual`), so a canary planted on that thread reaches every flush and
//! compaction.
//!
//! **Single picks.** [`pick_opts`]: `Manual`, `l0_compaction_trigger` 1
//! and every level's target 1 byte, so one `run_background_once` runs
//! exactly one triggered pick: L0's if L0 holds a table, else the
//! shallowest non-empty level's first table with the tables of the next
//! level it meets (`compaction::pick_triggered`). The hand-built stores
//! place tables so that the pick is the one the case names.

#![allow(dead_code)]

use std::collections::BTreeMap;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::{Db, IterOptions, Options};

use crate::built::{self, Spec, spec};
use crate::rdel_e2e_util::check::{self, At};
use crate::rdel_e2e_util::disk;
use crate::rdel_e2e_util::model::{Model, Op, show};
use crate::rdel_e2e_util::{ops, write};
use crate::rdel_fmt_util::store;
use crate::rdel_gc_util::{
    self as gc, CountingFs, beneath_of, check_sections, deeper, expected_gc, floors_dropped,
    kept_by_gc, kept_set, store_versions, table_versions, tombs_of_frags,
};
use crate::rdel_util::oracle::{Frag, Tomb};

/// `k{n:03}`.
pub fn kk(n: u64) -> Vec<u8> {
    format!("k{n:03}").into_bytes()
}

fn vv(n: u64) -> Vec<u8> {
    let mut v = format!("v{n:04}-").into_bytes();
    v.resize(40, b'.');
    v
}

/// One `run_background_once` = one triggered pick (module docs).
pub fn pick_opts() -> Options {
    let mut o = store::opts();
    o.background = Background::Manual;
    o.l0_compaction_trigger = 1;
    o.l0_stop_trigger = 64;
    o.level_base_bytes = 1;
    o.level_multiplier = 1;
    o
}

/// The GC counters now.
pub fn counters(db: &Db) -> (u64, u64, u64) {
    let s = db.range_del_stats();
    (s.gc_versions_dropped, s.gc_floors_dropped, s.inputs_skipped)
}

// ---------------------------------------------------------------------------
// One triggered pick over a hand-built store

/// What a pick over hand-built tables must write: per key, the versions of
/// the input tables `inputs` that §2.1 keeps at `oldest` against the
/// inputs' fragments `tombs`, newest first; and how many it drops.
pub fn expected_versions(
    inputs: &[&Spec],
    tombs: &[Tomb],
    oldest: Seq,
    bottom: bool,
) -> (BTreeMap<Vec<u8>, Vec<Seq>>, u64) {
    let mut by_key: BTreeMap<Vec<u8>, Vec<(Seq, bool)>> = BTreeMap::new();
    for s in inputs {
        for (k, q, v) in &s.entries {
            by_key.entry(k.clone()).or_default().push((*q, v.is_none()));
        }
    }
    let mut kept = BTreeMap::new();
    let mut dropped = 0;
    for (k, mut vs) in by_key {
        vs.sort_unstable_by_key(|v| std::cmp::Reverse(v.0));
        let gc = tombs
            .iter()
            .filter(|t| {
                t.seq <= oldest && crate::rdel_e2e_util::holds(&t.start, t.end.as_deref(), &k)
            })
            .map(|t| t.seq)
            .max()
            .unwrap_or(0);
        let mut out = Vec::new();
        let mut seen_old = false;
        for (p, tomb) in vs {
            if gc > p {
                dropped += 1;
                continue;
            }
            if p > oldest {
                out.push(p);
            } else if !seen_old {
                seen_old = true;
                if !(tomb && bottom) {
                    out.push(p);
                }
            }
        }
        if !out.is_empty() {
            kept.insert(k, out);
        }
    }
    (kept, dropped)
}

/// A pick over a hand-built store (module docs): the case's name, its
/// tables, its last sequence, the pick's output level and its input
/// tables (by number), what to write through the engine first (above a
/// snapshot, if `snapshot`), and the options.
pub struct PickCase {
    pub name: String,
    pub specs: Vec<Spec>,
    pub last: Seq,
    pub out_level: usize,
    pub inputs: Vec<u64>,
    pub opts: Options,
}

/// What [`run_pick`] leaves for the case's own checks.
pub struct Picked {
    pub fs: SimFs,
    pub db: Db,
    pub model: Model,
    pub outs: Vec<TableMeta>,
    pub want: Vec<Frag>,
}

/// Runs `c`: builds the store, computes the expected output list
/// ([`expected_gc`] over the inputs' fragments, `oldest` = the last
/// sequence, "beneath" from the manifest's tables deeper than the output
/// level), runs one `run_background_once`, then checks:
///
/// - the inputs are gone from the manifest, and every new table is at the
///   output level;
/// - the outputs' sections are the expected list clipped at the cuts;
/// - the outputs' versions are §2.1's kept set of the inputs' versions;
/// - `gc_versions_dropped` and `gc_floors_dropped` rose by the expected
///   counts;
/// - every read path equals the model; after a reopen (`check_version`)
///   too.
pub fn run_pick(c: &PickCase) -> Picked {
    let ctx = c.name.as_str();
    let (fs, _) = built::store(&c.specs, c.last);
    let below = deeper(&fs, c.out_level);
    let bottom = below.is_empty();
    let beneath = beneath_of(below);
    let inputs: Vec<&Spec> = c
        .specs
        .iter()
        .filter(|s| c.inputs.contains(&s.number))
        .collect();
    assert_eq!(
        inputs.len(),
        c.inputs.len(),
        "{ctx}: fixture: the inputs {:?} are tables of the case",
        c.inputs
    );
    let tombs = tombs_of_frags(inputs.iter().flat_map(|s| s.frags.iter()));
    let oldest = c.last;
    let want = expected_gc(&tombs, oldest, &beneath);
    let floors = floors_dropped(&tombs, oldest, &beneath);
    let (want_versions, dropped) = expected_versions(&inputs, &tombs, oldest, bottom);
    let m = built::model(&c.specs);
    let db = store::open(&fs, c.opts.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: before the pick"));
    let (v0, f0, _) = counters(&db);
    let ran = db
        .run_background_once()
        .unwrap_or_else(|e| panic!("{ctx}: run_background_once: {e}"));
    assert!(ran, "{ctx}: fixture: no pick ran");
    let numbers: Vec<u64> = c.specs.iter().map(|s| s.number).collect();
    let tables = disk::tables(&fs);
    for (l, t) in &tables {
        assert!(
            !c.inputs.contains(&t.number),
            "{ctx}: input table {} still in the manifest (L{l})",
            t.number
        );
    }
    let outs: Vec<TableMeta> = tables
        .iter()
        .filter(|(_, t)| !numbers.contains(&t.number))
        .map(|(l, t)| {
            assert_eq!(
                *l, c.out_level,
                "{ctx}: fixture: new table {} at L{l}, not at the pick's output level",
                t.number
            );
            t.clone()
        })
        .collect();
    check_sections(
        &fs,
        &outs,
        &want,
        &format!("{ctx} (oldest {oldest}, output L{})", c.out_level),
    );
    let mut got_versions: BTreeMap<Vec<u8>, Vec<Seq>> = BTreeMap::new();
    for t in &outs {
        for (k, q, _) in table_versions(&fs, t) {
            got_versions.entry(k).or_default().push(q);
        }
    }
    assert!(
        got_versions == want_versions,
        "{ctx}: the outputs' versions (§2.1)\n  got  {}\n  want {}",
        show_versions(&got_versions),
        show_versions(&want_versions)
    );
    let (v1, f1, _) = counters(&db);
    assert_eq!(
        v1 - v0,
        dropped,
        "{ctx}: gc_versions_dropped rose by {}, want {dropped} (§2.1)",
        v1 - v0
    );
    assert_eq!(
        f1 - f0,
        floors,
        "{ctx}: gc_floors_dropped rose by {}, want {floors} (§2.2)",
        f1 - f0
    );
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: after the pick"));
    drop(db);
    let db = store::open(&fs, c.opts.clone())
        .unwrap_or_else(|e| panic!("{ctx}: reopen (check_version): {e}"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: reopened"));
    Picked {
        fs,
        db,
        model: m,
        outs,
        want,
    }
}

pub fn show_versions(v: &BTreeMap<Vec<u8>, Vec<Seq>>) -> String {
    v.iter()
        .map(|(k, q)| format!("{}: {q:?}", show(k)))
        .collect::<Vec<_>>()
        .join(", ")
}

/// After a pick: `compact_all` takes every table to the bottom, where no
/// fragment keeps its floor (no snapshot): no fragment remains, the
/// tables hold §2.1's kept set at the bottom, and every read equals the
/// model.
pub fn then_compact_all(p: &Picked, ctx: &str) {
    p.db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    let ctx = format!("{ctx}: then compact_all (bottom, no snapshot)");
    gc::no_fragments(&p.db, &ctx);
    let want = kept_set(&p.model, p.model.last, true);
    let got = store_versions(&p.fs);
    assert!(
        got == want,
        "{ctx}: the tables' versions\n  got  {}\n  want {}",
        show_versions(&got),
        show_versions(&want)
    );
    check::full(&p.db, &p.model, At::latest(&p.db), &ctx);
}

// ---------------------------------------------------------------------------
// §5.1: version drop

/// §5.1 `gc_drops_covered_versions` (replaces 049d's `no_gc`, same
/// fixture): 600 random batches over 200 keys, flushed every 150, then
/// `compact_all` with no snapshot. A snapshot is held from the open until
/// after the last flush, so that no flush drops a shadowed version
/// (slice 022) and the compaction's inputs hold every version the model
/// has; it is dropped before `compact_all`. Then: the outputs' entries
/// (manifest) equal `kept_by_gc(m.last, true)`; the model had covered
/// versions; `gc_versions_dropped` equals their count; no fragment
/// remains; every read equals the model.
pub fn gc_drops_covered_versions() {
    crate::rdel_e2e_util::for_each_seed(
        "gc_drops_covered_versions",
        "GLUON_RDEL_SEED",
        &crate::rdel_e2e_util::seeds_or(10),
        |seed| {
            let ctx = format!("gc_drops_covered_versions: seed {seed}");
            let mut rng = SimRng::new(seed ^ 0x049d_06c0);
            let mut o = store::opts();
            o.table_bytes = 8192;
            o.memtable_bytes = 64 << 10;
            o.l0_stop_trigger = 1000;
            o.l0_compaction_trigger = 1000;
            let fs = SimFs::new();
            let db = crate::rdel_e2e_util::open_ok(&fs, &o, &ctx);
            let snap = db.snapshot();
            let mut m = Model::default();
            let u: Vec<Vec<u8>> = (0..200).map(|i| format!("k{i:04}").into_bytes()).collect();
            for i in 0..600u64 {
                let b = ops::batch(&mut rng, &u, &m, 10, 3, i);
                write(&db, &mut m, &b, false, &format!("{ctx} op {i}"));
                if i % 150 == 149 {
                    db.flush().unwrap();
                }
            }
            db.flush().unwrap();
            drop(snap);
            let covered = gc::gc_dropped(&m, m.last);
            assert!(covered > 0, "{ctx}: fixture: no covered version");
            assert_eq!(
                covered,
                m.covered_versions(),
                "{ctx}: fixture: with no snapshot every covered version is below gc"
            );
            let (v0, _, _) = counters(&db);
            db.compact_all()
                .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            let entries = gc::entries(&fs);
            let want = kept_by_gc(&m, m.last, true);
            assert_eq!(
                entries, want,
                "{ctx}: the outputs' entries after compact_all, against §2.1's kept set \
                 ({covered} covered versions in the model)"
            );
            let got = store_versions(&fs);
            let want_set = kept_set(&m, m.last, true);
            assert!(
                got == want_set,
                "{ctx}: the tables' versions\n  got  {}\n  want {}",
                show_versions(&got),
                show_versions(&want_set)
            );
            let (v1, _, _) = counters(&db);
            assert_eq!(
                v1 - v0,
                covered,
                "{ctx}: gc_versions_dropped rose by {}, want the {covered} covered versions",
                v1 - v0
            );
            gc::no_fragments(&db, &ctx);
            check::full(&db, &m, At::latest(&db), &ctx);
        },
    );
}

/// The `GcIgnoresOldest` case's fixed store (see
/// [`gc_keeps_versions_for_a_snapshot`]).
fn snapshot_fixture(db: &Db, m: &mut Model, ctx: &str) -> gluon_storage::Snapshot {
    let k = |i: u64| format!("k{i:02}").into_bytes();
    for i in 0..20 {
        write(
            db,
            m,
            &[Op::Put(k(i), format!("v1-{i}").into_bytes())],
            false,
            ctx,
        );
    }
    // Below the snapshot: hides k00..k04 from every reader.
    write(db, m, &[Op::Range(k(0), Some(k(5)))], false, ctx);
    write(db, m, &[Op::Put(k(2), b"v2".to_vec())], false, ctx);
    db.flush().unwrap();
    let snap = db.snapshot();
    // Above the snapshot: the snapshot still reads k05..k14.
    write(db, m, &[Op::Range(k(3), Some(k(15)))], false, ctx);
    write(db, m, &[Op::Put(k(4), b"v3".to_vec())], false, ctx);
    write(db, m, &[Op::Del(k(16))], false, ctx);
    db.flush().unwrap();
    snap
}

/// §5.1 `gc_keeps_versions_for_a_snapshot` (the `GcIgnoresOldest` case):
/// a snapshot `S` between two range deletes, then `compact_all`. The
/// covered versions `S` reads stay (`gc` uses sequences at or below
/// `oldest` only); the tables hold `kept_set(S, true)` and their entries
/// equal `kept_by_gc(S, true)`; `get_at`, `scan_at` and `DbIter` at `S`
/// equal its model before and after. After `S` drops (and a write, so
/// that the next `compact_all` rewrites the level), a second
/// `compact_all` drops them: `kept_set(m.last, true)`, no fragment left.
/// The fixed store, then seeded ones (`GLUON_RDEL_SEEDS`, default 10).
pub fn gc_keeps_versions_for_a_snapshot() {
    let ctx = "gc_keeps_versions_for_a_snapshot: fixed";
    let o = store::opts();
    let fs = SimFs::new();
    let db = crate::rdel_e2e_util::open_ok(&fs, &o, ctx);
    let mut m = Model::default();
    let snap = snapshot_fixture(&db, &mut m, ctx);
    snapshot_case(&fs, &db, &mut m, snap, ctx);
    crate::rdel_e2e_util::for_each_seed(
        "gc_keeps_versions_for_a_snapshot",
        "GLUON_RDEL_SEED",
        &crate::rdel_e2e_util::seeds_or(10),
        |seed| {
            let ctx = format!("gc_keeps_versions_for_a_snapshot: seed {seed}");
            let mut rng = SimRng::new(seed ^ 0x049e_5a90);
            let mut o = store::opts();
            o.table_bytes = 8192;
            o.memtable_bytes = 32 << 10;
            let fs = SimFs::new();
            let db = crate::rdel_e2e_util::open_ok(&fs, &o, &ctx);
            let mut m = Model::default();
            let u: Vec<Vec<u8>> = (0..120).map(|i| format!("k{i:04}").into_bytes()).collect();
            for i in 0..200u64 {
                let b = ops::batch(&mut rng, &u, &m, 15, 3, i);
                write(&db, &mut m, &b, false, &format!("{ctx} op {i}"));
            }
            let snap = db.snapshot();
            for i in 200..400u64 {
                let b = ops::batch(&mut rng, &u, &m, 15, 3, i);
                write(&db, &mut m, &b, false, &format!("{ctx} op {i}"));
            }
            db.flush().unwrap();
            snapshot_case(&fs, &db, &mut m, snap, &ctx);
        },
    );
}

fn snapshot_case(fs: &SimFs, db: &Db, m: &mut Model, snap: gluon_storage::Snapshot, ctx: &str) {
    let s = snap.seq();
    check::full(db, m, At::snap(&snap), &format!("{ctx}: at S={s} before"));
    check::full(db, m, At::latest(db), &format!("{ctx}: latest before"));
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    let want = kept_set(m, s, true);
    let got = store_versions(fs);
    assert!(
        got == want,
        "{ctx}: the tables' versions after compact_all with S={s} held (§2.1: a version \
         covered only above oldest stays)\n  got  {}\n  want {}",
        show_versions(&got),
        show_versions(&want)
    );
    assert_eq!(
        gc::entries(fs),
        kept_by_gc(m, s, true),
        "{ctx}: entries with S={s} held"
    );
    check::full(
        db,
        m,
        At::snap(&snap),
        &format!("{ctx}: at S={s} after compact_all"),
    );
    check::full(
        db,
        m,
        At::latest(db),
        &format!("{ctx}: latest after compact_all"),
    );
    let mut it = db
        .iter(IterOptions::default().snapshot(&snap))
        .unwrap_or_else(|e| panic!("{ctx}: iter at S: {e}"));
    let fwd = check::walk_fwd(&mut it, ctx);
    check::assert_pairs(&fwd, &m.live(s), &format!("{ctx}: DbIter at S={s}"));
    drop(it);
    drop(snap);
    // A write, so that `compact_all` rewrites the level (it leaves a store
    // already in one level, with an empty memtable, alone).
    write(
        db,
        m,
        &[Op::Put(b"zz-marker".to_vec(), b"m".to_vec())],
        false,
        ctx,
    );
    db.compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: second compact_all: {e}"));
    let want = kept_set(m, m.last, true);
    let got = store_versions(fs);
    assert!(
        got == want,
        "{ctx}: the tables' versions after the snapshot dropped and a second compact_all\n  \
         got  {}\n  want {}",
        show_versions(&got),
        show_versions(&want)
    );
    gc::no_fragments(db, &format!("{ctx}: after the second compact_all"));
    check::full(
        db,
        m,
        At::latest(db),
        &format!("{ctx}: after the second compact_all"),
    );
}

/// §5.1 `gc_point_tombstones_and_values` (the `GcAfterFloorDrop` case):
/// one L0 pick into L1, which is not the bottom (L2 holds `a5` and `k`).
///
/// - `[a, l) @ 12` covers L1's point tombstone `k @ 5` and its value
///   `k2 @ 6`: both dropped (a covered point tombstone goes like a value).
///   L2 meets `[a, l)`, so its floor stays, and L2's `k @ 2` and `a5 @ 1`
///   stay hidden.
/// - `[m, n) @ 13` covers L1's `m1 @ 7` and point tombstone `m2 @ 8`: both
///   dropped. Nothing lies beneath `[m, n)`, so its floor is dropped too:
///   the version drop must test against `M` (before the floor drop), or
///   `m1` would come back.
pub fn gc_point_tombstones_and_values() {
    let specs = vec![
        spec(2, 30).put(b"a5", 1, b"deep").put(b"k", 2, b"deep"),
        spec(1, 10)
            .del(b"k", 5)
            .put(b"k2", 6, b"v")
            .put(b"m1", 7, b"v")
            .del(b"m2", 8)
            .put(b"q", 9, b"live"),
        spec(0, 50)
            .frag(b"a", Some(b"l"), &[12])
            .frag(b"m", Some(b"n"), &[13])
            .put(b"z", 14, b"live"),
    ];
    let p = run_pick(&PickCase {
        name: "gc_point_tombstones_and_values".into(),
        specs,
        last: 14,
        out_level: 1,
        inputs: vec![50, 10],
        opts: pick_opts(),
    });
    let ctx = "gc_point_tombstones_and_values";
    for k in [&b"a5"[..], b"k", b"k2", b"m1", b"m2"] {
        assert_eq!(p.db.get(k).unwrap(), None, "{ctx}: {} is covered", show(k));
    }
    assert_eq!(
        p.db.get(b"q").unwrap().as_deref(),
        Some(&b"live"[..]),
        "{ctx}: q"
    );
    then_compact_all(&p, ctx);
}

/// §5.1 `gc_same_key_mixed`: one key `k` with versions below, between and
/// above two covering range deletes, one at or below `oldest` (`r1`) and
/// one above it (`r2`, above the snapshot `S`):
/// `k@1 k@2 r1@3 k@4 | S | k@5 r2@6 k@7`. With `S` held, `compact_all`
/// keeps `k@7` and `k@5` (above `oldest`) and `k@4` (the newest at or
/// below it, above `gc = r1`), and drops `k@2` and `k@1` (below `gc`).
/// A second key `n` is wholly covered at or below `oldest`: every version
/// goes. Reads at `S` and at the latest equal the model; after `S` drops
/// (and a write), a second `compact_all` keeps `k@7` alone.
pub fn gc_same_key_mixed() {
    let ctx = "gc_same_key_mixed";
    let fs = SimFs::new();
    let db = crate::rdel_e2e_util::open_ok(&fs, &store::opts(), ctx);
    let mut m = Model::default();
    let k = b"k".to_vec();
    let mut kend = k.clone();
    kend.push(0);
    let s1 = write(
        &db,
        &mut m,
        &[Op::Put(k.clone(), b"v1".to_vec())],
        false,
        ctx,
    );
    let s2 = write(
        &db,
        &mut m,
        &[Op::Put(k.clone(), b"v2".to_vec())],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[Op::Put(b"n".to_vec(), b"n1".to_vec())],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[Op::Put(b"n".to_vec(), b"n2".to_vec())],
        false,
        ctx,
    );
    let r1 = write(
        &db,
        &mut m,
        &[Op::Range(k.clone(), Some(kend.clone()))],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[Op::Range(b"n".to_vec(), Some(b"n\0".to_vec()))],
        false,
        ctx,
    );
    let s4 = write(
        &db,
        &mut m,
        &[Op::Put(k.clone(), b"v4".to_vec())],
        false,
        ctx,
    );
    db.flush().unwrap();
    let snap = db.snapshot();
    let s5 = write(
        &db,
        &mut m,
        &[Op::Put(k.clone(), b"v5".to_vec())],
        false,
        ctx,
    );
    let r2 = write(
        &db,
        &mut m,
        &[Op::Range(b"j".to_vec(), Some(b"l".to_vec()))],
        false,
        ctx,
    );
    let s7 = write(
        &db,
        &mut m,
        &[Op::Put(k.clone(), b"v7".to_vec())],
        false,
        ctx,
    );
    db.flush().unwrap();
    assert!(
        s1 < s2 && s2 < r1 && r1 < s4 && s4 <= snap.seq() && snap.seq() < s5 && s5 < r2 && r2 < s7,
        "{ctx}: fixture: the order of the sequences"
    );
    db.compact_all().unwrap();
    let got = store_versions(&fs);
    assert_eq!(
        got.get(&k).cloned().unwrap_or_default(),
        vec![s7, s5, s4],
        "{ctx}: k's versions with S={} held: k@{s7} and k@{s5} (above oldest) and k@{s4} \
         (newest at or below oldest, above gc r1@{r1}) stay; k@{s2} and k@{s1} (below gc) \
         go; r2@{r2} is above oldest and drops nothing",
        snap.seq()
    );
    assert_eq!(
        got.get(b"n".as_slice()),
        None,
        "{ctx}: n's versions are all below its gc"
    );
    assert!(
        got == kept_set(&m, snap.seq(), true),
        "{ctx}: every key's versions against kept_set"
    );
    check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at S"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: latest"));
    assert_eq!(
        db.get_at(&snap, &k).unwrap().as_deref(),
        Some(&b"v4"[..]),
        "{ctx}: k at S"
    );
    drop(snap);
    write(
        &db,
        &mut m,
        &[Op::Put(b"zz-marker".to_vec(), b"m".to_vec())],
        false,
        ctx,
    );
    db.compact_all().unwrap();
    let got = store_versions(&fs);
    assert_eq!(
        got.get(&k).cloned().unwrap_or_default(),
        vec![s7],
        "{ctx}: k's versions with no snapshot: k@{s7} alone"
    );
    check::full(
        &db,
        &m,
        At::latest(&db),
        &format!("{ctx}: after the snapshot"),
    );
}

// ---------------------------------------------------------------------------
// §5.2: "nothing beneath"

/// `floor_kept_with_data_beneath_L{out}` (the `DropWithDataBeneath` case
/// at L2): one pick into L`out` (from L0 for L1, else from L`out-1`); a
/// table at L`out+1` holds `k150 @ 1` under the fragment `[k100, k200) @
/// 20`, so its floor stays and `k150` stays hidden. The input `k120 @ 5`
/// below it is dropped. Then `compact_all` takes everything to the
/// bottom, where the floor goes.
pub fn floor_kept_with_data_beneath(out: u8) {
    let up = if out == 1 { 0 } else { out - 1 };
    let specs = vec![
        spec(up, 50)
            .frag(&kk(100), Some(&kk(200)), &[20])
            .put(&kk(500), 21, &vv(500)),
        spec(out, 10)
            .put(&kk(120), 5, &vv(120))
            .put(&kk(300), 6, &vv(300)),
        spec(out + 1, 30).put(&kk(150), 1, b"deep"),
    ];
    let name = format!("floor_kept_with_data_beneath_L{out}");
    let p = run_pick(&PickCase {
        name: name.clone(),
        specs,
        last: 21,
        out_level: usize::from(out),
        inputs: vec![50, 10],
        opts: pick_opts(),
    });
    assert_eq!(
        p.want.len(),
        1,
        "{name}: fixture: the floor of [k100, k200) stays: {:?}",
        p.want
    );
    assert_eq!(
        p.db.get(&kk(150)).unwrap(),
        None,
        "{name}: L{}'s k150 stays hidden",
        out + 1
    );
    then_compact_all(&p, &name);
}

/// §5.2 `floor_dropped_nothing_beneath_non_bottom`: L2 holds `[k800,
/// k900]`, so the output L1 is not the bottom; nothing meets `[k100,
/// k200) @ 20`, whose floor is dropped, while `[k850, k860) @ 22`, which
/// L2 meets, keeps its own. The versions under both go.
pub fn floor_dropped_nothing_beneath_non_bottom() {
    let specs = vec![
        spec(0, 50)
            .frag(&kk(100), Some(&kk(200)), &[20])
            .frag(&kk(850), Some(&kk(860)), &[22])
            .put(&kk(500), 21, &vv(500)),
        spec(1, 10)
            .put(&kk(120), 5, &vv(120))
            .put(&kk(855), 6, &vv(855)),
        spec(2, 30)
            .put(&kk(800), 1, &vv(800))
            .put(&kk(900), 2, &vv(900)),
    ];
    let name = "floor_dropped_nothing_beneath_non_bottom";
    let p = run_pick(&PickCase {
        name: name.into(),
        specs,
        last: 22,
        out_level: 1,
        inputs: vec![50, 10],
        opts: pick_opts(),
    });
    assert_eq!(
        p.want.len(),
        1,
        "{name}: fixture: only [k850, k860) keeps its floor: {:?}",
        p.want
    );
}

/// The fixture of the edge cases: `[k100, k200) @ 20` (or as given) in
/// L0, `k150 @ 5` and `k300 @ 6` in L1, and `deep` at L2.
fn edge(name: &str, frag: (Vec<u8>, Option<Vec<u8>>), deep: Spec, kept: bool) -> Picked {
    let specs = vec![
        spec(0, 50).frag(&frag.0, frag.1.as_deref(), &[20]),
        spec(1, 10)
            .put(&kk(150), 5, &vv(150))
            .put(&kk(300), 6, &vv(300))
            .put(&kk(600), 7, &vv(600)),
        deep,
    ];
    let p = run_pick(&PickCase {
        name: name.into(),
        specs,
        last: 20,
        out_level: 1,
        inputs: vec![50, 10],
        opts: pick_opts(),
    });
    assert_eq!(
        !p.want.is_empty(),
        kept,
        "{name}: fixture: the floor is {} ({:?})",
        if kept { "kept" } else { "dropped" },
        p.want
    );
    p
}

/// §5.2 edge: a deeper table whose smallest key equals the fragment's
/// exclusive end does not meet it: the floor is dropped.
pub fn edge_deeper_smallest_at_fragment_end() {
    let p = edge(
        "edge: deeper smallest == the fragment's exclusive end",
        (kk(100), Some(kk(200))),
        spec(2, 30)
            .put(&kk(200), 1, b"deep")
            .put(&kk(250), 2, b"deep"),
        false,
    );
    assert_eq!(
        p.db.get(&kk(200)).unwrap().as_deref(),
        Some(&b"deep"[..]),
        "k200 is live"
    );
}

/// §5.2 edge: a deeper table whose inclusive largest key equals the
/// fragment's start meets it: the floor is kept.
pub fn edge_deeper_inclusive_largest_at_fragment_start() {
    let p = edge(
        "edge: deeper inclusive largest == the fragment's start",
        (kk(100), Some(kk(200))),
        spec(2, 30)
            .put(&kk(50), 1, b"deep")
            .put(&kk(100), 2, b"deep"),
        true,
    );
    assert_eq!(p.db.get(&kk(100)).unwrap(), None, "k100 stays hidden");
}

/// §5.2 edge: a deeper tag 8 table whose exclusive extended end equals
/// the fragment's start does not meet it: the floor is dropped.
pub fn edge_deeper_exclusive_end_at_fragment_start() {
    let p = edge(
        "edge: deeper tag 8 exclusive end == the fragment's start",
        (kk(100), Some(kk(200))),
        spec(2, 30)
            .put(&kk(50), 1, b"deep")
            .frag(&kk(60), Some(&kk(100)), &[3]),
        false,
    );
    let deep: Vec<TableMeta> = disk::tables(&p.fs)
        .into_iter()
        .filter(|(l, _)| *l == 2)
        .map(|(_, t)| t)
        .collect();
    assert!(
        deep.len() == 1
            && deep[0].rd.is_some_and(|r| r.bound_flags == 1)
            && deep[0].largest == kk(100),
        "fixture: the deeper table's extended end is k100, exclusive: {deep:?}"
    );
}

/// §5.2 edge: an unbounded fragment and a deeper table far to its right:
/// they meet, the floor is kept.
pub fn edge_unbounded_fragment_far_right_table() {
    let p = edge(
        "edge: unbounded fragment, deeper table far right",
        (kk(100), None),
        spec(2, 30)
            .put(&kk(900), 1, b"deep")
            .put(&kk(950), 2, b"deep"),
        true,
    );
    assert_eq!(p.db.get(&kk(900)).unwrap(), None, "k900 stays hidden");
}

/// §5.2 edge: a fragment met in part keeps its floor over its whole range.
pub fn edge_fragment_met_in_part() {
    let p = edge(
        "edge: a fragment met in part",
        (kk(100), Some(kk(500))),
        spec(2, 30)
            .put(&kk(400), 1, b"deep")
            .put(&kk(450), 2, b"deep"),
        true,
    );
    assert_eq!(
        p.want,
        vec![Frag {
            start: kk(100),
            end: Some(kk(500)),
            seqs: vec![20],
        }],
        "the floor over the whole range"
    );
}

/// §5.2 `floor_above_oldest_never_dropped`: a snapshot `S` at the store's
/// last sequence, then range deletes written above it and flushed
/// (`store::opts()`: no trigger fires); `compact()` runs the one L0 pick
/// into L1, the bottom (nothing beneath anything). Every sequence above `oldest`
/// stays; every floor at or below it goes.
pub fn floor_above_oldest_never_dropped() {
    let ctx = "floor_above_oldest_never_dropped";
    let specs = vec![
        spec(0, 50)
            .frag(&kk(100), Some(&kk(200)), &[20])
            .frag(&kk(300), Some(&kk(400)), &[22, 21])
            .put(&kk(900), 23, &vv(900)),
        spec(1, 10)
            .put(&kk(150), 5, &vv(150))
            .put(&kk(310), 6, &vv(310))
            .put(&kk(550), 7, &vv(550)),
    ];
    let last = 25;
    let (fs, _) = built::store(&specs, last);
    let mut m = built::model(&specs);
    let db = store::open(&fs, store::opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let snap = db.snapshot();
    assert_eq!(snap.seq(), last, "{ctx}: fixture: S is the last sequence");
    write(
        &db,
        &mut m,
        &[Op::Range(kk(300), Some(kk(350)))],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[Op::Range(kk(500), Some(kk(600)))],
        false,
        ctx,
    );
    write(&db, &mut m, &[Op::Put(kk(700), vv(700))], false, ctx);
    db.flush().unwrap();
    let mut tombs = tombs_of_frags(specs[0].frags.iter());
    tombs.extend(gc::model_tombs(&m, last));
    let want = expected_gc(&tombs, last, |_, _| false);
    let floors = floors_dropped(&tombs, last, |_, _| false);
    check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at S before"));
    let (_, f0, _) = counters(&db);
    db.compact()
        .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
    assert_eq!(
        db.shape().tables.iter().skip(2).sum::<usize>() + db.shape().tables[0],
        0,
        "{ctx}: fixture: every table in L1 after compact()"
    );
    let outs: Vec<TableMeta> = disk::tables(&fs)
        .into_iter()
        .filter(|(l, _)| *l == 1)
        .map(|(_, t)| t)
        .collect();
    check_sections(&fs, &outs, &want, &format!("{ctx} (oldest {last})"));
    assert_eq!(
        want,
        vec![
            Frag {
                start: kk(300),
                end: Some(kk(350)),
                seqs: vec![last + 1],
            },
            Frag {
                start: kk(500),
                end: Some(kk(600)),
                seqs: vec![last + 2],
            },
        ],
        "{ctx}: fixture: the sequences above oldest alone"
    );
    let (_, f1, _) = counters(&db);
    assert_eq!(f1 - f0, floors, "{ctx}: gc_floors_dropped");
    check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at S after"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: latest after"));
    assert_eq!(
        db.get_at(&snap, &kk(550)).unwrap().as_deref(),
        Some(vv(550).as_slice()),
        "{ctx}: S reads k550 (covered only above oldest)"
    );
    drop(snap);
    drop(db);
    let db = store::open(&fs, store::opts()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: reopened"));
}

/// §5.2 `clip_keeps_both_pieces_over_data_beneath` (`ClipDropsPiece`,
/// after GC): `[k100, k900) @ 500` in L0 with newer entries at every key
/// but `k700..k749`, so the pick into L1 (4 KiB tables) cuts several
/// outputs inside the fragment; L2's `k720 @ 1` lies beneath its second
/// half, so the floor stays on the whole fragment, every output gets its
/// piece with the whole list, and `k720` stays hidden in the output that
/// covers it.
///
/// A second fragment `[k950, k960) @ 500`, with L2's `k955 @ 2` beneath it
/// (so its floor stays too), follows the first: `ClipDropsPiece` starts a
/// later output's piece at the next fragment that begins at or after the
/// output's start, so with a single fragment in the list it would leave
/// out nothing and the canary could not fail this test.
pub fn clip_keeps_both_pieces_over_data_beneath() {
    let mut l0 =
        spec(0, 50)
            .frag(&kk(100), Some(&kk(900)), &[500])
            .frag(&kk(950), Some(&kk(960)), &[500]);
    let mut q = 501;
    for n in 100..900 {
        if (700..750).contains(&n) {
            continue;
        }
        l0 = l0.put(&kk(n), q, &vv(n));
        q += 1;
    }
    let specs = vec![
        l0,
        spec(2, 30)
            .put(&kk(720), 1, b"deep")
            .put(&kk(955), 2, b"deep"),
    ];
    let mut o = pick_opts();
    o.table_bytes = 4096;
    let name = "clip_keeps_both_pieces_over_data_beneath";
    let p = run_pick(&PickCase {
        name: name.into(),
        specs,
        last: q - 1,
        out_level: 1,
        inputs: vec![50],
        opts: o,
    });
    let pieces = p.outs.iter().filter(|t| t.rd.is_some()).count();
    assert!(
        pieces >= 2,
        "{name}: fixture: the fragment spans output cuts: {pieces} outputs with a piece of {}",
        p.outs.len()
    );
    let holder = p
        .outs
        .iter()
        .filter(|t| t.smallest <= kk(720))
        .max_by(|a, b| a.smallest.cmp(&b.smallest))
        .unwrap_or_else(|| panic!("{name}: no output at or below k720"));
    assert!(
        p.outs.first().map(|t| t.number) != Some(holder.number),
        "{name}: fixture: k720 is not in the first output"
    );
    assert_eq!(
        p.db.get(&kk(720)).unwrap(),
        None,
        "{name}: L2's k720 stays hidden"
    );
    assert_eq!(
        p.db.get(&kk(955)).unwrap(),
        None,
        "{name}: L2's k955 stays hidden"
    );
}

// ---------------------------------------------------------------------------
// §5.3: input skip

/// The skip store: L1 tables `L` (number 10: `k200..k299` at 1..100) and
/// 11 (`k380..k420` at 101..141), last 141; opened through a
/// [`CountingFs`] with `store::opts()` (`compact()` runs the L0 pick
/// alone). If `snapshot`, a snapshot is taken first. Then two touching
/// range deletes `[k150, k250)` and `[k250, k400)` and a put of `k500`,
/// flushed: an L0 table whose run covers `L`, and whose extended bounds
/// meet 11 too (which extends past the run).
pub struct SkipStore {
    pub fs: SimFs,
    pub cfs: CountingFs,
    pub db: Db,
    pub model: Model,
    pub snap: Option<gluon_storage::Snapshot>,
}

pub fn skip_store(snapshot: bool, ctx: &str) -> SkipStore {
    let mut l = spec(1, 10);
    for (i, n) in (200..300).enumerate() {
        l = l.put(&kk(n), 1 + i as u64, &vv(n));
    }
    let mut r = spec(1, 11);
    for (i, n) in (380..421).enumerate() {
        r = r.put(&kk(n), 101 + i as u64, &vv(n));
    }
    let specs = vec![l, r];
    let (fs, _) = built::store(&specs, 141);
    let mut m = built::model(&specs);
    let cfs = CountingFs::new(fs.clone());
    let db =
        store::open_on(cfs.arc(), store::opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let snap = snapshot.then(|| db.snapshot());
    write(
        &db,
        &mut m,
        &[Op::Range(kk(150), Some(kk(250)))],
        false,
        ctx,
    );
    write(
        &db,
        &mut m,
        &[Op::Range(kk(250), Some(kk(400)))],
        false,
        ctx,
    );
    write(&db, &mut m, &[Op::Put(kk(500), vv(500))], false, ctx);
    db.flush().unwrap();
    SkipStore {
        fs,
        cfs,
        db,
        model: m,
        snap,
    }
}

/// `db.compact()` with the table cache emptied and the read counts reset
/// first. Returns `(reads of table 10's file, its table-cache loads
/// during the job, inputs_skipped's rise)`.
pub fn compact_counted(s: &SkipStore, l: u64, ctx: &str) -> (u64, u64, u64) {
    s.db.empty_table_cache();
    let loads = |db: &Db| db.table_load_counts().get(&l).copied().unwrap_or(0);
    let l0 = loads(&s.db);
    let (_, _, k0) = counters(&s.db);
    s.cfs.reads.reset();
    s.db.compact()
        .unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
    let reads = s.cfs.reads.of_table(l).1;
    let (_, _, k1) = counters(&s.db);
    (reads, loads(&s.db) - l0, k1 - k0)
}

/// §5.3 `skip_never_reads_covered_input`: `L` lies inside the L0 run,
/// whose `gc` (142, 143) is above `L`'s sequences (at most 100; no
/// fragments). With the table cache emptied, `compact()` reads nothing of
/// `L`'s file and loads it not once; `inputs_skipped` rises by 1; the edit
/// removes `L` and its file is gone after the job; every read equals the
/// model.
pub fn skip_never_reads_covered_input() {
    let ctx = "skip_never_reads_covered_input";
    let s = skip_store(false, ctx);
    check::full(
        &s.db,
        &s.model,
        At::latest(&s.db),
        &format!("{ctx}: before"),
    );
    let (reads, loads, skipped) = compact_counted(&s, 10, ctx);
    assert_eq!(
        reads, 0,
        "{ctx}: reads of the skipped input's file during the job"
    );
    assert_eq!(
        loads, 0,
        "{ctx}: table-cache loads of the skipped input during the job"
    );
    assert_eq!(skipped, 1, "{ctx}: inputs_skipped rises by 1");
    assert!(
        !disk::tables(&s.fs).iter().any(|(_, t)| t.number == 10),
        "{ctx}: the edit removes the skipped input"
    );
    assert!(
        !s.fs.exists(&disk::table_path(10)),
        "{ctx}: the skipped input's file is deleted after the synced edit"
    );
    assert!(
        !disk::tables(&s.fs).iter().any(|(_, t)| t.number == 11),
        "{ctx}: table 11 (past the run) was merged"
    );
    check::full(&s.db, &s.model, At::latest(&s.db), &format!("{ctx}: after"));
}

/// §5.3 `skip_disabled_under_snapshot` (the `SkipIgnoresSnapshot` case):
/// the same store with a snapshot below the covering tombstones, so their
/// `gc` is 0: `L` is read and merged, `inputs_skipped` does not change,
/// and at the snapshot the reads equal its model before and after.
pub fn skip_disabled_under_snapshot() {
    let ctx = "skip_disabled_under_snapshot";
    let s = skip_store(true, ctx);
    let snap = s.snap.as_ref().unwrap();
    check::full(
        &s.db,
        &s.model,
        At::snap(snap),
        &format!("{ctx}: at S before"),
    );
    let (reads, _, skipped) = compact_counted(&s, 10, ctx);
    assert!(reads > 0, "{ctx}: L is read and merged");
    assert_eq!(skipped, 0, "{ctx}: inputs_skipped does not change");
    assert!(
        !disk::tables(&s.fs).iter().any(|(_, t)| t.number == 10),
        "{ctx}: L was an input"
    );
    check::full(
        &s.db,
        &s.model,
        At::snap(snap),
        &format!("{ctx}: at S after"),
    );
    check::full(
        &s.db,
        &s.model,
        At::latest(&s.db),
        &format!("{ctx}: latest after"),
    );
    assert_eq!(
        s.db.get_at(snap, &kk(250)).unwrap().as_deref(),
        Some(vv(250).as_slice()),
        "{ctx}: S reads L's k250"
    );
}

/// One `skip_conditions` case: hand-built `L` (number 10, L1) and the
/// upper L0 table (number 50) holding the run; `compact()` with the cache
/// emptied; `skip` says whether `L` must be skipped.
fn skip_case(name: &str, l: Spec, u: Spec, last: Seq, skip: bool) {
    let ctx = format!("skip_conditions: {name}");
    let entry_free = l.entries.is_empty();
    let specs = vec![l, u];
    let (fs, _) = built::store(&specs, last);
    let m = built::model(&specs);
    let cfs = CountingFs::new(fs.clone());
    let db =
        store::open_on(cfs.arc(), store::opts()).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    check::full(&db, &m, At::latest(&db), &format!("{ctx}: before"));
    let s = SkipStore {
        fs,
        cfs,
        db,
        model: m,
        snap: None,
    };
    let (reads, loads, skipped) = compact_counted(&s, 10, &ctx);
    if skip {
        assert_eq!(
            (reads, loads, skipped),
            (0, 0, 1),
            "{ctx}: L is skipped: (reads of its file, its loads, inputs_skipped's rise)"
        );
    } else {
        // An entry-free L's list is in memory (its handle): a merge of it
        // need not read its file, so only the counter tells.
        assert!(
            entry_free || reads > 0,
            "{ctx}: L is read and merged (no skip)"
        );
        assert_eq!(skipped, 0, "{ctx}: inputs_skipped does not change");
    }
    assert!(
        !disk::tables(&s.fs).iter().any(|(_, t)| t.number == 10),
        "{ctx}: L is removed by the edit"
    );
    check::full(&s.db, &s.model, At::latest(&s.db), &format!("{ctx}: after"));
    drop(s.db);
    let db = store::open(&s.fs, store::opts()).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    check::full(&db, &s.model, At::latest(&db), &format!("{ctx}: reopened"));
}

/// `L` with entries `k{a}..k{b-1}` at sequences from `first`.
fn l_with(a: u64, b: u64, first: Seq) -> Spec {
    let mut l = spec(1, 10);
    for (i, n) in (a..b).enumerate() {
        l = l.put(&kk(n), first + i as u64, &vv(n));
    }
    l
}

/// §5.3 `skip_conditions` (the `SkipIgnoresRdSeq` case: "gc at or below
/// `L.rd_max_seq`"). No skip when `L` extends past the run; when the run
/// has a gap; when one fragment's `gc` is at or below `L.max_seq`; when
/// `gc` is at or below `L.rd_max_seq` (an `L` with fragments of its own,
/// with entries and entry-free); when the only fragment over `L` is its
/// own (a lower input's). A skip for an unbounded `L` inside an unbounded
/// run, and for an exclusive-end `L` inside a run that ends at its end.
/// Every store keeps §1.4's source order (each L0 sequence above every L1
/// sequence about the same key).
pub fn skip_conditions() {
    // No skip.
    skip_case(
        "L extends past the run",
        l_with(200, 451, 1),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(250)), &[500])
            .frag(&kk(250), Some(&kk(400)), &[501]),
        501,
        false,
    );
    skip_case(
        "the run has a gap",
        l_with(200, 300, 1),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(250)), &[500])
            .frag(&kk(260), Some(&kk(400)), &[501]),
        501,
        false,
    );
    skip_case(
        "one fragment's gc at or below L.max_seq",
        l_with(200, 300, 1),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(250)), &[60])
            .frag(&kk(250), Some(&kk(400)), &[150]),
        150,
        false,
    );
    skip_case(
        "gc at or below L.rd_max_seq (L with entries and a fragment)",
        l_with(200, 300, 1).frag(&kk(300), Some(&kk(310)), &[120]),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(250)), &[110])
            .frag(&kk(250), Some(&kk(400)), &[130]),
        130,
        false,
    );
    skip_case(
        "gc at or below L.rd_max_seq (entry-free L)",
        spec(1, 10)
            .frag(&kk(200), Some(&kk(220)), &[40])
            .frag(&kk(280), Some(&kk(300)), &[41]),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(230)), &[45])
            .frag(&kk(230), Some(&kk(270)), &[30])
            .frag(&kk(270), Some(&kk(400)), &[50])
            .put(&kk(500), 51, &vv(500)),
        51,
        false,
    );
    skip_case(
        "the covering fragment is a lower input's own",
        l_with(200, 300, 1).frag(&kk(150), Some(&kk(400)), &[110]),
        spec(0, 50).put(&kk(250), 200, &vv(250)),
        200,
        false,
    );
    // A skip.
    skip_case(
        "an unbounded L inside an unbounded run",
        l_with(500, 510, 1).frag(&kk(520), None, &[20]),
        spec(0, 50)
            .frag(&kk(400), None, &[100])
            .put(&kk(100), 101, &vv(100)),
        101,
        true,
    );
    skip_case(
        "an exclusive-end L inside a run that ends at its end",
        l_with(200, 250, 1).frag(&kk(260), Some(&kk(300)), &[60]),
        spec(0, 50)
            .frag(&kk(150), Some(&kk(300)), &[100])
            .put(&kk(100), 101, &vv(100)),
        101,
        true,
    );
}

/// §5.3 `skip_with_held_iterator`: a `DbIter` opened before the
/// compaction (it registers no snapshot, so the skip still fires) keeps
/// the version holding `L`. After the skip `L`'s file stays (deferred,
/// 048a); the iterator then walks through `L`'s range against the model
/// at its sequence, reading `L` through its pinned version. Once it
/// drops, the next flush's purge deletes `L`'s file.
pub fn skip_with_held_iterator() {
    let ctx = "skip_with_held_iterator";
    let mut s = skip_store(false, ctx);
    let seq = s.db.snapshot().seq();
    let want = s.model.live(seq);
    let mut it =
        s.db.iter(IterOptions::default())
            .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    let (_, _, skipped) = compact_counted(&s, 10, ctx);
    assert_eq!(skipped, 1, "{ctx}: inputs_skipped rises by 1");
    assert!(
        !disk::tables(&s.fs).iter().any(|(_, t)| t.number == 10),
        "{ctx}: the edit removes L"
    );
    assert!(
        s.fs.exists(&disk::table_path(10)),
        "{ctx}: L's file stays while the iterator holds its version (deferred)"
    );
    s.cfs.reads.reset();
    let got = check::walk_fwd(&mut it, ctx);
    check::assert_pairs(&got, &want, &format!("{ctx}: the held iterator at {seq}"));
    let (_, reads) = s.cfs.reads.of_table(10);
    assert!(
        reads > 0,
        "{ctx}: the held iterator reads L through its pinned version"
    );
    drop(it);
    assert!(
        s.fs.exists(&disk::table_path(10)),
        "{ctx}: L's file waits for the purge"
    );
    write(
        &s.db,
        &mut s.model,
        &[Op::Put(kk(990), vv(990))],
        false,
        ctx,
    );
    s.db.flush().unwrap();
    assert!(
        !s.fs.exists(&disk::table_path(10)),
        "{ctx}: the purge after the iterator dropped deletes L's file"
    );
    check::full(&s.db, &s.model, At::latest(&s.db), &format!("{ctx}: after"));
}
