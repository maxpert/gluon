//! Slice 059c re-review 5 (`the design notes` §19, §20):
//! once a repair has committed, no later fault lets a repair or an open
//! replay a WAL record that lies past a damaged record of the old chain;
//! and decision 2's link (an unsealed tail) is pinned.
//!
//! **M1.** When the old chain stops at a bad record in segment `j` before
//! its tail `T`, the segments `j..=T` lost bytes, so they are copied into
//! `lost/` before the commit and removed from `wal/` after it. The new
//! floor segment `w` links to `T`. If some of those removals happen and a
//! later one fails (EIO) or is cut by a crash, a manifest-lost
//! (`rebuild_manifest`) repair may find the chain `… → T → w` without `j`,
//! replay records from past the damage, and produce a state that never
//! existed (a hole, then present keys). Ported from the reviewer's
//! `baselines/repair-poc-2026-12-17/review6_link_scratch.rs`.
//!
//! The stores are `repair_review2_util::wal_store` (the fixture plus 2,000
//! synced puts of `zz` keys over WAL segments of 64 KiB, one put per
//! record) with one bit flipped in the middle record of segment `j`,
//! counting the segments at or above the manifest's WAL floor:
//!
//! - **before the tail:** `j = T - 1` (the reviewer's store);
//! - **middle:** the middle segment, at least one segment between `j` and
//!   `T` (so a cut can leave `j` gone and both `j + 1` and `T` present).
//!
//! The reference for each store: a repair (manifest path) of a fork of the
//! untouched store, then a `rebuild_manifest` repair, then a strict open.
//!
//! 1. [`eio_on_a_copied_segment_removal_then_rebuild_matches_the_reference`]:
//!    for each segment `n` in `j..=T`, a repair whose post-commit removal
//!    (or move) of `wal/n` fails with EIO; the repair returns `Ok`; then a
//!    `rebuild_manifest` repair and a strict open.
//! 2. [`crash_at_each_copied_segment_removal_then_rebuild_matches_the_reference`]:
//!    for each post-commit removal (or move) of a segment in `j..=T`, a
//!    power cut at that event, then a Process crash (and a power loss,
//!    which keeps a prefix of `wal/`'s pending operations), each over
//!    `GLUON_CRASH_SEEDS` seeds (default 2); then a `rebuild_manifest`
//!    repair and a strict open.
//!
//!    In both, the outcome is checked only by what is visible:
//!    - no `zz` key at or past the damaged record's key reads;
//!    - no missing `zz` key is followed by a present one;
//!    - the `zz` keys that read equal the reference's, key by key;
//!    - every fixture key and `zz` key reads what it reads after the
//!      reference;
//!    - the rebuild's `wal.records_merged` equals the reference rebuild's.
//!
//!    A strict open of the faulted store before the rebuild must also read
//!    the reference's `zz` keys (the invariant covers open too).
//! 3. [`unsealed_tail_rerun_after_a_failed_current_tmp_matches_the_reference`]
//!    pins decision 2 (`repair.rs` `out.link = Some((t, e))`, the chain
//!    reaches its tail but the tail is not sealed): a store `B` carrying a
//!    table copied from a later fork, whose seqs lie above `B`'s WAL tail;
//!    a `rebuild_manifest` repair whose creation of `CURRENT.tmp` fails;
//!    then a rerun. The rerun's `wal.records_merged`, `wal.bytes_lost`,
//!    `lost()` and every key it reads equal a reference repair of the
//!    untouched `B`.
//!
//! Decisions the rulings did not settle:
//!
//! - **The damaged record's key** is read from the original segment bytes
//!   of the damaged record (`zz` and eight digits). The reference must read
//!   exactly the `zz` keys below it (precondition, labelled "reference").
//! - **"Remove index"** is any post-commit event that removes or renames
//!   away `wal/n` for `n` in `j..=T`, found from the reference run's event
//!   log, so the test does not depend on the order (fix (a) reverses it) or
//!   on removal against a move.
//! - **The EIO case** fails every post-commit removal or rename of `wal/n`
//!   for one `n` at a time, over every `n` in `j..=T`, not only `T`.
//! - **The power-loss image** is added to the Process image the ruling
//!   names. With `SimFs`'s default model a power loss keeps a prefix of
//!   each directory's pending operations, so its images are those of a
//!   Process crash at an earlier removal.
//! - **The reference count for `records_merged`** is a `rebuild_manifest`
//!   repair after the unfaulted reference repair, not the reference repair
//!   itself (which merged the WAL into its tables).
//! - **Test 3 merges no record in either run.** On the manifest-lost path
//!   an unsealed tail means a table holds a seq above every WAL seq, and
//!   the path keeps only WAL records above the highest table seq. So
//!   "merges exactly the reference records" is checked with
//!   `records_merged`, `bytes_lost` and `lost()` together: without the
//!   link the rerun takes the leftover `w` for a one-segment chain and
//!   counts every old segment as lost. A strict open of `B` after the
//!   failed run is not checked (§19 L1, a follow-up).

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, is_current_tmp, put_file};
use repair_review2_util::{
    PUTS, Rec, crash_at, reads, record_events, wal_dir, wal_segments, wal_store, zz, zz_present,
    zz_value,
};
use repair_util::{
    arc, dir, expected_last_seq, flip, opts, panic_text, reopen, ropts, run_repair, seeds, state,
};
use verify_util::wal_records;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|b| **b).count()
}

/// The first missing `zz` key followed by a present one, and that one.
fn hole_then_present(v: &[bool]) -> Option<(usize, usize)> {
    let gap = v.iter().position(|b| !*b)?;
    let after = v[gap..].iter().position(|b| *b)? + gap;
    Some((gap, after))
}

// ───────────────────────────── the stores ─────────────────────────────

#[derive(Debug, Clone, Copy)]
enum Damage {
    /// The bad record is in `T - 1`.
    BeforeTail,
    /// The bad record is in the middle segment, at least one segment
    /// between it and `T`.
    Middle,
}

struct Store {
    name: String,
    fs: SimFs,
    /// The damaged segment `j` and the tail `T`.
    j: u64,
    t: u64,
    /// The segments `j..=T` (number, name).
    copied: Vec<(u64, String)>,
    /// The index of the `zz` key of the damaged record.
    first_lost: usize,
}

/// The first `zz` key (`zz` and eight digits) in `bytes`.
fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

fn store(d: Damage) -> Store {
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<(u64, String, Vec<u8>)> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    let name = format!("{d:?}");
    let i = match d {
        Damage::BeforeTail => segs.len().saturating_sub(2),
        Damage::Middle => segs.len() / 2,
    };
    let need = match d {
        Damage::BeforeTail => i + 2 == segs.len(),
        Damage::Middle => i + 2 < segs.len(),
    };
    assert!(
        segs.len() >= 3 && need,
        "test bug: {name}: segments at or above the floor {floor}: {:?}, damaged index {i}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (j, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {name}: {seg} holds {} records, want at least 4",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    let first_lost = zz_key_in(&orig[a..b])
        .unwrap_or_else(|| panic!("test bug: {name}: the damaged record of {seg} holds no zz key"));
    assert!(
        first_lost > 0 && first_lost < PUTS as usize,
        "test bug: {name}: the damaged record holds zz{first_lost}"
    );
    flip(&*arc(&fs), &wal_dir().join(&seg), ((a + b) / 2) as u64);
    let t = segs.last().map(|s| s.0).unwrap_or_default();
    let copied = segs[i..].iter().map(|s| (s.0, s.1.clone())).collect();
    Store {
        name,
        fs,
        j,
        t,
        copied,
        first_lost,
    }
}

// ───────────────────────────── the reference ─────────────────────────────

struct Reference {
    /// The `zz` keys a strict open reads after the reference repair.
    zz: Vec<bool>,
    /// Every fixture and `zz` key's read after the reference rebuild.
    reads: Vec<Option<Vec<u8>>>,
    /// The reference rebuild's `wal.records_merged`.
    merged: u64,
}

/// A repair of a fork of the untouched store, a strict open (of a fork),
/// then a `rebuild_manifest` repair and a strict open.
fn reference(s: &Store) -> Reference {
    let ctx = format!("{}: reference", s.name);
    let fs = s.fs.fork();
    let r0 = run_repair(&fs, &ropts(), &ctx);
    let zz = zz_present(&reopen(&fs.fork(), &ctx), &ctx);
    let want: Vec<bool> = (0..PUTS as usize).map(|i| i < s.first_lost).collect();
    assert!(
        r0.wal.records_merged > 0 && r0.lost() && zz == want,
        "reference: {}: the reference repair must merge WAL records, report a loss, and read \
         exactly the zz keys below the damaged record's zz{} (segment {:#x}, tail {:#x}): merged \
         {}, lost() {}, {} zz keys, first hole then present {:?}",
        s.name,
        s.first_lost,
        s.j,
        s.t,
        r0.wal.records_merged,
        r0.lost(),
        count(&zz),
        hole_then_present(&zz)
    );
    let rr = run_repair(&fs, &rebuild(), &format!("{ctx} rebuild"));
    let db = reopen(&fs, &format!("{ctx} rebuild"));
    let reads = reads(&db, &format!("{ctx} rebuild"));
    let zzr = zz_present(&db, &format!("{ctx} rebuild"));
    drop(db);
    assert!(
        zzr == zz,
        "{ctx}: a rebuild_manifest repair after a committed, unfaulted repair reads {} zz keys \
         (first hole then present {:?}), the repair {}",
        count(&zzr),
        hole_then_present(&zzr),
        count(&zz)
    );
    Reference {
        zz,
        reads,
        merged: rr.wal.records_merged,
    }
}

/// On the image `fs` of a committed repair that met a fault after its
/// commit: a strict open (of a fork) reads the reference's `zz` keys; then
/// a `rebuild_manifest` repair and a strict open give the reference's
/// outcome. Panics (naming `ctx`) with every violation.
fn check(fs: &SimFs, s: &Store, r: &Reference, ctx: &str) {
    let mut bad: Vec<String> = Vec::new();
    {
        let zz = zz_present(
            &reopen(&fs.fork(), &format!("{ctx}: open before the rebuild")),
            ctx,
        );
        if zz != r.zz {
            bad.push(format!(
                "a strict open before the rebuild reads {} zz keys (first hole then present \
                 {:?}), the reference {}",
                count(&zz),
                hole_then_present(&zz),
                count(&r.zz)
            ));
        }
    }
    let r1 = run_repair(fs, &rebuild(), &format!("{ctx}: rebuild"));
    let db = reopen(fs, &format!("{ctx}: open after the rebuild"));
    let zz = zz_present(&db, ctx);
    let all = reads(&db, ctx);
    drop(db);
    let past: Vec<usize> = (s.first_lost..PUTS as usize).filter(|&i| zz[i]).collect();
    if !past.is_empty() {
        bad.push(format!(
            "{} zz keys at or past the damaged record's zz{} read (first {:?}): records from \
             past the damage were replayed",
            past.len(),
            s.first_lost,
            &past[..past.len().min(4)]
        ));
    }
    if let Some((gap, after)) = hole_then_present(&zz) {
        bad.push(format!(
            "zz{gap} is missing but zz{after} reads: a state that never existed"
        ));
    }
    if zz != r.zz {
        bad.push(format!(
            "{} zz keys read, the reference {} ({} keys differ)",
            count(&zz),
            count(&r.zz),
            zz.iter().zip(&r.zz).filter(|(a, b)| a != b).count()
        ));
    }
    if all != r.reads {
        bad.push(format!(
            "{} of {} fixture and zz keys read otherwise than after the reference",
            all.iter().zip(&r.reads).filter(|(a, b)| a != b).count(),
            all.len()
        ));
    }
    if r1.wal.records_merged != r.merged {
        bad.push(format!(
            "the rebuild merged {} WAL records, the reference rebuild {}",
            r1.wal.records_merged, r.merged
        ));
    }
    assert!(
        bad.is_empty(),
        "{ctx}: after the committed repair, a rebuild_manifest repair and a strict open: {} \
         (rebuild report: records_merged {}, bytes_lost {}, lost() {}; §19 M1: once the commit \
         is done, no later fault may let a repair or an open replay a record past the damaged \
         record)",
        bad.join("; "),
        r1.wal.records_merged,
        r1.wal.bytes_lost,
        r1.lost()
    );
}

/// Named checks, each run on its context.
type Cases<'a> = Vec<(String, Box<dyn Fn(&str) + 'a>)>;

/// Runs each case, collecting failures; panics naming each one.
fn each(what: &str, cases: Cases<'_>) {
    assert!(!cases.is_empty(), "test bug: {what}: no case");
    let mut failed = Vec::new();
    for (ctx, f) in &cases {
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(ctx)));
        if let Err(p) = r {
            eprintln!("{ctx} FAILED: {}", panic_text(p.as_ref()));
            failed.push(ctx.clone());
        }
    }
    assert!(
        failed.is_empty(),
        "{what}: {} of {} cases failing: {failed:?} (replay a seed with GLUON_CRASH_SEED=n)",
        failed.len(),
        cases.len()
    );
}

/// Whether `rec` removes or renames away `wal/<name>`.
fn touches(rec: &Rec, name: &str) -> bool {
    let p = format!("wal/{name}");
    match rec {
        Rec::Remove(a) | Rec::Rename(a, _) => *a == p,
        _ => false,
    }
}

// ─────────────────────────── 1. EIO on a removal ───────────────────────────

/// A fork of the store after a repair whose post-commit removal or rename
/// of `wal/<name>` fails with EIO. The repair must return `Ok`.
fn eio_after_commit(s: &Store, name: &str, ctx: &str) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let hit = Arc::new(AtomicBool::new(false));
    {
        let (c, hit) = (commit.clone(), Arc::clone(&hit));
        let p = wal_dir().join(name);
        hook.set_hook(move |e| {
            let ph = c.see(e);
            match *e {
                Ev::Remove(a) | Ev::Rename(a, _) if ph == Phase::Committed && a == p => {
                    hit.store(true, Ordering::Relaxed);
                    Err(eio())
                }
                _ => Ok(()),
            }
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
    hook.clear_hook();
    assert!(
        hit.load(Ordering::Relaxed),
        "{ctx}: the repair never removed or moved wal/{name} after its commit (§2.6 step 4)"
    );
    if let Err(e) = res {
        panic!("{ctx}: the repair returned Err after its commit (review 1 H1): {e:?}");
    }
    fs
}

/// Both stores with their references.
fn stores() -> Vec<(Store, Reference)> {
    [Damage::BeforeTail, Damage::Middle]
        .into_iter()
        .map(|d| {
            let s = store(d);
            let r = reference(&s);
            (s, r)
        })
        .collect()
}

#[test]
fn eio_on_a_copied_segment_removal_then_rebuild_matches_the_reference() {
    let all = stores();
    let mut cases: Cases<'_> = Vec::new();
    for (s, r) in &all {
        for (n, name) in &s.copied {
            let ctx = format!(
                "{}: EIO on the post-commit removal of wal/{name} (segment {n:#x}; damaged \
                 {:#x}, tail {:#x})",
                s.name, s.j, s.t
            );
            cases.push((
                ctx,
                Box::new(move |ctx: &str| {
                    let fs = eio_after_commit(s, name, ctx);
                    check(&fs, s, r, ctx);
                }),
            ));
        }
    }
    each("EIO on a copied segment's post-commit removal", cases);
}

// ───────────────────────── 2. a crash between removals ─────────────────────────

/// The events of an unfaulted repair of `s` that remove or rename away a
/// segment of `j..=T` after the commit, with the event log.
fn removal_events(s: &Store) -> (Vec<usize>, Vec<(Phase, Rec)>) {
    let (res, log, _) = record_events(&s.fs, &ropts());
    if let Err(e) = res {
        panic!(
            "test bug: {}: the recorded repair returned Err: {e:?}",
            s.name
        );
    }
    let mut ats: Vec<usize> = Vec::new();
    for (_, name) in &s.copied {
        let found: Vec<usize> = log
            .iter()
            .enumerate()
            .filter(|(_, (ph, rec))| *ph == Phase::Committed && touches(rec, name))
            .map(|(i, _)| i)
            .collect();
        assert!(
            !found.is_empty(),
            "{}: the repair never removed or moved wal/{name} after its commit (§2.6 step 4)",
            s.name
        );
        ats.extend(found);
    }
    ats.sort_unstable();
    (ats, log)
}

#[test]
fn crash_at_each_copied_segment_removal_then_rebuild_matches_the_reference() {
    let all = stores();
    let mut cases: Cases<'_> = Vec::new();
    for (s, r) in &all {
        let (ats, log) = removal_events(s);
        for at in ats {
            for seed in seeds(2) {
                for kind in [CrashKind::Process, CrashKind::PowerLoss] {
                    let want = log[at].1.clone();
                    let ctx = format!(
                        "seed {seed}, {kind:?}, {}: power cut at event {at} ({want:?}; damaged \
                         {:#x}, tail {:#x})",
                        s.name, s.j, s.t
                    );
                    cases.push((
                        ctx,
                        Box::new(move |ctx: &str| {
                            let (img, hit) = crash_at(&s.fs, &ropts(), at, kind, seed);
                            assert!(
                                hit.as_ref() == Some(&want),
                                "test bug: {ctx}: the cut hit {hit:?}"
                            );
                            check(&img, s, r, ctx);
                        }),
                    ));
                }
            }
        }
    }
    each("a crash at a copied segment's post-commit removal", cases);
}

// ─────────────────────── 3. decision 2: the unsealed link ───────────────────────

/// `wal_store` (`B`) plus the tables a later fork `A` of it flushed after
/// 50 more puts (`zz(100_000 + i)`): their seqs lie above `B`'s WAL tail,
/// so a `rebuild_manifest` repair finds a chain reaching its tail that it
/// does not seal. Returns `B` and the extra keys.
fn unsealed_store() -> (SimFs, Vec<Vec<u8>>) {
    let b = wal_store();
    let a = b.fork();
    let before: BTreeSet<String> = a.list(dir()).unwrap().into_iter().collect();
    let extra: Vec<Vec<u8>> = (0..50).map(|i| zz(100_000 + i)).collect();
    {
        let db = Db::open(arc(&a), dir(), opts()).expect("test: open A");
        for k in &extra {
            db.put(k, &zz_value()).expect("test: put");
        }
        db.flush().expect("test: flush");
        db.close().expect("test: close");
    }
    let new_tables: Vec<String> = a
        .list(dir())
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb") && !before.contains(n))
        .collect();
    assert!(
        !new_tables.is_empty(),
        "test bug: the later fork flushed no table"
    );
    for n in &new_tables {
        let bytes = a.read_all(&dir().join(n)).unwrap();
        put_file(&*arc(&b), &dir().join(n), &bytes);
    }
    (b, extra)
}

struct Outcome {
    merged: u64,
    bytes_lost: u64,
    lost: bool,
    last_seq: u64,
    reads: Vec<Option<Vec<u8>>>,
    extra: Vec<Option<Vec<u8>>>,
}

fn rebuild_and_read(fs: &SimFs, extra: &[Vec<u8>], ctx: &str) -> Outcome {
    let r = run_repair(fs, &rebuild(), ctx);
    let db = reopen(fs, ctx);
    let reads = reads(&db, ctx);
    let extra = extra
        .iter()
        .map(|k| db.get(k).unwrap_or_else(|e| panic!("{ctx}: get: {e}")))
        .collect();
    drop(db);
    Outcome {
        merged: r.wal.records_merged,
        bytes_lost: r.wal.bytes_lost,
        lost: r.lost(),
        last_seq: r.last_seq,
        reads,
        extra,
    }
}

#[test]
fn unsealed_tail_rerun_after_a_failed_current_tmp_matches_the_reference() {
    let name = "an unsealed tail (a table above the WAL tail), rebuild_manifest";
    let (b, extra) = unsealed_store();
    let wal_last = expected_last_seq(&b.fork());
    let r0 = rebuild_and_read(&b.fork(), &extra, &format!("{name}: reference"));
    assert!(
        r0.last_seq > wal_last
            && r0
                .extra
                .iter()
                .all(|v| v.as_deref() == Some(&zz_value()[..])),
        "test bug: {name}: the reference's last_seq {} is not above the WAL's {wal_last}, or the \
         later table's keys do not read: the tail would be sealed",
        r0.last_seq
    );

    let fs = b.fork();
    let hook = HookFs::over(&fs);
    let failed = Arc::new(Mutex::new(false));
    {
        let failed = Arc::clone(&failed);
        hook.set_hook(move |e| match *e {
            Ev::Create(p) if is_current_tmp(p) => {
                *failed.lock().unwrap_or_else(|p| p.into_inner()) = true;
                Err(eio())
            }
            _ => Ok(()),
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    assert!(
        *failed.lock().unwrap_or_else(|p| p.into_inner()) && res.is_err(),
        "test bug: {name}: the creation of CURRENT.tmp was not failed, or the repair returned \
         Ok: {:?}",
        res.map(|r| r.lost())
    );

    let ctx = format!("{name}: rerun after the creation of CURRENT.tmp failed");
    let r1 = rebuild_and_read(&fs, &extra, &ctx);
    eprintln!(
        "{name}: reference merged {} bytes_lost {} lost() {} last_seq {} (WAL {wal_last}); rerun \
         merged {} bytes_lost {} lost() {}",
        r0.merged, r0.bytes_lost, r0.lost, r0.last_seq, r1.merged, r1.bytes_lost, r1.lost
    );
    let mut bad: Vec<String> = Vec::new();
    if r1.merged != r0.merged {
        bad.push(format!(
            "records_merged {}, the reference {}",
            r1.merged, r0.merged
        ));
    }
    if r1.bytes_lost != r0.bytes_lost {
        bad.push(format!(
            "wal.bytes_lost {}, the reference {}",
            r1.bytes_lost, r0.bytes_lost
        ));
    }
    if r1.lost != r0.lost {
        bad.push(format!("lost() {}, the reference {}", r1.lost, r0.lost));
    }
    if r1.reads != r0.reads || r1.extra != r0.extra {
        bad.push(format!(
            "{} keys read otherwise than after the reference",
            r1.reads
                .iter()
                .zip(&r0.reads)
                .filter(|(a, b)| a != b)
                .count()
                + r1.extra
                    .iter()
                    .zip(&r0.extra)
                    .filter(|(a, b)| a != b)
                    .count()
        ));
    }
    let names: Vec<String> = wal_segments(&fs).into_iter().map(|s| s.1).collect();
    assert!(
        bad.is_empty(),
        "{ctx}: {} (§19 decision 2: the new floor segment links to the old chain's tail even \
         when it is not sealed, so a rerun after a failure before the commit salvages exactly \
         what the reference did; wal/ now {names:?})",
        bad.join("; ")
    );
}
