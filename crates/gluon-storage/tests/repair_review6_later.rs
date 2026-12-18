//! Slice 059c re-review 5 (`the design notes` §19 M1),
//! added by the implementer: the invariant holds across *later* passes
//! that take the old WAL segments out of `wal/`, not only the repair's own.
//!
//! §19 M1's invariant: once a repair has committed, no sequence of later
//! faults lets a repair or an open replay a WAL record that lies past a
//! damaged record of the old chain. `repair_review6_link.rs` covers the
//! committing repair's own removals. Here every post-commit removal or
//! move of a segment in `j..=T` (the damaged segment to the old tail)
//! fails with EIO, so all of them stay in `wal/`, the new floor segment
//! `w` still linking to `T`. Then a later pass takes them out and is cut:
//!
//! 1. [`open_cut_at_each_leftover_removal_then_rebuild_matches_the_reference`]:
//!    a strict `Db::open` removes them as segments below its floor (its
//!    step 9). Before this fix it removed them in listing order
//!    (ascending): `j` first, so a cut after it left `w → T → … → j + 1`,
//!    a chain that a `rebuild_manifest` repair took from floor `j + 1`.
//! 2. [`rerun_cut_at_each_leftover_move_then_rebuild_matches_the_reference`]:
//!    a rerun of the repair (manifest path) moves them into `lost/` after
//!    its own commit. Before this fix it moved them in ascending order.
//!
//! Each cut is a power cut at that event, then a Process crash and a power
//! loss, over `GLUON_CRASH_SEEDS` seeds (default 2); then a
//! `rebuild_manifest` repair and a strict open, checked as in
//! `repair_review6_link.rs` against the same reference (no `zz` key at or
//! past the damaged record's reads, no hole followed by a present key,
//! every key reads as after the reference).

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio};
use repair_review2_util::{
    PUTS, Rec, crash_at, reads, record_events, wal_dir, wal_segments, wal_store, zz_present,
};
use repair_util::{arc, dir, flip, opts, panic_text, reopen, ropts, run_repair, seeds, state};
use verify_util::wal_records;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn count(v: &[bool]) -> usize {
    v.iter().filter(|b| **b).count()
}

fn hole_then_present(v: &[bool]) -> Option<(usize, usize)> {
    let gap = v.iter().position(|b| !*b)?;
    let after = v[gap..].iter().position(|b| *b)? + gap;
    Some((gap, after))
}

#[derive(Debug, Clone, Copy)]
enum Damage {
    BeforeTail,
    Middle,
}

struct Store {
    name: String,
    fs: SimFs,
    j: u64,
    t: u64,
    /// The segments `j..=T` (number, name).
    copied: Vec<(u64, String)>,
    first_lost: usize,
}

fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

/// `repair_review6_link.rs`'s stores: `wal_store` with one bit flipped in
/// the middle record of `T - 1` or of the middle segment.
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
    assert!(
        segs.len() >= 3 && i + 2 <= segs.len(),
        "test bug: {name}: segments {:?}",
        segs.iter().map(|s| s.0).collect::<Vec<_>>()
    );
    let (j, seg, orig) = segs[i].clone();
    let recs = wal_records(&orig);
    assert!(
        recs.len() >= 4,
        "test bug: {name}: {seg} holds too few records"
    );
    let (a, b) = recs[recs.len() / 2];
    let first_lost = zz_key_in(&orig[a..b])
        .unwrap_or_else(|| panic!("test bug: {name}: the damaged record holds no zz key"));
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

struct Reference {
    zz: Vec<bool>,
    reads: Vec<Option<Vec<u8>>>,
}

fn reference(s: &Store) -> Reference {
    let ctx = format!("{}: reference", s.name);
    let fs = s.fs.fork();
    run_repair(&fs, &ropts(), &ctx);
    let zz = zz_present(&reopen(&fs.fork(), &ctx), &ctx);
    let want: Vec<bool> = (0..PUTS as usize).map(|i| i < s.first_lost).collect();
    assert!(
        zz == want,
        "reference: {}: reads {} zz keys, want the {} below the damaged record",
        s.name,
        count(&zz),
        s.first_lost
    );
    run_repair(&fs, &rebuild(), &format!("{ctx} rebuild"));
    let db = reopen(&fs, &format!("{ctx} rebuild"));
    let reads = reads(&db, &ctx);
    drop(db);
    Reference { zz, reads }
}

/// A strict open of (a fork of) `fs` reads the reference's `zz` keys; then
/// a `rebuild_manifest` repair and a strict open read what the reference
/// reads, with no key past the damaged record.
fn check(fs: &SimFs, s: &Store, r: &Reference, ctx: &str) {
    let mut bad: Vec<String> = Vec::new();
    let zz = zz_present(&reopen(&fs.fork(), &format!("{ctx}: open")), ctx);
    if zz != r.zz {
        bad.push(format!(
            "a strict open before the rebuild reads {} zz keys (first hole then present {:?}), \
             the reference {}",
            count(&zz),
            hole_then_present(&zz),
            count(&r.zz)
        ));
    }
    let r1 = run_repair(fs, &rebuild(), &format!("{ctx}: rebuild"));
    let db = reopen(fs, &format!("{ctx}: open after the rebuild"));
    let zz = zz_present(&db, ctx);
    let all = reads(&db, ctx);
    drop(db);
    let past = (s.first_lost..PUTS as usize).filter(|&i| zz[i]).count();
    if past > 0 {
        bad.push(format!(
            "{past} zz keys at or past the damaged record's zz{} read",
            s.first_lost
        ));
    }
    if let Some((gap, after)) = hole_then_present(&zz) {
        bad.push(format!("zz{gap} is missing but zz{after} reads"));
    }
    if all != r.reads {
        bad.push(format!(
            "{} keys read otherwise than after the reference",
            all.iter().zip(&r.reads).filter(|(a, b)| a != b).count()
        ));
    }
    assert!(
        bad.is_empty(),
        "{ctx}: {} (rebuild: records_merged {}, bytes_lost {}; §19 M1)",
        bad.join("; "),
        r1.wal.records_merged,
        r1.wal.bytes_lost
    );
}

type Cases<'a> = Vec<(String, Box<dyn Fn(&str) + 'a>)>;

fn each(what: &str, cases: Cases<'_>) {
    assert!(!cases.is_empty(), "test bug: {what}: no case");
    let mut failed = Vec::new();
    for (ctx, f) in &cases {
        if let Err(p) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(ctx))) {
            eprintln!("{ctx} FAILED: {}", panic_text(p.as_ref()));
            failed.push(ctx.clone());
        }
    }
    assert!(
        failed.is_empty(),
        "{what}: {} of {} cases failing: {failed:?}",
        failed.len(),
        cases.len()
    );
}

/// Whether `rec` removes or renames away `wal/<n>` for some `n` of `j..=T`.
fn takes_copied(s: &Store, rec: &Rec) -> bool {
    s.copied.iter().any(|(_, name)| {
        let p = format!("wal/{name}");
        matches!(rec, Rec::Remove(a) | Rec::Rename(a, _) if *a == p)
    })
}

/// The store after a committed repair whose every post-commit removal or
/// move of a segment of `j..=T` failed with EIO: all of them are still in
/// `wal/`, the new floor segment linking to `T`.
fn with_leftovers(s: &Store) -> SimFs {
    let fs = s.fs.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let hit = Arc::new(AtomicBool::new(false));
    {
        let (c, hit) = (commit.clone(), Arc::clone(&hit));
        let paths: Vec<_> = s.copied.iter().map(|(_, n)| wal_dir().join(n)).collect();
        hook.set_hook(move |e| {
            let ph = c.see(e);
            match *e {
                Ev::Remove(a) | Ev::Rename(a, _)
                    if ph == Phase::Committed && paths.iter().any(|p| p == a) =>
                {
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
        hit.load(Ordering::Relaxed) && res.is_ok(),
        "test bug: {}: the repair never tried to take a segment of j..=T out, or failed: {:?}",
        s.name,
        res.map(|r| r.lost())
    );
    let left: Vec<u64> = wal_segments(&fs).into_iter().map(|x| x.0).collect();
    assert!(
        s.copied.iter().all(|(n, _)| left.contains(n)),
        "test bug: {}: segments of {:#x}..={:#x} left: {left:?}",
        s.name,
        s.j,
        s.t
    );
    fs
}

fn stores() -> Vec<(Store, Reference, SimFs)> {
    [Damage::BeforeTail, Damage::Middle]
        .into_iter()
        .map(|d| {
            let s = store(d);
            let r = reference(&s);
            let base = with_leftovers(&s);
            check(
                &base.fork(),
                &s,
                &r,
                &format!("{}: leftovers, uncut", s.name),
            );
            (s, r, base)
        })
        .collect()
}

// ─────────────────────── 1. open's removal of the leftovers ───────────────────────

/// A strict open of a fork of `base`, its events recorded.
fn open_events(base: &SimFs) -> Vec<Rec> {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let log: Arc<Mutex<Vec<Rec>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let log = Arc::clone(&log);
        hook.set_hook(move |e| {
            let r = match *e {
                Ev::Remove(p) => Rec::Remove(rel(p)),
                Ev::Rename(a, b) => Rec::Rename(rel(a), rel(b)),
                _ => Rec::Other,
            };
            log.lock().unwrap_or_else(|p| p.into_inner()).push(r);
            Ok(())
        });
    }
    let db = Db::open(hook.clone() as Arc<dyn Fs>, dir(), opts()).expect("test: open");
    hook.clear_hook();
    drop(db);
    std::mem::take(&mut *log.lock().unwrap_or_else(|p| p.into_inner()))
}

fn rel(p: &std::path::Path) -> String {
    p.strip_prefix(dir())
        .map(|r| r.display().to_string())
        .unwrap_or_else(|_| p.display().to_string())
}

/// A strict open of a fork of `base` with a power cut at its event `at`,
/// then the image of a crash of `kind`.
fn open_cut_at(base: &SimFs, at: usize, kind: CrashKind, seed: u64) -> (SimFs, Option<Rec>) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let n = Arc::new(AtomicUsize::new(0));
    let hit: Arc<Mutex<Option<Rec>>> = Arc::new(Mutex::new(None));
    {
        let (sim, n, hit) = (fs.clone(), Arc::clone(&n), Arc::clone(&hit));
        hook.set_hook(move |e| {
            if n.fetch_add(1, Ordering::Relaxed) == at {
                sim.cut_power();
                let r = match *e {
                    Ev::Remove(p) => Rec::Remove(rel(p)),
                    Ev::Rename(a, b) => Rec::Rename(rel(a), rel(b)),
                    _ => Rec::Other,
                };
                *hit.lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
                return Err(std::io::Error::other("power cut"));
            }
            Ok(())
        });
    }
    let res = Db::open(hook.clone() as Arc<dyn Fs>, dir(), opts());
    hook.clear_hook();
    drop(res);
    let hit = hit.lock().unwrap_or_else(|p| p.into_inner()).clone();
    (fs.crash(kind, &mut SimRng::new(seed ^ 0x059C_6001)), hit)
}

#[test]
fn open_cut_at_each_leftover_removal_then_rebuild_matches_the_reference() {
    let all = stores();
    let mut cases: Cases<'_> = Vec::new();
    for (s, r, base) in &all {
        let log = open_events(base);
        let ats: Vec<usize> = log
            .iter()
            .enumerate()
            .filter(|(_, rec)| takes_copied(s, rec))
            .map(|(i, _)| i)
            .collect();
        assert!(
            ats.len() == s.copied.len(),
            "test bug: {}: the open took {} of the {} leftover segments out: {log:?}",
            s.name,
            ats.len(),
            s.copied.len()
        );
        for at in ats {
            for seed in seeds(2) {
                for kind in [CrashKind::Process, CrashKind::PowerLoss] {
                    let want = log[at].clone();
                    let ctx = format!(
                        "seed {seed}, {kind:?}, {}: open cut at event {at} ({want:?}; damaged \
                         {:#x}, tail {:#x})",
                        s.name, s.j, s.t
                    );
                    cases.push((
                        ctx,
                        Box::new(move |ctx: &str| {
                            let (img, hit) = open_cut_at(base, at, kind, seed);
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
    each("an open cut while it removes the leftovers", cases);
}

// ─────────────────────── 2. a rerun's move of the leftovers ───────────────────────

#[test]
fn rerun_cut_at_each_leftover_move_then_rebuild_matches_the_reference() {
    let all = stores();
    let mut cases: Cases<'_> = Vec::new();
    for (s, r, base) in &all {
        let (res, log, _) = record_events(base, &ropts());
        assert!(res.is_ok(), "test bug: {}: the rerun failed", s.name);
        let ats: Vec<usize> = log
            .iter()
            .enumerate()
            .filter(|(_, (ph, rec))| *ph == Phase::Committed && takes_copied(s, rec))
            .map(|(i, _)| i)
            .collect();
        assert!(
            ats.len() == s.copied.len(),
            "test bug: {}: the rerun took {} of the {} leftover segments out",
            s.name,
            ats.len(),
            s.copied.len()
        );
        for at in ats {
            for seed in seeds(2) {
                for kind in [CrashKind::Process, CrashKind::PowerLoss] {
                    let want = log[at].1.clone();
                    let ctx = format!(
                        "seed {seed}, {kind:?}, {}: rerun cut at event {at} ({want:?}; damaged \
                         {:#x}, tail {:#x})",
                        s.name, s.j, s.t
                    );
                    cases.push((
                        ctx,
                        Box::new(move |ctx: &str| {
                            let (img, hit) = crash_at(base, &ropts(), at, kind, seed);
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
    each("a rerun cut while it moves the leftovers", cases);
}
