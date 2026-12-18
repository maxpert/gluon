//! Slice 059c re-review 8 (`the design notes` §25), the
//! implementer's tests beside `repair_review9_floor.rs`. They pin the M1
//! mechanism (the link open crosses, and the floor marker) and M2's retry,
//! which `repair_review9_floor.rs` leaves to the implementer.
//!
//! 1. [`failed_rebuild_with_live_records_keeps_the_old_store_opening`] (M1)
//!    on the `rv9_b` store (1,000 synced `yy` puts in the live WAL, a chain stop
//!    below the manifest floor). After a `rebuild_manifest` repair fails
//!    before its commit, strict and lenient opens read what they read
//!    before, `yy` keys included. With the new floor segment's `first_seq`
//!    at the repair's `last_seq + 1` (below the old tail's next seq) open
//!    would fail the seq check across the link; and the failed run leaves
//!    no floor marker behind.
//! 2. [`a_marked_link_is_never_crossed_after_the_commit`] (M1) on the same store:
//!    a committed `rebuild_manifest` repair (which loses the `yy` records:
//!    its chain stops below the floor), an open with 100 synced `xx` puts,
//!    a crash, then subsets of the old segments put back into `wal/` (as
//!    removals that did not survive would leave them), then a second
//!    `rebuild_manifest` repair. No `yy` key comes back, every fixture and
//!    `zz` key reads as after the first repair, and every `xx` key reads
//!    when the damaged segment is not among those put back. Its mutant is
//!    the marker's creation in `repair` removed: the second repair then
//!    crosses the link and merges the `yy` records. Test 1's mutant is the
//!    raise of `last_seq` to the old tail's seq removed.
//! 3. [`records_after_a_boundary_are_kept`] (M2): a middle segment at or
//!    above the floor truncated, then a `rebuild_manifest` repair: every
//!    `zz` key whose record lies in a segment after the truncated one
//!    reads, and the loss before it is reported.
//!
//! With the whole old chain from the damaged segment up put back (test 2's
//! last subset), the second repair stops at the damaged record before the
//! link and the `xx` records are lost (a residual of the module docs); the
//! test checks only that nothing is resurrected there.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{eio, is_current_tmp, put_file};
use repair_review2_util::{PUTS, lenient, reads, wal_dir, wal_segments, wal_store, zz_present};
use repair_util::{arc, dir, flip, opts, ropts, state};
use verify_util::wal_records;

const PUTS_B: u64 = 1_000;
const PUTS_X: u64 = 100;

fn rebuild() -> RepairOptions {
    let mut r = ropts();
    r.rebuild_manifest = true;
    r
}

fn yy(i: u64) -> Vec<u8> {
    format!("yy{i:08}").into_bytes()
}

fn xx(i: u64) -> Vec<u8> {
    format!("xx{i:08}").into_bytes()
}

fn value(b: u8) -> Vec<u8> {
    vec![b; 100]
}

fn wal_list(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&wal_dir()).unwrap_or_default();
    v.sort();
    v
}

fn lost_list(fs: &SimFs) -> Vec<String> {
    let mut v = fs.list(&dir().join("lost")).unwrap_or_default();
    v.sort();
    v
}

/// How many of `n` keys `k(i)` read `want` (and never another value).
fn present(db: &Db, n: u64, k: fn(u64) -> Vec<u8>, want: &[u8], ctx: &str) -> usize {
    (0..n)
        .filter(|&i| match db.get(&k(i)) {
            Err(e) => panic!("{ctx}: get {}: {e}", String::from_utf8_lossy(&k(i))),
            Ok(None) => false,
            Ok(Some(v)) => {
                assert!(v == want, "{ctx}: a key reads a value never written");
                true
            }
        })
        .count()
}

/// `repair_review9_floor.rs`'s `lingering` (the reviewer's fixed form),
/// returning also the name of the damaged below-floor segment.
fn lingering(puts: u64) -> (SimFs, String) {
    let fs = wal_store();
    let mut o = opts();
    o.wal_segment_bytes = 64 << 10;
    let hook = HookFs::over(&fs);
    let db = Db::open(hook.clone() as Arc<dyn Fs>, dir(), o.clone()).expect("test: open");
    {
        let sim = fs.clone();
        hook.set_hook(move |e| match *e {
            Ev::Remove(p) if p.parent() == Some(wal_dir().as_path()) => {
                sim.cut_power();
                Err(eio())
            }
            _ => Ok(()),
        });
    }
    let _ = db.flush();
    hook.clear_hook();
    drop(db);
    let fs = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    let floor = state(&arc(&fs), dir()).log_number;
    let below: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 < floor)
        .collect();
    assert!(!below.is_empty(), "test bug: no segment below the floor");
    let fs = if puts > 0 {
        let db = Db::open(arc(&fs), dir(), o).expect("test: open 2");
        for i in 0..puts {
            db.put(&yy(i), &value(7)).expect("test: put yy");
        }
        db.sync_wal().expect("test: sync_wal");
        drop(db);
        let fs = fs.crash(CrashKind::Process, &mut SimRng::new(2));
        for (_, name, bytes) in &below {
            put_file(&*arc(&fs), &wal_dir().join(name), bytes);
        }
        fs.sync_dir(&wal_dir()).expect("test: sync_dir");
        fs
    } else {
        fs
    };
    let (_, name, bytes) = below[below.len() / 2].clone();
    let recs = wal_records(&bytes);
    assert!(
        recs.len() >= 4,
        "test bug: {name} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&name), ((a + b) / 2) as u64);
    (fs, name)
}

/// A fork of `base` after a `rebuild_manifest` repair whose creation of
/// `CURRENT.tmp` fails (before the commit).
fn failed_rebuild(base: &SimFs, ctx: &str) -> SimFs {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let hit = Arc::new(AtomicBool::new(false));
    {
        let hit = Arc::clone(&hit);
        hook.set_hook(move |e| match *e {
            Ev::Create(p) if is_current_tmp(p) => {
                hit.store(true, Ordering::Relaxed);
                Err(eio())
            }
            _ => Ok(()),
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    assert!(
        hit.load(Ordering::Relaxed),
        "test bug: {ctx}: no CURRENT.tmp"
    );
    assert!(res.is_err(), "{ctx}: the rebuild returned Ok");
    fs
}

type Reads = (Vec<Option<Vec<u8>>>, usize);

fn open_reads(fs: &SimFs, o: gluon_storage::Options, ctx: &str) -> Result<Reads, String> {
    match Db::open(arc(&fs.fork()), dir(), o) {
        Err(e) => Err(format!("{e}")),
        Ok(db) => Ok((reads(&db, ctx), present(&db, PUTS_B, yy, &value(7), ctx))),
    }
}

// ─────────────────────────────────── 1 ───────────────────────────────────

#[test]
fn failed_rebuild_with_live_records_keeps_the_old_store_opening() {
    let ctx = "a failed rebuild (chain stop below the floor, 1,000 live yy records)";
    let (base, _) = lingering(PUTS_B);
    let strict0 = open_reads(&base, opts(), ctx).expect("test bug: untouched strict open");
    let lenient0 = open_reads(&base, lenient(), ctx).expect("test bug: untouched lenient open");
    assert_eq!(strict0.1, PUTS_B as usize, "test bug: yy keys before");
    let failed = failed_rebuild(&base, ctx);
    let mut bad = Vec::new();
    for (what, o, before) in [
        ("strict", opts(), &strict0),
        ("lenient", lenient(), &lenient0),
    ] {
        match open_reads(&failed, o, ctx) {
            Err(e) => bad.push(format!("a {what} open fails: {e}")),
            Ok(r) if r != *before => bad.push(format!(
                "a {what} open reads otherwise than before ({} yy keys, {} before)",
                r.1, before.1
            )),
            Ok(_) => {}
        }
    }
    let markers: Vec<String> = lost_list(&failed)
        .into_iter()
        .filter(|n| n.ends_with(".repair-floor"))
        .collect();
    if !markers.is_empty() {
        bad.push(format!("the failed run left floor markers {markers:?}"));
    }
    assert!(
        bad.is_empty(),
        "{ctx}: {} (wal/ {:?})",
        bad.join("; "),
        wal_list(&failed)
    );
}

// ─────────────────────────────────── 2 ───────────────────────────────────

#[test]
fn a_marked_link_is_never_crossed_after_the_commit() {
    let what = "a committed rebuild with a chain stop below the floor, an open with xx puts, \
                old segments put back, a second rebuild";
    let (base, damaged) = lingering(PUTS_B);
    let old = wal_segments(&base);
    let t = old.last().expect("test bug: no segment").0;
    let j = old
        .iter()
        .position(|s| s.1 == damaged)
        .expect("test bug: the damaged segment");

    let fs = base.fork();
    let r1 = repair(arc(&fs), dir(), &rebuild()).expect("the first rebuild");
    assert!(
        r1.lost(),
        "the first rebuild must report the yy records lost"
    );
    let w = state(&arc(&fs), dir()).log_number;
    let db = Db::open(arc(&fs), dir(), opts()).expect("a strict open after the first rebuild");
    let yy1 = present(&db, PUTS_B, yy, &value(7), what);
    let after1 = reads(&db, what);
    for i in 0..PUTS_X {
        db.put(&xx(i), &value(5)).expect("test: put xx");
    }
    db.sync_wal().expect("test: sync_wal");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(3));
    drop(db);

    let subsets: Vec<(&str, Vec<usize>)> = vec![
        (
            "every old segment but the damaged one",
            (0..old.len()).filter(|&i| i != j).collect(),
        ),
        ("the old tail only", vec![old.len() - 1]),
        (
            "the old segments after the damaged one",
            (j + 1..old.len()).collect(),
        ),
        (
            "the old chain from the damaged segment up",
            (j..old.len()).collect(),
        ),
    ];
    let mut failed = Vec::new();
    for (name, idx) in subsets {
        let ctx = format!("{what}: {name}");
        let fs = img.fork();
        let present_now = wal_list(&fs);
        for &i in &idx {
            let (_, n, b) = &old[i];
            if !present_now.contains(n) {
                put_file(&fs, &wal_dir().join(n), b);
            }
        }
        fs.sync_dir(&wal_dir()).expect("test: sync_dir");
        let listing = wal_list(&fs);
        let r2 = match repair(arc(&fs), dir(), &rebuild()) {
            Ok(r) => r,
            Err(e) => {
                failed.push(format!("{ctx}: the second rebuild failed: {e:?}"));
                continue;
            }
        };
        let db = match Db::open(arc(&fs), dir(), opts()) {
            Ok(db) => db,
            Err(e) => {
                failed.push(format!(
                    "{ctx}: a strict open after the second rebuild fails: {e}"
                ));
                continue;
            }
        };
        let yy2 = present(&db, PUTS_B, yy, &value(7), &ctx);
        let xx2 = present(&db, PUTS_X, xx, &value(5), &ctx);
        let after2 = reads(&db, &ctx);
        drop(db);
        eprintln!(
            "{ctx}: wal/ {listing:?}; merged {} bytes_lost {}; yy {yy2} (after the first {yy1}); \
             xx {xx2}",
            r2.wal.records_merged, r2.wal.bytes_lost
        );
        let mut bad = Vec::new();
        if yy2 != yy1 {
            bad.push(format!(
                "{yy2} yy keys read, {yy1} after the first rebuild: records of the old chain \
                 past its damage were merged across the link into the new floor segment {w:#x} \
                 (old tail {t:#x})"
            ));
        }
        if after2 != after1 {
            let n = after2.iter().zip(&after1).filter(|(a, b)| a != b).count();
            bad.push(format!(
                "{n} fixture and zz keys read otherwise than after the first"
            ));
        }
        if !idx.contains(&j) && xx2 != PUTS_X as usize {
            bad.push(format!("{xx2} of {PUTS_X} acknowledged xx keys read"));
        }
        if !bad.is_empty() {
            failed.push(format!("{ctx}: {}", bad.join("; ")));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

// ─────────────────────────────────── 3 ───────────────────────────────────

/// The first `zz` key (`zz` and eight digits) in `bytes`.
fn zz_key_in(bytes: &[u8]) -> Option<usize> {
    bytes.windows(10).find_map(|w| {
        (w[..2] == *b"zz" && w[2..].iter().all(u8::is_ascii_digit))
            .then(|| std::str::from_utf8(&w[2..]).ok()?.parse().ok())
            .flatten()
    })
}

#[test]
fn records_after_a_boundary_are_kept() {
    let ctx = "a middle segment truncated, then a rebuild_manifest repair";
    let fs = wal_store();
    let floor = state(&arc(&fs), dir()).log_number;
    let segs: Vec<_> = wal_segments(&fs)
        .into_iter()
        .filter(|s| s.0 >= floor)
        .collect();
    assert!(segs.len() >= 3, "test bug: {} segments", segs.len());
    let m = segs.len() / 2;
    let (_, name, bytes) = segs[m].clone();
    let path = wal_dir().join(&name);
    fs.remove(&path).expect("test: remove");
    put_file(&fs, &path, &bytes[..bytes.len() - 100]);
    let after: Vec<usize> = segs[m + 1..]
        .iter()
        .flat_map(|(_, _, b)| {
            wal_records(b)
                .into_iter()
                .filter_map(|(a, e)| zz_key_in(&b[a..e]))
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(!after.is_empty(), "test bug: no zz record after {name}");
    let r = repair(arc(&fs), dir(), &rebuild()).expect("the rebuild");
    let db = Db::open(arc(&fs), dir(), opts()).expect("a strict open after the rebuild");
    let zz = zz_present(&db, ctx);
    drop(db);
    let missing: Vec<usize> = after.iter().copied().filter(|&i| !zz[i]).collect();
    assert!(
        missing.is_empty(),
        "{ctx}: {} of {} zz keys whose records lie after the truncated segment {name} do not \
         read (first {:?}; §25 M2: records on segments after a boundary are kept)",
        missing.len(),
        after.len(),
        &missing[..missing.len().min(4)]
    );
    assert!(
        r.lost() && r.wal.bytes_lost > 0,
        "{ctx}: the records before the boundary must be reported lost"
    );
    let n = zz.iter().filter(|b| **b).count();
    assert!(
        n < PUTS as usize,
        "{ctx}: every zz key reads, so nothing was dropped"
    );
}
