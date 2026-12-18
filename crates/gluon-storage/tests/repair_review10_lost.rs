//! Slice 059c re-review 9 (`the design notes` §27 (b)),
//! the implementer's pin beside `repair_review10_marker.rs`: a floor marker
//! is ignored only while a live manifest reads with its `log_number` below
//! the marked segment. With the manifest really lost (no `CURRENT`), every
//! marker still counts.
//!
//! [`a_marker_counts_when_no_manifest_reads`]: `repair_review9_marker`
//! test 2's store and steps (a committed `rebuild_manifest` repair whose
//! floor segment `w` is marked, an open with 100 synced `xx` puts, a crash,
//! the old segments after the damaged one put back into `wal/`), then
//! `CURRENT` removed, then a repair of each kind (`rebuild_manifest` and
//! the plain manifest-lost one). No `yy` key comes back across the marked
//! link and every `xx` key reads. Its mutant is §27 (b)'s filter made to
//! drop every marker when no manifest reads
//! (`live_floor.is_some_and(|f| w <= f)`): the replay then crosses the link
//! and merges the `yy` records.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{eio, put_file};
use repair_review2_util::{wal_dir, wal_segments, wal_store};
use repair_util::{arc, dir, flip, opts, ropts, state};
use verify_util::wal_records;

const PUTS_B: u64 = 1_000;
const PUTS_X: u64 = 100;
const MARKER_SUFFIX: &str = ".repair-floor";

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

/// `repair_review9_marker.rs`'s `lingering(PUTS_B)`: a chain stop below the
/// manifest floor (a damaged, obsolete segment) and 1,000 synced `yy` puts
/// in the live WAL. Returns the store and the damaged segment's name.
fn lingering() -> (SimFs, String) {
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
    let db = Db::open(arc(&fs), dir(), o).expect("test: open 2");
    for i in 0..PUTS_B {
        db.put(&yy(i), &value(7)).expect("test: put yy");
    }
    db.sync_wal().expect("test: sync_wal");
    drop(db);
    let fs = fs.crash(CrashKind::Process, &mut SimRng::new(2));
    for (_, name, bytes) in &below {
        put_file(&*arc(&fs), &wal_dir().join(name), bytes);
    }
    fs.sync_dir(&wal_dir()).expect("test: sync_dir");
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

#[test]
fn a_marker_counts_when_no_manifest_reads() {
    let (base, damaged) = lingering();
    let old = wal_segments(&base);
    let j = old
        .iter()
        .position(|s| s.1 == damaged)
        .expect("test bug: the damaged segment");
    assert!(
        j + 1 < old.len(),
        "test bug: no old segment after the damage"
    );

    let fs = base.fork();
    let r1 = repair(arc(&fs), dir(), &rebuild()).expect("the first rebuild");
    assert!(r1.lost(), "test bug: the first rebuild lost no yy record");
    let w = state(&arc(&fs), dir()).log_number;
    let marker = format!("{w:016x}{MARKER_SUFFIX}");
    assert!(
        fs.list(&dir().join("lost"))
            .unwrap_or_default()
            .contains(&marker),
        "test bug: the first rebuild left no marker {marker}"
    );
    let db = Db::open(arc(&fs), dir(), opts()).expect("a strict open after the first rebuild");
    let yy1 = present(&db, PUTS_B, yy, &value(7), "after the first rebuild");
    for i in 0..PUTS_X {
        db.put(&xx(i), &value(5)).expect("test: put xx");
    }
    db.sync_wal().expect("test: sync_wal");
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(3));
    drop(db);
    assert!(
        state(&arc(&img), dir()).log_number <= w,
        "test bug: a flush moved the floor past the marked segment"
    );

    let mut failed = Vec::new();
    for (kind, ro) in [("rebuild_manifest", rebuild()), ("manifest-lost", ropts())] {
        let ctx = format!(
            "the old segments after the damaged one put back, CURRENT removed, a {kind} repair"
        );
        let fs = img.fork();
        let now = fs.list(&wal_dir()).unwrap_or_default();
        for (_, n, b) in &old[j + 1..] {
            if !now.contains(n) {
                put_file(&fs, &wal_dir().join(n), b);
            }
        }
        fs.sync_dir(&wal_dir()).expect("test: sync_dir wal");
        fs.remove(&dir().join("CURRENT"))
            .expect("test: remove CURRENT");
        fs.sync_dir(dir()).expect("test: sync_dir");
        let r2 = match repair(arc(&fs), dir(), &ro) {
            Ok(r) => r,
            Err(e) => {
                failed.push(format!("{ctx}: the repair failed: {e:?}"));
                continue;
            }
        };
        let db = match Db::open(arc(&fs), dir(), opts()) {
            Ok(db) => db,
            Err(e) => {
                failed.push(format!("{ctx}: a strict open after the repair fails: {e}"));
                continue;
            }
        };
        let y = present(&db, PUTS_B, yy, &value(7), &ctx);
        let x = present(&db, PUTS_X, xx, &value(5), &ctx);
        if y != yy1 || x != PUTS_X as usize {
            failed.push(format!(
                "{ctx}: yy {y} (after the first rebuild {yy1}), xx {x}/{PUTS_X} read (merged \
                 {}, bytes_lost {}): with no manifest that reads, the marker of {w:#x} must \
                 stop the replay at the link into it (§27 (b))",
                r2.wal.records_merged, r2.wal.bytes_lost
            ));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}
