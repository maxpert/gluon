//! Re-review 9 scratch (slice 059c): a floor marker left by a repair that
//! never committed, then an open of the old store, then a rebuild.
//! Not for commit as is; the maintainer may port it.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};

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
fn list(fs: &SimFs, d: &std::path::Path) -> Vec<String> {
    let mut v = fs.list(d).unwrap_or_default();
    v.sort();
    v
}
fn markers(fs: &SimFs) -> Vec<String> {
    list(fs, &dir().join("lost"))
        .into_iter()
        .filter(|n| n.ends_with(".repair-floor"))
        .collect()
}
fn present(db: &Db, n: u64, k: fn(u64) -> Vec<u8>, want: &[u8]) -> usize {
    (0..n)
        .filter(|&i| matches!(db.get(&k(i)), Ok(Some(v)) if v == want))
        .count()
}

/// repair_review9_marker.rs's `lingering`, verbatim in effect.
fn lingering(puts: u64) -> SimFs {
    let fs = wal_store();
    let mut o = opts();
    o.wal_segment_bytes = 64 << 10;
    let hook = HookFs::over(&fs);
    let db = Db::open(hook.clone() as Arc<dyn Fs>, dir(), o.clone()).expect("open");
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
    assert!(!below.is_empty());
    let db = Db::open(arc(&fs), dir(), o).expect("open 2");
    for i in 0..puts {
        db.put(&yy(i), &value(7)).expect("put yy");
    }
    db.sync_wal().expect("sync_wal");
    drop(db);
    let fs = fs.crash(CrashKind::Process, &mut SimRng::new(2));
    for (_, name, bytes) in &below {
        put_file(&*arc(&fs), &wal_dir().join(name), bytes);
    }
    fs.sync_dir(&wal_dir()).expect("sync_dir");
    let (_, name, bytes) = below[below.len() / 2].clone();
    let recs = wal_records(&bytes);
    let (a, b) = recs[recs.len() / 2];
    flip(&*arc(&fs), &wal_dir().join(&name), ((a + b) / 2) as u64);
    fs
}

/// `how`: 0 = EIO on the marker's own sync (repair returns Err, no crash);
/// 1 = process crash at the first event after the marker's `sync_dir(lost/)`.
fn failed_after_marker(base: &SimFs, how: u8) -> SimFs {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let state_ = Arc::new(AtomicU8::new(0)); // 1: marker created; 2: lost/ synced after it
    let hit = Arc::new(AtomicBool::new(false));
    {
        let (st, hit, sim) = (Arc::clone(&state_), Arc::clone(&hit), fs.clone());
        hook.set_hook(move |e| {
            match *e {
                Ev::Create(p) if p.to_string_lossy().ends_with(".repair-floor") => {
                    st.store(1, Ordering::Relaxed);
                }
                Ev::Sync(p) if how == 0 && p.to_string_lossy().ends_with(".repair-floor") => {
                    hit.store(true, Ordering::Relaxed);
                    return Err(eio());
                }
                Ev::SyncDir(p) if how == 1 && st.load(Ordering::Relaxed) == 1 && p.ends_with("lost") => {
                    st.store(2, Ordering::Relaxed);
                }
                _ if how == 1 && st.load(Ordering::Relaxed) == 2 && !hit.load(Ordering::Relaxed) => {
                    hit.store(true, Ordering::Relaxed);
                    sim.cut_power();
                    return Err(std::io::Error::other("crash"));
                }
                _ => {}
            }
            Ok(())
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    assert!(hit.load(Ordering::Relaxed), "fault point not reached: {:?}", res.map(|r| r.lost()));
    assert!(res.is_err(), "repair returned Ok");
    if how == 1 {
        fs.crash(CrashKind::Process, &mut SimRng::new(11))
    } else {
        fs
    }
}

fn run(how: u8) {
    let base = lingering(PUTS_B);
    let failed = failed_after_marker(&base, how);
    let m = markers(&failed);
    eprintln!("how {how}: after the failed run, markers {m:?}; wal/ {:?}", list(&failed, &wal_dir()));
    // The operator opens the old store: it opens and reads every yy key.
    let db = Db::open(arc(&failed), dir(), opts()).expect("strict open of the old store");
    let yy_open = present(&db, PUTS_B, yy, &value(7));
    for i in 0..PUTS_X {
        db.put(&xx(i), &value(5)).expect("put xx");
    }
    db.sync_wal().expect("sync_wal");
    let img = failed.crash(CrashKind::Process, &mut SimRng::new(3));
    drop(db);
    eprintln!(
        "how {how}: the old store opened, {yy_open} yy keys read, {PUTS_X} xx synced; wal/ {:?}; floor {:#x}",
        list(&img, &wal_dir()),
        state(&arc(&img), dir()).log_number
    );
    let mut out = Vec::new();
    for (name, strip) in [("as left", false), ("marker removed (control)", true)] {
        let fs = img.fork();
        if strip {
            for n in markers(&fs) {
                fs.remove(&dir().join("lost").join(n)).unwrap();
            }
            fs.sync_dir(&dir().join("lost")).unwrap();
        }
        let r = repair(arc(&fs), dir(), &rebuild()).expect("rebuild");
        let db = Db::open(arc(&fs), dir(), opts()).expect("open after rebuild");
        let y = present(&db, PUTS_B, yy, &value(7));
        let x = present(&db, PUTS_X, xx, &value(5));
        eprintln!(
            "how {how}: rebuild {name}: merged {} bytes_lost {} lost() {}; yy {y}/{PUTS_B}, xx {x}/{PUTS_X}",
            r.wal.records_merged,
            r.wal.bytes_lost,
            r.lost()
        );
        out.push((y, x));
    }
    assert_eq!(
        out[0], out[1],
        "how {how}: a marker left by a repair that never committed drops acknowledged writes the old store served"
    );
}

#[test]
fn rv10_marker_left_by_failed_sync() {
    run(0);
}

#[test]
fn rv10_marker_left_by_crash() {
    run(1);
}
