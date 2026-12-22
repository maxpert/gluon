//! What repair does around its commit point (the switch of `CURRENT`).
//!
//! - **EIO on a footer** ([`eio_on_a_footer_does_not_fail_the_repair`]):
//!   every read of one L1+ table's footer page fails with `EIO` (a bad
//!   sector), the manifest intact. Repair salvages the table without its
//!   footer and returns `Ok`; `lost/` exists, durably, when `CURRENT` is
//!   switched; the table is moved to `lost/` byte for byte (repair's own
//!   moves do not re-read the file); nothing is lost; `Db::open` on the
//!   result, through the same failing file system, succeeds and reads the
//!   model.
//! - **A failed move after the commit**
//!   ([`a_failed_move_after_the_commit_is_reported`]): the rename of one
//!   input table into `lost/` fails after the commit. Repair still returns
//!   `Ok` with the full report: the table is in `not_moved` with no
//!   `lost_name`, `lost()` is true, every other input is moved or listed;
//!   `Db::open` succeeds and reads the model; no original is gone.
//! - **A crash after the commit**
//!   ([`crash_after_the_commit_keeps_unmerged_originals`]): a store whose WAL
//!   lost bytes (a bad record mid-segment); a crash (power loss and process
//!   crash) right after the commit's directory sync, before any later step.
//!   `Db::open` succeeds, and the old manifest and the WAL segment that lost
//!   bytes are in `lost/` byte for byte.
//!
//! Seeds (the crash images): `GLUON_CRASH_SEEDS` (default 4),
//! `GLUON_CRASH_SEED=n` replays one. Every failure names its seed.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_util;
mod verify_util;

use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::repair;

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, in_lost, is_current, lost_holding};
use repair_util::{
    PAGE, arc, assert_originals_kept, check_reads, dir, fill, key, model, opts, ropts, seeds,
    sim_tables, state, table_bytes, table_report,
};
use verify_util::{live_segments, wal_records};

fn reads_model(db: &Db, ctx: &str) {
    let m = model();
    let none = BTreeSet::<u64>::new();
    check_reads(
        db,
        &|i| m.get(&i).cloned().flatten(),
        &|i| none.contains(&i),
        ctx,
    );
}

// ───────────────────────────── EIO on a footer, a failed move ─────────────────────────────

#[test]
fn eio_on_a_footer_does_not_fail_the_repair() {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    // An L1+ table without range deletes: its footer's loss alone loses
    // nothing.
    let t = ts
        .iter()
        .filter(|t| t.level > 0 && t.footer.rd.is_none() && t.footer.entries > 0)
        .max_by_key(|t| t.footer.key_pages)
        .cloned()
        .expect("test bug: no L1+ table without range deletes");
    let lost = dir().join("lost");
    assert!(!fs.exists(&lost), "test bug: the fixture has lost/ already");
    let footer_at = u64::from(t.pages() - 1) * PAGE;
    let ctx = format!(
        "EIO on every read of the footer page of {} (L{})",
        t.name, t.level
    );

    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    // At the switch onto CURRENT: (lost/ exists, lost/ survives a power
    // loss there).
    let at_switch: Arc<Mutex<Option<(bool, bool)>>> = Arc::new(Mutex::new(None));
    let eio_fired = Arc::new(AtomicBool::new(false));
    {
        let (path, c, sim, seen, fired) = (
            t.path.clone(),
            commit.clone(),
            fs.clone(),
            Arc::clone(&at_switch),
            Arc::clone(&eio_fired),
        );
        let lost = lost.clone();
        hook.set_hook(move |e| {
            let ph = c.see(e);
            if let Ev::Rename(_, to) = e
                && is_current(to)
                && ph == Phase::Before
            {
                let live = sim.exists(&lost);
                let durable = sim
                    .fork()
                    .crash(CrashKind::PowerLoss, &mut SimRng::new(7))
                    .exists(&lost);
                *seen.lock().unwrap_or_else(|p| p.into_inner()) = Some((live, durable));
            }
            match *e {
                Ev::Read {
                    path: p,
                    offset,
                    len,
                } if p == path && offset + len as u64 > footer_at => {
                    fired.store(true, Ordering::Relaxed);
                    Err(eio())
                }
                _ => Ok(()),
            }
        });
    }
    let fsd: Arc<dyn Fs> = hook.clone();
    let r = repair(Arc::clone(&fsd), dir(), &ropts()).unwrap_or_else(|e| {
        panic!(
            "{ctx}: repair returned Err: {e:?} (install phase reached: {:?}; past the commit \
             nothing may fail)",
            commit.phase()
        )
    });
    let show = format!("{ctx}; report {r:?}");
    assert!(
        eio_fired.load(Ordering::Relaxed),
        "test bug: no read of the footer page was attempted"
    );
    let seen = *at_switch.lock().unwrap_or_else(|p| p.into_inner());
    let (live, durable) =
        seen.unwrap_or_else(|| panic!("{show}: the repair never renamed onto CURRENT"));
    assert!(
        live,
        "{show}: lost/ did not exist when CURRENT was switched (create it before the \
         commit)"
    );
    assert!(
        durable,
        "{show}: lost/ was not durable when CURRENT was switched (create and sync it \
         before the commit)"
    );

    // The table: salvaged whole, moved byte for byte.
    let tr = table_report(&r, t.meta.number, &show);
    assert_eq!(
        tr.entries_recovered, t.footer.entries,
        "{show}: entries recovered from {} without its footer",
        t.name
    );
    assert_eq!(tr.values_lost, 0, "{show}: values lost");
    assert!(tr.lost_ranges.is_empty(), "{show}: lost ranges");
    assert!(!tr.range_dels_lost, "{show}: range_dels_lost");
    assert!(
        r.not_moved.is_empty(),
        "{show}: not_moved {:?}: repair's moves must not re-read its inputs",
        r.not_moved
    );
    let name = tr
        .lost_name
        .clone()
        .unwrap_or_else(|| panic!("{show}: {} has no lost_name", t.name));
    let got = fs
        .read_all(&lost.join(&name))
        .unwrap_or_else(|e| panic!("{show}: read lost/{name}: {e}"));
    assert!(
        got == t.bytes,
        "{show}: lost/{name} is not {} byte for byte",
        t.name
    );
    assert!(!r.lost(), "{show}: lost() with only a footer unreadable");

    // The result opens through the same failing file system.
    let db = Db::open(Arc::clone(&fsd), dir(), opts())
        .unwrap_or_else(|e| panic!("{show}: Db::open after the repair: {e}"));
    reads_model(&db, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}

#[test]
fn a_failed_move_after_the_commit_is_reported() {
    let fs = repair_util::fresh();
    let ts = sim_tables(&fs);
    let originals = table_bytes(&ts);
    let t = ts
        .iter()
        .find(|t| t.level > 0)
        .cloned()
        .expect("test bug: no L1+ table");
    let ctx = format!("the move of {} into lost/ fails after the commit", t.name);

    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let fired = Arc::new(AtomicBool::new(false));
    {
        let (path, c, f) = (t.path.clone(), commit.clone(), Arc::clone(&fired));
        hook.set_hook(move |e| {
            let ph = c.see(e);
            let hit = match *e {
                Ev::Rename(from, to) => from == path && in_lost(to),
                Ev::Remove(p) => p == path,
                _ => false,
            };
            if hit && ph == Phase::Committed {
                f.store(true, Ordering::Relaxed);
                return Err(eio());
            }
            Ok(())
        });
    }
    let fsd: Arc<dyn Fs> = hook.clone();
    let r = repair(Arc::clone(&fsd), dir(), &ropts()).unwrap_or_else(|e| {
        panic!(
            "{ctx}: repair returned Err: {e:?} (install phase reached: {:?}; past the commit \
             a failed move is reported, not returned)",
            commit.phase()
        )
    });
    hook.clear_hook();
    let show = format!("{ctx}; report {r:?}");
    assert!(
        fired.load(Ordering::Relaxed),
        "{show}: the table's move into lost/ was never attempted after the commit"
    );
    assert!(
        r.not_moved.contains(&t.name),
        "{show}: not_moved {:?} does not list {}",
        r.not_moved,
        t.name
    );
    let tr = table_report(&r, t.meta.number, &show);
    assert_eq!(
        tr.lost_name, None,
        "{show}: {} was not moved, yet has a lost_name",
        t.name
    );
    assert!(r.lost(), "{show}: lost() is false with a file not moved");
    assert!(
        r.to_json().contains("\"not_moved\":[") && r.to_json().contains(&t.name),
        "{show}: the JSON does not carry not_moved: {}",
        r.to_json()
    );
    // Every other input: moved (lost/<name> holds it) or listed.
    for tr in &r.tables {
        let name = repair_util::table_name(tr.number);
        match &tr.lost_name {
            Some(ln) => {
                let got = fs.read_all(&dir().join("lost").join(ln)).ok();
                assert!(
                    got.as_ref() == originals.get(&tr.number),
                    "{show}: lost/{ln} is not the original {name}"
                );
            }
            None => assert!(
                r.not_moved.contains(&name) && fs.exists(&dir().join(&name)),
                "{show}: {name} has no lost_name, yet is not listed in not_moved and kept"
            ),
        }
    }

    let db = Db::open(arc(&fs), dir(), opts())
        .unwrap_or_else(|e| panic!("{show}: Db::open after the repair: {e}"));
    reads_model(&db, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    assert_originals_kept(&*arc(&fs), &originals, &ctx);
}

// ───────────────────────────── a crash after the commit ─────────────────────────────

/// Files by name, with their bytes.
type Files = Vec<(String, Vec<u8>)>;

/// A fork of the fixture whose live WAL lost bytes: 10 synced batches of
/// 4 fresh keys, then one flipped byte mid-way through the sixth record of
/// the last live segment (later records present). Returns the fork, the
/// old manifests (name, bytes) and the segments that lost bytes.
fn wal_lost_store() -> (SimFs, Files, Files) {
    let fs = repair_util::fresh();
    let db = Db::open(arc(&fs), dir(), opts()).expect("test: open");
    for b in 0..10u64 {
        let mut wb = gluon_storage::WriteBatch::new();
        for j in 0..4u64 {
            let i = 8_000 + b * 4 + j;
            wb.put(&key(i), &fill(i ^ 0x059C_3333, 300));
        }
        db.write(&wb, true).expect("test: write");
    }
    db.close().expect("test: close");
    let segs = live_segments(&arc(&fs), dir());
    let (name, seg) = segs.last().cloned().expect("test bug: no live segment");
    let recs = wal_records(&seg);
    assert!(
        recs.len() >= 10,
        "test bug: the last live segment {name} holds {} records",
        recs.len()
    );
    let (a, b) = recs[recs.len() - 5];
    let path = dir().join("wal").join(&name);
    let damaged = repair_util::flip(&*arc(&fs), &path, ((a + b) / 2) as u64);
    let manifests: Files = fs
        .list(dir())
        .expect("test: list")
        .into_iter()
        .filter(|n| n.starts_with("MANIFEST-"))
        .map(|n| {
            let b = fs.read_all(&dir().join(&n)).expect("test: read manifest");
            (n, b)
        })
        .collect();
    assert!(!manifests.is_empty(), "test bug: no manifest");
    (fs, manifests, vec![(name, damaged)])
}

#[test]
fn crash_after_the_commit_keeps_unmerged_originals() {
    let (base, manifests, lost_segs) = wal_lost_store();
    let old_log = state(&arc(&base), dir()).log_number;
    let mut failed = Vec::new();
    for seed in seeds(4) {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            let ctx = format!("seed {seed}, {kind:?} right after the commit");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let fs = base.fork();
                let hook = HookFs::over(&fs);
                let commit = Commit::new();
                let cut = Arc::new(AtomicBool::new(false));
                {
                    let (c, sim, cut) = (commit.clone(), fs.clone(), Arc::clone(&cut));
                    hook.set_hook(move |e| {
                        if c.see(e) == Phase::Committed {
                            sim.cut_power();
                            cut.store(true, Ordering::Relaxed);
                            return Err(std::io::Error::other("power cut after the commit"));
                        }
                        Ok(())
                    });
                }
                let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &ropts());
                assert!(
                    cut.load(Ordering::Relaxed),
                    "{ctx}: no operation followed the commit's directory sync (repair: {:?})",
                    res.map(|r| r.lost())
                );
                let img = fs.crash(kind, &mut SimRng::new(seed ^ 0x059C_0003));
                let db = Db::open(arc(&img), dir(), opts())
                    .unwrap_or_else(|e| panic!("{ctx}: Db::open after the crash: {e}"));
                db.close()
                    .unwrap_or_else(|e| panic!("{ctx}: close after the crash: {e}"));
                let st = state(&arc(&img), dir());
                assert_ne!(
                    st.log_number, old_log,
                    "test bug: {ctx}: the store after the crash is the old one"
                );
                // What lost/ holds besides tables.
                let lost: Vec<String> = repair_util::lost_files(&*arc(&img))
                    .into_keys()
                    .filter(|n| !n.ends_with(".gtb"))
                    .collect();
                for (n, b) in &manifests {
                    assert!(
                        lost_holding(&*arc(&img), b).is_some(),
                        "{ctx}: the old manifest {n} is not in lost/ byte for byte (it must be \
                         copied before the commit); lost/ holds, besides tables, {lost:?}"
                    );
                }
                for (n, b) in &lost_segs {
                    assert!(
                        lost_holding(&*arc(&img), b).is_some(),
                        "{ctx}: the WAL segment {n}, which lost bytes, is not in lost/ byte \
                         for byte (it must be copied before the commit); lost/ holds, besides tables, {lost:?}"
                    );
                }
            }));
            if let Err(p) = r {
                eprintln!("{ctx} FAILED: {}", repair_util::panic_text(p.as_ref()));
                failed.push(format!("seed {seed} {kind:?}"));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "failing: {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
