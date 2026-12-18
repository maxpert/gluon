//! Slice 059c re-review 9 (`the design notes` §27, §28):
//! a floor marker (`lost/<w>.repair-floor`) left behind by a repair that
//! never committed must not make a later `rebuild_manifest` repair drop
//! acknowledged, synced writes; and the marker of a repair whose manifest
//! is live stays.
//!
//! The store is `repair_review9_marker.rs`'s `lingering(1_000)`: a chain
//! stop below the manifest floor (a damaged, obsolete segment), 1,000
//! synced `yy` puts in the live WAL. A `rebuild_manifest` repair of it
//! makes the link open crosses, so it creates the marker for its new floor
//! segment `w` between the segment and the manifest commit.
//!
//! 1. §28 test 1, the `rv10_marker_left_by_failed_sync` port, widened to
//!    every event from the marker's creation through the commit's
//!    directory sync: [`an_error_after_the_marker_drops_no_synced_write`].
//!    One `EIO` at that event; the repair returns `Err`. When the live
//!    manifest is still the old one (`log_number < w`), no marker is left
//!    (§27 (a)), the old store opens and reads every `yy` key, and after
//!    100 synced `xx` puts, a crash and a `rebuild_manifest` repair, every
//!    `yy` and `xx` key reads. When the live manifest is the new one
//!    (`log_number == w`), the marker stays.
//! 2. §28 test 1, the `rv10_marker_left_by_crash` port, widened the same
//!    way: [`a_crash_after_the_marker_drops_no_synced_write`]. Power cut at
//!    each event of the window (the scratch's point, the first event after
//!    the marker's `sync_dir(lost/)`, among them), then a `PowerLoss` or
//!    `Process` crash image per seed; the same checks without (a), which a
//!    crash cannot honour (§27 (b) covers it).
//! 3. §28 test 2, part (b) alone, with no error path:
//!    [`a_marker_above_the_live_floor_is_ignored`]. A marker planted for
//!    a segment above the live manifest's `log_number` of a plain WAL
//!    store; a `rebuild_manifest` repair reads exactly what it reads
//!    without the marker.
//! 4. §28 test 3, the L2 pin: [`a_live_repair_manifest_keeps_its_marker`].
//!    `EIO` on the commit's directory sync (after the rename onto
//!    `CURRENT`): `ManifestWriter::create` returns `Err`, but the live
//!    manifest is the repair's (`log_number == w`), so the cleanup guard
//!    `st.log_number != w` keeps the marker. Its mutant is the guard made
//!    `(st.log_number != w || true)`.
//!
//! Seeds: `GLUON_CRASH_SEEDS` (default 3) or `GLUON_CRASH_SEED` to replay
//! one; every failure names its seed, crash kind and event.

mod audit_util;
mod bg_util;
mod repair_review1_util;
mod repair_review2_util;
mod repair_util;
mod verify_util;

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use gluon_storage::Db;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, repair};

use bg_util::{Ev, HookFs};
use repair_review1_util::{Commit, Phase, eio, put_file};
use repair_review2_util::{reads, wal_dir, wal_segments, wal_store};
use repair_util::{arc, dir, flip, opts, ropts, seeds, state};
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

fn list(fs: &SimFs, d: &std::path::Path) -> Vec<String> {
    let mut v = fs.list(d).unwrap_or_default();
    v.sort();
    v
}

fn marker_name(w: u64) -> String {
    format!("{w:016x}{MARKER_SUFFIX}")
}

/// Every floor marker in `lost/`.
fn markers(fs: &SimFs) -> Vec<String> {
    list(fs, &dir().join("lost"))
        .into_iter()
        .filter(|n| n.ends_with(MARKER_SUFFIX))
        .collect()
}

/// The segment number a marker path names.
fn marker_number(p: &std::path::Path) -> Option<u64> {
    let n = p.file_name()?.to_str()?.strip_suffix(MARKER_SUFFIX)?;
    u64::from_str_radix(n, 16).ok()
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

/// `repair_review9_marker.rs`'s `lingering(PUTS_B)`, built once per test
/// binary; returns a private copy.
fn lingering() -> SimFs {
    static S: OnceLock<SimFs> = OnceLock::new();
    S.get_or_init(|| {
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
        fs
    })
    .fork()
}

/// Where the marker sits in a successful `rebuild_manifest` repair of
/// [`lingering`]: the index of its creation, of the first event after its
/// `sync_dir(lost/)`, of the commit's directory sync (every event counted
/// from 0), and the segment `w` it names. The event order is deterministic
/// (§8 ruling 8).
#[derive(Debug, Clone, Copy)]
struct Window {
    create: usize,
    after_lost_sync: usize,
    commit: usize,
    w: u64,
}

fn window() -> Window {
    static W: OnceLock<Window> = OnceLock::new();
    *W.get_or_init(|| {
        let fs = lingering();
        let hook = HookFs::over(&fs);
        let commit = Commit::new();
        let n = Arc::new(AtomicUsize::new(0));
        // (create, after_lost_sync, commit, w)
        let seen: Arc<Mutex<[Option<u64>; 4]>> = Arc::new(Mutex::new([None; 4]));
        {
            let (c, n, seen) = (commit.clone(), Arc::clone(&n), Arc::clone(&seen));
            hook.set_hook(move |e| {
                let i = n.fetch_add(1, Ordering::Relaxed) as u64;
                let ph = c.see(e);
                let mut s = seen.lock().unwrap_or_else(|p| p.into_inner());
                match *e {
                    Ev::Create(p)
                        if s[0].is_none() && p.to_string_lossy().ends_with(MARKER_SUFFIX) =>
                    {
                        s[0] = Some(i);
                        s[3] = marker_number(p);
                    }
                    Ev::SyncDir(p)
                        if s[0].is_some() && s[1].is_none() && p == dir().join("lost") =>
                    {
                        s[1] = Some(i + 1);
                    }
                    Ev::SyncDir(p) if ph == Phase::Switched && p == dir() && s[2].is_none() => {
                        s[2] = Some(i);
                    }
                    _ => {}
                }
                Ok(())
            });
        }
        let r = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
        hook.clear_hook();
        r.expect("test bug: the rebuild of the lingering store failed");
        let s = *seen.lock().unwrap_or_else(|p| p.into_inner());
        let w = Window {
            create: s[0].expect("test bug: the rebuild created no floor marker") as usize,
            after_lost_sync: s[1].expect("test bug: no sync_dir(lost/) after the marker") as usize,
            commit: s[2].expect("test bug: no commit directory sync") as usize,
            w: s[3].expect("test bug: the marker names no segment"),
        };
        assert!(
            w.create < w.after_lost_sync && w.after_lost_sync <= w.commit,
            "test bug: window {w:?}"
        );
        assert_eq!(
            state(&arc(&fs), dir()).log_number,
            w.w,
            "test bug: the committed rebuild's floor is not the marked segment"
        );
        w
    })
}

#[derive(Debug, Clone, Copy)]
enum Fault {
    /// `EIO` at the event; the repair carries on to its error path.
    Eio,
    /// Power cut at the event (it fails), then a crash image.
    Crash(CrashKind, u64),
}

/// A fork of [`lingering`] after a `rebuild_manifest` repair with `fault`
/// at event `at`, and a description of that event.
fn faulted(at: usize, fault: Fault) -> (SimFs, String, Option<bool>) {
    let fs = lingering();
    let hook = HookFs::over(&fs);
    let n = Arc::new(AtomicUsize::new(0));
    let hit: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let cut = Arc::new(AtomicBool::new(false));
    {
        let (sim, n, hit, cut) = (
            fs.clone(),
            Arc::clone(&n),
            Arc::clone(&hit),
            Arc::clone(&cut),
        );
        hook.set_hook(move |e| {
            if n.fetch_add(1, Ordering::Relaxed) != at {
                return Ok(());
            }
            *hit.lock().unwrap_or_else(|p| p.into_inner()) = Some(format!("{e:?}"));
            match fault {
                Fault::Eio => Err(eio()),
                Fault::Crash(..) => {
                    sim.cut_power();
                    cut.store(true, Ordering::Relaxed);
                    Err(std::io::Error::other("power cut"))
                }
            }
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), &rebuild());
    hook.clear_hook();
    let ev = hit
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .clone()
        .unwrap_or_else(|| panic!("test bug: event {at} not reached"));
    match fault {
        Fault::Eio => {
            let ok = res.is_ok();
            (fs, ev, Some(ok))
        }
        Fault::Crash(kind, seed) => (
            fs.crash(kind, &mut SimRng::new(seed ^ 0x059C_1001)),
            ev,
            None,
        ),
    }
}

/// The checks after a fault at the window's event (see the module docs);
/// returns what failed. `eio`: the fault was an error, not a crash, so no
/// marker may be left by an uncommitted run (§27 (a)).
fn check_after(
    failed: &SimFs,
    w: u64,
    eio: bool,
    kind: CrashKind,
    seed: u64,
    ctx: &str,
) -> Vec<String> {
    let mut bad = Vec::new();
    let live = state(&arc(failed), dir()).log_number;
    let left = markers(failed);
    if live >= w {
        // The repair's manifest is live: its marker stays (§25 M1, §27 L2).
        if !left.contains(&marker_name(w)) {
            bad.push(format!(
                "the live manifest is the repair's (log_number {live:#x}), but its floor \
                 marker {} is gone (markers {left:?})",
                marker_name(w)
            ));
        }
        return bad;
    }
    if eio && !left.is_empty() {
        bad.push(format!(
            "the repair failed before its commit (live log_number {live:#x} < w {w:#x}) and \
             left floor markers {left:?} (§27 (a))"
        ));
    }
    // The operator opens the old store: it opens and reads every yy key.
    let db = match Db::open(arc(failed), dir(), opts()) {
        Ok(db) => db,
        Err(e) => {
            bad.push(format!("a strict open of the old store fails: {e}"));
            return bad;
        }
    };
    let yy_open = present(&db, PUTS_B, yy, &value(7), ctx);
    if yy_open != PUTS_B as usize {
        bad.push(format!("the old store reads {yy_open} of {PUTS_B} yy keys"));
    }
    for i in 0..PUTS_X {
        db.put(&xx(i), &value(5)).expect("test: put xx");
    }
    db.sync_wal().expect("test: sync_wal");
    let img = failed.crash(kind, &mut SimRng::new(seed ^ 0x059C_1002));
    drop(db);
    let floor = state(&arc(&img), dir()).log_number;
    let r = match repair(arc(&img), dir(), &rebuild()) {
        Ok(r) => r,
        Err(e) => {
            bad.push(format!("the later rebuild fails: {e:?}"));
            return bad;
        }
    };
    let db = match Db::open(arc(&img), dir(), opts()) {
        Ok(db) => db,
        Err(e) => {
            bad.push(format!("a strict open after the later rebuild fails: {e}"));
            return bad;
        }
    };
    let y = present(&db, PUTS_B, yy, &value(7), ctx);
    let x = present(&db, PUTS_X, xx, &value(5), ctx);
    if y != PUTS_B as usize || x != PUTS_X as usize {
        bad.push(format!(
            "after a strict open of the old store, {PUTS_X} synced xx puts, a crash and a \
             rebuild_manifest repair: yy {y}/{PUTS_B}, xx {x}/{PUTS_X} read (merged {}, \
             bytes_lost {}; floor {floor:#x}, w {w:#x}, markers {:?}): a marker left by a \
             repair that never committed drops synced writes",
            r.wal.records_merged,
            r.wal.bytes_lost,
            markers(&img)
        ));
    }
    bad
}

// ─────────────────────────────────── 1 ───────────────────────────────────

#[test]
fn an_error_after_the_marker_drops_no_synced_write() {
    let win = window();
    let mut failed = Vec::new();
    for at in win.create..=win.commit {
        let (fs, ev, ok) = faulted(at, Fault::Eio);
        let ctx = format!("EIO at event {at} ({ev}; window {win:?})");
        if ok == Some(true) {
            // An error the repair absorbed: it committed (checked below).
            eprintln!("{ctx}: the repair returned Ok");
        }
        let bad = check_after(&fs, win.w, true, CrashKind::Process, 0, &ctx);
        if !bad.is_empty() {
            failed.push(format!("{ctx}: {}", bad.join("; ")));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

// ─────────────────────────────────── 2 ───────────────────────────────────

#[test]
fn a_crash_after_the_marker_drops_no_synced_write() {
    let win = window();
    let mut failed = Vec::new();
    for seed in seeds(3) {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            for at in win.create..=win.commit {
                let (fs, ev, _) = faulted(at, Fault::Crash(kind, seed));
                let what = if at == win.after_lost_sync {
                    " (the scratch's point: first event after sync_dir(lost/))"
                } else {
                    ""
                };
                let ctx = format!("seed {seed}, {kind:?}, power cut at event {at}{what} ({ev})");
                let bad = check_after(&fs, win.w, false, kind, seed, &ctx);
                if !bad.is_empty() {
                    failed.push(format!("{ctx}: {}", bad.join("; ")));
                }
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{}\n(replay one with GLUON_CRASH_SEED=n)",
        failed.join("\n")
    );
}

// ─────────────────────────────────── 3 ───────────────────────────────────

#[test]
fn a_marker_above_the_live_floor_is_ignored() {
    let base = wal_store();
    let floor = state(&arc(&base), dir()).log_number;
    let above: Vec<u64> = wal_segments(&base)
        .into_iter()
        .map(|s| s.0)
        .filter(|&s| s > floor)
        .collect();
    assert!(
        above.len() >= 2,
        "test bug: segments above the floor {floor:#x}: {above:?}"
    );
    let control = {
        let fs = base.fork();
        let r = repair(arc(&fs), dir(), &rebuild()).expect("the control rebuild");
        let db = Db::open(arc(&fs), dir(), opts()).expect("open after the control rebuild");
        (reads(&db, "control"), r.lost(), r.wal.records_merged)
    };
    let mut failed = Vec::new();
    for w in above {
        let ctx = format!(
            "a marker for segment {w:#x} planted above the live floor {floor:#x}, no error path"
        );
        let fs = base.fork();
        fs.create_dir_all(&dir().join("lost"))
            .expect("test: mkdir lost");
        put_file(&fs, &dir().join("lost").join(marker_name(w)), &[]);
        fs.sync_dir(dir()).expect("test: sync_dir");
        let r = match repair(arc(&fs), dir(), &rebuild()) {
            Ok(r) => r,
            Err(e) => {
                failed.push(format!("{ctx}: the rebuild fails: {e:?}"));
                continue;
            }
        };
        let db = match Db::open(arc(&fs), dir(), opts()) {
            Ok(db) => db,
            Err(e) => {
                failed.push(format!("{ctx}: a strict open after the rebuild fails: {e}"));
                continue;
            }
        };
        let got = reads(&db, &ctx);
        if got != control.0 || r.lost() != control.1 || r.wal.records_merged != control.2 {
            let n = got.iter().zip(&control.0).filter(|(a, b)| a != b).count();
            failed.push(format!(
                "{ctx}: {n} keys read otherwise than without the marker; merged {} (without \
                 {}), lost() {} (without {}) (§27 (b): a marker above a live manifest's \
                 log_number is ignored)",
                r.wal.records_merged,
                control.2,
                r.lost(),
                control.1
            ));
        }
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

// ─────────────────────────────────── 4 ───────────────────────────────────

#[test]
fn a_live_repair_manifest_keeps_its_marker() {
    let win = window();
    let (fs, ev, ok) = faulted(win.commit, Fault::Eio);
    let ctx = format!("EIO on the commit's directory sync ({ev})");
    assert_eq!(ok, Some(false), "test bug: {ctx}: the repair returned Ok");
    let live = state(&arc(&fs), dir()).log_number;
    assert_eq!(
        live, win.w,
        "test bug: {ctx}: the live manifest is not the repair's"
    );
    let left = markers(&fs);
    assert!(
        left.contains(&marker_name(win.w)),
        "{ctx}: the live manifest is the repair's (log_number {live:#x}), but the error path \
         removed its floor marker {} (markers {left:?}; §27 L2: the guard \
         `st.log_number != w`)",
        marker_name(win.w)
    );
}
