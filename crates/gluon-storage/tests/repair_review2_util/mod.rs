//! Shared support for slice 059c's re-review regression tests
//! (`tests/repair_review2_*.rs`, `the design notes` §11).
//!
//! Builds on `repair_util` (the fixture and its checks), `bg_util`
//! (`HookFs`) and `repair_review1_util` (`Commit`, `Phase`). What this
//! module adds:
//!
//! - [`wal_store`]: the fixture plus [`PUTS`] synced, acknowledged puts of
//!   `zz` keys over WAL segments of 64 KiB (review 1's H2 store before its
//!   damage), built once per test binary.
//! - [`wal_segments`]: every segment in `wal/`, ascending, with its bytes.
//! - [`crash_after_commit`] and [`crash_at`]: a repair through a `HookFs`
//!   that cuts power at the first event after the commit's directory sync,
//!   or at the `n`-th event, then the image of a crash of a given kind.
//! - [`reads`] and [`zz_present`]: what a store reads.

#![allow(dead_code)]

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::{Db, Options};

use crate::bg_util::{Ev, HookFs};
use crate::repair_review1_util::{Commit, Phase};
use crate::repair_util::{arc, dir, key, model, opts};

/// The `zz` puts of [`wal_store`].
pub const PUTS: u64 = 2_000;

/// The key of `zz` put `i`.
pub fn zz(i: u64) -> Vec<u8> {
    format!("zz{i:08}").into_bytes()
}

/// The value of every `zz` put.
pub fn zz_value() -> Vec<u8> {
    vec![9u8; 100]
}

/// The fixture, then [`PUTS`] synced puts of `zz` keys over WAL segments
/// of 64 KiB (as `repair_review1_wal`'s H2 test), closed. Built once per
/// test binary; returns a private copy.
pub fn wal_store() -> SimFs {
    static S: OnceLock<SimFs> = OnceLock::new();
    S.get_or_init(|| {
        let fs = crate::repair_util::fresh();
        let mut o = opts();
        o.wal_segment_bytes = 64 << 10;
        let db = Db::open(arc(&fs), dir(), o).expect("test: open");
        for i in 0..PUTS {
            db.put(&zz(i), &zz_value()).expect("test: put");
        }
        db.sync_wal().expect("test: sync_wal");
        db.close().expect("test: close");
        let segs = wal_segments(&fs);
        assert!(
            segs.len() >= 3,
            "test bug: the WAL store has segments {:?}",
            segs.iter().map(|s| &s.0).collect::<Vec<_>>()
        );
        fs
    })
    .fork()
}

/// Every segment in `<dir>/wal/` (number, name, bytes), ascending.
pub fn wal_segments(fs: &dyn Fs) -> Vec<(u64, String, Vec<u8>)> {
    let wal = dir().join("wal");
    let mut v: Vec<(u64, String, Vec<u8>)> = fs
        .list(&wal)
        .unwrap_or_default()
        .into_iter()
        .filter(|n| n.len() == 20 && n.ends_with(".log"))
        .filter_map(|n| {
            let x = u64::from_str_radix(&n[..16], 16).ok()?;
            let b = fs.read_all(&wal.join(&n)).expect("test: read a segment");
            Some((x, n, b))
        })
        .collect();
    v.sort();
    v
}

/// `<dir>/wal`.
pub fn wal_dir() -> std::path::PathBuf {
    dir().join("wal")
}

/// A fork of `base` repaired with `ro` through a `HookFs` that cuts power
/// at the first event after the commit's directory sync (failing that
/// event), then the image of a crash of `kind` drawn from `seed`. Panics
/// (naming `ctx`) if no event follows the commit.
pub fn crash_after_commit(
    base: &SimFs,
    ro: &RepairOptions,
    kind: CrashKind,
    seed: u64,
    ctx: &str,
) -> SimFs {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let cut = Arc::new(AtomicBool::new(false));
    {
        let (c, sim, cut) = (commit.clone(), fs.clone(), Arc::clone(&cut));
        hook.set_hook(move |e| {
            if c.see(e) == Phase::Committed && !cut.load(Ordering::Relaxed) {
                sim.cut_power();
                cut.store(true, Ordering::Relaxed);
                return Err(std::io::Error::other("power cut after the commit"));
            }
            Ok(())
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), ro);
    assert!(
        cut.load(Ordering::Relaxed),
        "{ctx}: no operation followed the commit's directory sync (phase {:?}; repair: {:?})",
        commit.phase(),
        res.map(|r| r.lost())
    );
    fs.crash(kind, &mut SimRng::new(seed ^ 0x059C_2001))
}

/// One event a repair issued, as [`record_events`] keeps it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rec {
    Create(String),
    Rename(String, String),
    Remove(String),
    SyncDir(String),
    Other,
}

fn rel(p: &Path) -> String {
    p.strip_prefix(dir())
        .map(|r| r.display().to_string())
        .unwrap_or_else(|_| p.display().to_string())
}

impl Rec {
    fn of(e: &Ev<'_>) -> Rec {
        match *e {
            Ev::Create(p) => Rec::Create(rel(p)),
            Ev::Rename(a, b) => Rec::Rename(rel(a), rel(b)),
            Ev::Remove(p) => Rec::Remove(rel(p)),
            Ev::SyncDir(p) => Rec::SyncDir(rel(p)),
            _ => Rec::Other,
        }
    }
}

/// A repair of a fork of `base` with `ro`, every event it issued recorded
/// in order with the install phase it ran in.
pub fn record_events(
    base: &SimFs,
    ro: &RepairOptions,
) -> (
    gluon_storage::Result<RepairReport>,
    Vec<(Phase, Rec)>,
    SimFs,
) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let commit = Commit::new();
    let log: Arc<Mutex<Vec<(Phase, Rec)>>> = Arc::new(Mutex::new(Vec::new()));
    {
        let (c, log) = (commit.clone(), Arc::clone(&log));
        hook.set_hook(move |e| {
            let ph = c.see(e);
            log.lock()
                .unwrap_or_else(|p| p.into_inner())
                .push((ph, Rec::of(e)));
            Ok(())
        });
    }
    let res = repair(hook.clone() as Arc<dyn Fs>, dir(), ro);
    hook.clear_hook();
    let log = std::mem::take(&mut *log.lock().unwrap_or_else(|p| p.into_inner()));
    (res, log, fs)
}

/// A fork of `base` repaired with `ro` through a `HookFs` that cuts power
/// at event `at` (0-based, counting every event; that event fails), then
/// the image of a crash of `kind` drawn from `seed`. Returns the image and
/// the event that was cut. The repair's event order is deterministic (§8
/// ruling 8), so `at` comes from [`record_events`].
pub fn crash_at(
    base: &SimFs,
    ro: &RepairOptions,
    at: usize,
    kind: CrashKind,
    seed: u64,
) -> (SimFs, Option<Rec>) {
    let fs = base.fork();
    let hook = HookFs::over(&fs);
    let n = Arc::new(AtomicUsize::new(0));
    let hit: Arc<Mutex<Option<Rec>>> = Arc::new(Mutex::new(None));
    {
        let (sim, n, hit) = (fs.clone(), Arc::clone(&n), Arc::clone(&hit));
        hook.set_hook(move |e| {
            if n.fetch_add(1, Ordering::Relaxed) == at {
                sim.cut_power();
                *hit.lock().unwrap_or_else(|p| p.into_inner()) = Some(Rec::of(e));
                return Err(std::io::Error::other("power cut"));
            }
            Ok(())
        });
    }
    let _ = repair(hook.clone() as Arc<dyn Fs>, dir(), ro);
    let hit = hit.lock().unwrap_or_else(|p| p.into_inner()).clone();
    (fs.crash(kind, &mut SimRng::new(seed ^ 0x059C_2002)), hit)
}

/// What `db` reads for every key of the fixture's model (ascending), then
/// for every `zz` key.
pub fn reads(db: &Db, ctx: &str) -> Vec<Option<Vec<u8>>> {
    model()
        .keys()
        .map(|&i| key(i))
        .chain((0..PUTS).map(zz))
        .map(|k| {
            db.get(&k)
                .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", String::from_utf8_lossy(&k)))
        })
        .collect()
}

/// Whether each `zz` key reads its value (and never another value).
pub fn zz_present(db: &Db, ctx: &str) -> Vec<bool> {
    let want = zz_value();
    (0..PUTS)
        .map(|i| {
            match db
                .get(&zz(i))
                .unwrap_or_else(|e| panic!("{ctx}: get zz{i}: {e}"))
            {
                None => false,
                Some(v) => {
                    assert!(v == want, "{ctx}: zz{i} reads a value never written");
                    true
                }
            }
        })
        .collect()
}

/// [`opts`] without `paranoid_checks`.
pub fn lenient() -> Options {
    let mut o = opts();
    o.paranoid_checks = false;
    o
}

/// Runs `f` once per seed and crash kind, collecting failures; panics at
/// the end naming every failing seed and kind.
pub fn per_seed(seeds: &[u64], what: &str, f: &dyn Fn(u64, CrashKind, &str)) {
    let mut failed = Vec::new();
    for &seed in seeds {
        for kind in [CrashKind::PowerLoss, CrashKind::Process] {
            let ctx = format!("seed {seed}, {kind:?}, {what}");
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(seed, kind, &ctx)));
            if let Err(p) = r {
                eprintln!(
                    "{ctx} FAILED: {}",
                    crate::repair_util::panic_text(p.as_ref())
                );
                failed.push(format!("seed {seed} {kind:?}"));
            }
        }
    }
    assert!(
        failed.is_empty(),
        "{what}: failing {failed:?} (replay one with GLUON_CRASH_SEED=n)"
    );
}
