//! Slice 031, red test 1 (G3, `the design notes`):
//! directory operations that survive a power loss out of order.
//!
//! A real file system need not persist a directory's pending operations as
//! a prefix: each may survive on its own, as long as a rename has its
//! source's create and a remove has its entry, and a file's own `fsync`
//! may persist its create (btrfs log tree, ext4 fast_commit). The open's
//! manifest install (`create MANIFEST`, `create CURRENT.tmp`,
//! `rename CURRENT.tmp -> CURRENT`) and its seal of the WAL tail
//! (`create .seal`, `rename .seal -> .log`) must survive any such subset.
//!
//! The sweep: a store with sync-acknowledged writes and an unsynced tail,
//! crashed (`Process`, so the open has a tail to seal, or `PowerLoss`).
//! Then a power cut at every mutating op `n` of the next open (measured on
//! a fork), and for each `n` every subset of the directory operations
//! pending at the cut (`SimFs::pending_dir_ops`; all subsets up to
//! [`MAX_ENUM`] of them, else [`SAMPLED`] seeded ones), kept by
//! `SimFs::crash_keeping_dir_ops`, which applies them under the
//! dependency rule. Each image is opened with `paranoid_checks` on:
//!
//! - it opens, with every sync-acknowledged write and a prefix of the
//!   unsynced ones, and what it recovered survives a further power loss and
//!   reopen; or
//! - it refuses with `Corruption` (a clean refusal; the spec allows it).
//!
//! Any other error, a lost acknowledged write, or a recovery that is not a
//! prefix fails, naming the image kind, `n`, the kept subset and the seed.
//!
//! Seeds per subset: `GLUON_AUDIT_SEEDS` (default 2 in release, 1 in
//! debug); `GLUON_AUDIT_SEED=s` runs one.

mod audit_util;

use std::path::Path;
use std::sync::Arc;

use audit_util::{open_ops, seeds};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
/// Enumerate every subset of at most this many pending operations.
const MAX_ENUM: usize = 6;
/// Otherwise, this many seeded subsets.
const SAMPLED: u64 = 64;
/// Sync-acknowledged writes, then unsynced ones.
const ACKED: usize = 12;
const UNSYNCED: usize = 6;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 256;
    o.table_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts())
}

fn key(i: usize) -> Vec<u8> {
    format!("key{i:04}").into_bytes()
}

fn value(i: usize) -> Vec<u8> {
    format!("value-{i}-").repeat(1 + i % 7).into_bytes()
}

fn seed_list() -> Vec<u64> {
    seeds(if cfg!(debug_assertions) { 1 } else { 2 })
}

/// What a session acknowledged: `key(0..acked)` were sync-acknowledged,
/// `key(0..attempted)` attempted.
#[derive(Debug, Clone, Copy)]
struct Acks {
    acked: usize,
    attempted: usize,
}

/// A session on `fs`: `ACKED` sync-acknowledged writes, a flush and a
/// compaction between them (so the manifest has edits, and a cut can leave
/// strays for the open to move), and `UNSYNCED` writes handed to the OS
/// but not synced. With `cut`, power is cut after that many mutating ops,
/// and the session stops at the first failure.
fn session(fs: &SimFs, cut: Option<u64>) -> (Option<Db>, Acks) {
    let mut a = Acks {
        acked: 0,
        attempted: 0,
    };
    let Ok(db) = open(fs) else {
        return (None, a);
    };
    if let Some(n) = cut {
        fs.cut_power_after(n);
    }
    for i in 0..ACKED + UNSYNCED {
        let mut b = WriteBatch::new();
        b.put(&key(i), &value(i));
        a.attempted = i + 1;
        let sync = i < ACKED;
        if db.write(&b, sync).is_err() {
            return (Some(db), a);
        }
        if sync {
            a.acked = i + 1;
        }
        if (i == ACKED / 3 || i == 2 * ACKED / 3) && db.flush().is_err() {
            return (Some(db), a);
        }
        if i == 2 * ACKED / 3 && db.compact().is_err() {
            return (Some(db), a);
        }
    }
    (Some(db), a)
}

/// `Ok(j)` if `db` holds exactly `key(0..j)` with their values, for some
/// `j` in `a.acked..=a.attempted`.
fn prefix(db: &Db, a: Acks) -> Result<usize, String> {
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    let j = got.len();
    if !(a.acked..=a.attempted).contains(&j) {
        return Err(format!(
            "recovered {j} keys, want the {} acknowledged and a prefix of the {} attempted",
            a.acked, a.attempted
        ));
    }
    for (i, (k, v)) in got.iter().enumerate() {
        if *k != key(i) || *v != value(i) {
            return Err(format!("recovered pair {i} is not key{i:04}: not a prefix"));
        }
    }
    Ok(j)
}

/// The subsets of `k` pending operations to try, as bit masks.
fn subsets(k: usize, rng: &mut SimRng) -> Vec<u64> {
    if k <= MAX_ENUM {
        (0..1u64 << k).collect()
    } else {
        let mut v: Vec<u64> = vec![0, (1u64 << k.min(63)) - 1];
        v.extend((0..SAMPLED).map(|_| rng.next_u64() & ((1u64 << k.min(63)) - 1)));
        v
    }
}

/// Opens `img` (a power-loss image with a chosen subset kept) and checks
/// it; then, if it opened, a power loss and a second open that must
/// recover the same prefix. `Ok(true)` if it opened, `Ok(false)` if it
/// refused with `Corruption`.
fn check_image(img: &SimFs, a: Acks, seed: u64) -> Result<bool, String> {
    let db = match open(img) {
        Ok(db) => db,
        Err(Error::Corruption(_)) => return Ok(false),
        Err(e) => return Err(format!("open failed with {e:?}, not a clean refusal")),
    };
    let j = prefix(&db, a)?;
    drop(db);
    let again = img.crash(CrashKind::PowerLoss, &mut SimRng::new(seed ^ 0x5EED));
    let db = open(&again)
        .map_err(|e| format!("open after a power loss of the reopened store: {e:?}"))?;
    let j2 =
        prefix(&db, a).map_err(|e| format!("after a power loss of the reopened store: {e}"))?;
    if j2 != j {
        return Err(format!(
            "the open recovered {j} keys, but after a power loss {j2}: what it recovered was not durable"
        ));
    }
    Ok(true)
}

/// The store a sweep starts from: a session cut after `pre` ops (or not
/// cut), then a crash of `kind`; and what it acknowledged.
fn crashed(kind: CrashKind, pre: Option<u64>) -> (SimFs, Acks) {
    let fs = SimFs::new();
    fs.set_reorder_dir_ops(true);
    let (db, a) = session(&fs, pre);
    let img = fs.crash(kind, &mut SimRng::new(31 ^ pre.unwrap_or(0)));
    drop(db);
    (img, a)
}

/// The sweep for one crashed store; returns (opens, refusals, largest
/// pending set) and pushes failures.
fn sweep(kind: CrashKind, pre: Option<u64>, failures: &mut Vec<String>) -> (u64, u64, usize) {
    let (img, a) = crashed(kind, pre);
    let total = open_ops(&img, |f| open(f).is_ok());
    let (mut opened, mut refused, mut widest) = (0, 0, 0);
    let mut pick = SimRng::new(0x6E3);
    for n in 0..=total {
        let run = img.fork();
        run.cut_power_after(n);
        drop(open(&run));
        let pending = run.pending_dir_ops();
        widest = widest.max(pending.len());
        for mask in subsets(pending.len(), &mut pick) {
            for &s in &seed_list() {
                let mut rng = SimRng::new(s.wrapping_mul(0x9E37) ^ n ^ (mask << 20));
                let image = run.crash_keeping_dir_ops(|i| mask & (1 << i) != 0, &mut rng);
                match check_image(&image, a, s) {
                    Ok(true) => opened += 1,
                    Ok(false) => refused += 1,
                    Err(e) => {
                        let kept: Vec<&String> = pending
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| mask & (1 << i) != 0)
                            .map(|(_, p)| p)
                            .collect();
                        failures.push(format!(
                            "{kind:?} image (session cut {pre:?}), open cut at op {n} of {total}, \
                             pending {pending:?}, kept {kept:?}, seed {s}: {e}"
                        ));
                    }
                }
            }
        }
    }
    (opened, refused, widest)
}

fn report(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{} failures, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(4)]
    );
}

/// Red test 1: the install and the seal under every subset of their
/// pending directory operations that the dependency rule allows, after a
/// process crash (a tail to seal) and after a power loss.
///
/// The session before the crash is cut too, at seeded points
/// (`GLUON_AUDIT_SEEDS` sessions per kind besides the uncut one, default 8
/// in release and 2 in debug), so that opens also find strays to move.
#[test]
fn g3_install_and_seal_survive_every_subset_of_their_directory_operations() {
    let mut failures = Vec::new();
    let session_ops = {
        let probe = SimFs::new();
        let (db, _) = session(&probe, None);
        drop(db);
        probe.mutating_ops()
    };
    let n_pre = seeds(if cfg!(debug_assertions) { 2 } else { 8 });
    for kind in [CrashKind::Process, CrashKind::PowerLoss] {
        let (mut opened, mut refused, mut widest) = (0, 0, 0);
        let mut pres = vec![None];
        pres.extend(
            n_pre
                .iter()
                .map(|&s| Some(SimRng::new(s ^ 0x9E3).below(session_ops))),
        );
        for pre in pres {
            let (o, r, w) = sweep(kind, pre, &mut failures);
            opened += o;
            refused += r;
            widest = widest.max(w);
        }
        eprintln!(
            "g3 {kind:?}: {opened} images opened, {refused} refused with Corruption, \
             at most {widest} pending directory operations at a cut"
        );
        assert!(opened > 0, "{kind:?}: no image opened");
        assert!(
            widest >= 2,
            "{kind:?}: no cut left two directory operations pending"
        );
    }
    report(&failures);
}

/// The sweep covers the operations the spec names: at some cut, the
/// install's `create CURRENT.tmp` and `rename CURRENT.tmp -> CURRENT` are
/// both pending, and so are the seal's create and rename; and at some cut
/// the new manifest's create is pending.
#[test]
fn g3_the_sweep_reaches_the_install_and_the_seal() {
    let (img, _) = crashed(CrashKind::Process, None);
    let total = open_ops(&img, |f| open(f).is_ok());
    let (mut install, mut seal, mut manifest) = (false, false, false);
    for n in 0..=total {
        let run = img.fork();
        run.cut_power_after(n);
        drop(open(&run));
        let p = run.pending_dir_ops();
        let has = |s: &str| p.iter().any(|o| o.contains(s));
        install |= has("create /db/CURRENT.tmp") && has("rename /db/CURRENT.tmp -> /db/CURRENT");
        seal |= has(".seal")
            && p.iter()
                .any(|o| o.starts_with("rename") && o.ends_with(".log"));
        manifest |= p.iter().any(|o| o.starts_with("create /db/MANIFEST-"));
    }
    assert!(
        install,
        "no cut left the install's create and rename pending"
    );
    assert!(seal, "no cut left the seal's create and rename pending");
    assert!(manifest, "no cut left the new manifest's create pending");
}
