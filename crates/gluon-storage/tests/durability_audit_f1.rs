//! Slice 030, F1 and G1 (`the design notes`):
//! open must not delete tables on the word of a manifest edit it never made
//! durable.
//!
//! A compaction appends its edit `{RemoveTable(inputs), AddTable(outputs)}`;
//! the bytes reach the page cache but the sync does not complete, either
//! because the process dies between `write(2)` and `fsync` or because the
//! sync fails with EIO. The next open, in the same boot, reads the edit and
//! must not make the inputs' deletion durable before its own new manifest
//! is: a power loss in between would leave the durable old manifest naming
//! tables that are gone.
//!
//! Both tests sweep a power cut over **every** mutating op of that open
//! (G1: measured on a fork, not a fixed `below(12)`), then lose power with
//! several seeds, then reopen: every pair must reopen with all acked data.
//! A failure lists how many `(n, m, seed)` triples failed and the first few.
//!
//! Seeds per cut: `GLUON_AUDIT_SEEDS` (default 16 in release, 4 in debug);
//! `GLUON_AUDIT_SEED=s` runs one.

mod audit_util;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::Arc;

use audit_util::{open_ops, seeds};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Error, Options};

const DIR: &str = "/db";
type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 256;
    o.table_bytes = 1 << 20;
    o.l0_compaction_trigger = 8;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o
}

fn open(fs: &SimFs) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts())
}

fn seed_list() -> Vec<u64> {
    seeds(if cfg!(debug_assertions) { 4 } else { 16 })
}

/// A store with two L0 tables that overlap, every write acked by a flush,
/// still open (so a compaction can be cut).
fn two_l0_tables() -> (SimFs, Db, Model) {
    let fs = SimFs::new();
    let db = open(&fs).expect("fixture: open");
    let mut m = Model::new();
    for (round, keys) in [(1u8, 0..24u32), (2, 12..36)] {
        for i in keys {
            let k = format!("key{i:04}").into_bytes();
            let v = format!("value{round}-{i}-").repeat(3).into_bytes();
            db.put(&k, &v).expect("fixture: put");
            m.insert(k, v);
        }
        db.flush().expect("fixture: flush");
    }
    assert_eq!(db.shape().tables.first().copied(), Some(2), "fixture: L0");
    (fs, db, m)
}

/// `Err` describing how `db` differs from `m`.
fn check(db: &Db, m: &Model) -> Result<(), String> {
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    if got.len() != m.len() || got.iter().zip(m).any(|(g, (k, v))| g.0 != *k || g.1 != *v) {
        return Err(format!("scan: {} pairs, want {}", got.len(), m.len()));
    }
    Ok(())
}

/// Sweeps a cut over every op of an open of `img` (a same-boot image: the
/// unsynced edit is readable), then power loss with every seed, then a
/// reopen that must hold `m`. Returns the failures, each naming `n`, `m`
/// and the seed.
fn sweep_open(img: &SimFs, model: &Model, tag: &str, failures: &mut Vec<String>) {
    let total = open_ops(img, |f| open(f).is_ok());
    for cut in 0..=total {
        let run = img.fork();
        run.cut_power_after(cut);
        drop(open(&run));
        for &s in &seed_list() {
            let after = run.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
            let r = open(&after).and_then(|db| check(&db, model).map_err(Error::Corruption));
            if let Err(e) = r {
                failures.push(format!("{tag} m={cut} (of {total}) s={s}: {e}"));
            }
        }
    }
}

fn report(failures: &[String]) {
    assert!(
        failures.is_empty(),
        "{} failures, first: {:#?}",
        failures.len(),
        &failures[..failures.len().min(4)]
    );
}

/// The auditor's sweep: two L0 flushes, a cut at every op `n` of the
/// compaction, a process crash, then a cut at every op `m` of the next open
/// and a power loss with seeds `s`. Every reopen must hold every key.
#[test]
fn f1_cut_compaction_then_cut_open_then_power_loss_keeps_every_table() {
    // Ops of an uncut compaction.
    let (fs, db, _) = two_l0_tables();
    let before = fs.mutating_ops();
    db.compact().expect("uncut compaction");
    let ops = fs.mutating_ops() - before;
    drop(db);
    assert!(ops > 4, "fixture: the compaction took only {ops} ops");

    let mut failures = Vec::new();
    for n in 0..=ops {
        let (fs, db, model) = two_l0_tables();
        fs.cut_power_after(n);
        let _ = db.compact();
        drop(db);
        // The process died; the edit's bytes, if handed over, are readable.
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(n));
        sweep_open(&img, &model, &format!("n={n} (of {ops})"), &mut failures);
    }
    report(&failures);
}

/// G2 (a), the EIO variant: the compaction's manifest sync fails, which
/// poisons the store; the same boot reopens (the failed edit is readable
/// but will never be durable), with a cut swept over that open, then power
/// is lost. Every reopen must hold every key.
#[test]
fn f1_manifest_sync_eio_then_same_boot_open_then_power_loss_keeps_every_table() {
    let (fs, db, model) = two_l0_tables();
    let manifest = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST-"))
    };
    fs.fail_next(SimOp::Sync, manifest, io::ErrorKind::Other, 1);
    let r = db.compact();
    assert!(r.is_err(), "the compaction's manifest sync failed: {r:?}");
    assert_eq!(fs.faults_fired(), 1, "the fault fired on the manifest sync");
    assert!(
        matches!(db.put(b"x", b"y"), Err(Error::Poisoned)),
        "a failed manifest sync poisons"
    );
    drop(db);
    assert!(!fs.is_powered_off());

    let mut failures = Vec::new();
    sweep_open(&fs, &model, "manifest sync EIO", &mut failures);
    report(&failures);
}
