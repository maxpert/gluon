//! Slice 030, F7 and G9 (`the design notes`):
//! creating a new store path must sync every newly created ancestor's
//! parent, deepest first, not only the store directory's parent.
//!
//! Open `/a/b/db` on an empty `SimFs` (so `/a`, `/a/b` and `/a/b/db` are
//! all new), sync-ack a put, lose power: the put must survive every seed.
//! Today only `/a/b` is synced, so `/a`'s entry in `/` (and `b`'s in `/a`)
//! can be lost with the whole store under it.
//!
//! With `SimFs::set_count_create_dir` (G9), each `mkdir` is an op a cut can
//! land on: a cut anywhere in that first open, then a power loss, must
//! leave a store that opens as new (nothing was acked).
//!
//! `GLUON_AUDIT_SEEDS` sets the power-loss seeds (default 64).

mod audit_util;

use std::path::Path;
use std::sync::Arc;

use audit_util::seeds;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

const NESTED: &str = "/a/b/db";

fn opts() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o
}

fn open(fs: &SimFs, dir: &str) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(dir), opts())
}

/// F7: a sync-acked put in a store at a new nested path survives every
/// power loss.
#[test]
fn f7_sync_acked_put_in_a_new_nested_store_survives_power_loss() {
    let mut lost = Vec::new();
    let all = seeds(64);
    for &s in &all {
        let fs = SimFs::new();
        let db = open(&fs, NESTED).unwrap();
        let mut b = WriteBatch::new();
        b.put(b"k", b"v");
        db.write(&b, true).unwrap();
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
        drop(db);
        // Which directories survived, before the reopen recreates them.
        let survived = ["/a", "/a/b", NESTED].map(|d| img.exists(Path::new(d)));
        let got = open(&img, NESTED).map(|db| db.get(b"k").ok().flatten());
        match got {
            Ok(Some(v)) if v == b"v" => {}
            other => lost.push(format!(
                "seed {s}: get(k) = {:?}; after the power loss /a {}, /a/b {}, /a/b/db {}",
                other.map(|v| v.map(|v| String::from_utf8_lossy(&v).into_owned())),
                survived[0],
                survived[1],
                survived[2],
            )),
        }
    }
    assert!(
        lost.is_empty(),
        "the acked put was lost in {} of {} power losses, first: {:#?}",
        lost.len(),
        all.len(),
        &lost[..lost.len().min(4)]
    );
}

/// G9 guard: with each `mkdir` counted, a cut anywhere in the first open
/// of a nested store, then a power loss, leaves a store that opens as new
/// and writable (nothing was acked).
#[test]
fn g9_cut_anywhere_in_a_nested_first_open_reopens_as_new() {
    let probe = SimFs::new();
    probe.set_count_create_dir(true);
    drop(open(&probe, NESTED).unwrap());
    let total = probe.mutating_ops();
    assert!(total > 3, "fixture: the mkdirs are counted ({total} ops)");
    for cut in 0..total {
        for s in 0..4 {
            let fs = SimFs::new();
            fs.set_count_create_dir(true);
            fs.cut_power_after(cut);
            assert!(open(&fs, NESTED).is_err(), "cut {cut}: survived");
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
            let db =
                open(&img, NESTED).unwrap_or_else(|e| panic!("cut {cut} seed {s}: reopen: {e}"));
            assert_eq!(db.get(b"k").unwrap(), None, "cut {cut} seed {s}");
            db.put(b"k", b"v")
                .unwrap_or_else(|e| panic!("cut {cut} seed {s}: not writable: {e}"));
        }
    }
}
