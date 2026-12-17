//! Slice 059c review 1 (`the design notes` §9 M2):
//! bounded open files.
//!
//! A store of at least 200 tables (64 KiB tables, `max_open_files` 16) on a
//! `SimFs`, seen through `table_cache_util::CapFs`, which counts the
//! handles open through it (readers, writers, the lock, transient syncs
//! and listings) and refuses one past 32 with `EMFILE`, as the kernel
//! refuses one past `RLIMIT_NOFILE` (deterministic, no `ulimit`).
//!
//! [`many_tables_repair_under_a_handle_limit`]: `Db::open` of the store
//! under that limit works (the control); `repair` under the same limit,
//! with the same options, must work too, and the repaired store opens and
//! reads under it.

mod audit_util;
mod bg_util;
mod repair_util;
mod table_cache_util;
mod verify_util;

use gluon_storage::fs::SimFs;
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Options, WriteBatch};

use repair_util::{arc, dir, fill, key, sim_tables};
use table_cache_util::CapFs;

/// Handles open at once through the file system, in all.
const CAP: u64 = 32;
const MAX_OPEN: usize = 16;
const KEYS: u64 = 60_000;

fn many_opts() -> Options {
    let mut o = repair_util::opts();
    o.memtable_bytes = 4 << 20;
    o.table_bytes = 64 << 10;
    o.max_open_files = Some(MAX_OPEN);
    o
}

fn value(i: u64) -> Vec<u8> {
    fill(i ^ 0x059C_0002, 200)
}

fn many_tables_store() -> SimFs {
    let fs = SimFs::new();
    let db = Db::open(arc(&fs), dir(), many_opts()).expect("test: open");
    let mut b = WriteBatch::new();
    for i in 0..KEYS {
        b.put(&key(i), &value(i));
        if b.len() >= 100 {
            db.write(&b, false).expect("test: write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("test: write");
    }
    db.flush().expect("test: flush");
    db.compact_all().expect("test: compact_all");
    db.close().expect("test: close");
    fs
}

fn reads(db: &Db, ctx: &str) {
    for i in (0..KEYS).step_by(97) {
        let got = db
            .get(&key(i))
            .unwrap_or_else(|e| panic!("{ctx}: get {i}: {e}"));
        assert_eq!(got, Some(value(i)), "{ctx}: key {i}");
    }
}

#[test]
fn many_tables_repair_under_a_handle_limit() {
    let fs = many_tables_store();
    let tables = sim_tables(&fs).len();
    assert!(tables >= 200, "test bug: the store has {tables} tables");
    let cap = CapFs::new(arc(&fs), CAP);

    // The control: the store opens and reads under the limit.
    let db = Db::open(cap.arc(), dir(), many_opts()).unwrap_or_else(|e| {
        panic!(
            "test bug: Db::open of {tables} tables under {CAP} handles: {e}; {:?}",
            cap.snap()
        )
    });
    reads(&db, "control");
    db.close().expect("test: close");
    let s = cap.snap();
    assert_eq!(
        s.refused, 0,
        "test bug: Db::open under {CAP} handles was refused some: {s:?}"
    );

    cap.reset_peaks();
    let ctx = format!(
        "repair of {tables} tables under {CAP} handles (max_open_files {MAX_OPEN}, which \
         Db::open keeps to)"
    );
    let r = repair(cap.arc(), dir(), &RepairOptions::new(many_opts())).unwrap_or_else(|e| {
        panic!(
            "{ctx}: repair returned Err: {e:?}; handles {:?} (§9 M2: planning opens, probes and \
             closes one table at a time; the merge holds one file per cursor)",
            cap.snap()
        )
    });
    let s = cap.snap();
    assert_eq!(s.refused, 0, "{ctx}: handles refused: {s:?}");
    assert!(!r.lost(), "{ctx}: lost() on a clean store: {r:?}");

    let db = Db::open(cap.arc(), dir(), many_opts())
        .unwrap_or_else(|e| panic!("{ctx}: Db::open after the repair: {e}; {:?}", cap.snap()));
    reads(&db, &ctx);
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
