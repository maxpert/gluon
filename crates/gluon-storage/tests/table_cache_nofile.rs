//! Slice 029, acceptance 6 on the engine's side: `gluon_sys::
//! raise_nofile_limit` in the real process, then a store on `StdFs`.
//!
//! A child process starts at a soft limit of 256 (lowered by a shell), as
//! under launchd's default. It calls the helper, which must leave the soft
//! limit at least where it was and report the limit in force; the hard
//! limit is unchanged. A store opened afterwards with the default options
//! derives `max_open_files` from the raised limit, and a store of more
//! tables than the old soft limit allows descriptors for opens, writes and
//! reads on `StdFs`.
//!
//! In its own binary: the helper changes the whole process's limit.

mod table_cache_util;

use std::env;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::StdFs;
use gluon_storage::{Db, Options, WriteBatch};
use table_cache_util::*;

const VAR: &str = "GLUON_029_RAISE";

#[test]
fn raise_nofile_limit_then_open_a_std_store() {
    let (_, hard) = nofile_limits();
    assert!(
        hard.is_none_or(|h| h >= 256),
        "fixture: hard limit {hard:?} below 256"
    );
    run_child_with_soft_limit("raise_child", 256, &[(VAR, "1")]);
}

#[test]
#[ignore = "child of raise_nofile_limit_then_open_a_std_store"]
fn raise_child() {
    if env::var(VAR).is_err() {
        return;
    }
    let (soft0, hard0) = nofile_limits();
    assert_eq!(soft0, Some(256), "the shell set the soft limit");
    let r = gluon_sys::raise_nofile_limit().expect("raise_nofile_limit");
    let (soft1, hard1) = nofile_limits();
    assert_eq!(hard1, hard0, "the hard limit must not change");
    let after = soft1.unwrap_or(u64::MAX);
    assert!(after >= 256, "the soft limit fell from 256 to {soft1:?}");
    if soft1.is_some() {
        assert_eq!(
            r, after,
            "raise_nofile_limit returns the soft limit in force"
        );
    }

    // A store at the raised limit: more tables than 256 descriptors allow
    // on the parent commit, which kept every table open.
    let tmp = TempDir::new("raise");
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 8 << 10;
    o.block_bytes = 512;
    o.table_bytes = 2 << 10;
    o.l0_compaction_trigger = 2;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.background = Background::Inline;
    let dir = tmp.path().join("db");
    let db = Db::open(Arc::new(StdFs), &dir, o.clone()).expect("open");
    assert_eq!(
        db.table_cache_stats().max_open_files,
        derived_max_open_files(soft1),
        "max_open_files derives from the raised soft limit {soft1:?}"
    );
    let mut model = Model::new();
    let mut b = WriteBatch::new();
    for i in 0..6000u64 {
        let k = format!("n{i:06}").into_bytes();
        let v = vec![b'a' + (i % 26) as u8; 80];
        b.put(&k, &v);
        model.insert(k, v);
        if b.len() == 32 {
            db.write(&b, false).expect("write");
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).expect("write");
    }
    db.flush().expect("flush");
    db.compact().expect("compact");
    let tables = table_count(&db);
    assert!(tables > 256, "fixture: {tables} tables, want more than 256");
    assert_db_eq(&db, &model, &[], "after load");
    db.close().expect("close");
    let db = Db::open(Arc::new(StdFs), Path::new(&dir), o).expect("reopen");
    assert_db_eq(&db, &model, &[], "after reopen");
    db.close().expect("close");
}
