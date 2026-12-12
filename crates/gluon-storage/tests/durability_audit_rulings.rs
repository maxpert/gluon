//! Slice 030, the maintainer's rulings on the test author's questions
//! that the red tests do not pin (`the design notes`,
//! `the design notes`), added by the
//! implementer:
//!
//! - **Ruling 7.** A damaged header on the newest WAL segment, which holds
//!   synced records, is damage, not a torn create: with `paranoid_checks`
//!   open fails with `Corruption` and changes nothing; without it, open
//!   recovers what precedes the segment and keeps the original in `lost/`,
//!   reported in `lost_files()` and the recovery report.
//! - **F3, before any write.** A damaged tail behind segments whose replay
//!   flushes tables is refused before the replay writes one.
//! - **Ruling 4.** `sync_wal` on a store a background step poisoned syncs
//!   the healthy WAL, then returns `Poisoned`.

mod audit_util;

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{is_table, names, tree, tree_diff, wal_records};
use gluon_storage::budget::{MIN_MEMORY_BUDGET, MIN_METADATA_BYTES, background_reserve};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";

fn opts(paranoid: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 1 << 20;
    o.block_bytes = 256;
    o.block_cache_bytes = 0;
    o.paranoid_checks = paranoid;
    o
}

fn open(fs: &SimFs, paranoid: bool) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts(paranoid))
}

fn wal_dir() -> PathBuf {
    Path::new(DIR).join("wal")
}

fn sync_put(db: &Db, k: &str, v: &str) {
    let mut b = WriteBatch::new();
    b.put(k.as_bytes(), v.as_bytes());
    db.write(&b, true).unwrap();
}

/// Rewrites `path` on `fs` with `bytes` (durably), as rot at rest would
/// leave it.
fn rewrite(fs: &SimFs, path: &Path, bytes: &[u8]) {
    fs.remove(path).unwrap();
    let mut f = fs.create(path).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    fs.sync_dir(path.parent().unwrap()).unwrap();
}

/// A store whose older segment holds `k0` and whose newest segment (the
/// one the reopen created) holds the sync-acked `k1` and `k2`, after a
/// power loss. Returns the image and the newest segment.
fn two_segments() -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    sync_put(&db, "k0", "v0");
    db.close().unwrap();
    let db = open(&fs, true).unwrap();
    sync_put(&db, "k1", "v1");
    sync_put(&db, "k2", "v2");
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(5));
    let mut logs: Vec<String> = names(&img, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    logs.sort();
    assert_eq!(logs.len(), 2, "fixture: two segments, {logs:?}");
    let newest = wal_dir().join(&logs[1]);
    assert_eq!(
        wal_records(&img.read_all(&newest).unwrap()).len(),
        2,
        "fixture: k1 and k2 in the newest segment"
    );
    (img, newest)
}

/// Ruling 7, paranoid: a flipped bit anywhere in the newest segment's
/// header (every byte, one bit each) fails open with `Corruption`, and
/// changes no file.
#[test]
fn r7_damaged_header_of_the_newest_segment_with_records_fails_open() {
    let (base, seg) = two_segments();
    let header = base.read_all(&seg).unwrap();
    let mut rng = SimRng::new(0x7);
    let mut failures = Vec::new();
    for at in 0..audit_util::WAL_HEADER_LEN {
        let fs = base.fork();
        let mut b = header.clone();
        let bit = rng.below(8);
        b[at] ^= 1 << bit;
        rewrite(&fs, &seg, &b);
        let before = tree(&fs, Path::new(DIR));
        let r = open(&fs, true);
        let ok = matches!(r, Err(Error::Corruption(_)));
        let what = match &r {
            Ok(db) => format!(
                "open succeeded: k1 = {:?}",
                db.get(b"k1").map(|v| v.is_some())
            ),
            Err(e) => format!("open failed: {e}"),
        };
        drop(r);
        if !ok {
            failures.push(format!("header byte {at} bit {bit}: {what}"));
            continue;
        }
        if let Some(d) = tree_diff(&before, &tree(&fs, Path::new(DIR))) {
            failures.push(format!("header byte {at}: a refused open changed {d}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Ruling 7, not paranoid: open recovers `k0`, keeps the damaged segment
/// in `lost/` byte for byte, and reports it.
#[test]
fn r7_damaged_header_is_kept_in_lost_when_not_paranoid() {
    let (fs, seg) = two_segments();
    let mut b = fs.read_all(&seg).unwrap();
    b[0x10] ^= 1;
    rewrite(&fs, &seg, &b);
    let db = open(&fs, false).unwrap_or_else(|e| panic!("non-paranoid open: {e}"));
    assert_eq!(db.get(b"k0").unwrap().as_deref(), Some(&b"v0"[..]));
    assert_eq!(db.get(b"k1").unwrap(), None);
    let lost = Path::new(DIR).join("lost");
    let kept: Vec<String> = tree(&fs, &lost)
        .into_iter()
        .filter(|(_, bytes)| *bytes == b)
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(kept.len(), 1, "lost/ holds {:?}", names(&fs, &lost));
    assert!(!fs.exists(&seg), "the damaged segment left wal/");
    let report = db.recovery_report();
    assert_eq!(report.damaged_wal, kept);
    assert_eq!(report.lost_files, db.lost_files());
    assert!(db.lost_files().contains(&kept[0]));
    // The store goes on: a write and a reopen.
    sync_put(&db, "k3", "v3");
    db.close().unwrap();
    let db = open(&fs, true).unwrap();
    assert_eq!(db.get(b"k3").unwrap().as_deref(), Some(&b"v3"[..]));
    assert!(db.lost_files().is_empty(), "nothing moved twice");
}

/// Ruling 7 guard: a header torn by a crash in the segment's create (no
/// record behind it) is still garbage, never `Corruption`.
#[test]
fn r7_a_bad_header_with_no_record_is_garbage() {
    let (fs, seg) = two_segments();
    let b = fs.read_all(&seg).unwrap();
    let mut torn = b[..audit_util::WAL_HEADER_LEN].to_vec();
    torn[0x10] ^= 1;
    rewrite(&fs, &seg, &torn);
    let db = open(&fs, true).unwrap_or_else(|e| panic!("a torn create: {e}"));
    assert_eq!(db.get(b"k0").unwrap().as_deref(), Some(&b"v0"[..]));
    assert!(db.recovery_report().damaged_wal.is_empty());
    assert!(db.lost_files().is_empty());
}

/// Options whose replay must flush (as `tests/memory_budget_replay.rs`):
/// 64 KiB memtables and a block cache that leaves metadata its floor.
fn small(paranoid: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.background = Background::Manual;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes =
        MIN_MEMORY_BUDGET - (128 << 10) - background_reserve(&o) - MIN_METADATA_BYTES;
    o.paranoid_checks = paranoid;
    o
}

/// About 20 MiB of writes in 1 MiB segments, nothing flushed, then a
/// clean close.
fn big_log() -> SimFs {
    let fs = SimFs::new();
    let mut o = Options::default();
    o.memtable_bytes = 8 << 20;
    o.max_imms = 2;
    o.wal_segment_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    let goal = 2 * o.memtable_bytes as u64 + (4 << 20);
    let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), o).unwrap();
    let mut i = 0u64;
    while db.shape().imms < 2 || db.memory_usage().memtables.live < goal {
        let mut b = WriteBatch::new();
        for _ in 0..16 {
            let k = format!("key{:08}", i % 150_000).into_bytes();
            let v = format!("v{i}-").repeat(1 + (i % 7) as usize).into_bytes();
            b.put(&k, &v);
            i += 1;
        }
        db.write(&b, false).unwrap();
    }
    db.close().unwrap();
    fs
}

/// F3: the tail of a long chain, damaged before its last record, is
/// refused before the replay of the segments below it flushes any table
/// (the replay does flush without the damage), and no file changes.
#[test]
fn f3_a_damaged_tail_is_refused_before_the_replay_writes() {
    let fs = big_log();
    let mut logs: Vec<String> = names(&fs, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    logs.sort();
    assert!(logs.len() > 2, "fixture: a chain, {logs:?}");

    // Undamaged, the replay flushes tables.
    let probe = fs.fork();
    let db = Db::open(Arc::new(probe.clone()), Path::new(DIR), small(true)).unwrap();
    assert!(
        names(&probe, Path::new(DIR))
            .iter()
            .any(|n| is_table(Path::new(n))),
        "fixture: the replay flushed no table"
    );
    drop(db);

    let tail = wal_dir().join(logs.last().unwrap());
    let mut b = fs.read_all(&tail).unwrap();
    let recs = wal_records(&b);
    assert!(recs.len() > 2, "fixture: records in the tail");
    let (lo, hi) = recs[recs.len() / 2];
    b[lo + (hi - lo) / 2] ^= 0x10;
    rewrite(&fs, &tail, &b);
    let before = tree(&fs, Path::new(DIR));
    let r = Db::open(Arc::new(fs.clone()), Path::new(DIR), small(true));
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "a damaged tail: {:?}",
        r.as_ref().err()
    );
    drop(r);
    let after: BTreeMap<PathBuf, Vec<u8>> = tree(&fs, Path::new(DIR));
    if let Some(d) = tree_diff(&before, &after) {
        panic!("a refused open changed files: {d}");
    }
}

/// A tail of `n` sync-acked records, one key each, after a power loss.
fn acked_tail(n: usize) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for i in 0..n {
        sync_put(&db, &format!("k{i}"), &format!("v{i}-").repeat(4));
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(11));
    let logs: Vec<String> = names(&img, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    (img, wal_dir().join(&logs[0]))
}

/// F3: a damaged record whose successor was torn by a crash (zeros) while
/// a later record survived is still damage: its own framing is intact.
#[test]
fn f3_damage_before_a_torn_record_is_still_corruption() {
    let (fs, seg) = acked_tail(5);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    let (lo, hi) = recs[1];
    b[lo + RECORD_BODY_AT + 2] ^= 0x04;
    let (lo2, hi2) = recs[2];
    b[lo2..hi2].fill(0);
    rewrite(&fs, &seg, &b);
    let r = open(&fs, true);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "record 1 [{lo}, {hi}) damaged, record 2 torn, record 3 intact: {:?}",
        r.as_ref().map(|db| db.get(b"k1").ok().flatten().is_some())
    );
}

/// Guard (D-B2): a record torn by a crash (a dropped write reads as zeros)
/// before one that survived out of order is a torn tail, not damage: open
/// recovers the records before it.
#[test]
fn f3_a_torn_record_before_a_surviving_one_is_a_torn_tail() {
    let (fs, seg) = acked_tail(5);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    let (lo, hi) = recs[2];
    b[lo..hi].fill(0);
    rewrite(&fs, &seg, &b);
    let db = open(&fs, true).unwrap_or_else(|e| panic!("a torn record: {e}"));
    assert!(db.get(b"k1").unwrap().is_some());
    assert_eq!(db.get(b"k2").unwrap(), None);
    assert!(db.recovery_report().damaged_wal.is_empty());
}

/// Offset of a WAL record's body (`src/wal.rs`).
const RECORD_BODY_AT: usize = audit_util::WAL_RECORD_HEADER_LEN;

/// Ruling 4: `sync_wal` on a store a background step poisoned syncs the
/// healthy WAL, then returns `Poisoned`; after a power loss every acked
/// write is there.
#[test]
fn ruling4_sync_wal_after_a_background_poison_syncs_then_returns_poisoned() {
    let fs = SimFs::new();
    let mut o = opts(true);
    o.background = Background::Manual;
    let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), o.clone()).unwrap();
    for i in 0..10 {
        db.put(format!("a{i}").as_bytes(), b"flushed").unwrap();
    }
    db.flush().unwrap();
    for i in 0..10 {
        let mut b = WriteBatch::new();
        b.put(format!("b{i}").as_bytes(), b"unsynced");
        db.write(&b, false).unwrap();
    }
    db.put(b"c", b"x").unwrap();
    fs.fail_next(SimOp::Create, is_table, io::ErrorKind::StorageFull, 1);
    assert!(db.flush().is_err(), "fixture: the flush fails");
    assert!(matches!(db.sync_wal(), Err(Error::Poisoned)));
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(9));
    drop(db);
    let db = Db::open(Arc::new(img), Path::new(DIR), o).unwrap();
    for i in 0..10 {
        assert_eq!(
            db.get(format!("b{i}").as_bytes()).unwrap().as_deref(),
            Some(&b"unsynced"[..]),
            "b{i}"
        );
    }
}
