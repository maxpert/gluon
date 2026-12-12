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

// ---------------------------------------------------------------------------
// Slice 030 review, round 1: regression tests for the accepted findings.
// ---------------------------------------------------------------------------

/// A tail of `n` sync-acked records, key `k{i}` and value `value(i)`, after
/// a power loss with `seed`.
fn acked_tail_with(n: usize, seed: u64, value: impl Fn(usize) -> Vec<u8>) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for i in 0..n {
        let mut b = WriteBatch::new();
        b.put(format!("k{i}").as_bytes(), &value(i));
        db.write(&b, true).unwrap();
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
    let logs: Vec<String> = names(&img, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    (img, wal_dir().join(&logs[0]))
}

/// How many of `k0..k{n}` `fs` serves after a paranoid open, or the error.
fn paranoid_open(fs: &SimFs, n: usize) -> Result<usize, Error> {
    let db = open(fs, true)?;
    Ok((0..n)
        .filter(|i| db.get(format!("k{i}").as_bytes()).unwrap().is_some())
        .count())
}

/// Review finding 1 (repro 1): damage across the end of record 2 (its
/// link) and the start of record 3 (its header) leaves no record chained
/// to record 2, but records 4 onwards are valid: proof of damage.
#[test]
fn review1_damage_across_two_records_is_corruption() {
    let (fs, seg) = acked_tail_with(8, 7, |i| format!("v{i}-").repeat(4).into_bytes());
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 8, "fixture: 8 records");
    let hi2 = recs[2].1;
    for x in &mut b[hi2 - 4..hi2 + 8] {
        *x ^= 0x5a;
    }
    rewrite(&fs, &seg, &b);
    let r = paranoid_open(&fs, 8);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "valid records after the damage: {r:?} keys served"
    );
}

/// Review finding 1 (repro 2): a 512-byte run of random bytes in the
/// middle of a 60-record tail is damage: valid records follow it.
#[test]
fn review1_random_sector_in_the_middle_of_the_tail_is_corruption() {
    let (fs, seg) = acked_tail_with(60, 7, |i| format!("v{i}-").repeat(4).into_bytes());
    let mut b = fs.read_all(&seg).unwrap();
    assert!(b.len() > 2048, "fixture: a long tail, {} bytes", b.len());
    let mut rng = SimRng::new(99);
    for chunk in b[1024..1536].chunks_mut(8) {
        let r = rng.next_u64().to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&r[..n]);
    }
    rewrite(&fs, &seg, &b);
    let r = paranoid_open(&fs, 60);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "valid records after the random sector: {r:?} keys served"
    );
}

/// The newest segment, holding `k1..k{n}`, of a store whose older segment
/// holds `k0`, after a power loss with seed 5.
fn newest_of_two(n: usize) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    sync_put(&db, "k0", "v0");
    db.close().unwrap();
    let db = open(&fs, true).unwrap();
    for i in 1..=n {
        sync_put(&db, &format!("k{i}"), &format!("v{i}"));
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(5));
    let mut logs: Vec<String> = names(&img, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    logs.sort();
    assert_eq!(logs.len(), 2, "fixture: two segments, {logs:?}");
    (img, wal_dir().join(&logs[1]))
}

/// XORs 0xa5 over the segment's header from 0x10 and its first record's
/// first 8 bytes; returns the damaged bytes.
fn damage_header_and_first_record(fs: &SimFs, seg: &Path) -> Vec<u8> {
    let mut b = fs.read_all(seg).unwrap();
    for x in &mut b[0x10..72] {
        *x ^= 0xa5;
    }
    rewrite(fs, seg, &b);
    b
}

/// Review finding 2: a bad header whose first record is damaged too still
/// proves damage when a later record verifies: paranoid open fails and
/// changes nothing.
#[test]
fn review2_bad_header_and_first_record_with_later_records_fails_open() {
    let (fs, seg) = newest_of_two(5);
    damage_header_and_first_record(&fs, &seg);
    let before = tree(&fs, Path::new(DIR));
    let r = open(&fs, true);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "a bad header with records behind it: {:?}",
        r.as_ref().err()
    );
    drop(r);
    if let Some(d) = tree_diff(&before, &tree(&fs, Path::new(DIR))) {
        panic!("a refused open changed files: {d}");
    }
}

/// Review finding 2, not paranoid: the segment is kept in `lost/` and
/// reported, never deleted as garbage.
#[test]
fn review2_bad_header_and_first_record_is_kept_in_lost_when_not_paranoid() {
    let (fs, seg) = newest_of_two(5);
    let b = damage_header_and_first_record(&fs, &seg);
    let db = open(&fs, false).unwrap_or_else(|e| panic!("non-paranoid open: {e}"));
    assert_eq!(db.get(b"k0").unwrap().as_deref(), Some(&b"v0"[..]));
    let kept: Vec<String> = tree(&fs, &Path::new(DIR).join("lost"))
        .into_iter()
        .filter(|(_, bytes)| *bytes == b)
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(kept.len(), 1, "the damaged segment is in lost/");
    assert_eq!(db.recovery_report().damaged_wal, kept);
}

/// Review finding 3 (accepted limit): a damaged record whose own value
/// holds a 512-byte aligned run of zeros reads as torn, so open recovers
/// the prefix instead of refusing. Nothing in WAL v1's framing tells this
/// from a crash that dropped that sector of an unsynced write; WAL v2's
/// synced-length watermark will.
#[test]
#[ignore = "known limit until WAL v2: a zero run inside a damaged record reads as a tear"]
fn review3_damage_in_a_record_with_a_zero_run_is_corruption() {
    let (fs, seg) = acked_tail_with(4, 7, |_| vec![0u8; 1100]);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    b[recs[1].0 + 20] ^= 1;
    rewrite(&fs, &seg, &b);
    let r = paranoid_open(&fs, 4);
    assert!(matches!(r, Err(Error::Corruption(_))), "{r:?}");
}

/// Review finding 4 (SimFs): an `InvalidInput` (EINVAL) from syncing an
/// ancestor above the store directory is ignored, as PostgreSQL's
/// `fsync_fname_ext` does; any other error there fails open, and the store
/// directory's own sync fails open on every error.
#[test]
fn review4_ancestor_sync_einval_is_ignored_and_eio_fails() {
    let nested = Path::new("/a/b/db");
    let setup = || {
        let fs = SimFs::new();
        let db = Db::open(Arc::new(fs.clone()), nested, opts(true)).unwrap();
        sync_put(&db, "k", "v");
        db.close().unwrap();
        fs
    };
    let fs = setup();
    fs.fail_next(
        SimOp::SyncDir,
        |p| p == Path::new("/a"),
        io::ErrorKind::InvalidInput,
        1,
    );
    let db = Db::open(Arc::new(fs.clone()), nested, opts(true))
        .unwrap_or_else(|e| panic!("EINVAL on an ancestor: {e}"));
    assert_eq!(fs.faults_fired(), 1, "fixture: the fault fired");
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
    drop(db);

    let fs = setup();
    fs.fail_next(
        SimOp::SyncDir,
        |p| p == Path::new("/a"),
        io::ErrorKind::Other,
        1,
    );
    assert!(
        Db::open(Arc::new(fs.clone()), nested, opts(true)).is_err(),
        "EIO on an ancestor must fail open"
    );
    for kind in [io::ErrorKind::InvalidInput, io::ErrorKind::PermissionDenied] {
        let fs = setup();
        fs.fail_next(SimOp::SyncDir, move |p| p == Path::new("/a/b/db"), kind, 1);
        assert!(
            Db::open(Arc::new(fs.clone()), nested, opts(true)).is_err(),
            "{kind:?} on the store directory must fail open"
        );
    }
}

/// Review finding 4 (StdFs): a store under an ancestor the process may
/// write and search but not read (mode 0300) reopens.
#[cfg(unix)]
#[test]
fn review4_store_under_an_unreadable_ancestor_reopens() {
    use std::os::unix::fs::PermissionsExt;
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-durability_audit_rulings-review4-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let a = base.join("a");
    let store = a.join("b").join("db");
    let fs: Arc<dyn Fs> = Arc::new(gluon_storage::fs::StdFs);
    let db = Db::open(Arc::clone(&fs), &store, opts(true)).unwrap();
    sync_put(&db, "k", "v");
    db.close().unwrap();
    std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o300)).unwrap();
    let r = Db::open(Arc::clone(&fs), &store, opts(true));
    let got = r.map(|db| db.get(b"k").unwrap());
    std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_dir_all(&base);
    match got {
        Ok(v) => assert_eq!(v.as_deref(), Some(&b"v"[..])),
        Err(e) => panic!("reopen under a mode-0300 ancestor: {e}"),
    }
}

/// A store with one flushed table and one stray table (a flush whose
/// manifest append failed), after a process crash, as in
/// `durability_audit_f8.rs`.
fn store_with_a_stray() -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    db.put(b"a", b"1").unwrap();
    db.flush().unwrap();
    db.put(b"b", b"2").unwrap();
    let before = names(&fs, Path::new(DIR));
    let manifest = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST-"))
    };
    fs.fail_next(SimOp::Append, manifest, io::ErrorKind::Other, 1);
    assert!(db.flush().is_err(), "fixture: the flush fails at its edit");
    drop(db);
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(1));
    let stray: Vec<String> = names(&img, Path::new(DIR))
        .into_iter()
        .filter(|n| is_table(Path::new(n)) && !before.contains(n))
        .collect();
    assert_eq!(stray.len(), 1, "fixture: one stray, {stray:?}");
    (img, Path::new(DIR).join(&stray[0]))
}

/// Review finding 5 (mutation M14): the stat of a stray is its own read.
/// With `lost/` empty, F6 reads nothing of the stray, so a failed read
/// can only be the stat's: open fails and moves nothing.
#[test]
fn review5_a_failed_stat_read_alone_fails_open_and_moves_nothing() {
    let (fs, stray) = store_with_a_stray();
    let s = stray.clone();
    fs.fail_next(SimOp::Read, move |p| p == s, io::ErrorKind::Other, u64::MAX);
    let r = open(&fs, true);
    let fired = fs.faults_fired();
    let failed = r.is_err();
    drop(r);
    fs.clear_faults();
    assert!(
        fired > 0 && failed,
        "open failed {failed}, faults fired {fired}"
    );
    assert!(fs.exists(&stray), "the stray stays in place");
    assert!(names(&fs, &Path::new(DIR).join("lost")).is_empty());
}

type OpLog = Vec<(&'static str, PathBuf)>;

/// An `Fs` over a `SimFs` that records each mutating call and its path.
#[derive(Debug)]
struct OpRec {
    inner: SimFs,
    log: std::sync::Mutex<OpLog>,
}

impl OpRec {
    fn push(&self, op: &'static str, p: &Path) {
        self.log.lock().unwrap().push((op, p.to_path_buf()));
    }
}

impl Fs for OpRec {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.push("create_dir_all", path);
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::WritableFile>> {
        self.push("create", path);
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn gluon_storage::fs::ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.push("rename", from);
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.push("remove", path);
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.push("sync_dir", dir);
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.push("sync_file", path);
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// Review finding 6 (mutation M13): a stray that `lost/` already holds is
/// deleted only after `lost/` is synced (this open's moves made durable),
/// and the store directory is synced after that delete, never between the
/// moves and `lost/`'s sync.
#[test]
fn review6_duplicates_go_after_lost_is_synced_and_before_the_source_sync() {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    sync_put(&db, "a", "1");
    db.close().unwrap();
    let d = Path::new(DIR);
    let lost = d.join("lost");
    let plant = |p: &Path, bytes: &[u8]| {
        fs.create_dir_all(p.parent().unwrap()).unwrap();
        let mut f = fs.create(p).unwrap();
        f.append(bytes).unwrap();
        f.sync().unwrap();
        fs.sync_dir(p.parent().unwrap()).unwrap();
    };
    let dup_bytes = vec![0x5au8; 300];
    plant(&lost.join("00000000000000e0.gtb"), &dup_bytes);
    fs.sync_dir(d).unwrap();
    let moved = d.join("00000000000000f0.gtb");
    let dup = d.join("00000000000000f1.gtb");
    plant(&moved, &[0x33u8; 200]);
    plant(&dup, &dup_bytes);

    let rec = Arc::new(OpRec {
        inner: fs.clone(),
        log: std::sync::Mutex::new(Vec::new()),
    });
    let db = Db::open(rec.clone(), d, opts(true)).unwrap();
    let log = rec.log.lock().unwrap().clone();
    drop(db);
    assert!(
        !fs.exists(&dup) && !fs.exists(&moved),
        "fixture: both handled"
    );
    let at = |op: &str, p: &Path| log.iter().position(|(o, q)| *o == op && q == p);
    let rename = at("rename", &moved).expect("the stray is renamed into lost/");
    let remove = at("remove", &dup).expect("the duplicate is removed");
    let sync_lost = log
        .iter()
        .rposition(|(o, q)| *o == "sync_dir" && *q == lost)
        .expect("lost/ is synced");
    assert!(
        rename < sync_lost && sync_lost < remove,
        "the duplicate is removed before lost/ is synced: {log:?}"
    );
    assert!(
        !log[rename..sync_lost]
            .iter()
            .any(|(o, q)| *o == "sync_dir" && q == d),
        "the store directory is synced before lost/: {log:?}"
    );
    assert!(
        log[remove..]
            .iter()
            .any(|(o, q)| *o == "sync_dir" && q == d),
        "no sync of the store directory after the duplicate's removal: {log:?}"
    );
}
