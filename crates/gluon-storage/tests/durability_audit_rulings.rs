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
    let mut o = Options::legacy_runs();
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
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 64 << 10;
    o.max_imms = 1;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 4096;
    o.table_bytes = 4 << 20;
    o.background = Background::Manual;
    o.memory_budget = MIN_MEMORY_BUDGET;
    o.block_cache_bytes = MIN_MEMORY_BUDGET
        - (128 << 10)
        - background_reserve(&o)
        - gluon_storage::budget::decoder_pool_bytes(&o)
        - MIN_METADATA_BYTES;
    o.paranoid_checks = paranoid;
    o
}

/// About 20 MiB of writes in 1 MiB segments, nothing flushed, then a
/// clean close. Slice 033 (WAL v2): the bulk is written unsynced, so the
/// load ends with three synced writes: the last one's `synced_end` covers
/// every record of the tail before the second-to-last, so damage to them
/// is provable.
fn big_log() -> SimFs {
    let fs = SimFs::new();
    let mut o = Options::legacy_runs();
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
    for j in 0..3 {
        let mut b = WriteBatch::new();
        b.put(format!("synced{j}").as_bytes(), b"v");
        db.write(&b, true).unwrap();
    }
    db.close().unwrap();
    fs
}

/// F3: the tail of a long chain, damaged before its last record, is
/// refused before the replay of the segments below it flushes any table
/// (the replay does flush without the damage), and no file changes.
/// Slice 033: the damaged record lies before the last proven sync (the
/// fixture checks that the last record's `synced_end` covers it).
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
    let last = recs.last().unwrap().0;
    assert!(
        audit_util::wal_synced_end(&b, last) > lo as u64,
        "fixture: the last record's synced_end covers the damaged record"
    );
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

/// F3: a damaged record whose successor reads as zeros while a later record
/// survived is still damage. Slice 033 (WAL v2): every record here was
/// sync-acked, so the later record's `synced_end` lies past the damaged
/// record, which proves it had been synced (v1 relied on its intact
/// framing instead).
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
///
/// Slice 033 (rewritten; v1 relied on the zero-piece rule): the scenario
/// needs records 2 to 4 unsynced, as a crash can only drop unsynced bytes.
/// `k0` and `k1` are sync-acked, `k2` to `k4` are handed to the OS only;
/// record 2 then reads as zeros while records 3 and 4 survived. Their
/// `synced_end` is record 2's offset, so nothing proves record 2 had been
/// synced. (Under v2, the same zeros in a sync-acked tail are damage: see
/// `f3_zeros_in_a_covered_record_are_corruption`.)
#[test]
fn f3_a_torn_record_before_a_surviving_one_is_a_torn_tail() {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for i in 0..5 {
        let mut b = WriteBatch::new();
        b.put(
            format!("k{i}").as_bytes(),
            format!("v{i}-").repeat(4).as_bytes(),
        );
        db.write(&b, i < 2).unwrap();
    }
    // A process crash keeps every byte handed to the OS.
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(11));
    drop(db);
    let logs: Vec<String> = names(&img, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    let seg = wal_dir().join(&logs[0]);
    let mut b = img.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 5, "fixture: five records");
    let (lo, hi) = recs[2];
    for &(at, _) in &recs[3..] {
        assert_eq!(
            audit_util::wal_synced_end(&b, at),
            lo as u64,
            "fixture: the unsynced records' synced_end is record 2's offset"
        );
    }
    b[lo..hi].fill(0);
    rewrite(&img, &seg, &b);
    let db = open(&img, true).unwrap_or_else(|e| panic!("a torn record: {e}"));
    assert!(db.get(b"k1").unwrap().is_some());
    assert_eq!(db.get(b"k2").unwrap(), None);
    assert_eq!(db.get(b"k3").unwrap(), None, "nothing past the tear");
    assert!(db.recovery_report().damaged_wal.is_empty());
}

/// Slice 033: the same zeros in a sync-acked tail are damage, not a tear.
/// Record 2 of five sync-acked records reads as zeros; record 3's
/// `synced_end` lies past record 2's offset, so record 2 had been synced
/// (v1's zero-piece rule called this a tear).
#[test]
fn f3_zeros_in_a_covered_record_are_corruption() {
    let (fs, seg) = acked_tail(5);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    let (lo, hi) = recs[2];
    assert!(
        audit_util::wal_synced_end(&b, recs[3].0) > lo as u64,
        "fixture: record 3 covers record 2"
    );
    b[lo..hi].fill(0);
    rewrite(&fs, &seg, &b);
    let before = tree(&fs, Path::new(DIR));
    let r = open(&fs, true);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "zeros over a covered record: {:?}",
        r.as_ref().map(|db| db.get(b"k1").ok().flatten().is_some())
    );
    drop(r);
    if let Some(d) = tree_diff(&before, &tree(&fs, Path::new(DIR))) {
        panic!("a refused open changed files: {d}");
    }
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
/// to record 2, but records 4 onwards are valid: proof of damage. Slice
/// 033: kept as is; under v2 the proof is record 4's `synced_end`, past
/// record 2's offset, not a chain (v1's chain-to-D rule is gone).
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

/// Review finding 3 (an accepted v1 limit, closed by slice 033): a
/// damaged record whose own value holds a 512-byte aligned run of zeros
/// read as torn under v1's zero-piece rule. Under v2, record 2's
/// `synced_end` proves record 1 had been synced: `Corruption`, whether
/// the flip is in record 1's header (byte 0x12, its `synced_end` field) or
/// in its zero run.
#[test]
fn review3_damage_in_a_record_with_a_zero_run_is_corruption() {
    let (base, seg) = acked_tail_with(4, 7, |_| vec![0u8; 1100]);
    let recs = wal_records(&base.read_all(&seg).unwrap());
    assert_eq!(recs.len(), 4, "fixture: four records");
    for at in [
        recs[1].0 + audit_util::WAL_SYNCED_END_AT + 2,
        recs[1].0 + audit_util::WAL_RECORD_HEADER_LEN + 600,
    ] {
        let fs = base.fork();
        let mut b = fs.read_all(&seg).unwrap();
        b[at] ^= 1;
        rewrite(&fs, &seg, &b);
        let r = paranoid_open(&fs, 4);
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "flip at {at}: {r:?}"
        );
    }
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

// ---------------------------------------------------------------------------
// Slice 030 review, round 2: regression tests for the accepted findings
// (the reviewer's scratch tests, ported).
// ---------------------------------------------------------------------------

fn rr_put(db: &Db, k: &str, v: &[u8], sync: bool) {
    let mut b = WriteBatch::new();
    b.put(k.as_bytes(), v);
    db.write(&b, sync).unwrap();
}

/// The WAL segments of `fs`, oldest first.
fn rr_logs(fs: &SimFs) -> Vec<PathBuf> {
    let mut l: Vec<String> = names(fs, &wal_dir())
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    l.sort();
    l.into_iter().map(|n| wal_dir().join(n)).collect()
}

/// The bytes of a valid WAL record with seq 2, from another store.
fn record_image_seq2() -> Vec<u8> {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    rr_put(&db, "other1", b"x", true);
    rr_put(&db, "other2", b"y", true);
    db.close().unwrap();
    let seg = rr_logs(&fs).pop().unwrap();
    let b = fs.read_all(&seg).unwrap();
    let r = wal_records(&b);
    b[r[1].0..r[1].1].to_vec()
}

/// A value that embeds the image of a WAL record with seq 2.
fn value_embedding_a_record() -> Vec<u8> {
    let mut v = vec![b'a'; 100];
    v.extend_from_slice(&record_image_seq2());
    v.extend_from_slice(&[b'b'; 1500]);
    v
}

/// A store with `k0` acked (seq 1), then D (seq 2), whose value embeds a
/// WAL record image, written and acked too. Returns the file system, the
/// segment, D's range and the offset of the image in the segment.
fn store_with_embedded() -> (SimFs, PathBuf, (usize, usize), usize) {
    let img = record_image_seq2();
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    rr_put(&db, "k0", b"v0", true);
    rr_put(&db, "big", &value_embedding_a_record(), true);
    db.close().unwrap();
    let seg = rr_logs(&fs).pop().unwrap();
    let b = fs.read_all(&seg).unwrap();
    let r = wal_records(&b);
    let d = r[1];
    let at = b
        .windows(img.len())
        .position(|w| w == &img[..])
        .expect("fixture: the image is in the segment");
    assert!(
        at > d.0 && at + img.len() < d.1,
        "fixture: the image is inside D"
    );
    (fs, seg, d, at)
}

/// Review round 2, finding 1: a dropped sector inside D after the record
/// image its value embeds is a crash during D's write, not damage: open
/// recovers `k0`.
#[test]
fn round2_tear_after_an_embedded_record_is_not_corruption() {
    let (fs, seg, d, at) = store_with_embedded();
    let mut b = fs.read_all(&seg).unwrap();
    let s = (at + 200).div_ceil(512) * 512;
    assert!(
        s + 512 <= d.1,
        "fixture: a whole sector of D after the image"
    );
    b[s..s + 512].fill(0);
    rewrite(&fs, &seg, &b);
    let r = open(&fs, true).map(|db| db.get(b"k0").unwrap());
    assert!(
        matches!(r, Ok(Some(_))),
        "a torn record D refused or lost k0: {r:?}"
    );
}

/// Review round 2, finding 1: a process crash that keeps a prefix of D's
/// write (G6), ending inside D after the embedded image, is a torn tail.
#[test]
fn round2_partial_write_after_an_embedded_record_is_not_corruption() {
    let (fs, seg, d, at) = store_with_embedded();
    let b = fs.read_all(&seg).unwrap();
    let cut = at + 200;
    assert!(cut < d.1, "fixture: the cut is inside D");
    rewrite(&fs, &seg, &b[..cut]);
    let r = open(&fs, true).map(|db| db.get(b"k0").unwrap());
    assert!(
        matches!(r, Ok(Some(_))),
        "a short write of D refused or lost k0: {r:?}"
    );
}

/// Review round 2, finding 1: D written unsynced, then a power loss with
/// each of 300 seeds; no paranoid open refuses, and `k0` is kept.
#[test]
fn round2_power_loss_during_a_record_embedding_a_record_is_not_corruption() {
    let v = value_embedding_a_record();
    let mut refused = Vec::new();
    for seed in 0..300u64 {
        let fs = SimFs::new();
        fs.set_zero_extend(true);
        let db = open(&fs, true).unwrap();
        rr_put(&db, "k0", b"v0", true);
        rr_put(&db, "big", &v, false);
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
        drop(db);
        match open(&img, true) {
            Ok(db) => assert!(db.get(b"k0").unwrap().is_some(), "seed {seed}: k0 lost"),
            Err(Error::Corruption(m)) => refused.push((seed, m)),
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    assert!(
        refused.is_empty(),
        "{} of 300 refused, first: {:?}",
        refused.len(),
        &refused[..refused.len().min(3)]
    );
}

/// `n` sync-acked records, `k{i}` = `val(i)`, after a power loss (seed 3).
fn rr_acked(n: usize, val: impl Fn(usize) -> Vec<u8>) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for i in 0..n {
        rr_put(&db, &format!("k{i}"), &val(i), true);
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(3));
    let seg = rr_logs(&img).pop().unwrap();
    (img, seg)
}

/// XORs `x` over `range` of `seg` and asserts a paranoid open refuses it.
fn rr_damage_is_corruption(fs: &SimFs, seg: &Path, range: std::ops::Range<usize>, x: u8) {
    let mut b = fs.read_all(seg).unwrap();
    for byte in &mut b[range.clone()] {
        *byte ^= x;
    }
    rewrite(fs, seg, &b);
    let r = open(fs, true).map(|_| ());
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "damage over {range:?}: {r:?}"
    );
}

/// Review round 2 guard: damage across records 2 to 5 is still caught.
#[test]
fn round2_damage_across_records_2_to_5_is_corruption() {
    let (fs, seg) = rr_acked(10, |i| format!("val{i}").repeat(5).into_bytes());
    let r = wal_records(&fs.read_all(&seg).unwrap());
    rr_damage_is_corruption(&fs, &seg, r[2].0 + 30..r[5].0 + 10, 0x5a);
}

/// Review round 2 guard: damage over a whole record but its length, ending
/// exactly at the next record, is still caught.
#[test]
fn round2_damage_ending_at_a_record_boundary_is_corruption() {
    let (fs, seg) = rr_acked(10, |i| format!("val{i}").repeat(5).into_bytes());
    let r = wal_records(&fs.read_all(&seg).unwrap());
    rr_damage_is_corruption(&fs, &seg, r[3].0 + 8..r[3].1, 0x11);
}

/// Review round 2 guard: damage to a record's link alone is still caught.
#[test]
fn round2_damage_to_a_link_alone_is_corruption() {
    let (fs, seg) = rr_acked(10, |i| format!("val{i}").repeat(5).into_bytes());
    let r = wal_records(&fs.read_all(&seg).unwrap());
    rr_damage_is_corruption(&fs, &seg, r[3].1 - 8..r[3].1, 0x11);
}

/// Review round 2 guard: a bad header with the first 55 of 60 records
/// damaged too is still caught by the records after them.
#[test]
fn round2_bad_header_and_55_of_60_records_damaged_is_corruption() {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    rr_put(&db, "k0", b"v0", true);
    db.close().unwrap();
    let db = open(&fs, true).unwrap();
    for i in 1..=60 {
        rr_put(
            &db,
            &format!("k{i}"),
            format!("v{i}").repeat(10).as_bytes(),
            true,
        );
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(5));
    let seg = rr_logs(&img).pop().unwrap();
    let r = wal_records(&img.read_all(&seg).unwrap());
    rr_damage_is_corruption(&img, &seg, 0x10..r[55].1 - 3, 0xa5);
}

/// Opens a new store at `/a/b/db` with an `kind` error on the sync of
/// `ancestor`: the open must fail. After a power loss, an open with no
/// fault creates the store, and a synced put survives the next power loss.
fn new_store_with_an_unsyncable_ancestor_fails_open(ancestor: &'static str, kind: io::ErrorKind) {
    let store = Path::new("/a/b/db");
    for seed in 0..50u64 {
        let fs = SimFs::new();
        fs.fail_next(SimOp::SyncDir, move |p| p == Path::new(ancestor), kind, 1);
        let r = Db::open(Arc::new(fs.clone()), store, opts(true));
        assert_eq!(fs.faults_fired(), 1, "fixture: the fault fired");
        match r {
            Err(Error::Io(e)) => assert_eq!(e.kind(), kind, "{ancestor} {kind:?}: {e}"),
            Err(e) => panic!("{ancestor} {kind:?}: not the sync's error: {e}"),
            Ok(db) => {
                rr_put(&db, "k", b"v", true);
                let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
                drop(db);
                let db = Db::open(Arc::new(img), store, opts(true)).unwrap();
                panic!(
                    "{ancestor} {kind:?}: a new store opened over an unsynced entry; its \
                     acked put {} the power loss (seed {seed})",
                    if db.get(b"k").unwrap().is_some() {
                        "survived"
                    } else {
                        "was lost in"
                    }
                );
            }
        }
        fs.clear_faults();
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
        let db = Db::open(Arc::new(img.clone()), store, opts(true)).unwrap();
        rr_put(&db, "k", b"v", true);
        let img2 = img.crash(CrashKind::PowerLoss, &mut SimRng::new(seed + 1000));
        drop(db);
        let db = Db::open(Arc::new(img2), store, opts(true)).unwrap();
        assert_eq!(
            db.get(b"k").unwrap().as_deref(),
            Some(&b"v"[..]),
            "{ancestor} {kind:?}, seed {seed}: the put after a clean open"
        );
    }
}

/// Review round 2, finding 2: a new store whose directory's own parent
/// cannot be synced (EACCES or EINVAL) fails open, so it never acks a
/// synced put that a power loss would lose.
#[test]
fn round2_new_store_under_an_unsyncable_parent_fails_open() {
    new_store_with_an_unsyncable_ancestor_fails_open("/a/b", io::ErrorKind::PermissionDenied);
    new_store_with_an_unsyncable_ancestor_fails_open("/a/b", io::ErrorKind::InvalidInput);
}

/// Review round 2, finding 2, the F7 scenario: a new nested store whose
/// ancestor `/a` cannot be synced fails open.
#[test]
fn round2_new_nested_store_under_an_unsyncable_ancestor_fails_open() {
    new_store_with_an_unsyncable_ancestor_fails_open("/a", io::ErrorKind::PermissionDenied);
    new_store_with_an_unsyncable_ancestor_fails_open("/a", io::ErrorKind::InvalidInput);
}

/// Review round 2, finding 3 (kills the removal of `held(len)` in
/// `wal::holds_record`): the whole read of a bad-header segment is charged
/// to the memtables share while open holds it, so the open's peak charge
/// is at least that segment's length, though everything it replays is far
/// smaller.
#[test]
fn round2_the_read_of_a_bad_header_segment_is_charged() {
    let fs = SimFs::new();
    let db = open(&fs, false).unwrap();
    sync_put(&db, "k0", "v0");
    db.close().unwrap();
    let db = open(&fs, false).unwrap();
    for i in 0..500 {
        rr_put(&db, &format!("big{i}"), &[b'x'; 1024], false);
    }
    db.close().unwrap();
    let segs = rr_logs(&fs);
    assert_eq!(segs.len(), 2, "fixture: two segments, {segs:?}");
    let newest = &segs[1];
    let len = damage_header_and_first_record(&fs, newest).len() as u64;
    assert!(
        len > 400 << 10,
        "fixture: a large damaged segment, {len} bytes"
    );
    let db = open(&fs, false).unwrap_or_else(|e| panic!("non-paranoid open: {e}"));
    let report = db.recovery_report();
    assert_eq!(report.damaged_wal.len(), 1, "fixture: {report:?}");
    assert!(
        report.memtables_peak >= len,
        "the open's peak memtables charge {} is below the {len} bytes it read whole",
        report.memtables_peak
    );
}

// ---------------------------------------------------------------------------
// Slice 030 review, round 3: regression tests for the accepted findings.
// ---------------------------------------------------------------------------

/// Round 3, M1 (SimFs): a new store under an ancestor that exists, durably,
/// but cannot be synced (EACCES on `/a`, every time) opens: no entry this
/// open made lives in `/a`. Its synced puts survive a power loss.
#[test]
fn round3_new_store_under_an_existing_unsyncable_ancestor_opens() {
    let store = Path::new("/a/b/db");
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/a/b")).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs.sync_dir(Path::new("/a")).unwrap();
    let fs = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(1));
    assert!(fs.exists(Path::new("/a/b")), "fixture: /a/b is durable");
    fs.fail_next(
        SimOp::SyncDir,
        |p| p == Path::new("/a"),
        io::ErrorKind::PermissionDenied,
        u64::MAX,
    );
    let db = Db::open(Arc::new(fs.clone()), store, opts(true))
        .unwrap_or_else(|e| panic!("a new store under an existing /a/b: {e}"));
    assert!(fs.faults_fired() > 0, "fixture: the sync of /a failed");
    sync_put(&db, "k", "v");
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(2));
    drop(db);
    let db = Db::open(Arc::new(img), store, opts(true)).unwrap();
    assert_eq!(db.get(b"k").unwrap().as_deref(), Some(&b"v"[..]));
}

/// Round 3, M1 (StdFs): a new store under `x/y`, where `x` exists with
/// mode 0311 (write and search, no read), opens.
#[cfg(unix)]
#[test]
fn round3_new_store_under_an_exec_only_ancestor_opens_std() {
    use std::os::unix::fs::PermissionsExt;
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-durability_audit_rulings-round3-m1-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let x = base.join("x");
    std::fs::create_dir_all(x.join("y")).unwrap();
    std::fs::set_permissions(&x, std::fs::Permissions::from_mode(0o311)).unwrap();
    let store = x.join("y").join("db");
    let fs: Arc<dyn Fs> = Arc::new(gluon_storage::fs::StdFs);
    let r = Db::open(Arc::clone(&fs), &store, opts(true)).map(|db| {
        sync_put(&db, "k", "v");
        db.close()
    });
    std::fs::set_permissions(&x, std::fs::Permissions::from_mode(0o755)).unwrap();
    let _ = std::fs::remove_dir_all(&base);
    match r {
        Ok(closed) => closed.unwrap(),
        Err(e) => panic!("a new store under a mode-0311 ancestor: {e}"),
    }
}

/// Round 3, M1: the error of a new store whose directory entries cannot be
/// synced names the directory and what to do. Creating the directories
/// beforehand, and syncing them, helps when the failed sync is of a
/// directory above the store directory's parent (`/a`, where this open
/// created `/a/b`), not of its parent (`/a/b`), which holds the store
/// directory's entry either way. Round 4: creating the store directory
/// alone, unsynced, is never advised: a retry would see it as existing.
#[test]
fn round3_new_store_error_names_the_unsyncable_directory() {
    for (up, yourself) in [("/a/b", false), ("/a", true)] {
        let fs = SimFs::new();
        fs.fail_next(
            SimOp::SyncDir,
            move |p| p == Path::new(up),
            io::ErrorKind::PermissionDenied,
            1,
        );
        let m = match Db::open(Arc::new(fs.clone()), Path::new("/a/b/db"), opts(true)) {
            Ok(_) => panic!("{up}: a new store under an unsyncable new entry opened"),
            Err(e) => e.to_string(),
        };
        assert!(m.contains(&format!("make {up} readable")), "{m}");
        assert_eq!(
            m.contains("create and sync the directories down to /a/b yourself"),
            yourself,
            "{m}"
        );
        assert!(!m.contains("create the store directory yourself"), "{m}");
    }
}

/// Round 3, M2: `n` sync-acked records of about 50 bytes, after a power
/// loss; returns the segment and its records.
fn round3_tail() -> (SimFs, PathBuf, Vec<(usize, usize)>) {
    let (fs, seg) = rr_acked(10, |i| format!("val{i}").repeat(5).into_bytes());
    let r = wal_records(&fs.read_all(&seg).unwrap());
    assert_eq!(r.len(), 10, "fixture: 10 records");
    (fs, seg, r)
}

/// XORs each `(offset, x)` into `seg` and asserts a paranoid open refuses.
fn round3_flips_are_corruption(fs: &SimFs, seg: &Path, flips: &[(usize, u8)]) {
    let mut b = fs.read_all(seg).unwrap();
    for &(at, x) in flips {
        b[at] ^= x;
    }
    rewrite(fs, seg, &b);
    let r = open(fs, true).map(|db| {
        (0..10)
            .filter(|i| db.get(format!("k{i}").as_bytes()).unwrap().is_some())
            .collect::<Vec<_>>()
    });
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "flips {flips:?}: open kept keys {r:?}"
    );
}

/// Round 3, M2: D's length raised past the end of the file (an illegal
/// length) and its checksum flipped: the records after D prove damage.
/// Slice 033 (v1's illegal-length rule is gone): D's `head_check` fails,
/// so its extent is unknown, and record 4's `synced_end`, past D's
/// offset, proves the damage. The checksum is v2's, at 0x18.
#[test]
fn round3_length_up_past_eof_and_checksum_is_corruption() {
    let (fs, seg, r) = round3_tail();
    let d = r[3].0;
    round3_flips_are_corruption(
        &fs,
        &seg,
        &[(d + 3, 0x80), (d + audit_util::WAL_CHECKSUM_AT, 0x01)],
    );
}

/// Round 3, M2: D's whole 32-byte (v2) header XORed with 0x5a.
#[test]
fn round3_whole_header_xor_is_corruption() {
    let (fs, seg, r) = round3_tail();
    let d = r[3].0;
    let flips: Vec<(usize, u8)> = (d..d + audit_util::WAL_RECORD_HEADER_LEN)
        .map(|at| (at, 0x5a))
        .collect();
    round3_flips_are_corruption(&fs, &seg, &flips);
}

/// Round 3, M2 guard: unsynced records torn by a power loss (each of 300
/// seeds, zero-extended tails) never read as damage: a tear zeroes or cuts
/// bytes, so it never makes an illegal length.
#[test]
fn round3_power_loss_after_unsynced_records_is_not_corruption() {
    let mut refused = Vec::new();
    for seed in 0..300u64 {
        let fs = SimFs::new();
        fs.set_zero_extend(true);
        let db = open(&fs, true).unwrap();
        rr_put(&db, "k0", b"v0", true);
        for i in 1..6 {
            rr_put(&db, &format!("k{i}"), &vec![b'a' + i as u8; 300 * i], false);
        }
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
        drop(db);
        match open(&img, true) {
            Ok(db) => assert!(db.get(b"k0").unwrap().is_some(), "seed {seed}: k0 lost"),
            Err(Error::Corruption(m)) => refused.push((seed, m)),
            Err(e) => panic!("seed {seed}: {e}"),
        }
    }
    assert!(
        refused.is_empty(),
        "{} of 300 refused, first: {:?}",
        refused.len(),
        &refused[..refused.len().min(3)]
    );
}

/// Round 3, L1: with no `CURRENT` but WAL records, open refuses with
/// `Corruption` (F2) even when an ancestor's sync fails, on `/a` or on the
/// store directory's own parent `/a/b`.
#[test]
fn round3_f2_missing_current_with_an_ancestor_error_is_corruption() {
    let store = Path::new("/a/b/db");
    for ancestor in ["/a", "/a/b"] {
        let fs = SimFs::new();
        let db = Db::open(Arc::new(fs.clone()), store, opts(true)).unwrap();
        sync_put(&db, "k", "v");
        db.close().unwrap();
        let current = store.join("CURRENT");
        fs.remove(&current).unwrap();
        fs.sync_dir(store).unwrap();
        fs.fail_next(
            SimOp::SyncDir,
            move |p| p == Path::new(ancestor),
            io::ErrorKind::PermissionDenied,
            1,
        );
        let r = Db::open(Arc::new(fs.clone()), store, opts(true));
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{ancestor}: {:?}",
            r.err()
        );
    }
}

/// Round 3, L2 (pinned `p >= e`, not `p > e`): D = record 8 damaged;
/// record 9, the last, starts exactly where D's length ends it and does not
/// chain to it: proof of damage.
///
/// Slice 033 (rewritten; v1's `p >= e` rule is gone): v2's rule 3 says a V
/// "at or past D's end" counts when D's own header verifies. So D's header
/// is left intact here and D is damaged from its body on, through its
/// link; record 9, exactly at D's end, with a `synced_end` past D's
/// offset, proves the damage. A second case damages D from its seq on (its
/// `head_check` fails, its extent is unknown), as v1's test did.
#[test]
fn round3_unchained_record_exactly_at_the_damaged_records_end_is_corruption() {
    for from in [audit_util::WAL_RECORD_HEADER_LEN, audit_util::WAL_SEQ_AT] {
        let (fs, seg, r) = round3_tail();
        let flips: Vec<(usize, u8)> = (r[8].0 + from..r[8].1).map(|at| (at, 0x11)).collect();
        round3_flips_are_corruption(&fs, &seg, &flips);
    }
}

// ---------------------------------------------------------------------------
// Slice 030 review, round 4: regression tests for the accepted findings.
// ---------------------------------------------------------------------------

/// Whether every one of 20 power losses of `fs` keeps `k`, opening each
/// image.
fn round4_k_survives_power_losses(fs: &SimFs, store: &Path) -> Vec<u64> {
    let mut lost = Vec::new();
    let mut rng = SimRng::new(4);
    for seed in 0..20u64 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let kept = Db::open(Arc::new(img), store, opts(true))
            .ok()
            .and_then(|db| db.get(b"k").unwrap());
        if kept.as_deref() != Some(&b"v"[..]) {
            lost.push(seed);
        }
    }
    lost
}

/// `/a` durable, every sync of `/a` failing with `kind`, `count` times.
fn round4_fs(kind: io::ErrorKind, count: u64) -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/a")).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs.fail_next(SimOp::SyncDir, |p| p == Path::new("/a"), kind, count);
    fs
}

/// Round 4, 1 (high), the reviewer's repro: the first open of a new store
/// under `/a`, whose syncs fail, fails; so must a retry, which must not
/// take the directories the failed open created for old ones. Once `/a`
/// syncs, an open and a synced put survive every power loss.
#[test]
fn round4_retry_after_a_failed_new_store_open_still_fails() {
    let store = Path::new("/a/b/db");
    let fs = round4_fs(io::ErrorKind::PermissionDenied, u64::MAX);
    for attempt in ["first open", "retry"] {
        match Db::open(Arc::new(fs.clone()), store, opts(true)) {
            Ok(_) => panic!("{attempt}: a store whose entry in /a was never synced opened"),
            Err(Error::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}"),
            Err(e) => panic!("{attempt}: {e}"),
        }
    }
    fs.clear_faults();
    let db = Db::open(Arc::new(fs.clone()), store, opts(true)).unwrap();
    sync_put(&db, "k", "v");
    let lost = round4_k_survives_power_losses(&fs, store);
    drop(db);
    assert!(lost.is_empty(), "k lost after power losses {lost:?}");
}

/// Round 4, 1: a new store's open that fails on a sync of `/a` with an
/// error that is never ignored (once) is retried; the retry opens, and must
/// make the entry of `/a/b` durable, not take it for an old one: a failed
/// sync drops the directory's pending entries (as `SimFs` models it).
#[test]
fn round4_retry_after_an_ancestor_sync_io_error_is_durable() {
    let store = Path::new("/a/b/db");
    let fs = round4_fs(io::ErrorKind::Other, 1);
    assert!(
        Db::open(Arc::new(fs.clone()), store, opts(true)).is_err(),
        "fixture: the first open fails"
    );
    let db = Db::open(Arc::new(fs.clone()), store, opts(true)).unwrap();
    sync_put(&db, "k", "v");
    let lost = round4_k_survives_power_losses(&fs, store);
    drop(db);
    assert!(lost.is_empty(), "k lost after power losses {lost:?}");
}

/// Round 4, 1: a failed open of a new store leaves none of the directories
/// it created, and every directory it found.
#[test]
fn round4_a_failed_new_store_open_leaves_no_directory_it_created() {
    // `/a` fails: `/a/b`, the store and `wal/` were created by the open.
    let fs = round4_fs(io::ErrorKind::PermissionDenied, u64::MAX);
    assert!(Db::open(Arc::new(fs.clone()), Path::new("/a/b/db"), opts(true)).is_err());
    assert!(fs.exists(Path::new("/a")));
    for gone in ["/a/b", "/a/b/db", "/a/b/db/wal"] {
        assert!(!fs.exists(Path::new(gone)), "{gone} left behind");
    }
    // The same with an error that is never ignored.
    let fs = round4_fs(io::ErrorKind::Other, 1);
    assert!(Db::open(Arc::new(fs.clone()), Path::new("/a/b/db"), opts(true)).is_err());
    for gone in ["/a/b", "/a/b/db", "/a/b/db/wal"] {
        assert!(
            !fs.exists(Path::new(gone)),
            "{gone} left behind (I/O error)"
        );
    }
    // `/a/b` exists and fails: only the store and `wal/` were created.
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/a/b")).unwrap();
    fs.fail_next(
        SimOp::SyncDir,
        |p| p == Path::new("/a/b"),
        io::ErrorKind::PermissionDenied,
        u64::MAX,
    );
    assert!(Db::open(Arc::new(fs.clone()), Path::new("/a/b/db"), opts(true)).is_err());
    assert!(
        fs.exists(Path::new("/a/b")),
        "/a/b was there before the open"
    );
    assert!(!fs.exists(Path::new("/a/b/db")), "/a/b/db left behind");
}

/// Round 4, 1 (StdFs): a new store under `a`, mode 0311 (write and search,
/// no read): the open fails, leaves neither `a/b` nor anything in it, and
/// so does its retry. Once `a` is readable, the store opens. Skipped where
/// the mode does not stop reads (root).
#[cfg(unix)]
#[test]
fn round4_retry_under_an_exec_only_ancestor_still_fails_std() {
    use std::os::unix::fs::PermissionsExt;
    let base = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!(
        "gluon-durability_audit_rulings-round4-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&base);
    let a = base.join("a");
    std::fs::create_dir_all(&a).unwrap();
    std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o311)).unwrap();
    if std::fs::read_dir(&a).is_ok() {
        eprintln!("skipped: mode 0311 does not stop reads here");
        std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o755)).unwrap();
        let _ = std::fs::remove_dir_all(&base);
        return;
    }
    let store = a.join("b").join("db");
    let fs: Arc<dyn Fs> = Arc::new(gluon_storage::fs::StdFs);
    let attempts: Vec<_> = (0..2)
        .map(|_| {
            let r = Db::open(Arc::clone(&fs), &store, opts(true)).map(|_| ());
            (r, a.join("b").exists())
        })
        .collect();
    std::fs::set_permissions(&a, std::fs::Permissions::from_mode(0o755)).unwrap();
    let reopened = Db::open(Arc::clone(&fs), &store, opts(true)).map(|db| {
        sync_put(&db, "k", "v");
        db.close()
    });
    let _ = std::fs::remove_dir_all(&base);
    for (i, (r, left)) in attempts.into_iter().enumerate() {
        match r {
            Ok(()) => panic!("attempt {i}: a store whose entry in a was never synced opened"),
            Err(Error::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}"),
            Err(e) => panic!("attempt {i}: {e}"),
        }
        assert!(!left, "attempt {i}: a/b left behind");
    }
    reopened.unwrap().unwrap();
}

/// Round 4, 2: the store directory exists (made by the caller, unsynced),
/// so the open creates only `wal/`; the sync of its parent `/a/b`, which
/// holds the store directory's entry, still must succeed for a new store.
#[test]
fn round4_the_store_directorys_parent_is_strict_when_the_directory_exists() {
    let fs = SimFs::new();
    fs.create_dir_all(Path::new("/a/b")).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs.sync_dir(Path::new("/a")).unwrap();
    fs.create_dir_all(Path::new("/a/b/db")).unwrap();
    fs.fail_next(
        SimOp::SyncDir,
        |p| p == Path::new("/a/b"),
        io::ErrorKind::PermissionDenied,
        u64::MAX,
    );
    match Db::open(Arc::new(fs.clone()), Path::new("/a/b/db"), opts(true)) {
        Ok(_) => panic!("a new store whose entry in /a/b was never synced opened"),
        Err(Error::Io(e)) => assert_eq!(e.kind(), io::ErrorKind::PermissionDenied, "{e}"),
        Err(e) => panic!("{e}"),
    }
    assert!(
        fs.exists(Path::new("/a/b/db")),
        "the caller's directory was removed"
    );
}
