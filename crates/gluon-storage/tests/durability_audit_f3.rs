//! Slice 030, F3 and G8 (`the design notes`):
//! a damaged synced record in the WAL tail must not silently drop every
//! later synced record.
//!
//! When a segment holds a damaged record followed by any valid record,
//! open must stop recovery at the damage and either
//!
//! - fail with `Corruption` (`Options::paranoid_checks`, the default), and
//!   change nothing; or
//! - with `paranoid_checks = false`, recover the prefix, move the original
//!   segment to `lost/` before writing its replacement tail, and report it
//!   in `Db::lost_files()` and `Db::recovery_report()`.
//!
//! A flip in the **last** record of the tail cannot be told from a torn
//! tail: there, open may recover the records before it.
//!
//! Slice 033 (WAL v2, red test 5): the proof is now the synced-length
//! watermark. A record D is damaged, not torn, if and only if a later
//! record's `synced_end` lies past D's offset (and that record's
//! `head_check`, checksum and seq verify). Rot in each part of a covered
//! record (its header, its body, its link, its length field) is
//! `Corruption` with `paranoid_checks` on and a copy in `lost/` with it
//! off. Rot after the last proven sync reads as a tear, as a crash could
//! only have lost those bytes anyway.
//!
//! Also (G8): a flip anywhere in a table or the manifest is detected and
//! never served: open fails with `Corruption`, or every read returns the
//! right value or an error.
//!
//! `GLUON_AUDIT_SEEDS` sets the rot draws per file (default 64 in release,
//! 16 in debug); `GLUON_AUDIT_SEED=s` runs one.

mod audit_util;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{names, seeds, tree, tree_diff, wal_records};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
type Model = BTreeMap<Vec<u8>, Vec<u8>>;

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

fn key(i: usize) -> Vec<u8> {
    format!("k{i}").into_bytes()
}

fn val(i: usize) -> Vec<u8> {
    format!("v{i}-").repeat(4).into_bytes()
}

/// A store whose tail segment holds `n` sync-acked records, one key each,
/// after a power loss (so every byte is at rest). Returns the image and
/// the tail segment's path.
fn acked_tail(n: usize) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for i in 0..n {
        let mut b = WriteBatch::new();
        b.put(&key(i), &val(i));
        db.write(&b, true).unwrap();
    }
    drop(db);
    let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(7));
    let wal = Path::new(DIR).join("wal");
    let logs: Vec<String> = names(&img, &wal)
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    (img, wal.join(&logs[0]))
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

/// Flips bit `bit` of byte `at` of `path`.
fn flip(fs: &SimFs, path: &Path, at: usize, bit: u8) -> Vec<u8> {
    let mut b = fs.read_all(path).unwrap();
    b[at] ^= 1 << bit;
    rewrite(fs, path, &b);
    b
}

fn gets(db: &Db, n: usize) -> Vec<Option<Vec<u8>>> {
    (0..n).map(|i| db.get(&key(i)).unwrap()).collect()
}

fn show(v: &[Option<Vec<u8>>]) -> String {
    let parts: Vec<String> = v
        .iter()
        .enumerate()
        .map(|(i, x)| format!("k{i}={}", if x.is_some() { "Some" } else { "None" }))
        .collect();
    parts.join(" ")
}

/// The auditor's reproduction: three sync puts, one bit flipped in the
/// middle record ("v1") of the tail segment, reopen with the default
/// options. Open must fail with `Corruption` and leave the segment as it
/// was (no seal rewrote it).
#[test]
fn f3_flip_in_a_synced_tail_record_fails_open_by_default() {
    let (fs, seg) = acked_tail(3);
    let recs = wal_records(&fs.read_all(&seg).unwrap());
    assert_eq!(recs.len(), 3, "fixture: three records");
    let (lo, hi) = recs[1];
    let damaged = flip(&fs, &seg, lo + (hi - lo) / 2, 0);
    let r = open(&fs, true);
    let what = match &r {
        Ok(db) => format!(
            "open succeeded: {}; tail {} B -> {:?} B",
            show(&gets(db, 3)),
            damaged.len(),
            fs.read_all(&seg).ok().map(|b| b.len())
        ),
        Err(e) => format!("open failed: {e}"),
    };
    let corrupt = matches!(r, Err(Error::Corruption(_)));
    drop(r);
    assert!(corrupt, "a damaged record before a valid one: {what}");
    assert_eq!(
        fs.read_all(&seg).ok().as_deref(),
        Some(&damaged[..]),
        "a refused open must keep the segment's bytes"
    );
}

/// The same with `paranoid_checks = false`: open recovers the prefix
/// before the damage, keeps the original segment byte for byte in `lost/`,
/// and reports it in `lost_files()` and the recovery report.
#[test]
fn f3_flip_in_a_synced_tail_record_keeps_the_segment_when_not_paranoid() {
    let (fs, seg) = acked_tail(3);
    let recs = wal_records(&fs.read_all(&seg).unwrap());
    let (lo, hi) = recs[1];
    let damaged = flip(&fs, &seg, lo + (hi - lo) / 2, 0);
    let db = open(&fs, false).unwrap_or_else(|e| panic!("non-paranoid open: {e}"));
    let got = gets(&db, 3);
    assert_eq!(got, vec![Some(val(0)), None, None], "{}", show(&got));
    let lost = Path::new(DIR).join("lost");
    let kept: Vec<String> = tree(&fs, &lost)
        .into_iter()
        .filter(|(_, b)| *b == damaged)
        .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
        .collect();
    assert_eq!(
        kept.len(),
        1,
        "the original segment must be in lost/ byte for byte; lost/ holds {:?}",
        names(&fs, &lost)
    );
    assert!(
        db.lost_files().contains(&kept[0]),
        "lost_files() {:?} must list {}",
        db.lost_files(),
        kept[0]
    );
    let report = db.recovery_report();
    assert_eq!(report.damaged_wal, vec![kept[0].clone()]);
    assert_eq!(report.lost_files, db.lost_files());
}

/// G8 sweep over the records: a flip in any byte of any record but the
/// last, of a tail holding six sync-acked records, fails the default open
/// with `Corruption`. A flip in the last record may instead recover the
/// five before it (a torn tail), never fewer.
#[test]
fn f3_flip_anywhere_before_the_last_record_is_corruption() {
    const N: usize = 6;
    let (base, seg) = acked_tail(N);
    let bytes = base.read_all(&seg).unwrap();
    let recs = wal_records(&bytes);
    assert_eq!(recs.len(), N);
    let mut failures = Vec::new();
    let mut rng = SimRng::new(0x0F3);
    for (r, &(lo, hi)) in recs.iter().enumerate() {
        for at in lo..hi {
            let fs = base.fork();
            let bit = rng.below(8) as u8;
            flip(&fs, &seg, at, bit);
            let res = open(&fs, true);
            let ok = match &res {
                Err(Error::Corruption(_)) => true,
                Err(_) => false,
                Ok(db) => {
                    let got = gets(db, N);
                    r == N - 1 && got[..N - 1].iter().all(Option::is_some)
                }
            };
            if !ok {
                failures.push(format!(
                    "record {r} byte {at} bit {bit}: {}",
                    match &res {
                        Ok(db) => format!("open succeeded: {}", show(&gets(db, N))),
                        Err(e) => format!("open failed: {e}"),
                    }
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} of {} flips not detected, first: {:#?}",
        failures.len(),
        recs.last().unwrap().1 - recs[0].0,
        &failures[..failures.len().min(4)]
    );
}

// ---------------------------------------------------------------------------
// Slice 033 (WAL v2), red test 5: damage is still caught, by proof.
// ---------------------------------------------------------------------------

/// Sets the `body_len` field of the record at `lo` to `v`.
fn set_len(b: &mut [u8], lo: usize, v: u32) {
    b[lo..lo + 4].copy_from_slice(&v.to_le_bytes());
}

/// The rot cases of red test 5, over record `r` (not the last) of a
/// sync-acked tail `b` with records `recs`: each a name and the bytes after
/// the rot. Header (each field, `synced_end` and `head_check` included),
/// body, link, and the length field (up and down by one, to zero, up past
/// the end of the file, to exactly the next record's end, and `u32::MAX`).
fn covered_rot_cases(b: &[u8], recs: &[(usize, usize)], r: usize) -> Vec<(String, Vec<u8>)> {
    let (lo, hi) = recs[r];
    let len = u32::from_le_bytes(b[lo..lo + 4].try_into().unwrap());
    let flip = |at: usize, x: u8| {
        let mut c = b.to_vec();
        c[at] ^= x;
        c
    };
    let with_len = |v: u32| {
        let mut c = b.to_vec();
        set_len(&mut c, lo, v);
        c
    };
    let next_len = (recs[r + 1].1 - recs[r + 1].0) as u32;
    let mut cases = vec![
        ("header: version".to_string(), flip(lo + 4, 0x01)),
        ("header: kind".to_string(), flip(lo + 5, 0x01)),
        ("header: flags".to_string(), flip(lo + 6, 0x01)),
        ("header: seq".to_string(), flip(lo + 8, 0x01)),
        (
            "header: synced_end".to_string(),
            flip(lo + audit_util::WAL_SYNCED_END_AT, 0x01),
        ),
        (
            "header: checksum".to_string(),
            flip(lo + audit_util::WAL_CHECKSUM_AT, 0x01),
        ),
        (
            "header: head_check".to_string(),
            flip(lo + audit_util::WAL_HEAD_CHECK_AT + 3, 0x80),
        ),
        (
            "body".to_string(),
            flip(lo + audit_util::WAL_RECORD_HEADER_LEN + 5, 0x04),
        ),
        ("link".to_string(), flip(hi - 4, 0x20)),
        ("length + 1".to_string(), with_len(len + 1)),
        ("length - 1".to_string(), with_len(len - 1)),
        ("length 0".to_string(), with_len(0)),
        (
            "length past the end of the file".to_string(),
            with_len(len + b.len() as u32),
        ),
        (
            "length to the next record's end".to_string(),
            with_len(len + next_len),
        ),
        ("length u32::MAX".to_string(), with_len(u32::MAX)),
    ];
    // The whole header zeroed, as a dropped sector would leave it.
    let mut z = b.to_vec();
    z[lo..lo + audit_util::WAL_RECORD_HEADER_LEN].fill(0);
    cases.push(("header zeroed".to_string(), z));
    cases
}

/// Red test 5, paranoid: rot in each part of a synced record (record 1 of
/// 3, every one sync-acked), before a later record whose `synced_end`
/// covers it, fails the open with `Corruption` and changes no file.
#[test]
fn v2_rot_in_a_covered_record_is_corruption() {
    let (base, seg) = acked_tail(3);
    let bytes = base.read_all(&seg).unwrap();
    let recs = wal_records(&bytes);
    assert_eq!(recs.len(), 3, "fixture: three records");
    assert!(
        audit_util::wal_synced_end(&bytes, recs[2].0) > recs[1].0 as u64,
        "fixture: record 2's synced_end covers record 1"
    );
    let mut failures = Vec::new();
    for (what, damaged) in covered_rot_cases(&bytes, &recs, 1) {
        let fs = base.fork();
        rewrite(&fs, &seg, &damaged);
        let before = tree(&fs, Path::new(DIR));
        let r = open(&fs, true);
        let outcome = match &r {
            Ok(db) => format!("open succeeded: {}", show(&gets(db, 3))),
            Err(e) => format!("open failed: {e}"),
        };
        let corrupt = matches!(r, Err(Error::Corruption(_)));
        drop(r);
        if !corrupt {
            failures.push(format!("{what}: {outcome}"));
        } else if let Some(d) = tree_diff(&before, &tree(&fs, Path::new(DIR))) {
            failures.push(format!("{what}: the refused open changed files: {d}"));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Red test 5, not paranoid: the same rot recovers `k0` alone, keeps the
/// segment byte for byte in `lost/`, and reports it.
#[test]
fn v2_rot_in_a_covered_record_is_kept_in_lost_when_not_paranoid() {
    let (base, seg) = acked_tail(3);
    let bytes = base.read_all(&seg).unwrap();
    let recs = wal_records(&bytes);
    assert_eq!(recs.len(), 3, "fixture: three records");
    let lost = Path::new(DIR).join("lost");
    let mut failures = Vec::new();
    for (what, damaged) in covered_rot_cases(&bytes, &recs, 1) {
        let fs = base.fork();
        rewrite(&fs, &seg, &damaged);
        let db = match open(&fs, false) {
            Ok(db) => db,
            Err(e) => {
                failures.push(format!("{what}: non-paranoid open failed: {e}"));
                continue;
            }
        };
        let got = gets(&db, 3);
        if got != vec![Some(val(0)), None, None] {
            failures.push(format!("{what}: recovered {}", show(&got)));
            continue;
        }
        let kept: Vec<String> = tree(&fs, &lost)
            .into_iter()
            .filter(|(_, b)| *b == damaged)
            .map(|(p, _)| p.file_name().unwrap().to_string_lossy().into_owned())
            .collect();
        if kept.len() != 1 || db.recovery_report().damaged_wal != kept {
            failures.push(format!(
                "{what}: lost/ copies {kept:?}, damaged_wal {:?}",
                db.recovery_report().damaged_wal
            ));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// Writes `k{i}` = `val(i)` for each `sync` flag in order, then takes a
/// process crash image (every byte handed to the OS kept). Returns the
/// image and the tail segment.
fn tail_with_syncs(syncs: &[bool]) -> (SimFs, PathBuf) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    for (i, &sync) in syncs.iter().enumerate() {
        let mut b = WriteBatch::new();
        b.put(&key(i), &val(i));
        db.write(&b, sync).unwrap();
    }
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(7));
    drop(db);
    let wal = Path::new(DIR).join("wal");
    let logs: Vec<String> = names(&img, &wal)
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .collect();
    assert_eq!(logs.len(), 1, "fixture: one segment, {logs:?}");
    (img, wal.join(&logs[0]))
}

/// Red test 5, the rule's other side (a documented v2 limit): rot after the
/// last proven sync reads as a tear. `k0` is sync-acked; `k1` to `k3` are
/// handed to the OS only, so their `synced_end` is `k1`'s offset. A flip in
/// `k1`'s body: no later record proves `k1` was synced, so the paranoid
/// open recovers `k0` and reports nothing.
#[test]
fn v2_rot_after_the_last_proven_sync_reads_as_a_tear() {
    let (fs, seg) = tail_with_syncs(&[true, false, false, false]);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 4, "fixture: four records");
    for &(at, _) in &recs[1..] {
        assert_eq!(
            audit_util::wal_synced_end(&b, at),
            recs[1].0 as u64,
            "fixture: no record covers k1"
        );
    }
    b[recs[1].0 + audit_util::WAL_RECORD_HEADER_LEN + 5] ^= 0x04;
    rewrite(&fs, &seg, &b);
    let db = open(&fs, true).unwrap_or_else(|e| panic!("rot after the last proven sync: {e}"));
    let got = gets(&db, 4);
    assert_eq!(got, vec![Some(val(0)), None, None, None], "{}", show(&got));
    assert!(db.recovery_report().damaged_wal.is_empty());
}

/// Red test 5: a later sync covers an unsynced record. `k0` sync-acked,
/// `k1` handed over only, `k2` and `k3` sync-acked: `k2`'s sync made `k1`
/// durable, and `k3`'s `synced_end` (the length when that sync started)
/// lies past `k1`. A flip in `k1`'s body is `Corruption`.
#[test]
fn v2_rot_in_a_record_a_later_sync_covered_is_corruption() {
    let (fs, seg) = tail_with_syncs(&[true, false, true, true]);
    let mut b = fs.read_all(&seg).unwrap();
    let recs = wal_records(&b);
    assert_eq!(recs.len(), 4, "fixture: four records");
    assert_eq!(
        audit_util::wal_synced_end(&b, recs[2].0),
        recs[1].0 as u64,
        "fixture: k2 was appended before the sync that covered k1"
    );
    assert_eq!(
        audit_util::wal_synced_end(&b, recs[3].0),
        recs[2].1 as u64,
        "fixture: k3's synced_end is the length when k2's sync started"
    );
    b[recs[1].0 + audit_util::WAL_RECORD_HEADER_LEN + 5] ^= 0x04;
    rewrite(&fs, &seg, &b);
    let r = open(&fs, true);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{:?}",
        r.as_ref().map(|db| show(&gets(db, 4)))
    );
}

/// Opens `fs` and checks that nothing wrong is served: `Corruption` at
/// open, or each key reads as `m` or fails. Returns a failure, if any.
fn never_served(fs: &SimFs, m: &Model, ctx: &str) -> Option<String> {
    let db = match open(fs, true) {
        Err(Error::Corruption(_)) => return None,
        Err(e) => return Some(format!("{ctx}: open failed but not as Corruption: {e}")),
        Ok(db) => db,
    };
    for (k, v) in m {
        match db.get(k) {
            Ok(Some(g)) if g == *v => {}
            Err(Error::Corruption(_)) => {}
            other => {
                return Some(format!(
                    "{ctx}: get {} = {:?}",
                    String::from_utf8_lossy(k),
                    other.map(|o| o.map(|g| g.len()))
                ));
            }
        }
    }
    match db.scan(b"", None, usize::MAX) {
        Err(Error::Corruption(_)) => None,
        Err(e) => Some(format!("{ctx}: scan failed but not as Corruption: {e}")),
        Ok(got) => {
            let want: Vec<(Vec<u8>, Vec<u8>)> =
                m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            (got != want).then(|| {
                format!(
                    "{ctx}: scan served {} pairs, want {}",
                    got.len(),
                    want.len()
                )
            })
        }
    }
}

/// A store with data in two flushed tables and a manifest with edits,
/// then a power loss. Returns the image and the model.
fn flushed_store() -> (SimFs, Model) {
    let fs = SimFs::new();
    let db = open(&fs, true).unwrap();
    let mut m = Model::new();
    for round in 0..2 {
        for i in 0..40 {
            let k = format!("key{i:03}").into_bytes();
            let v = format!("r{round}-{i}-").repeat(5).into_bytes();
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        db.flush().unwrap();
    }
    db.close().unwrap();
    (fs.crash(CrashKind::PowerLoss, &mut SimRng::new(3)), m)
}

/// G8: rot in a table (any synced byte) is detected and never served.
#[test]
fn rot_in_a_table_is_detected_and_never_served() {
    let (base, m) = flushed_store();
    let tables = |p: &Path| p.extension().is_some_and(|e| e == "gtb");
    let draws = seeds(if cfg!(debug_assertions) { 16 } else { 64 });
    let mut failures = Vec::new();
    for s in draws {
        let fs = base.fork();
        let rot = fs
            .rot(&mut SimRng::new(s), tables)
            .expect("fixture: a table");
        if let Some(f) = never_served(&fs, &m, &format!("seed {s} {rot:?}")) {
            failures.push(f);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

/// G8: rot in the manifest or `CURRENT` is detected and never served.
#[test]
fn rot_in_the_manifest_is_detected_and_never_served() {
    let (base, m) = flushed_store();
    let manifest = |p: &Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.starts_with("MANIFEST-") || n == "CURRENT")
    };
    let draws = seeds(if cfg!(debug_assertions) { 16 } else { 64 });
    let mut failures = Vec::new();
    for s in draws {
        let fs = base.fork();
        let rot = fs
            .rot(&mut SimRng::new(s), manifest)
            .expect("fixture: a manifest");
        if let Some(f) = never_served(&fs, &m, &format!("seed {s} {rot:?}")) {
            failures.push(f);
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}
