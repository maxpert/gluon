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
//! tail without a synced-length watermark (deferred to WAL v2): there, open
//! may recover the records before it.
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

use audit_util::{names, seeds, tree, wal_records};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";
type Model = BTreeMap<Vec<u8>, Vec<u8>>;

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
