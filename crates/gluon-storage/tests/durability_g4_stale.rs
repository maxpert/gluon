//! Slice 031, red test 2 (G4, `the design notes`):
//! stale blocks. On ext4 `data=writeback` a region inside a file's size
//! whose data never reached the disk can read back as an old block of a
//! deleted file instead of zeros. `SimFs::set_stale_reads` models it: the
//! dropped region reads as the bytes at the same offsets of a recently
//! deleted file, or random bytes.
//!
//! Two shapes, both expected to pass already (green guards; the tests are
//! what was missing):
//!
//! - **WAL.** A tail whose dropped region holds a valid record copied from
//!   a deleted segment: same seq, same offset, same length, a valid
//!   checksum and body, but another segment's link chain. The link rejects
//!   it: recovery stops there, and the record's value is never replayed.
//!   With `paranoid_checks` off the open recovers exactly the synced
//!   prefix; with it on the open may also refuse, but only with a WAL v1
//!   tail refusal (maintainer ruling 1, `audit_util::is_v1_tail_refusal`:
//!   every byte the crash changed in the segment lies at or past its synced
//!   length; the copied record and the intact record after it look like
//!   damage under the WAL v1 framing), and then the same image opens with
//!   `paranoid_checks` off to exactly the synced prefix. It never replays
//!   the copied record.
//! - **Manifest.** A manifest tail whose dropped region holds a frame from
//!   an older manifest, at the same offset: its checks are seeded with the
//!   other manifest's nonce, so the nonce rejects it, and the recovered
//!   version never names what it added.
//!
//! The "deleted file" is built by a second history of the same workload
//! that differs only where it must: another segment number (the WAL), or
//! another nonce (the manifest), and values or keys of the same lengths,
//! so that every record lies at the same offset. Its bytes are written to
//! a file of the first history's file system and deleted, so that the
//! power loss can read them back as stale blocks. Power-loss seeds are
//! tried until one puts exactly those bytes in the dropped region; each
//! failure names its seed.

mod audit_util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::{is_v1_tail_refusal, wal_records};
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimOp, SimRng};
use gluon_storage::manifest;
use gluon_storage::{Db, Options, WriteBatch};

const DIR: &str = "/db";
/// Power-loss seeds tried for a matching image.
const MAX_SEEDS: u64 = 4000;
/// Matching images checked per test.
const WANT: usize = 8;

fn opts(paranoid: bool) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 1 << 20;
    o.wal_segment_bytes = 1 << 20;
    o.block_bytes = 256;
    o.table_bytes = 1 << 20;
    o.block_cache_bytes = 0;
    o.background = Background::Manual;
    o.reserve_bytes = Some(0);
    o.paranoid_checks = paranoid;
    o
}

fn open(fs: &SimFs, paranoid: bool) -> gluon_storage::Result<Db> {
    Db::open(Arc::new(fs.clone()), Path::new(DIR), opts(paranoid))
}

fn write(db: &Db, k: &[u8], v: &[u8], sync: bool) {
    let mut b = WriteBatch::new();
    b.put(k, v);
    db.write(&b, sync).expect("fixture: write");
}

/// The newest WAL segment of the store on `fs`: its path and bytes.
fn newest_segment(fs: &SimFs) -> (PathBuf, Vec<u8>) {
    let wal = Path::new(DIR).join("wal");
    let name = fs
        .list(&wal)
        .expect("fixture: list wal")
        .into_iter()
        .filter(|n| n.ends_with(".log"))
        .max()
        .expect("fixture: a segment");
    let p = wal.join(name);
    let b = fs.read_all(&p).expect("fixture: read segment");
    (p, b)
}

/// Writes `bytes` to `/stale-src` on `fs`, durably, then deletes it, so
/// that a power loss with stale reads can read them back.
fn bury(fs: &SimFs, bytes: &[u8]) {
    let p = Path::new("/stale-src");
    let mut f = fs.create(p).expect("fixture: create stale source");
    f.append(bytes).expect("fixture: append stale source");
    f.sync().expect("fixture: sync stale source");
    drop(f);
    fs.sync_dir(Path::new("/")).expect("fixture: sync /");
    fs.remove(p).expect("fixture: remove stale source");
    fs.sync_dir(Path::new("/")).expect("fixture: sync /");
}

fn value(tag: &str, i: usize) -> Vec<u8> {
    format!("{tag}-value-{i:04}-").repeat(6).into_bytes()
}

/// Four records: two synced, two handed to the OS only; values tagged
/// `tag` (same lengths for every tag).
fn wal_workload(db: &Db, tag: &str) {
    for i in 0..4 {
        write(db, format!("key{i}").as_bytes(), &value(tag, i), i < 2);
    }
}

/// History 2 of the WAL shape: the same workload, all synced, in a later
/// segment (one open and close first), so its links differ. Returns its
/// segment's bytes.
fn wal_history_2() -> Vec<u8> {
    let fs = SimFs::new();
    drop(open(&fs, true).expect("h2: first open"));
    let db = open(&fs, true).expect("h2: second open");
    for i in 0..4 {
        write(&db, format!("key{i}").as_bytes(), &value("phan", i), true);
    }
    drop(db);
    newest_segment(&fs).1
}

/// Runs the WAL shape with `paranoid`; returns how many matching images it
/// checked and how many the open refused.
fn wal_shape(paranoid: bool) -> (usize, usize) {
    let h2 = wal_history_2();
    let fs = SimFs::new();
    fs.set_stale_reads(true);
    let db = open(&fs, paranoid).expect("h1: open");
    wal_workload(&db, "real");
    let (seg_path, seg) = newest_segment(&fs.fork());
    let recs = wal_records(&seg);
    assert_eq!(recs.len(), 4, "fixture: four records in the tail");
    let (r3, r4) = (recs[2], recs[3]);
    assert!(h2.len() >= r4.1, "fixture: history 2 covers the tail");
    assert_eq!(
        wal_records(&h2)[..4],
        recs[..],
        "fixture: history 2's records lie at the same offsets"
    );
    assert_ne!(h2[r3.0..r3.1], seg[r3.0..r3.1], "fixture: the copy differs");
    bury(&fs, &h2);
    drop(db);

    let (mut checked, mut refused) = (0, 0);
    for s in 0..MAX_SEEDS {
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
        let Ok(b) = img.read_all(&seg_path) else {
            continue;
        };
        // The record the stale block holds, and the intact record after it.
        if b.len() < r4.1 || b[r3.0..r3.1] != h2[r3.0..r3.1] || b[r4.0..r4.1] != seg[r4.0..r4.1] {
            continue;
        }
        checked += 1;
        let ctx = format!("paranoid {paranoid}, seed {s}");
        let r = match open(&img, paranoid) {
            Err(e) if paranoid && is_v1_tail_refusal(&img, Path::new(DIR), &e) => {
                // Ruling 1: a v1 tail refusal; the image must open with
                // paranoid_checks off.
                refused += 1;
                eprintln!("{ctx}: paranoid open refused (a v1 tail refusal): {e}");
                Ok(open(&img, false).unwrap_or_else(|e2| {
                    panic!("{ctx}: after a v1 tail refusal, the open with paranoid_checks off failed: {e2:?}")
                }))
            }
            r => r,
        };
        match r {
            Ok(db) => {
                let got = db.scan(b"", None, usize::MAX).expect("scan");
                for (k, v) in &got {
                    assert!(
                        !v.starts_with(b"phan"),
                        "{ctx}: the copied record was replayed: {}",
                        String::from_utf8_lossy(k)
                    );
                }
                let want: Vec<(Vec<u8>, Vec<u8>)> = (0..2)
                    .map(|i| (format!("key{i}").into_bytes(), value("real", i)))
                    .collect();
                assert_eq!(got, want, "{ctx}: not exactly the synced prefix");
            }
            Err(e) => panic!("{ctx}: open failed (not a v1 tail refusal): {e:?}"),
        }
        if checked == WANT {
            break;
        }
    }
    (checked, refused)
}

/// Red test 2, WAL (guard): the link rejects a record copied from a
/// deleted segment into the tail's dropped region; `paranoid_checks` off.
#[test]
fn g4_wal_link_rejects_a_record_from_a_deleted_segment() {
    let (checked, _) = wal_shape(false);
    assert!(
        checked > 0,
        "no power-loss seed put the copied record in the tail"
    );
}

/// The same with `paranoid_checks` on: the open recovers the synced prefix,
/// or refuses only with a WAL v1 tail refusal (ruling 1) after which the
/// image opens with `paranoid_checks` off to the synced prefix; it never
/// replays the copied record.
#[test]
fn g4_wal_paranoid_never_replays_a_record_from_a_deleted_segment() {
    let (checked, refused) = wal_shape(true);
    assert!(
        checked > 0,
        "no power-loss seed put the copied record in the tail"
    );
    eprintln!("g4 wal paranoid: {refused} of {checked} matching images refused");
}

fn is_manifest(p: &Path) -> bool {
    p.file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.starts_with("MANIFEST-"))
}

/// The manifest `CURRENT` names on `fs`: its path and bytes.
fn current_manifest(fs: &SimFs) -> (PathBuf, Vec<u8>) {
    let cur = fs
        .read_all(&Path::new(DIR).join("CURRENT"))
        .expect("fixture: CURRENT");
    let name = String::from_utf8_lossy(cur.split(|&c| c == b'\n').next().unwrap()).into_owned();
    let p = Path::new(DIR).join(name);
    let b = fs.read_all(&p).expect("fixture: manifest");
    (p, b)
}

/// The manifest workload: synced writes of `tag`-keyed keys, a flush (edit
/// 1), more synced writes, a second flush (edit 2). Keys of every tag have
/// the same length. With `fail`, the second flush's manifest sync fails.
fn manifest_workload(fs: &SimFs, tag: &str, fail: bool) -> Db {
    let db = open(fs, true).expect("open");
    for round in 0..2 {
        for i in 0..8 {
            let k = format!("{tag}-{round}-{i:03}");
            write(&db, k.as_bytes(), &value(tag, i), true);
        }
        if round == 1 && fail {
            fs.fail_next(SimOp::Sync, is_manifest, std::io::ErrorKind::Other, 1);
            assert!(db.flush().is_err(), "fixture: the second flush must fail");
        } else {
            db.flush().expect("fixture: flush");
        }
    }
    db
}

/// Red test 2, manifest (guard): a frame from another manifest (another
/// nonce) in the dropped region of the tail is rejected; the recovered
/// version never names the table it added, and every acked write is
/// served.
#[test]
fn g4_manifest_nonce_rejects_a_frame_from_an_older_manifest() {
    // History 2: an extra nonce draw first, so its manifest's nonce differs.
    let fs2 = SimFs::new();
    let _ = fs2.nonce();
    let db2 = manifest_workload(&fs2, "phan", false);
    drop(db2);
    let (_, m2) = current_manifest(&fs2);

    let fs = SimFs::new();
    fs.set_stale_reads(true);
    fs.set_zero_extend(true);
    let db = manifest_workload(&fs, "real", true);
    let (mpath, m1) = current_manifest(&fs.fork());
    assert_eq!(
        m1.len(),
        m2.len(),
        "fixture: both manifests have the same layout"
    );
    assert_ne!(m1[..0x20], m2[..0x20], "fixture: the nonces differ");
    bury(&fs, &m2);
    drop(db);
    // The second edit's bytes: where the two manifests last agree in
    // length but the first is not yet durable. Found from a power loss
    // without the edit: its synced length.
    let mut synced_len = usize::MAX;
    for s in 0..64 {
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(1 << 40 | s));
        if let Ok(b) = img.read_all(&mpath) {
            synced_len = synced_len.min(b.len());
        }
    }
    assert!(
        synced_len < m1.len(),
        "fixture: the second edit is not durable"
    );
    let edit = synced_len..m1.len();

    let mut checked = 0;
    for s in 0..MAX_SEEDS {
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(s));
        let Ok(b) = img.read_all(&mpath) else {
            continue;
        };
        if b.len() < edit.end || b[edit.clone()] != m2[edit.clone()] {
            continue;
        }
        checked += 1;
        let ctx = format!("seed {s}");
        let afs: Arc<dyn Fs> = Arc::new(img.clone());
        let v = manifest::recover(&afs, Path::new(DIR))
            .unwrap_or_else(|e| panic!("{ctx}: manifest recovery failed: {e}"));
        for t in v.levels.iter().flatten() {
            assert!(
                !t.smallest.starts_with(b"phan") && !t.largest.starts_with(b"phan"),
                "{ctx}: the recovered version names a table of the other manifest's edit: {t:?}"
            );
        }
        let db = open(&img, true).unwrap_or_else(|e| panic!("{ctx}: open failed: {e:?}"));
        for round in 0..2 {
            for i in 0..8 {
                let k = format!("real-{round}-{i:03}");
                let got = db.get(k.as_bytes()).expect("get");
                assert_eq!(got, Some(value("real", i)), "{ctx}: acked {k} lost");
            }
        }
        if checked == WANT {
            break;
        }
    }
    assert!(
        checked > 0,
        "no power-loss seed put the other manifest's frame in the tail"
    );
}
