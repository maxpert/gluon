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
//!   With `paranoid_checks` off or on, the open recovers exactly the
//!   synced prefix, and never replays the copied record. Slice 033 (WAL
//!   v2, red test 3): the paranoid open needs no refusal at all. The slice
//!   031 tolerance of a WAL v1 tail refusal (ruling 1) is gone: the record
//!   after the copy carries a `synced_end` at the copy's offset, so it
//!   proves nothing about the copied bytes, and the tail reads as torn.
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
//!
//! Only a block allocated after the last sync can hold stale bytes
//! (`SimFs` review L1), so each workload pads its first write (a value for
//! the WAL; for the manifest, since slice 033's 1 KiB key limit, the keys
//! its first edits name) until the synced length ends on a 4 KiB boundary:
//! the dropped record or edit then starts a new block.

mod audit_util;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use audit_util::wal_records;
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
    let mut o = Options::legacy_runs();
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

/// Pads of the WAL workload's values: the first (synced) ends the synced
/// records on a 4 KiB boundary; the third (the dropped record) ends it on
/// a sector boundary, so that the intact record after it has sectors of
/// its own (a sector keeps a prefix of its write history).
type Pad = (usize, usize);

/// The WAL workload's value `i` of `tag`, padded by `pad`.
fn wal_value(tag: &str, i: usize, pad: Pad) -> Vec<u8> {
    let mut v = value(tag, i);
    let extra = match i {
        0 => pad.0,
        2 => pad.1,
        _ => 0,
    };
    v.resize(v.len() + extra, b'p');
    v
}

/// Four records: two synced, two handed to the OS only; values tagged
/// `tag` (same lengths for every tag), padded by `pad`.
fn wal_workload(db: &Db, tag: &str, pad: Pad) {
    for i in 0..4 {
        write(
            db,
            format!("key{i}").as_bytes(),
            &wal_value(tag, i, pad),
            i < 2,
        );
    }
}

/// The pads (see [`Pad`]).
fn wal_pad() -> Pad {
    let ends = |pad: Pad| {
        let fs = SimFs::new();
        let db = open(&fs, true).expect("pad: open");
        wal_workload(&db, "real", pad);
        let recs = wal_records(&newest_segment(&fs).1);
        (recs[1].1, recs[2].1)
    };
    let mut pad = (0, 0);
    for _ in 0..16 {
        let end = ends(pad).0 % 4096;
        if end == 0 {
            break;
        }
        pad.0 += 4096 - end;
    }
    for _ in 0..16 {
        let (a, b) = ends(pad);
        assert_eq!(a % 4096, 0, "fixture: no pad aligns the synced records");
        if b % 512 == 0 {
            return pad;
        }
        pad.1 += 512 - b % 512;
    }
    panic!("fixture: no pad ends the dropped record on a sector");
}

/// History 2 of the WAL shape: the same workload, all synced, in a later
/// segment (one open and close first), so its links differ. Returns its
/// segment's bytes.
fn wal_history_2(pad: Pad) -> Vec<u8> {
    let fs = SimFs::new();
    drop(open(&fs, true).expect("h2: first open"));
    let db = open(&fs, true).expect("h2: second open");
    for i in 0..4 {
        write(
            &db,
            format!("key{i}").as_bytes(),
            &wal_value("phan", i, pad),
            true,
        );
    }
    drop(db);
    newest_segment(&fs).1
}

/// Runs the WAL shape with `paranoid`; returns how many matching images it
/// checked.
fn wal_shape(paranoid: bool) -> usize {
    let pad = wal_pad();
    let h2 = wal_history_2(pad);
    let fs = SimFs::new();
    fs.set_stale_reads(true);
    let db = open(&fs, paranoid).expect("h1: open");
    wal_workload(&db, "real", pad);
    let (seg_path, seg) = newest_segment(&fs.fork());
    let recs = wal_records(&seg);
    assert_eq!(recs.len(), 4, "fixture: four records in the tail");
    let (r3, r4) = (recs[2], recs[3]);
    assert_eq!(r3.0 % 4096, 0, "fixture: the dropped record starts a block");
    assert_eq!(r4.0 % 512, 0, "fixture: the intact record starts a sector");
    assert!(h2.len() >= r4.1, "fixture: history 2 covers the tail");
    assert_eq!(
        wal_records(&h2)[..4],
        recs[..],
        "fixture: history 2's records lie at the same offsets"
    );
    assert_ne!(h2[r3.0..r3.1], seg[r3.0..r3.1], "fixture: the copy differs");
    bury(&fs, &h2);
    drop(db);

    let mut checked = 0;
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
        match open(&img, paranoid) {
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
                    .map(|i| (format!("key{i}").into_bytes(), wal_value("real", i, pad)))
                    .collect();
                assert_eq!(got, want, "{ctx}: not exactly the synced prefix");
            }
            Err(e) => panic!("{ctx}: open failed: {e:?}"),
        }
        if checked == WANT {
            break;
        }
    }
    checked
}

/// Red test 2, WAL (guard): the link rejects a record copied from a
/// deleted segment into the tail's dropped region; `paranoid_checks` off.
#[test]
fn g4_wal_link_rejects_a_record_from_a_deleted_segment() {
    let checked = wal_shape(false);
    assert!(
        checked > 0,
        "no power-loss seed put the copied record in the tail"
    );
}

/// The same with `paranoid_checks` on (slice 033, red test 3: strict):
/// the open never refuses and recovers exactly the synced prefix; it never
/// replays the copied record.
#[test]
fn g4_wal_paranoid_never_replays_a_record_from_a_deleted_segment() {
    let checked = wal_shape(true);
    assert!(
        checked > 0,
        "no power-loss seed put the copied record in the tail"
    );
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

/// The longest key the engine accepts (slice 033: 1 KiB, engine-wide).
const MAX_KEY: usize = 1024;

/// Round 0 of the manifest workload is flushed in groups of this many
/// keys (slice 033 ruling, see [`mkey`]).
const ROUND0_GROUP: usize = 4;

/// The keys of round 0 that the manifest names: each flush's table is named
/// by its smallest and largest key, the first and last of its group.
const PADDED: [usize; 4] = [0, ROUND0_GROUP - 1, ROUND0_GROUP, 2 * ROUND0_GROUP - 1];

/// The manifest workload's key `i` of round `round`. Slice 033
/// (maintainer ruling): keys are at most 1 KiB, so the pad that used to
/// lengthen one key by up to 4 KiB is spread over the keys the manifest
/// names in round 0 ([`PADDED`], in that order), each filled up to
/// [`MAX_KEY`] bytes before the next takes the rest. A manifest edit names
/// only a table's smallest and largest keys, so round 0 is flushed in two
/// groups ([`ROUND0_GROUP`]) to give four such keys. Padding with `p` keeps
/// each key in place in the round's order.
fn mkey(tag: &str, round: usize, i: usize, pad: usize) -> Vec<u8> {
    let mut k = format!("{tag}-{round}-{i:03}").into_bytes();
    if round == 0 {
        let room = MAX_KEY - k.len();
        if let Some(slot) = PADDED.iter().position(|&p| p == i) {
            let before = slot * room;
            let extra = pad.saturating_sub(before).min(room);
            k.resize(k.len() + extra, b'p');
        }
    }
    k
}

/// The manifest workload: synced writes of `tag`-keyed keys, flushed (edit
/// 1; slice 033: round 0 is flushed in two groups of [`ROUND0_GROUP`]
/// keys, so edit 1 is two edits, both synced), more synced writes, a second
/// flush (edit 2). Keys of every tag have the same length. With `fail`, the
/// second flush's manifest sync fails. With `only_first`, it stops after
/// edit 1.
fn manifest_workload(fs: &SimFs, tag: &str, fail: bool, pad: usize, only_first: bool) -> Db {
    let db = open(fs, true).expect("open");
    for round in 0..2 {
        if round == 1 && only_first {
            break;
        }
        for i in 0..8 {
            let k = mkey(tag, round, i, pad);
            assert!(k.len() <= MAX_KEY, "fixture: a key within the 1 KiB limit");
            write(&db, &k, &value(tag, i), true);
            if round == 0 && i == ROUND0_GROUP - 1 {
                db.flush().expect("fixture: flush of round 0's first group");
            }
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

/// The pad that ends the manifest after edit 1 on a 4 KiB boundary.
fn manifest_pad() -> usize {
    let mut pad = 0;
    for _ in 0..16 {
        let fs = SimFs::new();
        drop(manifest_workload(&fs, "real", false, pad, true));
        let end = current_manifest(&fs).1.len() % 4096;
        if end == 0 {
            assert!(
                (0..8).all(|i| mkey("real", 0, i, pad).len() <= MAX_KEY),
                "fixture: every key within the 1 KiB limit"
            );
            assert_eq!(
                (0..8).map(|i| mkey("real", 0, i, pad).len()).sum::<usize>(),
                (0..8).map(|i| mkey("real", 0, i, 0).len()).sum::<usize>() + pad,
                "fixture: the keys carry the whole pad of {pad}"
            );
            return pad;
        }
        // Slice 033: the padded keys hold at most `room` bytes of pad each.
        // A key whose length passes 127 takes a longer length varint, so a
        // step can overshoot the boundary by a few bytes; past what the
        // keys hold, step back by the overshoot instead.
        let room = MAX_KEY - mkey("real", 0, 0, 0).len();
        let up = pad + 4096 - end;
        pad = if up <= PADDED.len() * room {
            up
        } else {
            pad.checked_sub(end)
                .expect("fixture: no pad within the keys aligns the manifest")
        };
    }
    panic!("fixture: no pad aligns the manifest");
}

/// Red test 2, manifest (guard): a frame from another manifest (another
/// nonce) in the dropped region of the tail is rejected; the recovered
/// version never names the table it added, and every acked write is
/// served.
#[test]
fn g4_manifest_nonce_rejects_a_frame_from_an_older_manifest() {
    // History 2: an extra nonce draw first, so its manifest's nonce differs.
    let pad = manifest_pad();
    // Slice 033 ruling: with the pad spread over keys of at most 1 KiB, the
    // manifest after edit 1 still ends on a 4 KiB boundary.
    {
        let fs = SimFs::new();
        drop(manifest_workload(&fs, "real", false, pad, true));
        let len = current_manifest(&fs).1.len();
        assert_eq!(
            len % 4096,
            0,
            "fixture: the manifest after edit 1 ends at {len}, not on a 4 KiB boundary"
        );
    }
    let fs2 = SimFs::new();
    let _ = fs2.nonce();
    let db2 = manifest_workload(&fs2, "phan", false, pad, false);
    drop(db2);
    let (_, m2) = current_manifest(&fs2);

    let fs = SimFs::new();
    fs.set_stale_reads(true);
    fs.set_zero_extend(true);
    let db = manifest_workload(&fs, "real", true, pad, false);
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
    assert_eq!(
        synced_len % 4096,
        0,
        "fixture: the second edit starts a block"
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
                let k = mkey("real", round, i, pad);
                let got = db.get(&k).expect("get");
                assert_eq!(
                    got,
                    Some(value("real", i)),
                    "{ctx}: acked {} lost",
                    String::from_utf8_lossy(&k)
                );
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
