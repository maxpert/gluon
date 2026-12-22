//! Slice FMT-W (`the design notes`): the WAL's
//! checksums are keyed by the store, so that no bytes a user stores can
//! pass for a record of the store's own log.
//!
//! The key K is computed here from the UUID in the manifest
//! ([`wal_store_key`]), never by the engine. Every `SimFs` draws the same
//! nonces, so two stores on fresh ones would share a UUID: each store here
//! burns a different number first ([`create`]).

mod audit_util;
mod verify_util;

use std::path::{Path, PathBuf};

use audit_util::{
    WAL_HEADER_LEN, WAL_RECORD_HEADER_LEN, tree, wal_header_key, wal_records, wal_reseal,
    wal_store_key, wal_v2_record,
};
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::repair::{RepairOptions, RepairReport, repair};
use gluon_storage::{Db, Error, Options, WriteBatch};
use verify_util::{arc, dir, image, live_segments, open, opts, rewrite, ro_opts, state};

type Pair = (Vec<u8>, Vec<u8>);
type Pairs = Vec<Pair>;

const SECTOR: usize = 512;

/// A new store whose UUID starts with the nonce number `burn`.
fn create(burn: u64) -> (SimFs, Db) {
    let fs = SimFs::new();
    for _ in 0..burn {
        fs.nonce();
    }
    let db = open(&fs, opts()).expect("create");
    (fs, db)
}

fn put(db: &Db, k: &[u8], v: &[u8], sync: bool) {
    let mut b = WriteBatch::new();
    b.put(k, v);
    db.write(&b, sync).expect("write");
}

/// Entry `i` of the store tagged `tag`.
fn entry(tag: char, i: usize) -> Pair {
    let v = format!("value{i:03}").into_bytes();
    (format!("{tag}{i:02}").into_bytes(), v)
}

/// Writes entries `r` of `tag`, one synced record each, and returns them.
fn put_synced(db: &Db, tag: char, r: std::ops::Range<usize>) -> Pairs {
    let all: Pairs = r.map(|i| entry(tag, i)).collect();
    for (k, v) in &all {
        put(db, k, v, true);
    }
    all
}

fn uuid(fs: &SimFs) -> [u8; 16] {
    state(&arc(fs), dir()).identity.store_uuid
}

/// The live segments: their paths and bytes.
fn segments(fs: &SimFs) -> Vec<(PathBuf, Vec<u8>)> {
    live_segments(&arc(fs), dir())
        .into_iter()
        .map(|(n, b)| (dir().join("wal").join(n), b))
        .collect()
}

fn lax() -> Options {
    let mut o = opts();
    o.paranoid_checks = false;
    o
}

/// Opens `fs` with `o`: it must hold exactly `want`.
fn holds(fs: &SimFs, o: Options, want: &[Pair]) -> Result<(), String> {
    let db = open(fs, o).map_err(|e| format!("open: {e}"))?;
    let got = db
        .scan(b"", None, usize::MAX)
        .map_err(|e| format!("scan: {e}"))?;
    if got != want {
        let keys = |p: &[Pair]| -> Vec<String> {
            p.iter()
                .map(|(k, _)| String::from_utf8_lossy(k).into_owned())
                .collect()
        };
        return Err(format!("holds {:?}, want {:?}", keys(&got), keys(want)));
    }
    Ok(())
}

#[track_caller]
fn report(bad: &[String]) {
    assert!(
        bad.is_empty(),
        "{} failures, the first of them:\n{}",
        bad.len(),
        bad[..bad.len().min(24)].join("\n")
    );
}

// ───────────────────────────── the format ─────────────────────────────

/// Change 1 to 3: every segment's header holds K at 0x30, every record is
/// sealed with it, and the bytes are the golden ones.
#[test]
fn every_segment_is_sealed_with_the_store_key() {
    // XXH3-64 (seed 0) of segment 1 of the store whose K is the first draw
    // of `SimRng::new(0)`, holding one put, from an encoder written apart
    // from this crate's.
    const GOLDEN: u64 = 0x81ee_fe37_3ad8_1929;
    let (fs, db) = create(0);
    assert_eq!(wal_store_key(&uuid(&fs)), 0xe220_a839_7b1d_cdaf, "K");
    put(&db, b"key", b"value", true);
    drop(db);
    let (path, b) = segments(&fs).swap_remove(0);
    assert!(path.ends_with("0000000000000001.log"), "{path:?}");
    let mut keyed = b.clone();
    audit_util::wal_rekey(&path, &mut keyed, wal_store_key(&uuid(&fs)));
    let xxh3 = |b: &[u8]| xxhash_rust::xxh3::xxh3_64_with_seed(b, 0);
    assert_eq!(xxh3(&keyed), GOLDEN, "the test's encoder drifted");
    assert_eq!(xxh3(&b), GOLDEN, "segment 1 is not the golden one");

    // The segment a second open starts, after the sealed first one.
    let db = open(&fs, opts()).expect("reopen");
    put_synced(&db, 'a', 0..3);
    drop(db);
    let segs = segments(&fs);
    assert_eq!(segs.len(), 2, "fixture: segments");
    for (path, b) in segs {
        assert_eq!(
            wal_header_key(&b),
            wal_store_key(&uuid(&fs)),
            "{}: the key at 0x30",
            path.display()
        );
        let mut sealed = b.clone();
        wal_reseal(&path, &mut sealed);
        assert!(sealed == b, "{}: not sealed with K", path.display());
    }
}

// ───────────────────────── images in torn values ─────────────────────────

/// A store with ten synced records, and an unsynced one, D, whose value
/// holds an image of another log.
struct Torn {
    /// The store before D was written.
    before: SimFs,
    acked: Pairs,
    big: Pair,
    path: PathBuf,
    /// The segment with D whole, and D's offset (D ends the segment).
    full: Vec<u8>,
    d: usize,
}

impl Torn {
    /// D's value: 600 bytes, the image `make` gives for D's offset, and
    /// filler up to 3 KiB.
    fn new(make: impl FnOnce(usize) -> Vec<u8>) -> Torn {
        let (fs, db) = create(1);
        let acked = put_synced(&db, 'a', 0..10);
        let (path, clean) = segments(&fs).swap_remove(0);
        assert!(path.ends_with("0000000000000001.log"), "{path:?}");
        let before = fs.fork();
        let d = clean.len();
        let mut v = vec![b'a'; 600];
        v.extend_from_slice(&make(d));
        v.resize(v.len().max(3 << 10), b'z');
        put(&db, b"big", &v, false);
        let full = fs.read_all(&path).expect("the segment");
        assert_eq!(wal_records(&full).last(), Some(&(d, full.len())), "D");
        assert!(
            (d % SECTOR) + WAL_RECORD_HEADER_LEN <= SECTOR
                && d + WAL_RECORD_HEADER_LEN + 600 > d.next_multiple_of(SECTOR),
            "fixture: D's header, and no byte of the image, is in its first sector"
        );
        Torn {
            before,
            acked,
            big: (b"big".to_vec(), v),
            path,
            full,
            d,
        }
    }

    /// The sectors D's write touches.
    fn sectors(&self) -> std::ops::Range<usize> {
        self.d / SECTOR..self.full.len().div_ceil(SECTOR)
    }

    /// The store after a power loss that kept of D's write the sectors
    /// `keep` accepts, numbered from 0. A dropped one reads as zeros, or as
    /// nothing at the file's end.
    fn image(&self, keep: impl Fn(usize) -> bool) -> SimFs {
        let mut b = self.full[..self.d].to_vec();
        for (i, s) in self.sectors().enumerate() {
            if keep(i) {
                let from = (s * SECTOR).max(self.d);
                let to = ((s + 1) * SECTOR).min(self.full.len());
                b.resize(to, 0);
                b[from..to].copy_from_slice(&self.full[from..to]);
            }
        }
        let fs = self.before.fork();
        rewrite(&fs, &self.path, &b);
        fs
    }
}

/// Segment 1 of another store: 20 synced records. As a build of the
/// record and segment version `version` would have written it.
fn other_segment(version: u8) -> Vec<u8> {
    let (fs, db) = create(3);
    put_synced(&db, 'b', 0..20);
    let (path, mut b) = segments(&fs).swap_remove(0);
    assert!(path.ends_with("0000000000000001.log"), "{path:?}");
    assert_ne!(
        wal_store_key(&uuid(&fs)),
        wal_store_key(&uuid(&create(1).0)),
        "fixture: the stores share a key"
    );
    b[0x08] = version;
    for (at, _) in wal_records(&b) {
        b[at + 4] = version;
    }
    wal_reseal(&path, &mut b);
    b
}

/// 41 bytes made by hand from the format's public constants: a record of
/// segment 1 of version `version`, whose `synced_end` is one past `d`.
fn crafted(version: u8, d: usize) -> Vec<u8> {
    let mut seg = vec![0; WAL_HEADER_LEN];
    seg.extend(wal_v2_record(1_000, d as u64 + 1, &[0], 1, 0, 0).0);
    seg[WAL_HEADER_LEN + 4] = version;
    // Under key 0: the header is all zeros.
    wal_reseal(Path::new("0000000000000001.log"), &mut seg);
    let image = seg.split_off(WAL_HEADER_LEN);
    assert_eq!(image.len(), 41);
    image
}

/// The four images, each in a torn store.
fn torn_stores() -> [(&'static str, Torn); 4] {
    [
        ("crafted, newer version", Torn::new(|d| crafted(3, d))),
        ("crafted, this version", Torn::new(|d| crafted(2, d))),
        ("copied, newer version", Torn::new(|_| other_segment(3))),
        ("copied, this version", Torn::new(|_| other_segment(2))),
    ]
}

/// The review's sequence: D's first sector, with its header, is lost and
/// every later one kept. Every open recovers the acknowledged records, and
/// so does every repair.
#[test]
fn a_torn_value_with_an_image_of_another_log_is_a_tear() {
    let mut bad = Vec::new();
    for (what, t) in torn_stores() {
        let fs = t.image(|i| i > 0);
        for (how, o) in [
            ("open", opts()),
            ("open, not paranoid", lax()),
            ("read-only open", ro_opts()),
        ] {
            if let Err(e) = holds(&fs.fork(), o, &t.acked) {
                bad.push(format!("{what}: {how}: {e}"));
            }
        }
        for rebuild in [false, true] {
            let fs = fs.fork();
            let mut o = RepairOptions::new(opts());
            o.rebuild_manifest = rebuild;
            let r = repair(arc(&fs), dir(), &o)
                .map_err(|e| format!("repair: {e}"))
                .and_then(|_| holds(&fs, opts(), &t.acked));
            if let Err(e) = r {
                bad.push(format!("{what}: rebuild_manifest {rebuild}: {e}"));
            }
        }
    }
    report(&bad);
}

/// The same for every subset of the sectors of D's write: the default open
/// recovers every acknowledged record, and D only if all of it was kept.
#[test]
fn every_sector_subset_of_a_torn_value_opens() {
    let mut bad = Vec::new();
    for (what, t) in torn_stores() {
        let n = t.sectors().len();
        assert!((6..=8).contains(&n), "fixture: D touches {n} sectors");
        for mask in 0..1usize << n {
            let mut want = t.acked.clone();
            if mask == (1 << n) - 1 {
                want.push(t.big.clone());
            }
            if let Err(e) = holds(&t.image(|i| mask >> i & 1 == 1), opts(), &want) {
                bad.push(format!("{what}: sectors kept {mask:#b} of {n}: {e}"));
            }
        }
    }
    report(&bad);
}

// ───────────────────────── no manifest ─────────────────────────

/// Removes `CURRENT`, and with `manifests` every manifest.
fn lose_manifest(fs: &SimFs, manifests: bool) {
    for n in fs.list(dir()).expect("list") {
        if n == "CURRENT" || (manifests && n.starts_with("MANIFEST-")) {
            fs.remove(&dir().join(n)).expect("remove");
        }
    }
    fs.sync_dir(dir()).expect("sync_dir");
}

/// A closed store without a table: a segment of five synced records per
/// open, `opens` of them.
fn wal_only(opens: usize) -> (SimFs, Pairs) {
    let (fs, db) = create(1);
    let mut all = put_synced(&db, 'a', 0..5);
    db.close().expect("close");
    for i in 1..opens {
        let db = open(&fs, opts()).expect("reopen");
        all.extend(put_synced(&db, 'a', 5 * i..5 * i + 5));
        db.close().expect("close");
    }
    assert_eq!(segments(&fs).len(), opens, "fixture: segments");
    (fs, all)
}

/// Ruling 2: without `CURRENT`, a segment longer than its header is a
/// store that lost it, whatever the segment's bytes still prove: every open
/// is `Corruption` and touches nothing. A segment that is only a header is
/// the leftover of a first open that never completed.
#[test]
fn no_current_and_more_than_a_header_is_corruption() {
    let (base, _) = wal_only(1);
    let (path, clean) = segments(&base).swap_remove(0);
    let body = WAL_HEADER_LEN + WAL_RECORD_HEADER_LEN;
    let edit = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = clean.clone();
        f(&mut b);
        b
    };
    let one = wal_records(&clean)[0].1;
    let cases = [
        ("an intact segment", clean.clone()),
        ("a flipped key in the header", edit(&|b| b[0x30] ^= 1)),
        ("a zeroed header", edit(&|b| b[..WAL_HEADER_LEN].fill(0))),
        (
            "a damaged only record",
            edit(&|b| {
                b.truncate(one);
                b[body] ^= 1;
            }),
        ),
        (
            "a zeroed header and a damaged only record",
            edit(&|b| {
                b.truncate(one);
                b[..WAL_HEADER_LEN].fill(0);
                b[body] ^= 1;
            }),
        ),
        (
            "a header and one byte",
            edit(&|b| b.truncate(WAL_HEADER_LEN + 1)),
        ),
    ];
    let mut bad = Vec::new();
    for manifests in [false, true] {
        for (what, b) in &cases {
            let fs = base.fork();
            rewrite(&fs, &path, b);
            lose_manifest(&fs, manifests);
            let before = image(&fs, dir());
            for (how, o) in [
                ("open", opts()),
                ("open, not paranoid", lax()),
                ("read-only open", ro_opts()),
            ] {
                let fs = fs.fork();
                let what = format!("{what}, manifests gone {manifests}: {how}");
                match open(&fs, o) {
                    Err(Error::Corruption(_)) => {}
                    Err(e) => bad.push(format!("{what}: {e:?}")),
                    Ok(_) => bad.push(format!("{what}: opened")),
                }
                if image(&fs, dir()) != before {
                    bad.push(format!("{what}: the directory changed"));
                }
            }
        }
    }
    let fs = base.fork();
    rewrite(&fs, &path, &clean[..WAL_HEADER_LEN]);
    lose_manifest(&fs, true);
    if let Err(e) = holds(&fs, opts(), &[]) {
        bad.push(format!("only a header: {e}"));
    }
    report(&bad);
}

fn repaired(fs: &SimFs, rebuild: bool, what: &str) -> RepairReport {
    let mut o = RepairOptions::new(opts());
    o.rebuild_manifest = rebuild;
    repair(arc(fs), dir(), &o).unwrap_or_else(|e| panic!("{what}: repair: {e}"))
}

/// Ruling 1: a repair with no manifest and no table keeps the log's K as
/// the first half of the new UUID, and draws the other half. The old and
/// the new segments share one key, so a second loss loses nothing.
#[test]
fn a_rebuilt_store_keeps_the_key_of_its_log() {
    let (fs, mut all) = wal_only(2);
    let old = uuid(&fs);
    lose_manifest(&fs, true);
    repaired(&fs, false, "first");
    holds(&fs, opts(), &all).unwrap_or_else(|e| panic!("after the first repair: {e}"));
    let new = uuid(&fs);
    assert_eq!(new[..8], old[..8], "the UUID's first half is the log's K");
    assert_ne!(new[8..], old[8..], "the second half is new");

    let db = open(&fs, opts()).expect("open");
    all.extend(put_synced(&db, 'a', 10..15));
    db.close().expect("close");
    lose_manifest(&fs, true);
    repaired(&fs, false, "second");
    holds(&fs, opts(), &all).unwrap_or_else(|e| panic!("after the second repair: {e}"));
}

/// Ruling 1: a repair with no manifest and no table, cut by a power loss
/// at each of its operations, leaves a store the next repair reads whole.
#[test]
fn an_interrupted_rebuild_still_reads_its_own_log() {
    let (base, all) = wal_only(1);
    lose_manifest(&base, true);
    for cut in 0.. {
        assert!(cut < 1_000, "the repair never ended");
        let fs = base.fork();
        fs.cut_power_after(cut);
        let _ = repair(arc(&fs), dir(), &RepairOptions::new(opts()));
        let done = !fs.is_powered_off();
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(cut));
        for rebuild in [false, true] {
            let what = format!("cut (and crash seed) {cut}, rebuild_manifest {rebuild}");
            let fs = img.fork();
            repaired(&fs, rebuild, &what);
            holds(&fs, opts(), &all).unwrap_or_else(|e| panic!("{what}: {e}"));
        }
        if done {
            assert!(cut > 5, "fixture: the repair did {cut} operations");
            return;
        }
    }
}

/// Repair with no manifest and no table salvages what it did before the
/// slice when a segment's header, and the key in it, is destroyed: that
/// segment is lost, counted and kept in `lost/`, the others are read.
#[test]
fn a_destroyed_header_without_a_manifest_is_reported_lost() {
    for opens in [1, 2] {
        let what = format!("the first of {opens} segments");
        let (fs, all) = wal_only(opens);
        let (path, mut b) = segments(&fs).swap_remove(0);
        b[..WAL_HEADER_LEN].fill(0);
        rewrite(&fs, &path, &b);
        lose_manifest(&fs, true);
        let r = repaired(&fs, false, &what);
        assert_eq!(r.wal.bytes_lost, b.len() as u64, "{what}: bytes lost");
        assert!(
            tree(&fs, &dir().join("lost")).values().any(|x| *x == b),
            "{what}: not in lost/"
        );
        holds(&fs, opts(), &all[5..]).unwrap_or_else(|e| panic!("{what}: {e}"));
    }
}
