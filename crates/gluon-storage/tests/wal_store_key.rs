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
use gluon_storage::repair::{LeftOutReason, RepairOptions, RepairReport, repair};
use gluon_storage::verify::ProblemKind;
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

// ───────────────────── whose store it is (rulings 6, 7, 10) ─────────────────────

/// The key and the entries of the other store whose segments
/// [`add_others`] plants.
fn other_store() -> (u64, Pairs) {
    let (fs, db) = create(3);
    let all = put_synced(&db, 'b', 0..20);
    (wal_store_key(&uuid(&fs)), all)
}

/// Plants `count` segments of the other store above every number of the one
/// on `fs`, each with the same records and no predecessor: their names and
/// bytes.
fn add_others(fs: &SimFs, count: u64) -> Vec<(String, Vec<u8>)> {
    let key = other_store().0;
    let first = state(&arc(fs), dir()).next_file + 10;
    let mut out = Vec::new();
    for n in first..first + count {
        let name = format!("{n:016x}.log");
        let path = dir().join("wal").join(&name);
        let mut b = other_segment(2);
        b[0x10..0x18].copy_from_slice(&n.to_le_bytes());
        audit_util::wal_rekey(&path, &mut b, key);
        let mut f = fs.create(&path).expect("create");
        f.append(&b).expect("append");
        f.sync().expect("sync");
        out.push((name, b));
    }
    fs.sync_dir(&dir().join("wal")).expect("sync_dir");
    out
}

/// A closed store of one table and one segment with records.
fn table_and_segment() -> (SimFs, Pairs) {
    let (fs, db) = create(1);
    let mut all = put_synced(&db, 'a', 0..5);
    db.flush().expect("flush");
    all.extend(put_synced(&db, 'a', 5..9));
    db.close().expect("close");
    assert_eq!(verify_util::sim_tables(&fs).len(), 1, "fixture: tables");
    let segs = segments(&fs);
    assert_eq!(segs.len(), 1, "fixture: segments");
    assert_eq!(wal_records(&segs[0].1).len(), 4, "fixture: records");
    (fs, all)
}

/// The report names each of `others` as another store's and says where in
/// `lost/` it is, nothing of this store was lost, and a dry run said so.
fn others_reported(fs: &SimFs, dry: &RepairReport, r: &RepairReport, others: &[(String, Vec<u8>)]) {
    assert!(!r.lost(), "{r:?}");
    assert_eq!(r.left_out, dry.left_out, "the dry run");
    assert_eq!(r.left_out.len(), others.len(), "{r:?}");
    for (name, b) in others {
        let t = r.left_out.iter().find(|t| t.name == format!("wal/{name}"));
        let t = t.unwrap_or_else(|| panic!("{name} is not in {r:?}"));
        assert_eq!(t.reason, LeftOutReason::ForeignStore);
        let lost = t.lost_name.as_ref().expect("its name in lost/");
        let kept = fs.read_all(&dir().join("lost").join(lost));
        assert!(kept.expect("lost/") == *b, "{name}: its bytes in lost/");
    }
}

fn dry_run(fs: &SimFs, rebuild: bool) -> RepairReport {
    let mut o = RepairOptions::new(opts());
    o.rebuild_manifest = rebuild;
    o.dry_run = true;
    repair(arc(fs), dir(), &o).unwrap_or_else(|e| panic!("dry run: {e}"))
}

/// Ruling 6: without a manifest, tables and segments with records count
/// alike per key; on a tie the key with a table is the store's.
#[test]
fn without_a_manifest_the_key_most_files_carry_is_the_stores() {
    let (base, all) = table_and_segment();
    let own = uuid(&base);

    // One table and one segment against two segments: a tie.
    let fs = base.fork();
    let others = add_others(&fs, 2);
    lose_manifest(&fs, true);
    let dry = dry_run(&fs, false);
    let r = repaired(&fs, false, "tie");
    others_reported(&fs, &dry, &r, &others);
    assert_eq!(uuid(&fs), own, "tie: the table's UUID");
    holds(&fs, opts(), &all).unwrap_or_else(|e| panic!("tie: {e}"));

    // Against three: the other store's files are the most.
    let fs = base.fork();
    let others = add_others(&fs, 3);
    let table = verify_util::sim_tables(&fs).swap_remove(0).name;
    let (path, own_segment) = segments(&fs).swap_remove(0);
    lose_manifest(&fs, true);
    let r = repaired(&fs, false, "outnumbered");
    let (key, theirs) = other_store();
    assert_eq!(wal_store_key(&uuid(&fs)), key, "outnumbered: the key");
    let name = path.file_name().unwrap().to_str().unwrap();
    let left: Vec<&str> = r.left_out.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(left, [table, format!("wal/{name}")], "{r:?}");
    let lost = tree(&fs, &dir().join("lost"));
    assert!(lost.values().any(|b| *b == own_segment), "not in lost/");
    assert_eq!(others.len(), 3);
    holds(&fs, opts(), &theirs).unwrap_or_else(|e| panic!("outnumbered: {e}"));
}

/// Ruling 7: `rebuild_manifest` over a manifest that reads takes the UUID
/// from it, however many files of another store there are.
#[test]
fn a_rebuild_over_a_readable_manifest_keeps_its_uuid() {
    let (fs, all) = wal_only(1);
    let own = uuid(&fs);
    let others = add_others(&fs, 3);
    let dry = dry_run(&fs, true);
    let r = repaired(&fs, true, "rebuild");
    assert!(r.manifest_rebuilt);
    others_reported(&fs, &dry, &r, &others);
    assert_eq!(uuid(&fs), own);
    holds(&fs, opts(), &all).unwrap_or_else(|e| panic!("{e}"));
}

/// Without a manifest, a table or a record that verifies, a valid header is
/// enough: the segment is this store's, damaged, not another's.
#[test]
fn a_header_alone_names_the_store_and_its_damage_is_reported() {
    let (fs, _) = wal_only(1);
    let own = uuid(&fs);
    let (path, mut b) = segments(&fs).swap_remove(0);
    b.truncate(wal_records(&b)[0].1);
    b[WAL_HEADER_LEN + WAL_RECORD_HEADER_LEN] ^= 1;
    rewrite(&fs, &path, &b);
    lose_manifest(&fs, true);
    let r = repaired(&fs, false, "a damaged only record");
    assert!(r.left_out.is_empty(), "{r:?}");
    assert_eq!(r.wal.bytes_lost, (b.len() - WAL_HEADER_LEN) as u64);
    assert_eq!(uuid(&fs)[..8], own[..8], "the key");
    holds(&fs, opts(), &[]).unwrap_or_else(|e| panic!("{e}"));
}

/// Ruling 10: a read-write open moves another store's segment to `lost/`
/// and reports it; cut by a power loss at each of its operations, the
/// segment is in `wal/` or in `lost/`, and the next open reads the store.
#[test]
fn an_open_moves_another_stores_segment_to_lost() {
    let (base, all) = wal_only(1);
    let (name, b) = add_others(&base, 1).swap_remove(0);
    let copies = |fs: &SimFs, d: &str| {
        let t = tree(fs, &dir().join(d));
        t.values().filter(|x| **x == b).count()
    };
    let fs = base.fork();
    let db = open(&fs, opts()).expect("open");
    assert_eq!(db.recovery_report().lost_files, [name]);
    assert!(db.recovery_report().damaged_wal.is_empty());
    drop(db);
    assert_eq!((copies(&fs, "wal"), copies(&fs, "lost")), (0, 1));

    for cut in 0.. {
        assert!(cut < 1_000, "the open never ended");
        let fs = base.fork();
        fs.cut_power_after(cut);
        drop(open(&fs, opts()));
        let done = !fs.is_powered_off();
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(cut));
        let what = format!("cut (and crash seed) {cut}");
        assert!(copies(&img, "wal") + copies(&img, "lost") > 0, "{what}");
        holds(&img, opts(), &all).unwrap_or_else(|e| panic!("{what}: {e}"));
        let now = (copies(&img, "wal"), copies(&img, "lost"));
        assert_eq!(now, (0, 1), "{what}: after the next open");
        if done {
            return;
        }
    }
}

/// `Db::verify` over a live segment that another store's replaced: one
/// problem, which says whose it is.
#[test]
fn verify_names_another_stores_live_segment() {
    let (fs, _) = wal_only(2);
    let db = open(&fs, ro_opts()).expect("open");
    let clean = db.verify().expect("verify");
    assert!(clean.is_clean(), "{:?}", clean.problems);
    for i in 0..2 {
        let (path, b) = segments(&fs).swap_remove(i);
        let mut other = b.clone();
        audit_util::wal_rekey(&path, &mut other, other_store().0);
        rewrite(&fs, &path, &other);
        let r = db.verify().expect("verify");
        let name = path.file_name().unwrap().to_str().unwrap();
        assert_eq!(r.problems.len(), 1, "segment {i}: {:?}", r.problems);
        let p = &r.problems[0];
        assert_eq!((p.kind, p.offset), (ProblemKind::Wal, Some(0)));
        assert!(p.file.ends_with(name), "segment {i}: {p:?}");
        assert!(p.detail.contains("another store"), "segment {i}: {p:?}");
        assert!(r.wal_records < clean.wal_records, "segment {i}");
        rewrite(&fs, &path, &b);
    }
}
