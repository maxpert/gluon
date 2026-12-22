//! Slice FMT-D: every file number is below 2^63 − 1. A larger one in a manifest or a segment
//! header is `Corruption` before anything is written; a file whose name holds one is not Gluon's.

mod audit_util;
mod verify_util;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use audit_util::{
    WAL_HEADER_LEN, WAL_RECORD_HEADER_LEN, tree, tree_diff, wal_reseal, wal_segment_number,
};
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::manifest::{manifest_path, recover};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::{Db, Error, Options};
use verify_util::{
    arc, dir, image, key, live_segments, open, opts, put_range, rewrite, ro_opts, sim_tables,
    state, table_name, val, verify, wal_records,
};

const LIMIT: u64 = (1 << 63) - 1;
const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
const KEYS: std::ops::Range<u64> = 0..50;
/// `prev` in a segment header, and its number.
const NUMBER_AT: usize = 0x10;
const PREV_AT: usize = 0x18;

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn get64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A closed store: one table, a log floor that is not 0, and two segments with records.
fn store() -> SimFs {
    static BASE: OnceLock<SimFs> = OnceLock::new();
    let base = BASE.get_or_init(|| {
        let fs = SimFs::new();
        let db = open(&fs, opts()).unwrap();
        put_range(&db, 0..30, 0, true);
        db.flush().unwrap();
        put_range(&db, 30..40, 0, true);
        db.close().unwrap();
        let db = open(&fs, opts()).unwrap();
        put_range(&db, 40..50, 0, true);
        db.close().unwrap();
        assert!(state(&arc(&fs), dir()).log_number > 1);
        assert_eq!(live_segments(&arc(&fs), dir()).len(), 2);
        fs
    });
    base.fork()
}

fn install(fs: &SimFs, path: &Path, bytes: &[u8]) {
    if !fs.exists(path) {
        fs.create(path).unwrap();
    }
    rewrite(fs, path, bytes);
}

fn current(fs: &SimFs) -> PathBuf {
    let c = fs.read_all(&dir().join("CURRENT")).unwrap();
    dir().join(std::str::from_utf8(&c[..25]).unwrap())
}

/// Appends a sound record with the fields `payload` to the live manifest.
fn append_edit(fs: &SimFs, payload: &[u8]) {
    let path = current(fs);
    let mut b = fs.read_all(&path).unwrap();
    let (mut at, mut index) = (64, 0u64);
    while at < b.len() {
        at += 32 + u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
        index += 1;
    }
    let mut r = (payload.len() as u32).to_le_bytes().to_vec();
    r.extend_from_slice(&[1, 0, 0, 0]);
    r.extend_from_slice(&index.to_le_bytes());
    let hcheck = xxh3(&r, get64(&b, 0x18));
    r.extend_from_slice(&hcheck.to_le_bytes());
    r.extend_from_slice(&xxh3(payload, hcheck).to_le_bytes());
    r.extend_from_slice(payload);
    b.extend_from_slice(&r);
    install(fs, &path, &b);
}

fn field(tag: u8, n: u64) -> Vec<u8> {
    [&[tag][..], &n.to_le_bytes()].concat()
}

/// `AddTable` of an empty-bounds table `n` at level 3, with (tag 8) or without range deletes.
fn add_table(tag: u8, n: u64) -> Vec<u8> {
    let mut p = vec![tag, 3];
    p.extend_from_slice(&n.to_le_bytes());
    p.extend_from_slice(&1u32.to_le_bytes());
    // Nonce, uuid, shard, two empty keys, `min_seq`, `max_seq`, entries.
    p.extend_from_slice(&[0; 8 + 16 + 4 + 2 + 16]);
    if tag == 8 {
        p.extend_from_slice(&[0; 8]);
        p.push(2);
        p.extend_from_slice(&1u32.to_le_bytes());
        for v in [1u64, 1, 0] {
            p.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        p.extend_from_slice(&1u64.to_le_bytes());
    }
    p
}

/// `CURRENT` and the live manifest, header included, renumbered to `n`.
fn renumber_manifest(fs: &SimFs, n: u64) {
    let old = current(fs);
    let mut b = fs.read_all(&old).unwrap();
    put64(&mut b, 0x10, n);
    let sum = xxh3(&b[..0x38], SEED_FILE);
    put64(&mut b, 0x38, sum);
    install(fs, &manifest_path(dir(), n), &b);
    fs.remove(&old).unwrap();
    let line = format!("MANIFEST-{n:016x}\n");
    let c = format!("{line}{:016x}\n", xxh3(line.as_bytes(), SEED_FILE));
    install(fs, &dir().join("CURRENT"), c.as_bytes());
    fs.sync_dir(dir()).unwrap();
}

/// Read-write and read-only, with `paranoid_checks` and without.
fn modes() -> [(&'static str, Options); 4] {
    let lax = |mut o: Options| {
        o.paranoid_checks = false;
        o
    };
    [
        ("read-write", opts()),
        ("read-only", ro_opts()),
        ("lax read-write", lax(opts())),
        ("lax read-only", lax(ro_opts())),
    ]
}

/// The error of `f`, which must leave every file as it was.
#[track_caller]
fn refused<T>(fs: &SimFs, what: &str, f: impl FnOnce(&SimFs) -> gluon_storage::Result<T>) -> Error {
    let fs = fs.fork();
    let before = image(&fs, dir());
    let e = f(&fs).map(|_| ()).expect_err(&format!("{what}: accepted"));
    assert_eq!(image(&fs, dir()), before, "{what}: {e}: a file changed");
    e
}

#[track_caller]
fn corrupt_in_every_mode(fs: &SimFs, what: &str) {
    for (mode, o) in modes() {
        let e = refused(fs, &format!("{what}, {mode}"), |fs| open(fs, o));
        assert!(matches!(e, Error::Corruption(_)), "{what}, {mode}: {e:?}");
        assert!(e.to_string().contains("not below"), "{what}, {mode}: {e}");
    }
}

#[track_caller]
fn holds_all(db: &Db, what: &str) {
    for i in KEYS {
        assert_eq!(db.get(&key(i)).unwrap(), Some(val(i, 0)), "{what}: key {i}");
    }
}

fn repair_opts(dry: bool, rebuild: bool) -> RepairOptions {
    let mut o = RepairOptions::new(opts());
    (o.dry_run, o.rebuild_manifest) = (dry, rebuild);
    o
}

// ───────────────────────────── the manifest ─────────────────────────────

#[test]
fn each_number_in_a_manifest_is_below_the_limit() {
    let remove = |n: u64| [add_table(7, n), vec![5, 3], n.to_le_bytes().to_vec()].concat();
    type Edit<'a> = &'a dyn Fn(u64) -> Vec<u8>;
    let fields: [(&str, Edit<'_>); 5] = [
        ("LogNumber", &|n| field(1, n)),
        ("NextFile", &|n| field(2, n)),
        ("AddTable", &|n| add_table(7, n)),
        ("AddTableRd", &|n| add_table(8, n)),
        ("RemoveTable", &remove),
    ];
    for (what, edit) in fields {
        let fs = store();
        append_edit(&fs, &edit(LIMIT - 1));
        recover(&arc(&fs), dir()).unwrap_or_else(|e| panic!("{what} below the limit: {e}"));
        for n in [LIMIT, LIMIT + 1, u64::MAX] {
            let fs = store();
            append_edit(&fs, &edit(n));
            corrupt_in_every_mode(&fs, &format!("{what} {n:#x}"));
        }
        // An unknown tag after it: a newer version goes first.
        let fs = store();
        append_edit(&fs, &[edit(LIMIT), vec![9]].concat());
        for (mode, o) in modes() {
            let e = refused(&fs, what, |fs| open(fs, o));
            assert!(
                matches!(e, Error::UnsupportedVersion { .. }),
                "{what}, {mode}: {e:?}"
            );
        }
    }
    // `RemoveTable` alone: the limit is what refuses it.
    let fs = store();
    append_edit(&fs, &[&[5, 3][..], &LIMIT.to_le_bytes()].concat());
    corrupt_in_every_mode(&fs, "RemoveTable alone");
    let fs = store();
    append_edit(&fs, &add_table(7, 0));
    let e = refused(&fs, "table 0", |fs| open(fs, opts()));
    assert!(matches!(e, Error::Corruption(_)), "{e:?}");
}

#[test]
fn the_manifests_own_number_is_below_the_limit() {
    let fs = store();
    renumber_manifest(&fs, LIMIT - 1);
    holds_all(&open(&fs, ro_opts()).unwrap(), "below the limit");
    let fs = store();
    renumber_manifest(&fs, LIMIT);
    corrupt_in_every_mode(&fs, "CURRENT and the manifest's header");
}

/// A manifest with a number at the limit is one that does not read: a repair rebuilds it.
#[test]
fn a_repair_rebuilds_a_manifest_with_a_number_at_the_limit() {
    let fs = store();
    append_edit(&fs, &field(2, LIMIT));
    let before = image(&fs, dir());
    let r = repair(arc(&fs), dir(), &repair_opts(true, false)).unwrap();
    assert!(r.manifest_rebuilt);
    assert_eq!(image(&fs, dir()), before, "a dry run");
    repair(arc(&fs), dir(), &repair_opts(false, false)).unwrap();
    assert!(state(&arc(&fs), dir()).next_file < 1 << 32);
    holds_all(&open(&fs, opts()).unwrap(), "repaired");
}

// ───────────────────────────── the segment header ─────────────────────────────

/// Live segment `i` with `v` at `at` of its header, resealed.
fn edit_segment(fs: &SimFs, i: usize, at: usize, v: u64) {
    let (name, mut b) = live_segments(&arc(fs), dir()).swap_remove(i);
    let path = dir().join("wal").join(name);
    put64(&mut b, at, v);
    wal_reseal(&path, &mut b);
    install(fs, &path, &b);
}

/// An empty segment `n` whose header names `prev`.
fn add_segment(fs: &SimFs, n: u64, prev: u64) {
    let (_, b) = live_segments(&arc(fs), dir()).swap_remove(1);
    let path = dir().join("wal").join(format!("{n:016x}.log"));
    assert!(!fs.exists(&path));
    let mut h = b[..WAL_HEADER_LEN].to_vec();
    put64(&mut h, NUMBER_AT, n);
    put64(&mut h, PREV_AT, prev);
    wal_reseal(&path, &mut h);
    install(fs, &path, &h);
}

#[test]
fn prev_is_below_the_limit_in_every_segment() {
    // The floor's `prev` is followed nowhere, nor is one off the chain.
    let fs = store();
    edit_segment(&fs, 0, PREV_AT, LIMIT - 1);
    add_segment(&fs, 1, LIMIT - 1);
    holds_all(&open(&fs, opts()).unwrap(), "below the limit");

    let newer = state(&arc(&store()), dir()).next_file;
    type Edit = Box<dyn Fn(&SimFs)>;
    let places: [(&str, Edit); 4] = [
        (
            "the floor",
            Box::new(|fs| edit_segment(fs, 0, PREV_AT, LIMIT)),
        ),
        (
            "the tail",
            Box::new(|fs| edit_segment(fs, 1, PREV_AT, LIMIT)),
        ),
        ("below the floor", Box::new(|fs| add_segment(fs, 1, LIMIT))),
        (
            "an empty one after the tail",
            Box::new(move |fs| add_segment(fs, newer, u64::MAX)),
        ),
    ];
    for (what, edit) in places {
        let fs = store();
        edit(&fs);
        corrupt_in_every_mode(&fs, what);
        // A repair goes on without that segment, and the store opens again.
        repair(arc(&fs), dir(), &repair_opts(false, false))
            .unwrap_or_else(|e| panic!("{what}: repair: {e}"));
        let db = open(&fs, opts()).unwrap_or_else(|e| panic!("{what}: repaired: {e}"));
        for i in 0..30 {
            assert!(db.get(&key(i)).unwrap().is_some(), "{what}: key {i}");
        }
    }
}

/// With a newer build's record in the same segment, that goes first.
#[test]
fn a_newer_record_goes_before_prev() {
    let fs = store();
    let (name, mut b) = live_segments(&arc(&fs), dir()).swap_remove(1);
    let path = dir().join("wal").join(name);
    put64(&mut b, PREV_AT, LIMIT);
    let at = wal_records(&b)[0].0;
    b[at + WAL_RECORD_HEADER_LEN + 4] = 4;
    wal_reseal(&path, &mut b);
    install(&fs, &path, &b);
    for (mode, o) in modes() {
        let e = refused(&fs, mode, |fs| open(fs, o));
        assert!(
            matches!(e, Error::UnsupportedVersion { .. }),
            "{mode}: {e:?}"
        );
    }
}

/// Without `CURRENT` the directory would be a new store's, and the segment deleted.
#[test]
fn prev_is_checked_without_current() {
    let fs = store();
    let (name, b) = live_segments(&arc(&fs), dir()).swap_remove(1);
    let path = dir().join("wal").join(name);
    let new = SimFs::new();
    drop(open(&new, opts()).unwrap());
    for f in tree(&new, dir()).into_keys() {
        if !f.ends_with("LOCK") {
            new.remove(&f).unwrap();
        }
    }
    let mut h = b[..WAL_HEADER_LEN].to_vec();
    put64(&mut h, PREV_AT, LIMIT);
    wal_reseal(&path, &mut h);
    install(&new, &path, &h);
    corrupt_in_every_mode(&new, "no CURRENT");
}

/// The segment's own number: never its name's, so its header is a bad one.
#[test]
fn a_segments_number_at_the_limit_is_refused() {
    for i in [0, 1] {
        let fs = store();
        edit_segment(&fs, i, NUMBER_AT, LIMIT);
        for o in [opts(), ro_opts()] {
            let e = refused(&fs, "number", |fs| open(fs, o));
            assert!(matches!(e, Error::Corruption(_)), "{e:?}");
        }
    }
}

// ───────────────────────────── names ─────────────────────────────

/// Files with numbers at and above the limit, each of which would be refused, moved, deleted or
/// counted if it were taken for Gluon's.
fn strays(fs: &SimFs) -> Vec<(PathBuf, Vec<u8>)> {
    let table = sim_tables(fs).remove(0).bytes;
    let mut manifest = fs.read_all(&current(fs)).unwrap();
    manifest[8] = 2;
    let sum = xxh3(&manifest[..0x38], SEED_FILE);
    put64(&mut manifest, 0x38, sum);
    let mut out = Vec::new();
    for n in [LIMIT, u64::MAX] {
        // A newer version's segment.
        let name = format!("{n:016x}.log");
        let log = dir().join("wal").join(&name);
        let mut h = live_segments(&arc(fs), dir()).remove(0).1;
        h.truncate(WAL_HEADER_LEN);
        h[8] = 3;
        put64(&mut h, NUMBER_AT, n);
        wal_reseal(&log, &mut h);
        assert_eq!(wal_segment_number(&log), n);
        let lost = dir().join("lost");
        out.extend([
            (dir().join(table_name(n)), table.clone()),
            (manifest_path(dir(), n), manifest.clone()),
            (log, h.clone()),
            (dir().join("wal").join(format!("{n:016x}.seal")), vec![1]),
            (lost.join(table_name(n)), table.clone()),
            (lost.join(format!("{}.1", table_name(n))), table.clone()),
            (lost.join(&name), h.clone()),
            (lost.join(format!("{name}.1")), h),
            (lost.join(format!("{n:016x}.repair-floor")), Vec::new()),
        ]);
    }
    out
}

fn plant(fs: &SimFs, files: &[(PathBuf, Vec<u8>)]) {
    fs.create_dir_all(&dir().join("lost")).unwrap();
    for (p, b) in files {
        install(fs, p, b);
    }
    for d in ["", "wal", "lost"] {
        fs.sync_dir(&dir().join(d)).unwrap();
    }
}

#[track_caller]
fn untouched(fs: &SimFs, files: &[(PathBuf, Vec<u8>)], what: &str) {
    for (p, b) in files {
        let now = fs.read_all(p).ok();
        assert_eq!(now.as_ref(), Some(b), "{what}: {}", p.display());
    }
    let next = state(&arc(fs), dir()).next_file;
    assert!(next < 1 << 32, "{what}: NextFile {next:#x}");
}

#[test]
fn names_at_the_limit_are_not_gluons() {
    let fs = store();
    let files = strays(&fs);
    plant(&fs, &files);

    let db = open(&fs, ro_opts()).unwrap();
    let r = db.recovery_report();
    assert!(
        !format!("{:?}", r.unreferenced).contains("7fffffffffffffff"),
        "{:?}",
        r.unreferenced
    );
    drop(db);

    for round in 0..2 {
        let db = open(&fs, opts()).unwrap();
        holds_all(&db, "open");
        assert!(db.lost_files().is_empty());
        db.put(b"zz", &[round]).unwrap();
        db.flush().unwrap();
        db.compact_all().unwrap();
        let orphans = verify(&db).orphans;
        assert!(orphans.is_empty(), "{orphans:?}");
        db.close().unwrap();
        untouched(&fs, &files, "open");
    }

    for rebuild in [false, true] {
        let fs = fs.fork();
        let r = repair(arc(&fs), dir(), &repair_opts(false, rebuild)).unwrap();
        assert!(r.left_out.is_empty(), "{:?}", r.left_out);
        assert_eq!(r.wal.bytes_lost, 0);
        untouched(&fs, &files, "repair");
        holds_all(&open(&fs, opts()).unwrap(), "repaired");
    }

    // Alone they are no store: a new one starts beside them.
    let fs = SimFs::new();
    fs.create_dir_all(&dir().join("wal")).unwrap();
    plant(&fs, &files);
    open(&fs, opts()).unwrap().close().unwrap();
    untouched(&fs, &files, "a new store");
}

// ───────────────────────────── the end of the numbers ─────────────────────────────

/// `NextFile` set to `n`, over a log with a torn tail, which an open would cut off.
fn torn_at(n: u64) -> SimFs {
    let fs = store();
    let (name, mut b) = live_segments(&arc(&fs), dir()).swap_remove(1);
    b.extend_from_slice(&[0xAA; 5]);
    install(&fs, &dir().join("wal").join(name), &b);
    append_edit(&fs, &field(2, n));
    fs
}

/// The fuzzer's input `00 05 00 00 00 9a ff×8`: the refused open had cut the log's tail.
#[test]
fn next_file_at_the_end_is_refused_before_the_seal() {
    corrupt_in_every_mode(&torn_at(u64::MAX), "NextFile u64::MAX");
}

/// An open takes two numbers, and `NextFile` after them must be below the limit too.
#[test]
fn an_open_without_two_numbers_left_changes_nothing() {
    for n in [LIMIT - 2, LIMIT - 1] {
        let fs = torn_at(n);
        holds_all(&open(&fs, ro_opts()).unwrap(), "read-only");
        let e = refused(&fs, "read-write", |fs| open(fs, opts()));
        assert!(matches!(e, Error::Corruption(_)), "{e:?}");
        for dry in [false, true] {
            let e = refused(&fs, "repair", |fs| {
                repair(arc(fs), dir(), &repair_opts(dry, false))
            });
            assert!(matches!(e, Error::Corruption(_)), "{e:?}");
        }
        // The way out: a rebuilt manifest numbers from the files present.
        repair(arc(&fs), dir(), &repair_opts(false, true)).unwrap();
        holds_all(&open(&fs, opts()).unwrap(), "rebuilt");
    }
}

/// A read-write open of `fs` is refused. Of all its files only `leftovers` may go; every other
/// one keeps its bytes, and none is added.
#[track_caller]
fn refused_but_for(fs: &SimFs, leftovers: &[PathBuf]) {
    let mut before = tree(fs, dir());
    let e = open(fs, opts()).map(drop).expect_err("accepted");
    assert!(matches!(e, Error::Corruption(_)), "{e:?}");
    let after = tree(fs, dir());
    for p in leftovers {
        assert!(before.contains_key(p), "{} was not there", p.display());
        if !after.contains_key(p) {
            before.remove(p);
        }
    }
    let diff = tree_diff(&before, &after);
    assert_eq!(diff, None, "{e}");
}

/// The same with a crash's leftovers, which an open for writing may remove first.
#[test]
fn an_open_without_two_numbers_left_removes_only_leftovers() {
    for n in [LIMIT - 2, LIMIT - 1] {
        let fs = torn_at(n);
        let leftovers = ["RESERVE.tmp", "LOST.tmp"].map(|name| dir().join(name));
        for p in &leftovers {
            install(&fs, p, b"cut off");
        }
        fs.sync_dir(dir()).unwrap();
        refused_but_for(&fs, &leftovers);
        holds_all(&open(&fs, ro_opts()).unwrap(), "read-only after it");
    }
}

/// The same for a new store, beside the segment of a first open that never completed.
#[test]
fn a_new_store_without_two_numbers_left_removes_only_leftovers() {
    let fs = SimFs::new();
    drop(open(&fs, opts()).unwrap());
    for f in tree(&fs, dir()).into_keys() {
        if !f.ends_with("LOCK") {
            fs.remove(&f).unwrap();
        }
    }
    let log = dir().join("wal").join(format!("{:016x}.log", LIMIT - 1));
    install(&fs, &log, &[0; WAL_HEADER_LEN]);
    refused_but_for(&fs, &[log]);
}

/// The last two numbers: what the engine writes with them still reads.
#[test]
fn the_engine_never_writes_a_number_at_the_limit() {
    let fs = torn_at(LIMIT - 3);
    let db = open(&fs, opts()).unwrap();
    holds_all(&db, "the last open");
    db.put(b"zz", b"1").unwrap();
    let e = db.flush().expect_err("a flush without a number");
    assert!(matches!(e, Error::Corruption(_)), "{e:?}");
    drop(db);
    assert_eq!(state(&arc(&fs), dir()).next_file, LIMIT - 1);
    holds_all(&open(&fs, ro_opts()).unwrap(), "read-only");
    let e = refused(&fs, "the next open", |fs| open(fs, opts()));
    assert!(matches!(e, Error::Corruption(_)), "{e:?}");
}

/// The largest name that is Gluon's still counts: no number is left above it.
#[test]
fn a_name_below_the_limit_counts() {
    let fs = store();
    let name = table_name(LIMIT - 1);
    install(&fs, &dir().join(&name), b"a table");
    fs.sync_dir(dir()).unwrap();
    let db = open(&fs, ro_opts()).unwrap();
    assert!(db.recovery_report().unreferenced.contains(&name));
    drop(db);
    let e = refused(&fs, "read-write", |fs| open(fs, opts()));
    assert!(matches!(e, Error::Corruption(_)), "{e:?}");
}
