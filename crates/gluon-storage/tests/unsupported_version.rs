//! A store a newer build wrote is refused with [`Error::UnsupportedVersion`]
//! and left byte for byte as it was; it is never read as torn or damaged. So
//! is one with a lower version number.
//!
//! One builder ([`base`]), one list of mutations ([`cases`]), each resealed,
//! and one checker ([`refused_untouched`]): read-write opens, a read-only
//! open and the three repairs, every file compared before and after. Each
//! mutation's unsealed twin (the same edit, a checksum left stale) must read
//! as torn or corrupt.
//!
//! A table's first index page is not read by the open of a shell, so it has its own test:
//! the refusal shows in reads, compactions, verify and repair.
//!
//! The sweeps check the reverse: a cut or rotten WAL tail, of this version or
//! a newer one, is never a newer store.

mod audit_util;
mod verify_util;

use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

use audit_util::{
    WAL_CHECKSUM_AT, WAL_HEADER_LEN, WAL_KEY_AT, WAL_LINK_LEN, WAL_RECORD_HEADER_LEN, tree,
    wal_header_key, wal_rekey, wal_reseal as seal_segment, wal_segment_number, wal_store_key,
    wal_synced_end, wal_v2_record,
};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimOp};
use gluon_storage::manifest::{ManifestWriter, VersionEdit, manifest_path};
use gluon_storage::repair::{RepairOptions, repair};
use gluon_storage::verify::ProblemKind;
use gluon_storage::{Db, Error, Options, WriteBatch};
use verify_util::{
    TableInfo, arc, dir, image, key, live_segments, open, opts, put_range, reseal, rewrite,
    ro_opts, show, sim_tables, state, wal_records,
};

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
/// Keys the WAL alone holds, one synced record each, five per segment.
const WAL_KEYS: std::ops::Range<u64> = 800_000..800_010;
const ALL: usize = 10;

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn put64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

fn get64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

// ───────────────────────────── the store ─────────────────────────────

fn put_wal(db: &Db, keys: std::ops::Range<u64>) {
    for i in keys {
        let mut b = WriteBatch::new();
        b.put(&key(i), &i.to_le_bytes());
        db.write(&b, true).expect("build: write");
    }
}

/// A closed store: with `tables`, one L1 table and one L0 table over it;
/// then a WAL chain of two segments of synced records (the first starts
/// with 200 range deletes, so that [`flushing`]'s replay flushes at its
/// end), and a manifest of three records.
fn build(tables: bool) -> SimFs {
    let fs = SimFs::new();
    let db = open(&fs, opts()).expect("build: open");
    if tables {
        put_range(&db, 0..1_500, 0, false);
        db.flush().expect("build: flush");
        db.compact_all().expect("build: compact_all");
        put_range(&db, 100..120, 1, false);
        db.flush().expect("build: flush");
        let mut b = WriteBatch::new();
        for i in 0..200 {
            b.delete_range(&key(900_000 + 2 * i), Some(&key(900_001 + 2 * i)));
        }
        db.write(&b, true).expect("build: range deletes");
    }
    put_wal(&db, WAL_KEYS.start..WAL_KEYS.start + 5);
    db.close().expect("build: close");
    let db = open(&fs, opts()).expect("build: reopen");
    put_wal(&db, WAL_KEYS.start + 5..WAL_KEYS.end);
    db.close().expect("build: close");

    let a = arc(&fs);
    let old = current_manifest(&fs);
    let mut st = state(&a, dir());
    let n = st.next_file;
    st.next_file += 1;
    let mut w = ManifestWriter::create(&a, dir(), n, &st).expect("build: manifest");
    for i in 2..4 {
        w.append(VersionEdit::new().next_file(n + i))
            .expect("build: edit");
    }
    drop(w);
    fs.remove(&old).expect("build: remove the old manifest");
    fs.sync_dir(dir()).expect("build: sync_dir");
    assert_eq!(live_segments(&a, dir()).len(), 2, "build: WAL segments");
    fs
}

fn base() -> &'static SimFs {
    static BASE: OnceLock<SimFs> = OnceLock::new();
    BASE.get_or_init(|| build(true))
}

fn current_manifest(fs: &SimFs) -> PathBuf {
    let c = fs.read_all(&dir().join("CURRENT")).expect("CURRENT");
    let hex = std::str::from_utf8(&c[9..25]).expect("CURRENT");
    manifest_path(dir(), u64::from_str_radix(hex, 16).expect("CURRENT"))
}

/// The path and bytes of live segment `i`.
fn segment(fs: &SimFs, i: usize) -> (PathBuf, Vec<u8>) {
    let (name, b) = live_segments(&arc(fs), dir()).swap_remove(i);
    (dir().join("wal").join(name), b)
}

/// The L1 table.
fn table(fs: &SimFs) -> TableInfo {
    sim_tables(fs)
        .into_iter()
        .find(|t| t.level > 0)
        .expect("build: a table below L0")
}

/// Options under which a read-write replay flushes a table at the end of
/// the first segment, before it reads the second.
fn flushing() -> Options {
    let mut o = opts();
    o.paranoid_checks = false;
    o.memtable_range_del_bytes = 4 << 10;
    o
}

// ───────────────────────────── resealing ─────────────────────────────

/// The start of each manifest frame.
fn frames(b: &[u8]) -> Vec<usize> {
    let (mut at, mut out) = (64, Vec::new());
    while at < b.len() {
        out.push(at);
        at += 32 + u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    }
    out
}

/// The WAL key of a store that is not the one on `fs`.
fn other_key(fs: &SimFs) -> u64 {
    !wal_store_key(&state(&arc(fs), dir()).identity.store_uuid)
}

/// An empty sealed segment of `version`, number `n`, after the tail.
fn extra_segment(fs: &SimFs, n: u64, version: u32) -> (PathBuf, Vec<u8>) {
    let (tail, b) = segment(fs, 1);
    let path = dir().join("wal").join(format!("{n:016x}.log"));
    let mut h = b[..WAL_HEADER_LEN].to_vec();
    h[0x08..0x0C].copy_from_slice(&version.to_le_bytes());
    put64(&mut h, 0x10, n);
    put64(&mut h, 0x18, wal_segment_number(&tail));
    put64(&mut h, 0x20, b.len() as u64);
    put64(&mut h, 0x28, get64(&b, 0x28) + 5);
    seal_segment(&path, &mut h);
    (path, h)
}

// ───────────────────────────── the mutations ─────────────────────────────

/// What `found` must be.
#[derive(Debug, Clone, Copy)]
enum Found {
    /// A version: `found`, and the version this build knows.
    Version(u64, u64),
    /// A kind, op, tag, codec or layout.
    Is(u64),
    /// A bit in a flags field.
    Bit(u64),
    /// Not pinned.
    Any,
}

/// What the unsealed twin does under a default open.
#[derive(Debug, Clone, Copy)]
enum Twin {
    /// It opens, with this many of the WAL's keys.
    Opens(usize),
    Corrupt,
}

struct Case {
    what: String,
    path: PathBuf,
    /// The file's bytes, sealed: authentic, and newer than this build.
    sealed: Vec<u8>,
    /// The same edit with a stale checksum, one form per checksum.
    stale: Vec<Vec<u8>>,
    found: Found,
    twin: Twin,
}

/// Writes `bytes` as `path`, replacing it if it exists.
fn install(fs: &SimFs, path: &Path, bytes: &[u8]) {
    if !fs.exists(path) {
        fs.create(path).expect("install: create");
    }
    rewrite(fs, path, bytes);
}

/// Every mutation an open meets.
fn cases(fs: &SimFs) -> Vec<Case> {
    let mut out = Vec::new();

    // WAL records: (offset in the record, value, found).
    let body = WAL_RECORD_HEADER_LEN;
    let edits = [
        ("version 3", 0x04, 3, Found::Version(3, 2)),
        ("kind 2", 0x05, 2, Found::Is(2)),
        ("flag bit 0", 0x06, 1, Found::Bit(1)),
        ("flag bit 15", 0x07, 0x80, Found::Bit(1 << 15)),
        ("op 4", body + 4, 4, Found::Is(4)),
        // A keyspace this build does not know.
        ("keyspace 1", body + 5, 1, Found::Is(1)),
    ];
    for (place, seg, rec, twin) in [
        ("the last record", 1, 4, Twin::Opens(ALL - 1)),
        ("a tail record with records after it", 1, 1, Twin::Corrupt),
        ("a record on the chain", 0, 2, Twin::Corrupt),
    ] {
        let (path, clean) = segment(fs, seg);
        let (at, end) = wal_records(&clean)[rec];
        for (what, off, v, found) in edits {
            let mut raw = clean.clone();
            raw[at + off] = v;
            let mut sealed = raw.clone();
            seal_segment(&path, &mut sealed);
            // The record header's checksums up to `head_check`, then up to
            // the checksum, with the link left stale.
            let mut head = raw.clone();
            head[at..at + WAL_CHECKSUM_AT].copy_from_slice(&sealed[at..at + WAL_CHECKSUM_AT]);
            let mut no_link = raw.clone();
            no_link[at..end - WAL_LINK_LEN].copy_from_slice(&sealed[at..end - WAL_LINK_LEN]);
            out.push(Case {
                what: format!("WAL {what}, {place}"),
                path: path.clone(),
                sealed,
                stale: vec![raw, head, no_link],
                found,
                twin,
            });
        }
    }

    // WAL segment headers. Whose key a newer one holds does not matter.
    let other = Some(other_key(fs));
    for (what, at, v, key, found) in [
        ("version 1", 0x08, 1, None, Found::Version(1, 2)),
        ("version 3", 0x08, 3, None, Found::Version(3, 2)),
        ("flag bit 0", 0x0C, 1, None, Found::Bit(1)),
        (
            "version 3 of another store",
            0x08,
            3,
            other,
            Found::Version(3, 2),
        ),
    ] {
        let edit = |raw: &mut [u8]| {
            raw[at] = v;
            if let Some(k) = key {
                put64(raw, WAL_KEY_AT, k);
            }
        };
        for (place, seg) in [("the tail", 1), ("the chain", 0)] {
            let (path, mut raw) = segment(fs, seg);
            edit(&mut raw);
            let mut sealed = raw.clone();
            seal_segment(&path, &mut sealed);
            out.push(Case {
                what: format!("WAL segment header {what}, {place}"),
                path,
                sealed,
                stale: vec![raw],
                found,
                twin: Twin::Corrupt,
            });
        }
        for (place, n) in [
            ("newer than the tail", state(&arc(fs), dir()).next_file),
            ("below the floor", 1),
        ] {
            let (path, mut raw) = extra_segment(fs, n, 2);
            assert!(!fs.exists(&path), "build: segment {n} exists");
            edit(&mut raw);
            let mut sealed = raw.clone();
            seal_segment(&path, &mut sealed);
            out.push(Case {
                what: format!("an empty WAL segment, {what}, {place}"),
                path,
                sealed,
                stale: vec![raw],
                found,
                twin: Twin::Opens(ALL),
            });
        }
    }

    // The manifest: header, then the first and the last record's first tag.
    let path = current_manifest(fs);
    let clean = fs.read_all(&path).expect("the manifest");
    for (what, at, v, found) in [
        ("version 1", 0x08, 1, Found::Version(1, 2)),
        ("version 3", 0x08, 3, Found::Version(3, 2)),
        ("feature bit 0", 0x0C, 1, Found::Bit(1)),
        ("feature bit 31", 0x0F, 0x80, Found::Bit(1 << 31)),
    ] {
        let mut raw = clean.clone();
        raw[at] = v;
        let mut sealed = raw.clone();
        let sum = xxh3(&sealed[..0x38], SEED_FILE);
        put64(&mut sealed, 0x38, sum);
        out.push(Case {
            what: format!("manifest {what}"),
            path: path.clone(),
            sealed,
            stale: vec![raw],
            found,
            twin: Twin::Corrupt,
        });
    }
    let fr = frames(&clean);
    assert_eq!(fr.len(), 3, "build: manifest records");
    for (what, at, end, twin) in [
        ("first", fr[0], fr[1], Twin::Corrupt),
        ("last", fr[2], clean.len(), Twin::Opens(ALL)),
    ] {
        let mut raw = clean.clone();
        raw[at + 32] = 9;
        let mut sealed = raw.clone();
        let sum = xxh3(&sealed[at + 32..end], get64(&sealed, at + 16));
        put64(&mut sealed, at + 24, sum);
        out.push(Case {
            what: format!("manifest tag 9 in the {what} record"),
            path: path.clone(),
            sealed,
            stale: vec![raw],
            found: Found::Is(9),
            twin,
        });
        // Another record type, under both of its checksums.
        let mut raw = clean.clone();
        raw[at + 4] = 2;
        let mut sealed = raw.clone();
        let head = xxh3(&sealed[at..at + 16], get64(&clean, 0x18));
        put64(&mut sealed, at + 16, head);
        let sum = xxh3(&sealed[at + 32..end], head);
        put64(&mut sealed, at + 24, sum);
        out.push(Case {
            what: format!("manifest record type 2 in the {what} record"),
            path: path.clone(),
            sealed,
            stale: vec![raw],
            found: Found::Is(2),
            twin,
        });
    }

    // `CURRENT`: another form, whose last line is still the hash of all
    // before it. That is all this build's hash can tell.
    let path = dir().join("CURRENT");
    let clean = fs.read_all(&path).expect("CURRENT");
    let hash = clean[26..].to_vec();
    for (what, mut raw) in [
        ("another first line", b"GLUONSTORE-2 7\n".to_vec()),
        ("one more line", [&clean[..26], b"features 1\n"].concat()),
    ] {
        let mut sealed = raw.clone();
        sealed.extend_from_slice(format!("{:016x}\n", xxh3(&raw, SEED_FILE)).as_bytes());
        raw.extend_from_slice(&hash);
        out.push(Case {
            what: format!("CURRENT with {what}"),
            path: path.clone(),
            sealed,
            stale: vec![raw],
            found: Found::Any,
            twin: Twin::Corrupt,
        });
    }

    // The footer and an index page: (offset in the page, value, found).
    let t = table(fs);
    let footer = [
        ("version 7", 0x08, 7, Found::Version(7, 8)),
        ("version 9", 0x08, 9, Found::Version(9, 8)),
        (
            "flag bit 4",
            0x0C,
            t.page(t.footer_page())[0x0C] | 16,
            Found::Bit(16),
        ),
        ("codec 2", 0xFF5, 2, Found::Is(2)),
        ("codec_mask bit 1", 0xF1, 2, Found::Bit(2)),
        ("codec_mask bit 2", 0xF1, 4, Found::Bit(4)),
        ("codec_mask bit 4", 0xF1, 16, Found::Bit(16)),
    ];
    for (what, at, v, found) in footer {
        out.push(page_case(&t, t.footer_page(), "footer", what, at, v, found));
    }
    let p = t.index_pages().start;
    for (what, at, v, found) in page_edits(t.page(p)[0x03]) {
        out.push(page_case(&t, p, "index page", what, at, v, found));
    }
    out
}

/// The edits of an index page whose flags' high byte is `hi`.
fn page_edits(hi: u8) -> [(&'static str, usize, u8, Found); 6] {
    [
        ("layout 3", 0x00, 3, Found::Is(3)),
        ("flag bit 9", 0x03, hi | 2, Found::Bit(1 << 9)),
        ("flag bit 15", 0x03, hi | 0x80, Found::Bit(1 << 15)),
        ("codec 1", 0xFF5, 1, Found::Is(1)),
        ("codec 4", 0xFF5, 4, Found::Is(4)),
        ("codec 6", 0xFF5, 6, Found::Is(6)),
    ]
}

fn page_case(
    t: &TableInfo,
    p: u32,
    page: &str,
    what: &str,
    at: usize,
    v: u8,
    found: Found,
) -> Case {
    let from = p as usize * 4096;
    let mut raw = t.bytes.clone();
    raw[from + at] = v;
    let mut sealed = raw.clone();
    reseal(&mut sealed[from..from + 4096], t.identity().seed());
    Case {
        what: format!("{page} {what}"),
        path: t.path.clone(),
        sealed,
        stale: vec![raw],
        found,
        twin: Twin::Corrupt,
    }
}

// ───────────────────────────── the checker ─────────────────────────────

/// Why `e` is not the refusal `c` wants, if it is not.
fn wrong_refusal(e: &Error, c: &Case) -> Option<String> {
    let Error::UnsupportedVersion {
        path,
        what,
        found,
        supported,
        ..
    } = e
    else {
        return Some(format!("got {e:?}"));
    };
    let ok = match c.found {
        Found::Version(f, s) => (*found, *supported) == (f, s),
        Found::Is(f) => *found == f,
        Found::Bit(b) => *found & b == b,
        Found::Any => true,
    };
    (*path != c.path || what.is_empty() || !ok).then(|| {
        format!(
            "wrong fields, want {} {:?}: {e:?}",
            c.path.display(),
            c.found
        )
    })
}

fn repairs() -> [(&'static str, RepairOptions); 3] {
    let plain = RepairOptions::new(opts());
    let mut dry = plain.clone();
    dry.dry_run = true;
    let mut rebuild = plain.clone();
    rebuild.rebuild_manifest = true;
    [
        ("repair", plain),
        ("repair --dry-run", dry),
        ("repair --rebuild-manifest", rebuild),
    ]
}

/// Runs `f` on a fork of `fs`: it must refuse as `c` wants, and leave every
/// file as it was. Returns what went wrong.
fn refused_untouched<T>(
    fs: &SimFs,
    c: &Case,
    how: &str,
    f: impl FnOnce(&SimFs) -> gluon_storage::Result<T>,
) -> Vec<String> {
    let fs = fs.fork();
    let before = image(&fs, dir());
    let mut bad = Vec::new();
    match f(&fs) {
        Ok(_) => bad.push(format!("{}: {how}: accepted", c.what)),
        Err(e) => {
            bad.extend(wrong_refusal(&e, c).map(|w| format!("{}: {how}: {w}", c.what)));
        }
    }
    if image(&fs, dir()) != before {
        bad.push(format!("{}: {how}: the directory changed", c.what));
    }
    bad
}

fn repair_checks(fs: &SimFs, c: &Case) -> Vec<String> {
    repairs()
        .into_iter()
        .flat_map(|(how, o)| refused_untouched(fs, c, how, |fs| repair(arc(fs), dir(), &o)))
        .collect()
}

#[track_caller]
fn report(bad: &[String]) {
    assert!(
        bad.is_empty(),
        "{} failures:\n{}",
        bad.len(),
        bad.join("\n")
    );
}

/// The WAL's keys the store holds.
fn wal_keys(db: &Db) -> usize {
    WAL_KEYS
        .filter(|&i| {
            let v = db.get(&key(i)).expect("get");
            assert!(
                v.is_none() || v.as_deref() == Some(&i.to_le_bytes()[..]),
                "WAL key {i} has another value"
            );
            v.is_some()
        })
        .count()
}

/// What a default read-only open gives, as a [`Twin`]; `Err` for anything
/// that is neither an open nor `Corruption`.
fn outcome(fs: &SimFs, o: Options) -> Result<Twin, String> {
    match open(fs, o) {
        Ok(db) => {
            let n = wal_keys(&db);
            // Records are lost from the end only.
            for i in 0..n as u64 {
                let k = key(WAL_KEYS.start + i);
                assert!(db.get(&k).expect("get").is_some(), "a hole at WAL key {i}");
            }
            Ok(Twin::Opens(n))
        }
        Err(Error::Corruption(_)) => Ok(Twin::Corrupt),
        Err(e) => Err(format!("{e:?}")),
    }
}

fn same(a: Twin, b: Twin) -> bool {
    match (a, b) {
        (Twin::Opens(a), Twin::Opens(b)) => a == b,
        (Twin::Corrupt, Twin::Corrupt) => true,
        _ => false,
    }
}

// ───────────────────────────── the tests ─────────────────────────────

/// The unmutated store opens and repairs, resealing changes nothing, and
/// [`flushing`] does flush in the replay: the cases below test the
/// mutations, not the fixture.
#[test]
fn the_healthy_store_is_accepted() {
    let fs = base();
    for i in 0..2 {
        let (path, clean) = segment(fs, i);
        let mut b = clean.clone();
        seal_segment(&path, &mut b);
        assert!(b == clean, "resealing segment {i} changed it");
    }
    for (what, o) in [("read-write", opts()), ("read-only", ro_opts())] {
        let db = open(&fs.fork(), o).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(wal_keys(&db), ALL, "{what}");
    }
    let before = sim_tables(fs).len();
    let f = fs.fork();
    drop(open(&f, flushing()).expect("flushing open"));
    assert_eq!(
        sim_tables(&f).len(),
        before + 1,
        "the replay flushed no table"
    );
    for (how, o) in repairs() {
        repair(arc(&fs.fork()), dir(), &o).unwrap_or_else(|e| panic!("{how}: {e}"));
    }
}

/// Rules 1 to 6: each authentic newer item is refused by every open and
/// every repair, with its path, and nothing on disk changes.
#[test]
fn a_newer_store_is_refused_and_untouched() {
    let base = base();
    let mut bad = Vec::new();
    for c in cases(base) {
        let fs = base.fork();
        install(&fs, &c.path, &c.sealed);
        let mut lax = opts();
        lax.paranoid_checks = false;
        for (how, o) in [
            ("open", opts()),
            ("open, not paranoid", lax),
            ("open, flushing in the replay", flushing()),
            ("read-only open", ro_opts()),
        ] {
            bad.extend(refused_untouched(&fs, &c, how, |fs| open(fs, o)));
        }
        bad.extend(repair_checks(&fs, &c));
    }
    report(&bad);
}

/// The same edits with a stale checksum are torn or corrupt, and repair does
/// not call them newer.
#[test]
fn the_same_edits_unsealed_are_torn_or_corrupt_as_before() {
    let base = base();
    let mut bad = Vec::new();
    for c in cases(base) {
        for (i, stale) in c.stale.iter().enumerate() {
            let fs = base.fork();
            install(&fs, &c.path, stale);
            for (how, o) in [("open", opts()), ("read-only open", ro_opts())] {
                match outcome(&fs.fork(), o) {
                    Ok(t) if same(t, c.twin) => {}
                    got => bad.push(format!(
                        "{}, stale form {i}: {how}: {got:?}, want {:?}",
                        c.what, c.twin
                    )),
                }
            }
            for (how, o) in repairs() {
                if let Err(e @ Error::UnsupportedVersion { .. }) =
                    repair(arc(&fs.fork()), dir(), &o)
                {
                    bad.push(format!("{}, stale form {i}: {how}: {e:?}", c.what));
                }
            }
        }
    }
    report(&bad);
}

/// Without `CURRENT`, a newer build's segment is not the leftover
/// of an unfinished first open, which an open removes.
#[test]
fn a_newer_segment_without_current_is_not_wiped() {
    let (path, sealed) = extra_segment(base(), 1, 3);
    let c = Case {
        what: "only a version 3 segment".to_owned(),
        path,
        sealed,
        stale: Vec::new(),
        found: Found::Version(3, 2),
        twin: Twin::Corrupt,
    };
    // A store with a `LOCK` and nothing else but the segment.
    let fs = SimFs::new();
    open(&fs, opts()).expect("open").close().expect("close");
    let files = image(&fs, dir()).0;
    for p in files.keys().filter(|p| !p.ends_with("LOCK")) {
        fs.remove(p).expect("remove");
    }
    install(&fs, &c.path, &c.sealed);
    let mut bad = refused_untouched(&fs, &c, "open", |fs| open(fs, opts()));
    bad.extend(repair_checks(&fs, &c));
    report(&bad);
}

/// A newer build's manifest that no `CURRENT` names is not the leftover of an
/// unfinished first open, and a newer build's table that no readable manifest
/// lists is not repaired by guess.
#[test]
fn a_newer_file_without_current_is_refused_and_untouched() {
    let mut bad = Vec::new();

    // No table and no record, so that an open would start a new store.
    let fs = empty_store_without_current();
    let path = manifest_path(dir(), newest_manifest(&fs));
    let mut sealed = fs.read_all(&path).expect("the manifest");
    sealed[0x08] = 3;
    let sum = xxh3(&sealed[..0x38], SEED_FILE);
    put64(&mut sealed, 0x38, sum);
    install(&fs, &path, &sealed);
    let c = Case {
        what: "a version 3 manifest without CURRENT".to_owned(),
        path,
        sealed,
        stale: Vec::new(),
        found: Found::Version(3, 2),
        twin: Twin::Corrupt,
    };
    bad.extend(refused_untouched(&fs, &c, "open", |fs| open(fs, opts())));
    bad.extend(repair_checks(&fs, &c));

    let base = base();
    for c in cases(base) {
        if c.path.extension().is_some_and(|x| x == "gtb") {
            let fs = base.fork();
            install(&fs, &c.path, &c.sealed);
            fs.remove(&dir().join("CURRENT")).expect("remove");
            bad.extend(repair_checks(&fs, &c));
        }
    }
    report(&bad);
}

/// A closed store without a table or a WAL record, whose `CURRENT` is gone.
fn empty_store_without_current() -> SimFs {
    let fs = SimFs::new();
    open(&fs, opts()).expect("open").close().expect("close");
    fs.remove(&dir().join("CURRENT")).expect("remove");
    fs.sync_dir(dir()).expect("sync_dir");
    fs
}

fn newest_manifest(fs: &SimFs) -> u64 {
    let names = fs.list(dir()).expect("list");
    let numbers = names.iter().filter_map(|n| n.strip_prefix("MANIFEST-"));
    let max = numbers.max().expect("a manifest");
    u64::from_str_radix(max, 16).expect("a manifest number")
}

/// A file an open could not read, from its `k`-th read on, is not known to be
/// garbage: it is left where it is, whatever the open does.
#[test]
fn an_open_deletes_nothing_it_could_not_read() {
    let base = base();
    let (segment, bytes) = extra_segment(base, 1, 2);
    let old = base.fork();
    install(&old, &segment, &bytes);
    let empty = empty_store_without_current();
    let manifest = manifest_path(dir(), newest_manifest(&empty));
    let mut bad = Vec::new();
    for (what, fs, path) in [
        ("a segment below the floor", old, segment),
        ("a manifest without CURRENT", empty, manifest),
    ] {
        let clean = fs.read_all(&path).expect("read");
        let control = fs.fork();
        open(&control, opts()).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert!(
            control.read_all(&path).ok().as_ref() != Some(&clean),
            "fixture: an open that reads {what} keeps it"
        );
        let mut fired = 0;
        for op in [SimOp::Open, SimOp::Read] {
            for k in 0..4 {
                let f = fs.fork();
                let (p, seen) = (path.clone(), AtomicU64::new(0));
                let pred = move |x: &Path| x == p && seen.fetch_add(1, Ordering::SeqCst) >= k;
                f.fail_next(op, pred, std::io::ErrorKind::Other, u64::MAX);
                let r = open(&f, opts()).map(drop);
                f.clear_faults();
                if f.faults_fired() == 0 {
                    continue;
                }
                fired += 1;
                if f.read_all(&path).ok().as_ref() != Some(&clean) {
                    bad.push(format!(
                        "{what}: {op:?} fails from {k} on: gone, open {r:?}"
                    ));
                }
            }
        }
        assert!(fired > 0, "fixture: no read of {what} failed");
    }
    report(&bad);
}

// ───────────────────────────── another store's segments ─────────────────────────────

const FORGED: &[u8] = b"forged";

/// Segment `n` with one record that continues the tail, a put of
/// [`FORGED`], sealed with `key`.
fn linked_segment(fs: &SimFs, n: u64, key: u64) -> (PathBuf, Vec<u8>) {
    let (path, mut b) = extra_segment(fs, n, 2);
    let mut body = vec![1, 0, 0, 0, 1, 0, 6, 1];
    body.extend_from_slice(FORGED);
    body.push(b'x');
    b.extend(wal_v2_record(get64(&b, 0x28), 64, &body, n, 0, 0).0);
    wal_rekey(&path, &mut b, key);
    (path, b)
}

/// Opens `fs`: the WAL's keys it holds, and whether [`FORGED`] is there.
fn opened(fs: &SimFs, o: Options) -> Result<(usize, bool), String> {
    let db = open(fs, o).map_err(|e| format!("{e:?}"))?;
    Ok((wal_keys(&db), db.get(FORGED).expect("get").is_some()))
}

/// A segment of another store is never replayed, wherever it lies
/// off the chain. A repair moves it to `lost/`, names it in its report, and
/// loses nothing of this store.
#[test]
fn another_stores_segment_is_never_replayed() {
    let base = base();
    let next = state(&arc(base), dir()).next_file;
    let own = wal_header_key(&segment(base, 1).1);
    let (path, b) = linked_segment(base, next, own);
    let fs = base.fork();
    install(&fs, &path, &b);
    assert_eq!(opened(&fs, opts()), Ok((ALL, true)), "control: own key");

    let mut bad = Vec::new();
    for (what, n) in [("newer than the tail", next), ("below the floor", 1)] {
        let (path, b) = linked_segment(base, n, other_key(base));
        let name = path.file_name().unwrap().to_str().unwrap();
        let fs = base.fork();
        install(&fs, &path, &b);
        let mut lax = opts();
        lax.paranoid_checks = false;
        for (how, o) in [
            ("open", opts()),
            ("open, not paranoid", lax),
            ("read-only open", ro_opts()),
        ] {
            let got = opened(&fs.fork(), o);
            if got != Ok((ALL, false)) {
                bad.push(format!("{what}: {how}: {got:?}"));
            }
        }
        for (how, o) in repairs() {
            let f = fs.fork();
            let r = match repair(arc(&f), dir(), &o) {
                Ok(r) => r,
                Err(e) => {
                    bad.push(format!("{what}: {how}: {e:?}"));
                    continue;
                }
            };
            if !r.to_json().contains(name) || r.lost() {
                bad.push(format!("{what}: {how}: report {}", r.to_json()));
            }
            let kept = tree(&f, &dir().join("lost")).values().any(|x| *x == b);
            if kept == o.dry_run {
                bad.push(format!("{what}: {how}: in lost/: {kept}"));
            }
            let got = opened(&f, opts());
            if got != Ok((ALL, false)) {
                bad.push(format!("{what}: {how}, then open: {got:?}"));
            }
        }
    }
    report(&bad);
}

/// With no manifest and no table, the key most segments' headers hold is the
/// store's.
#[test]
fn a_repair_without_manifest_or_table_takes_the_key_most_segments_hold() {
    let fs = build(false);
    let k = wal_store_key(&state(&arc(&fs), dir()).identity.store_uuid);
    let next = state(&arc(&fs), dir()).next_file;
    let (path, b) = linked_segment(&fs, next, other_key(&fs));
    install(&fs, &path, &b);
    fs.remove(&current_manifest(&fs)).expect("remove");
    fs.remove(&dir().join("CURRENT")).expect("remove");
    fs.sync_dir(dir()).expect("sync_dir");
    repair(arc(&fs), dir(), &RepairOptions::new(opts())).unwrap_or_else(|e| panic!("repair: {e}"));
    assert_eq!(opened(&fs, opts()), Ok((ALL, false)));
    let new = state(&arc(&fs), dir()).identity.store_uuid;
    assert_eq!(wal_store_key(&new), k, "the rebuilt store's key");
}

/// Another store's segment where the chain needs one is `Corruption` that says
/// so ("another store"), and nothing changes.
#[test]
fn another_stores_segment_on_the_chain_is_corruption() {
    let base = base();
    let (path, mut b) = segment(base, 0);
    wal_rekey(&path, &mut b, other_key(base));
    let two = base.fork();
    install(&two, &path, &b);
    let floor = two.fork();
    floor.remove(&segment(base, 1).0).expect("remove");
    let mut bad = Vec::new();
    for (what, fs) in [("under the tail", two), ("the only segment", floor)] {
        let before = image(&fs, dir());
        let mut lax = opts();
        lax.paranoid_checks = false;
        for (how, o) in [
            ("open", opts()),
            ("open, not paranoid", lax),
            ("read-only open", ro_opts()),
        ] {
            let f = fs.fork();
            match open(&f, o) {
                Err(Error::Corruption(m)) if m.contains("another store") => {}
                Err(e) => bad.push(format!("{what}: {how}: {e:?}")),
                Ok(db) => bad.push(format!("{what}: {how}: opened with {}", wal_keys(&db))),
            }
            if image(&f, dir()) != before {
                bad.push(format!("{what}: {how}: the directory changed"));
            }
        }
    }
    report(&bad);
}

/// Another store's header over this store's synced records is
/// damage to this store's segment: the key that judges the records is the
/// manifest's, not the header's.
#[test]
fn another_stores_header_over_this_stores_records_is_damage() {
    let base = base();
    let (path, clean) = segment(base, 1);
    let mut b = clean.clone();
    wal_rekey(&path, &mut b, other_key(base));
    b[WAL_HEADER_LEN..].copy_from_slice(&clean[WAL_HEADER_LEN..]);
    let fs = base.fork();
    install(&fs, &path, &b);
    let before = image(&fs, dir());
    for (how, o) in [("open", opts()), ("read-only open", ro_opts())] {
        let f = fs.fork();
        match open(&f, o) {
            Err(Error::Corruption(_)) => {}
            Err(e) => panic!("{how}: {e:?}"),
            Ok(db) => panic!("{how}: opened with {} of {ALL} keys", wal_keys(&db)),
        }
        assert!(image(&f, dir()) == before, "{how}: the directory changed");
    }
}

/// A damaged record that only a newer build's record proves synced is not a
/// tear. Either error is accepted, as the newer record's link cannot be
/// checked past the damage.
#[test]
fn damage_before_a_newer_record_is_not_a_tear() {
    let base = base();
    let (path, mut b) = segment(base, 1);
    let recs = wal_records(&b);
    b[recs[4].0 + 0x04] = 3;
    seal_segment(&path, &mut b);
    b[recs[3].0 + WAL_RECORD_HEADER_LEN + 8] ^= 1;
    let fs = base.fork();
    install(&fs, &path, &b);
    let before = image(&fs, dir());
    for (how, o) in [("open", opts()), ("read-only open", ro_opts())] {
        let f = fs.fork();
        match open(&f, o) {
            Err(Error::UnsupportedVersion { .. } | Error::Corruption(_)) => {}
            Err(e) => panic!("{how}: {e:?}"),
            Ok(db) => panic!("{how}: opened with {} of {ALL} keys", wal_keys(&db)),
        }
        assert!(image(&f, dir()) == before, "{how}: the directory changed");
    }
}

/// Wherever damage hides a newer build's record from the strict
/// read: every open and every repair refuses, and touches nothing, not even
/// a leftover of a crash that an open cleans up.
#[test]
fn a_newer_record_past_damage_is_refused_and_untouched() {
    let base = base();
    let mut out = Vec::new();
    let mut case = |what: &str, path: &Path, sealed: Vec<u8>, found| {
        out.push(Case {
            what: what.to_owned(),
            path: path.to_path_buf(),
            sealed,
            stale: Vec::new(),
            found,
            twin: Twin::Corrupt,
        });
    };
    for (seg, place) in [(0, "the chain"), (1, "the tail")] {
        let (path, mut b) = segment(base, seg);
        let recs = wal_records(&b);
        b[recs[3].0 + 0x04] = 3;
        seal_segment(&path, &mut b);
        let v3 = Found::Version(3, 2);
        for (what, at) in [
            ("a damaged body", recs[1].0 + WAL_RECORD_HEADER_LEN + 8),
            ("a damaged record header", recs[1].0 + 1),
            ("a damaged segment header", 0x20),
        ] {
            let mut d = b.clone();
            d[at] ^= 1;
            case(&format!("{what} on {place}"), &path, d, v3);
        }
    }
    let path = current_manifest(base);
    let mut b = base.read_all(&path).expect("the manifest");
    let fr = frames(&b);
    b[fr[2] + 32] = 9;
    let sum = xxh3(&b[fr[2] + 32..], get64(&b, fr[2] + 16));
    put64(&mut b, fr[2] + 24, sum);
    for (what, at) in [("payload", fr[1] + 32), ("frame", fr[1])] {
        let mut d = b.clone();
        d[at] ^= 1;
        let what = format!("a damaged {what} in the manifest");
        case(&what, &path, d, Found::Is(9));
    }

    let mut bad = Vec::new();
    for c in out {
        let fs = base.fork();
        install(&fs, &c.path, &c.sealed);
        install(&fs, &dir().join("RESERVE.tmp"), b"a leftover");
        for (how, o) in [
            ("open", opts()),
            ("open, flushing in the replay", flushing()),
            ("read-only open", ro_opts()),
        ] {
            bad.extend(refused_untouched(&fs, &c, how, |fs| open(fs, o)));
        }
        bad.extend(repair_checks(&fs, &c));
    }
    report(&bad);
}

/// The image of a newer build's record, sealed for this very segment, in a
/// value of a record that verifies is a value: damage before that record is
/// damage.
#[test]
fn an_image_of_a_newer_record_in_a_value_is_not_one() {
    let fs = base().fork();
    let db = open(&fs, opts()).expect("open");
    db.put(b"a", b"1").expect("put");
    let (path, _) = segment(&fs, live_segments(&arc(&fs), dir()).len() - 1);
    let (_, donor) = segment(base(), 1);
    let (at, end) = wal_records(&donor)[4];
    let mut one = donor[..WAL_HEADER_LEN].to_vec();
    one.extend_from_slice(&donor[at..end]);
    one[WAL_HEADER_LEN + 4] = 3;
    seal_segment(&path, &mut one);
    let mut b = WriteBatch::new();
    b.put(b"b", &one[WAL_HEADER_LEN..]);
    db.write(&b, true).expect("write");
    db.close().expect("close");

    let mut raw = fs.read_all(&path).expect("the segment");
    let recs = wal_records(&raw);
    let image = &one[WAL_HEADER_LEN..];
    assert!(
        raw[recs[1].0..].windows(image.len()).any(|w| w == image),
        "build: no image"
    );
    // The first record's header, so that its extent is not known.
    raw[recs[0].0 + 1] ^= 1;
    rewrite(&fs, &path, &raw);
    match open(&fs, opts()) {
        Err(Error::UnsupportedVersion { .. }) => panic!("the image was judged"),
        Err(Error::Corruption(_)) | Ok(_) => {}
        Err(e) => panic!("{e:?}"),
    }
}

/// A bit a reader may ignore (the u32 at 0x20) is ignored: the
/// store opens, reads and writes.
#[test]
fn a_manifest_bit_a_reader_may_ignore_is_ignored() {
    let base = base();
    let path = current_manifest(base);
    for bit in [0, 31] {
        let mut b = base.read_all(&path).expect("the manifest");
        b[0x20..0x24].copy_from_slice(&(1u32 << bit).to_le_bytes());
        let sum = xxh3(&b[..0x38], SEED_FILE);
        put64(&mut b, 0x38, sum);
        let fs = base.fork();
        install(&fs, &path, &b);
        let db = open(&fs, ro_opts()).unwrap_or_else(|e| panic!("bit {bit}: read-only: {e}"));
        assert_eq!(wal_keys(&db), ALL, "bit {bit}: read-only");
        drop(db);
        let db = open(&fs, opts()).unwrap_or_else(|e| panic!("bit {bit}: {e}"));
        assert_eq!(wal_keys(&db), ALL, "bit {bit}");
        db.put(b"new", b"value").expect("put");
        db.close().expect("close");
        let db = open(&fs, opts()).unwrap_or_else(|e| panic!("bit {bit}: reopen: {e}"));
        assert_eq!(db.get(b"new").expect("get").as_deref(), Some(&b"value"[..]));
        assert_eq!(wal_keys(&db), ALL, "bit {bit}: reopened");
    }
}

/// Options under which every table below L0 is a shell: it loads with the footer and the
/// root of the index alone.
fn shells(mut o: Options) -> Options {
    o.metadata_limit = Some(1);
    o
}

/// The cases of a page that the load of a shell does not read: the first page of the L1
/// table's index, which leads to `key(0)`.
fn index_page_cases(fs: &SimFs) -> Vec<Case> {
    let t = table(fs);
    assert!(t.footer.index_levels >= 2, "build: an index of one page");
    let p = t.index_pages().start;
    page_edits(t.page(p)[0x03])
        .into_iter()
        .map(|(what, at, v, found)| page_case(&t, p, "index page", what, at, v, found))
        .collect()
}

/// The open of a shell does not read the pages below its root. A read and a compaction that
/// meet a newer one return the refusal, the table is not isolated, and
/// repair refuses before it changes anything.
#[test]
fn a_newer_index_page_is_refused_where_it_is_read() {
    let base = base();
    let mut bad = Vec::new();
    for c in index_page_cases(base) {
        let fs = base.fork();
        install(&fs, &c.path, &c.sealed);
        for (how, o) in [
            ("read-write", shells(opts())),
            ("read-only", shells(ro_opts())),
        ] {
            let db = open(&fs.fork(), o).unwrap_or_else(|e| panic!("{}: {how}: {e}", c.what));
            for (op, r) in [
                ("get", db.get(&key(0)).map(|_| ())),
                ("scan", db.scan(&key(0), None, 10).map(|_| ())),
            ] {
                match r {
                    Ok(()) => bad.push(format!("{}: {how} {op}: accepted", c.what)),
                    Err(e) => bad.extend(
                        wrong_refusal(&e, &c).map(|w| format!("{}: {how} {op}: {w}", c.what)),
                    ),
                }
            }
        }

        let f = fs.fork();
        let db = open(&f, shells(opts())).expect("open");
        match db.compact_all() {
            Ok(()) => bad.push(format!("{}: compact_all: accepted", c.what)),
            Err(e) => {
                bad.extend(wrong_refusal(&e, &c).map(|w| format!("{}: compact_all: {w}", c.what)));
            }
        }
        if !db.bad_tables().is_empty() {
            bad.push(format!("{}: isolated as bad", c.what));
        }
        drop(db);
        if f.read_all(&c.path).ok().as_ref() != Some(&c.sealed) {
            bad.push(format!(
                "{}: compact_all changed or moved the table",
                c.what
            ));
        }
        bad.extend(repair_checks(&fs, &c));

        // The unsealed twin.
        let fs = base.fork();
        install(&fs, &c.path, &c.stale[0]);
        let db = open(&fs, shells(ro_opts())).expect("open");
        match db.get(&key(0)) {
            Err(Error::Corruption(_)) => {}
            r => bad.push(format!("{}, unsealed: get: {r:?}", c.what)),
        }
    }
    report(&bad);
}

/// A damaged footer does not hide that another page is of a newer format: a repair
/// refuses, and does not move the table away as a damaged one. Where the footer's own
/// copy of the table's identity is damaged, only the manifest says whose page it is; a
/// repair that rebuilds the manifest does not have that.
#[test]
fn a_newer_page_behind_a_damaged_footer_is_refused_and_untouched() {
    const NONCE_AT: usize = 0x18;
    let base = base();
    let footer = table(base).footer_page() as usize * 4096;
    let mut bad = Vec::new();
    for mut c in index_page_cases(base) {
        let page = c.what;
        for (field, at, ways) in [("magic", 0, 3), ("nonce", NONCE_AT, 2)] {
            c.what = format!("{page}, footer with a damaged {field}");
            let mut b = c.sealed.clone();
            b[footer + at] ^= 1;
            let fs = base.fork();
            install(&fs, &c.path, &b);
            for (how, o) in repairs().into_iter().take(ways) {
                bad.extend(refused_untouched(&fs, &c, how, |fs| {
                    repair(arc(fs), dir(), &o)
                }));
            }
        }
    }
    report(&bad);
}

/// A compaction refused for a newer page (of the index, which an open under
/// [`shells`] does not read) neither poisons the store nor
/// isolates the table. Writes, flushes and reads go on, in every background
/// mode, and a write that only that compaction could let through is refused
/// with the same error, not left waiting.
#[test]
fn a_refused_compaction_neither_poisons_nor_isolates() {
    let base = base();
    for c in index_page_cases(base) {
        for background in [Background::Inline, Background::Threads] {
            let how = format!("{}, {background:?}", c.what);
            let fs = base.fork();
            install(&fs, &c.path, &c.sealed);
            let mut o = shells(opts());
            o.background = background;
            let db = open(&fs, o.clone()).expect("open");
            for _ in 0..2 {
                let e = db.compact_all().expect_err("compact_all");
                assert_eq!(wrong_refusal(&e, &c), None, "{how}");
            }
            for round in 0..3u64 {
                db.put(b"other", &round.to_le_bytes())
                    .unwrap_or_else(|e| panic!("{how}: put: {e}"));
                db.flush().unwrap_or_else(|e| panic!("{how}: flush: {e}"));
            }
            assert_eq!(
                db.get(b"other").expect("get").as_deref(),
                Some(&2u64.to_le_bytes()[..]),
                "{how}"
            );
            assert!(db.bad_tables().is_empty(), "{how}: isolated");
            db.close().unwrap_or_else(|e| panic!("{how}: close: {e}"));

            // L0 at its stop trigger, and only the refused compaction frees
            // it.
            o.l0_compaction_trigger = 2;
            o.l0_stop_trigger = 4;
            let db = open(&fs, o).expect("reopen");
            let refused = (0..20u64).find_map(|i| {
                let r = db.put(&key(0), &i.to_le_bytes());
                r.and_then(|_| db.flush()).err()
            });
            let e = refused.unwrap_or_else(|| panic!("{how}: L0 never stopped a write"));
            assert_eq!(wrong_refusal(&e, &c), None, "{how}: at the stop trigger");
            assert_eq!(wal_keys(&db), ALL, "{how}: reads");
            assert!(db.bad_tables().is_empty(), "{how}: isolated");
            db.close().unwrap_or_else(|e| panic!("{how}: close: {e}"));
            assert_eq!(
                fs.read_all(&c.path).ok().as_ref(),
                Some(&c.sealed),
                "{how}: the table changed or moved"
            );
        }
    }
}

/// Verify, on a store whose file became a newer one after the open,
/// reports it once, for that file, and as none of the kinds of damage.
#[test]
fn verify_reports_a_newer_file_as_its_own_finding() {
    let base = base();
    let mut bad = Vec::new();
    let all = cases(base).into_iter();
    // Verify reads the tables and the live segments, not the manifest;
    // `gluon-fsck` meets that one in its open.
    for c in all.filter(|c| {
        c.path.extension().is_some_and(|x| x == "gtb" || x == "log") && base.exists(&c.path)
    }) {
        let fs = base.fork();
        let db = open(&fs, ro_opts()).expect("open");
        install(&fs, &c.path, &c.sealed);
        let r = match db.verify() {
            Ok(r) => r,
            Err(e) => {
                bad.push(format!("{}: verify returned {e:?}", c.what));
                continue;
            }
        };
        let name = c.path.file_name().unwrap().to_str().unwrap();
        let damage = |k: ProblemKind| {
            matches!(
                k,
                ProblemKind::Missing
                    | ProblemKind::Mismatch
                    | ProblemKind::Checksum
                    | ProblemKind::Structure
                    | ProblemKind::Order
                    | ProblemKind::Bounds
                    | ProblemKind::LevelOverlap
                    | ProblemKind::Wal
            )
        };
        let ok = r.problems.len() == 1
            && r.problems[0].file.ends_with(name)
            && !damage(r.problems[0].kind);
        if !ok {
            bad.push(format!("{}: {}", c.what, show(&r)));
        }
    }
    report(&bad);
}

// ───────────────────────────── the sweeps ─────────────────────────────

/// What a default open gives for the tail segment `b`, damaged from `clean`
/// (header, five records). Damage a later intact record's `synced_end` proves
/// synced is `Corruption`, as is a damaged header above an intact record; else
/// the log ends at the first damaged record, or at the segment before a bad
/// header.
fn tail_model(clean: &[u8], b: &[u8]) -> Twin {
    let intact = |(at, end): (usize, usize)| b.get(at..end) == Some(&clean[at..end]);
    let recs = wal_records(clean);
    if !intact((0, WAL_HEADER_LEN)) {
        return if recs.iter().any(|&r| intact(r)) {
            Twin::Corrupt
        } else {
            Twin::Opens(ALL - recs.len())
        };
    }
    let Some(d) = recs.iter().position(|&r| !intact(r)) else {
        return Twin::Opens(ALL);
    };
    let proven = recs[d + 1..]
        .iter()
        .any(|&r| intact(r) && wal_synced_end(clean, r.0) > recs[d].0 as u64);
    if proven {
        Twin::Corrupt
    } else {
        Twin::Opens(ALL - recs.len() + d)
    }
}

/// Every cut, every cut filled with zeros, and two flips of every byte, of
/// bytes `range` of `b`. Each one changes `b`: checksums and links depend
/// on the store's key and may end in zeros, and a tail that is all zeros is
/// filled with `FF` instead.
fn damages(b: &[u8], range: std::ops::Range<usize>) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for at in range {
        out.push((format!("cut at {at}"), b[..at].to_vec()));
        let zeros = b[at..].iter().all(|&x| x == 0);
        let fill = if zeros { 0xFF } else { 0 };
        let mut z = b.to_vec();
        z[at..].fill(fill);
        out.push((format!("{fill:#04x} from {at}"), z));
        for mask in [0x01, 0xFF] {
            let mut f = b.to_vec();
            f[at] ^= mask;
            out.push((format!("byte {at} ^ {mask:#04x}"), f));
        }
    }
    out
}

/// A read-only open of `fs` with `path` holding `b` gives `want`.
fn check_sweep(fs: &SimFs, path: &Path, what: &str, b: &[u8], want: Twin, bad: &mut Vec<String>) {
    let f = fs.fork();
    install(&f, path, b);
    match outcome(&f, ro_opts()) {
        Ok(t) if same(t, want) => {}
        got => bad.push(format!("{what}: {got:?}, want {want:?}")),
    }
}

/// The reverse mistake: a torn or rotten tail of this version is never a newer
/// store, and gives what [`tail_model`] says.
#[test]
fn a_damaged_tail_is_never_a_newer_store() {
    let fs = build(false);
    let (path, clean) = segment(&fs, 1);
    let mut bad = Vec::new();
    for (what, b) in damages(&clean, 0..clean.len()) {
        check_sweep(&fs, &path, &what, &b, tail_model(&clean, &b), &mut bad);
    }
    report(&bad);
}

/// A newer record, or a newer segment's header, that is itself cut or
/// rotten is not authentic: a tear, or garbage.
#[test]
fn a_damaged_newer_tail_is_a_tear() {
    let fs = build(false);
    let mut bad = Vec::new();
    let (path, mut b) = segment(&fs, 1);
    let (at, end) = wal_records(&b)[4];
    b[at + 0x04] = 3;
    seal_segment(&path, &mut b);
    for (what, d) in damages(&b, at..end) {
        let what = format!("version 3 record: {what}");
        check_sweep(&fs, &path, &what, &d, Twin::Opens(ALL - 1), &mut bad);
    }
    let (path, h) = extra_segment(&fs, state(&arc(&fs), dir()).next_file, 3);
    for (what, d) in damages(&h, 0..h.len()) {
        let what = format!("version 3 segment: {what}");
        check_sweep(&fs, &path, &what, &d, Twin::Opens(ALL), &mut bad);
    }
    report(&bad);
}
