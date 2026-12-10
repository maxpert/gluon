//! Slice 004 (manifest): tests for the maintainer's decisions on the red
//! commit (`the design notes`, "maintainer decisions"),
//! plus the implementer's own decisions. The frozen criteria tests are in
//! `tests/manifest_crash.rs`.
//!
//! - Decision 2: strict header fields.
//! - Decision 3: the pinned snapshot encoding (golden bytes).
//! - Decision 4: a stale `CURRENT.tmp` and a reused manifest number.
//! - Decision 5: replay validation, and the writer refusing edits that
//!   replay would reject.
//! - Decision 6: the install's operation order, observed through a
//!   recording `Fs` (the `sync_dir` before the `CURRENT` rename included).
//! - Implementer decisions: torn-tail classification and the snapshot
//!   record being mandatory.
//!
//! The file-format helpers below are written from P4, independent of
//! `manifest.rs`.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::manifest::{ManifestWriter, TableMeta, VersionEdit, VersionState, recover};

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
const HDR: usize = 64;
const FRAME: usize = 16;

// ---------------------------------------------------------------------------
// Spec encoder (P4).
// ---------------------------------------------------------------------------

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn xxh3_parts(parts: &[&[u8]], seed: u64) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::with_seed(seed);
    for p in parts {
        h.update(p);
    }
    h.digest()
}

fn put_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_bytes(out: &mut Vec<u8>, b: &[u8]) {
    let mut v = b.len() as u64;
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
    out.extend_from_slice(b);
}

fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[derive(Debug, Clone)]
enum Tag {
    LogNumber(u64),
    NextFile(u64),
    LastSeq(Seq),
    Add(u8, TableMeta),
    Remove(u8, u64),
}

use Tag::{Add, LastSeq, LogNumber, NextFile, Remove};

fn meta(number: u64, smallest: &[u8], largest: &[u8]) -> TableMeta {
    TableMeta {
        number,
        size: 1000 + number,
        smallest: smallest.to_vec(),
        largest: largest.to_vec(),
        min_seq: 1,
        max_seq: 2,
        entries: 3,
    }
}

fn payload(tags: &[Tag]) -> Vec<u8> {
    let mut p = Vec::new();
    for t in tags {
        match t {
            LogNumber(v) => {
                p.push(1);
                put_u64(&mut p, *v);
            }
            NextFile(v) => {
                p.push(2);
                put_u64(&mut p, *v);
            }
            LastSeq(v) => {
                p.push(3);
                put_u64(&mut p, *v);
            }
            Add(level, m) => {
                p.push(4);
                p.push(*level);
                put_u64(&mut p, m.number);
                put_u64(&mut p, m.size);
                put_bytes(&mut p, &m.smallest);
                put_bytes(&mut p, &m.largest);
                put_u64(&mut p, m.min_seq);
                put_u64(&mut p, m.max_seq);
                put_u64(&mut p, m.entries);
            }
            Remove(level, n) => {
                p.push(5);
                p.push(*level);
                put_u64(&mut p, *n);
            }
        }
    }
    p
}

/// A header with arbitrary bytes 0x00..0x38 and a correct checksum.
fn header_from(body: [u8; 0x38]) -> Vec<u8> {
    let mut h = body.to_vec();
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

fn header_body(number: u64) -> [u8; 0x38] {
    let mut b = [0u8; 0x38];
    b[..8].copy_from_slice(b"GLUONMAN");
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[0x10..0x18].copy_from_slice(&number.to_le_bytes());
    b
}

fn header_bytes(number: u64) -> Vec<u8> {
    header_from(header_body(number))
}

fn record_raw(rtype: u8, zeros: [u8; 3], payload: &[u8], prev: u64) -> (Vec<u8>, u64) {
    let len = u32::try_from(payload.len()).unwrap().to_le_bytes();
    let ck = xxh3_parts(&[&len, &[rtype], payload], prev);
    let mut r = len.to_vec();
    r.push(rtype);
    r.extend_from_slice(&zeros);
    put_u64(&mut r, ck);
    r.extend_from_slice(payload);
    (r, ck)
}

/// `header` then one type-1 record per edit; returns the bytes and the start
/// of each record.
fn manifest_with_header(header: Vec<u8>, edits: &[Vec<Tag>]) -> (Vec<u8>, Vec<usize>) {
    let mut bytes = header;
    let mut prev = get_u64(&bytes, 0x38);
    let mut starts = Vec::new();
    for e in edits {
        let (r, ck) = record_raw(1, [0; 3], &payload(e), prev);
        starts.push(bytes.len());
        bytes.extend_from_slice(&r);
        prev = ck;
    }
    (bytes, starts)
}

fn manifest(number: u64, edits: &[Vec<Tag>]) -> (Vec<u8>, Vec<usize>) {
    manifest_with_header(header_bytes(number), edits)
}

fn current_bytes(number: u64) -> Vec<u8> {
    let line = format!("MANIFEST-{number:016x}\n");
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

// ---------------------------------------------------------------------------
// File-system helpers.
// ---------------------------------------------------------------------------

fn dir() -> &'static Path {
    Path::new("/db")
}

fn path(name: &str) -> PathBuf {
    dir().join(name)
}

fn manifest_name(n: u64) -> String {
    format!("MANIFEST-{n:016x}")
}

fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(dir()).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs
}

fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A file system holding exactly `files` (name, bytes), all durable.
fn build(files: &[(String, Vec<u8>)]) -> SimFs {
    let fs = new_fs();
    for (name, bytes) in files {
        let mut f = fs.create(&path(name)).unwrap();
        if !bytes.is_empty() {
            f.append(bytes).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(dir()).unwrap();
    fs
}

fn build_store(number: u64, bytes: &[u8]) -> SimFs {
    build(&[
        (manifest_name(number), bytes.to_vec()),
        ("CURRENT".to_owned(), current_bytes(number)),
    ])
}

fn dir_image(fs: &SimFs) -> BTreeMap<String, Vec<u8>> {
    fs.list(dir())
        .unwrap()
        .into_iter()
        .map(|n| {
            let d = fs.read_all(&path(&n)).unwrap();
            (n, d)
        })
        .collect()
}

fn recover_fs(fs: &SimFs) -> gluon_storage::Result<VersionState> {
    recover(&dynfs(fs), dir())
}

fn expect_corruption_untouched(fs: &SimFs, ctx: &str) {
    let before = dir_image(fs);
    let r = recover_fs(fs);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{ctx}: expected Corruption, got {r:?}"
    );
    assert!(
        dir_image(fs) == before,
        "{ctx}: recovery changed the directory"
    );
}

fn edit_of(tags: &[Tag]) -> VersionEdit {
    let mut e = VersionEdit::new();
    for t in tags {
        match t {
            LogNumber(v) => e.log_number(*v),
            NextFile(v) => e.next_file(*v),
            LastSeq(v) => e.last_seq(*v),
            Add(l, m) => e.add_table(*l, m.clone()),
            Remove(l, n) => e.remove_table(*l, *n),
        };
    }
    e
}

/// The set of `(level, number)` in a state, plus its scalars.
fn summary(v: &VersionState) -> (Vec<(usize, u64)>, u64, u64, Seq) {
    let mut t: Vec<(usize, u64)> = v
        .levels
        .iter()
        .enumerate()
        .flat_map(|(l, ts)| ts.iter().map(move |m| (l, m.number)))
        .collect();
    t.sort_unstable();
    (t, v.log_number, v.next_file, v.last_seq)
}

/// A small valid snapshot: tables 5 (L0) and 6 (L1), next_file 0x20.
fn base_snapshot() -> Vec<Tag> {
    vec![
        LogNumber(3),
        NextFile(0x20),
        LastSeq(100),
        Add(0, meta(5, b"apple", b"pear")),
        Add(1, meta(6, b"", &[0xFF; 8])),
    ]
}

// ---------------------------------------------------------------------------
// Decision 2: strict header.
// ---------------------------------------------------------------------------

#[test]
fn header_nonzero_flags_is_corruption() {
    for flags in [1u32, 0x8000_0000, u32::MAX] {
        let mut body = header_body(9);
        body[12..16].copy_from_slice(&flags.to_le_bytes());
        let (m, _) = manifest_with_header(header_from(body), &[base_snapshot()]);
        expect_corruption_untouched(&build_store(9, &m), &format!("flags {flags:#x}"));
    }
}

#[test]
fn header_nonzero_reserved_byte_is_corruption() {
    for at in 0x18..0x38 {
        for v in [0x01u8, 0x80, 0xFF] {
            let mut body = header_body(9);
            body[at] = v;
            let (m, _) = manifest_with_header(header_from(body), &[base_snapshot()]);
            expect_corruption_untouched(
                &build_store(9, &m),
                &format!("reserved byte {at:#x} = {v:#x}"),
            );
        }
    }
}

#[test]
fn header_number_differing_from_current_is_corruption() {
    // The manifest file is named for 9 and CURRENT names 9, but its header
    // says 8 (or 10): a renamed or misplaced file.
    for header_number in [8u64, 10, 0, u64::MAX] {
        let (m, _) = manifest(header_number, &[base_snapshot()]);
        expect_corruption_untouched(
            &build_store(9, &m),
            &format!("header number {header_number} under CURRENT 9"),
        );
    }
    // Control: the same bytes with a matching header recover.
    let (m, _) = manifest(9, &[base_snapshot()]);
    recover_fs(&build_store(9, &m)).unwrap();
}

// ---------------------------------------------------------------------------
// Decision 3: pinned snapshot encoding.
// ---------------------------------------------------------------------------

/// Tables given in the order the engine holds them (L0 newest first, L1+
/// by smallest key), with an empty level in between and empty trailing
/// levels.
fn unsorted_snapshot() -> VersionState {
    VersionState {
        levels: vec![
            vec![meta(0x12, b"k", b"q"), meta(0x10, b"a", b"z")],
            vec![],
            vec![meta(0x15, b"a", b"c"), meta(0x11, b"m", b"p")],
            vec![],
            vec![],
        ],
        log_number: 7,
        next_file: 0x30,
        last_seq: 500,
    }
}

/// The pinned tag order for `unsorted_snapshot`.
fn pinned_tags() -> Vec<Tag> {
    vec![
        LogNumber(7),
        NextFile(0x30),
        LastSeq(500),
        Add(0, meta(0x10, b"a", b"z")),
        Add(0, meta(0x12, b"k", b"q")),
        Add(2, meta(0x11, b"m", b"p")),
        Add(2, meta(0x15, b"a", b"c")),
    ]
}

/// XXH3-64 (seed 0) of the whole manifest `create` writes for
/// `unsorted_snapshot` as number 0x31.
const PINNED_SNAPSHOT_FILE_XXH3: u64 = 0x60e4_df41_eb78_742c;

#[test]
fn snapshot_encoding_is_pinned() {
    let fs = new_fs();
    ManifestWriter::create(&dynfs(&fs), dir(), 0x31, &unsorted_snapshot()).unwrap();
    let file = fs.read_all(&path(&manifest_name(0x31))).unwrap();

    // Exactly one record, holding exactly the pinned tags.
    let (want, _) = manifest(0x31, &[pinned_tags()]);
    assert_eq!(file, want, "snapshot manifest bytes");

    // The payload, spelled out, so the pin does not rest on the encoder.
    let p = &file[HDR + FRAME..];
    let mut expect = vec![1, 7, 0, 0, 0, 0, 0, 0, 0, 2, 0x30, 0, 0, 0, 0, 0, 0, 0, 3];
    expect.extend_from_slice(&500u64.to_le_bytes());
    for (level, n, s, l) in [
        (0u8, 0x10u64, b"a", b"z"),
        (0, 0x12, b"k", b"q"),
        (2, 0x11, b"m", b"p"),
        (2, 0x15, b"a", b"c"),
    ] {
        expect.extend_from_slice(&[4, level]);
        expect.extend_from_slice(&n.to_le_bytes());
        expect.extend_from_slice(&(1000 + n).to_le_bytes());
        expect.extend_from_slice(&[1, s[0], 1, l[0]]);
        expect.extend_from_slice(&1u64.to_le_bytes());
        expect.extend_from_slice(&2u64.to_le_bytes());
        expect.extend_from_slice(&3u64.to_le_bytes());
    }
    assert_eq!(p, &expect[..], "snapshot payload");
    assert_eq!(
        u32::from_le_bytes(file[HDR..HDR + 4].try_into().unwrap()) as usize,
        expect.len()
    );

    assert_eq!(
        xxh3(&file, 0),
        PINNED_SNAPSHOT_FILE_XXH3,
        "pinned snapshot fingerprint changed: {:#018x}",
        xxh3(&file, 0)
    );
}

/// The same version in any table order, or with extra empty levels, writes
/// the same bytes.
#[test]
fn snapshot_bytes_do_not_depend_on_input_order() {
    let a = unsorted_snapshot();
    let mut b = a.clone();
    for l in &mut b.levels {
        l.reverse();
    }
    b.levels.truncate(3);
    let mut c = a.clone();
    c.levels.extend(std::iter::repeat_n(Vec::new(), 10));
    c.levels[0].swap(0, 1);
    let bytes: Vec<Vec<u8>> = [a, b, c]
        .iter()
        .map(|v| {
            let fs = new_fs();
            ManifestWriter::create(&dynfs(&fs), dir(), 0x31, v).unwrap();
            fs.read_all(&path(&manifest_name(0x31))).unwrap()
        })
        .collect();
    assert_eq!(bytes[0], bytes[1]);
    assert_eq!(bytes[0], bytes[2]);
}

/// Recovery hands back L0 newest first and L1+ by smallest key, with no
/// empty trailing levels.
#[test]
fn recovered_level_order() {
    let fs = new_fs();
    ManifestWriter::create(&dynfs(&fs), dir(), 0x31, &unsorted_snapshot()).unwrap();
    let v = recover_fs(&fs).unwrap();
    let numbers: Vec<Vec<u64>> = v
        .levels
        .iter()
        .map(|l| l.iter().map(|m| m.number).collect())
        .collect();
    assert_eq!(numbers, vec![vec![0x12, 0x10], vec![], vec![0x15, 0x11]]);
}

// ---------------------------------------------------------------------------
// Decision 4: stale files.
// ---------------------------------------------------------------------------

fn old_store() -> SimFs {
    let (m, _) = manifest(1, &[base_snapshot()]);
    build_store(1, &m)
}

#[test]
fn create_replaces_a_stale_current_tmp() {
    let stale: [(&str, Vec<u8>); 3] = [
        ("garbage", b"not a CURRENT file".to_vec()),
        ("naming an old manifest", current_bytes(1)),
        ("empty", Vec::new()),
    ];
    for (what, bytes) in stale {
        let fs = old_store();
        let mut f = fs.create(&path("CURRENT.tmp")).unwrap();
        if !bytes.is_empty() {
            f.append(&bytes).unwrap();
        }
        f.sync().unwrap();
        fs.sync_dir(dir()).unwrap();

        let snap = VersionState {
            next_file: 0x40,
            ..VersionState::default()
        };
        ManifestWriter::create(&dynfs(&fs), dir(), 0x30, &snap)
            .unwrap_or_else(|e| panic!("{what}: create over a stale CURRENT.tmp: {e}"));
        assert!(!fs.exists(&path("CURRENT.tmp")), "{what}: CURRENT.tmp left");
        assert_eq!(fs.read_all(&path("CURRENT")).unwrap(), current_bytes(0x30));
        for kind in [CrashKind::Process, CrashKind::PowerLoss] {
            let img = fs.crash(kind, &mut SimRng::new(3));
            assert_eq!(recover_fs(&img).unwrap(), snap, "{what}: {kind:?}");
        }
    }
}

/// A power cut at every operation of an install over a stale `CURRENT.tmp`
/// recovers the old state or the new one.
#[test]
fn stale_current_tmp_power_cut_at_every_op() {
    let setup = || {
        let fs = old_store();
        let mut f = fs.create(&path("CURRENT.tmp")).unwrap();
        f.append(&current_bytes(0x77)).unwrap();
        f.sync().unwrap();
        fs.sync_dir(dir()).unwrap();
        fs
    };
    let old = recover_fs(&setup()).unwrap();
    let new = VersionState {
        next_file: 0x40,
        last_seq: 9,
        ..VersionState::default()
    };
    let total = {
        let fs = setup();
        let start = fs.mutating_ops();
        ManifestWriter::create(&dynfs(&fs), dir(), 0x30, &new).unwrap();
        fs.mutating_ops() - start
    };
    for cut in 0..=total {
        for seed in 0..8 {
            for kind in [CrashKind::Process, CrashKind::PowerLoss] {
                let fs = setup();
                fs.cut_power_after(cut);
                let acked = ManifestWriter::create(&dynfs(&fs), dir(), 0x30, &new).is_ok();
                assert_eq!(acked, cut >= total);
                let img = fs.crash(kind, &mut SimRng::new(seed));
                let got = recover_fs(&img).unwrap_or_else(|e| panic!("cut {cut} {kind:?}: {e}"));
                if acked {
                    assert_eq!(got, new, "cut {cut} {kind:?} seed {seed}");
                } else {
                    assert!(got == old || got == new, "cut {cut} {kind:?} seed {seed}");
                }
            }
        }
    }
}

/// `create` never reuses a manifest number: an existing file of that number
/// (say, left by a crashed install) makes it fail before `CURRENT` moves.
#[test]
fn create_with_an_existing_number_fails_and_keeps_current() {
    let fs = old_store();
    let before = recover_fs(&fs).unwrap();
    let mut f = fs.create(&path(&manifest_name(0x30))).unwrap();
    f.append(b"left by a crashed install").unwrap();
    f.sync().unwrap();
    fs.sync_dir(dir()).unwrap();
    assert!(ManifestWriter::create(&dynfs(&fs), dir(), 0x30, &VersionState::default()).is_err());
    assert_eq!(fs.read_all(&path("CURRENT")).unwrap(), current_bytes(1));
    assert_eq!(recover_fs(&fs).unwrap(), before);
}

// ---------------------------------------------------------------------------
// Decision 5: replay validation.
// ---------------------------------------------------------------------------

/// Edits that replay rejects, after `base_snapshot` (tables 5 at L0 and 6
/// at L1, `last_seq` 100).
fn invalid_edits() -> Vec<(&'static str, Vec<Tag>)> {
    vec![
        ("RemoveTable of a missing table", vec![Remove(0, 7)]),
        ("RemoveTable at the wrong level", vec![Remove(1, 5)]),
        ("RemoveTable twice", vec![Remove(0, 5), Remove(0, 5)]),
        (
            "AddTable of an existing number, same level",
            vec![Add(0, meta(5, b"x", b"y"))],
        ),
        (
            "AddTable of an existing number, other level",
            vec![Add(3, meta(6, b"x", b"y"))],
        ),
        (
            "AddTable of one number twice in an edit",
            vec![Add(2, meta(9, b"x", b"y")), Add(3, meta(9, b"x", b"y"))],
        ),
        ("last_seq backwards", vec![LastSeq(99)]),
        (
            "last_seq backwards at the end of an edit",
            vec![LastSeq(300), LastSeq(50)],
        ),
    ]
}

#[test]
fn invalid_edit_is_corruption_on_replay() {
    for (what, bad) in invalid_edits() {
        // Mid-file and as the final record: its checksum is valid, so it is
        // never taken for a torn tail.
        for last in [false, true] {
            let mut edits = vec![base_snapshot(), vec![LogNumber(4)], bad.clone()];
            if !last {
                edits.push(vec![LogNumber(5)]);
            }
            let (m, _) = manifest(9, &edits);
            expect_corruption_untouched(&build_store(9, &m), &format!("{what}, final: {last}"));
        }
    }
}

#[test]
fn duplicate_table_in_the_snapshot_record_is_corruption() {
    let mut snap = base_snapshot();
    snap.push(Add(2, meta(5, b"q", b"r")));
    let (m, _) = manifest(9, &[snap]);
    expect_corruption_untouched(&build_store(9, &m), "duplicate in snapshot");
}

/// The valid neighbours of the rejected edits: a move (remove, then add the
/// same number elsewhere), re-adding a number removed earlier in the edit,
/// and `last_seq` dipping inside an edit but not across it.
#[test]
fn valid_edits_near_the_rules_replay() {
    let edits = vec![
        base_snapshot(),
        vec![Remove(0, 5), Add(1, meta(5, b"apple", b"pear"))],
        vec![LastSeq(50), LastSeq(100)],
        vec![Remove(1, 6), Add(1, meta(6, b"", &[0xFF; 8]))],
        vec![LastSeq(100)],
    ];
    let (m, _) = manifest(9, &edits);
    let v = recover_fs(&build_store(9, &m)).unwrap();
    assert_eq!(summary(&v), (vec![(1, 5), (1, 6)], 3, 0x20, 100));
}

/// The writer refuses an edit that replay would reject: `InvalidArgument`,
/// nothing written, the writer still usable.
#[test]
fn writer_refuses_invalid_edits() {
    for (what, bad) in invalid_edits() {
        let fs = new_fs();
        let snap = VersionState {
            levels: vec![
                vec![meta(5, b"apple", b"pear")],
                vec![meta(6, b"", &[0xFF; 8])],
            ],
            log_number: 3,
            next_file: 0x20,
            last_seq: 100,
        };
        let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap).unwrap();
        w.append(&edit_of(&[LogNumber(4)])).unwrap();
        let file = path(&manifest_name(9));
        let len = fs.read_all(&file).unwrap().len();
        match w.append(&edit_of(&bad)) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!("{what}: expected InvalidArgument, got {r:?}"),
        }
        assert_eq!(
            fs.read_all(&file).unwrap().len(),
            len,
            "{what}: bytes written"
        );
        w.append(&edit_of(&[LogNumber(5)]))
            .unwrap_or_else(|e| panic!("{what}: writer unusable after a refused edit: {e}"));
        let v = recover_fs(&fs).unwrap();
        assert_eq!(summary(&v), (vec![(0, 5), (1, 6)], 5, 0x20, 100), "{what}");
    }
}

/// A snapshot listing one table number twice (at any levels) is
/// `InvalidArgument`, and nothing is written.
#[test]
fn create_refuses_a_snapshot_with_duplicate_numbers() {
    for levels in [
        vec![vec![meta(5, b"a", b"b"), meta(5, b"c", b"d")]],
        vec![vec![meta(5, b"a", b"b")], vec![], vec![meta(5, b"c", b"d")]],
    ] {
        let fs = old_store();
        let before = dir_image(&fs);
        let snap = VersionState {
            levels,
            next_file: 0x10,
            ..VersionState::default()
        };
        match ManifestWriter::create(&dynfs(&fs), dir(), 0x30, &snap) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!("expected InvalidArgument, got {:?}", r.map(|w| w.number())),
        }
        assert!(dir_image(&fs) == before, "create wrote something");
    }
}

#[test]
fn create_refuses_tables_above_level_255() {
    let fs = new_fs();
    let mut levels = vec![Vec::new(); 257];
    levels[256].push(meta(5, b"a", b"b"));
    let snap = VersionState {
        levels,
        ..VersionState::default()
    };
    assert!(matches!(
        ManifestWriter::create(&dynfs(&fs), dir(), 1, &snap),
        Err(Error::InvalidArgument(_))
    ));
    assert!(fs.list(dir()).unwrap().is_empty());
    // Level 255 itself is fine.
    let mut levels = vec![Vec::new(); 256];
    levels[255].push(meta(5, b"a", b"b"));
    let snap = VersionState {
        levels,
        next_file: 6,
        ..VersionState::default()
    };
    ManifestWriter::create(&dynfs(&fs), dir(), 1, &snap).unwrap();
    assert_eq!(recover_fs(&fs).unwrap(), snap);
}

// ---------------------------------------------------------------------------
// Decision 6: install operation order, through a recording Fs.
// ---------------------------------------------------------------------------

type Log = Arc<Mutex<Vec<String>>>;

fn name(p: &Path) -> String {
    p.file_name().unwrap().to_str().unwrap().to_owned()
}

#[derive(Debug)]
struct RecordingFs {
    inner: SimFs,
    log: Log,
}

#[derive(Debug)]
struct RecordingFile {
    inner: Box<dyn WritableFile>,
    name: String,
    log: Log,
}

impl RecordingFs {
    fn push(&self, s: String) {
        self.log.lock().unwrap().push(s);
    }
}

impl WritableFile for RecordingFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.log
            .lock()
            .unwrap()
            .push(format!("append {}", self.name));
        self.inner.append(data)
    }
    fn sync(&mut self) -> io::Result<()> {
        self.log.lock().unwrap().push(format!("sync {}", self.name));
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for RecordingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.push(format!("create_dir_all {}", path.display()));
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.push(format!("create {}", name(path)));
        Ok(Box::new(RecordingFile {
            inner: self.inner.create(path)?,
            name: name(path),
            log: self.log.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.push(format!("rename {} {}", name(from), name(to)));
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.push(format!("remove {}", name(path)));
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.push(format!("sync_dir {}", dir.display()));
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
}

/// The operations `create` performs, in order.
fn recorded_install(fs: SimFs, number: u64) -> Vec<String> {
    let log = Log::default();
    let rec: Arc<dyn Fs> = Arc::new(RecordingFs {
        inner: fs,
        log: log.clone(),
    });
    ManifestWriter::create(&rec, dir(), number, &unsorted_snapshot()).unwrap();
    log.lock().unwrap().clone()
}

/// D-B5 and the `CURRENT` swap: the manifest is synced and its directory
/// entry synced before `CURRENT.tmp` exists; `CURRENT.tmp` is synced before
/// the rename; the directory is synced after it.
#[test]
fn install_operation_order() {
    let m = manifest_name(0x31);
    let want = [
        format!("create {m}"),
        format!("append {m}"),
        format!("sync {m}"),
        "sync_dir /db".to_owned(),
        "create CURRENT.tmp".to_owned(),
        "append CURRENT.tmp".to_owned(),
        "sync CURRENT.tmp".to_owned(),
        "rename CURRENT.tmp CURRENT".to_owned(),
        "sync_dir /db".to_owned(),
    ];
    let ops = recorded_install(new_fs(), 0x31);
    assert_eq!(ops, want);

    // Over a stale CURRENT.tmp: removed first, then the same protocol.
    let fs = old_store();
    let mut f = fs.create(&path("CURRENT.tmp")).unwrap();
    f.append(b"stale").unwrap();
    f.sync().unwrap();
    let ops = recorded_install(fs, 0x31);
    assert_eq!(ops[0], "remove CURRENT.tmp");
    assert_eq!(ops[1..], want);
}

/// An append is one write of the whole record, then one sync.
#[test]
fn append_is_one_write_then_one_sync() {
    let log = Log::default();
    let rec: Arc<dyn Fs> = Arc::new(RecordingFs {
        inner: new_fs(),
        log: log.clone(),
    });
    let mut w = ManifestWriter::create(&rec, dir(), 0x31, &unsorted_snapshot()).unwrap();
    log.lock().unwrap().clear();
    w.append(&edit_of(&[LogNumber(8), Add(5, meta(0x40, b"a", b"b"))]))
        .unwrap();
    let m = manifest_name(0x31);
    assert_eq!(
        *log.lock().unwrap(),
        vec![format!("append {m}"), format!("sync {m}")]
    );
}

// ---------------------------------------------------------------------------
// Implementer decisions: torn tail versus damage; the snapshot record.
// ---------------------------------------------------------------------------

/// A snapshot and three edits; the last spans several 512-byte sectors.
fn tail_fixture() -> (Vec<u8>, Vec<usize>) {
    manifest(
        9,
        &[
            base_snapshot(),
            vec![LogNumber(4)],
            vec![LastSeq(200)],
            vec![Add(3, meta(0x10, &[0x41; 1500], &[0x42; 1500]))],
        ],
    )
}

/// A torn final record whose first sector was lost (reads as zeros) while
/// later sectors survived is a torn tail, not corruption.
#[test]
fn torn_tail_with_zeroed_frame_recovers_the_earlier_edits() {
    let (m, starts) = tail_fixture();
    let last = starts[3];
    for zeroed in [FRAME, 8, 512, 1024] {
        let mut b = m.clone();
        let hi = (last + zeroed).min(b.len());
        b[last..hi].fill(0);
        let v = recover_fs(&build_store(9, &b))
            .unwrap_or_else(|e| panic!("zeroed {zeroed} bytes of the tail: {e}"));
        assert_eq!(summary(&v), (vec![(0, 5), (1, 6)], 4, 0x20, 200));
    }
    // Zero-filled sectors in the middle of the final record, and a tail cut
    // short after them.
    let mut b = m.clone();
    b[last + 600..last + 1200].fill(0);
    b.truncate(last + 2000);
    let v = recover_fs(&build_store(9, &b)).unwrap();
    assert_eq!(summary(&v).3, 200);
}

/// Zeroing a whole record that is not the last (a lost synced sector) is
/// damage, since valid records follow it: the two after it chain to each
/// other. (A destroyed record directly before the final one is the
/// documented blind spot: it reads as a torn tail.)
#[test]
fn zeroed_record_before_the_tail_is_corruption() {
    let (m, starts) = tail_fixture();
    let mut b = m.clone();
    b[starts[1]..starts[2]].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "record 1 zeroed");
    let mut b = m.clone();
    b[starts[1]..starts[1] + FRAME].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "frame of record 1 zeroed");
}

/// A final record with a valid checksum is never a torn tail: a bad type or
/// non-zero reserved bytes there is corruption.
#[test]
fn final_record_with_valid_checksum_but_bad_frame_is_corruption() {
    let (base, _) = manifest(9, &[base_snapshot()]);
    // The snapshot record's checksum, from its frame.
    let prev = get_u64(&base, HDR + 8);
    let p = payload(&[LogNumber(4)]);
    for (what, rtype, zeros) in [
        ("type 2", 2u8, [0u8; 3]),
        ("type 0", 0, [0; 3]),
        ("reserved byte 1", 1, [1, 0, 0]),
        ("reserved byte 3", 1, [0, 0, 0x80]),
    ] {
        let (r, _) = record_raw(rtype, zeros, &p, prev);
        let mut b = base.clone();
        b.extend_from_slice(&r);
        expect_corruption_untouched(&build_store(9, &b), what);
    }
}

/// A manifest without an intact snapshot record is corruption: `create`
/// never installs one, and recovering it as empty would orphan every table.
#[test]
fn manifest_without_a_snapshot_record_is_corruption() {
    let h = header_bytes(9);
    expect_corruption_untouched(&build_store(9, &h), "header only");
    let (m, starts) = manifest(9, &[base_snapshot(), vec![LogNumber(4)]]);
    expect_corruption_untouched(&build_store(9, &m[..starts[1] - 1]), "torn snapshot");
    let mut b = m.clone();
    b[starts[0]..starts[1]].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "zeroed snapshot");
}

/// Hex in `CURRENT` must be lowercase; the uppercase form of a valid
/// `CURRENT` is corruption.
#[test]
fn uppercase_current_is_corruption() {
    let (m, _) = manifest(0xab, &[base_snapshot()]);
    let cur = String::from_utf8(current_bytes(0xab)).unwrap();
    let upper = cur.replace("MANIFEST-", "").to_uppercase();
    let fs = build(&[
        (manifest_name(0xab), m.clone()),
        (
            "CURRENT".to_owned(),
            format!("MANIFEST-{upper}").into_bytes(),
        ),
    ]);
    expect_corruption_untouched(&fs, "uppercase CURRENT");
    // Control.
    recover_fs(&build_store(0xab, &m)).unwrap();
}
