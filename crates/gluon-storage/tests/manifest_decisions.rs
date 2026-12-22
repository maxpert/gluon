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
//! - Review round 1 (frame v1, decision 7): the boundary of rule (a), records
//!   under another nonce, maintainer readings 1 and 3 (an authentic but
//!   wrong frame; the `SimFs` nonce counter), and the fail-closed default of
//!   `Fs::sync_file`.
//! - Review round 2 (rulings 12 and 13): writer and replay agree across
//!   separate appends, and the simplified, strictly linear rule (b).
//!
//! The file-format helpers below are written from P4 and frame v1 (review
//! round 1, decision 7), independent of `manifest.rs`.
//!
//! Slice 039 re-baseline (design 03 §11.1): every snapshot starts with tag
//! 6 `Identity`, tables are tag 7 `AddTable2` (whole 4 KiB pages, a nonce,
//! the writer's uuid and shard), and the pinned snapshot bytes and
//! fingerprint follow.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::manifest::{
    Identity, ManifestWriter, TableMeta, VersionEdit, VersionState, recover,
};

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
const HDR: usize = 64;
/// Frame v1: `u32 len, u8 type, 3 zero bytes, u64 index, u64 hcheck,
/// u64 pcheck`.
const FRAME: usize = 32;
/// The nonce of hand-built manifests.
const NONCE: u64 = 0x6465_6369_7369_6f6e;

// ---------------------------------------------------------------------------
// Spec encoder (P4).
// ---------------------------------------------------------------------------

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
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
    /// Tag 7 `AddTable2` (slice 039).
    Add(u8, TableMeta),
    Remove(u8, u64),
    /// Tag 6 `Identity` (slice 039).
    Ident(Identity),
}

use Tag::{Add, Ident, LastSeq, LogNumber, NextFile, Remove};

/// The identity of the fixed manifests (slice 039).
const IDENT: Identity = Identity {
    store_uuid: *b"manifest-decide!",
    origin_shard: 0,
    writer_epoch: 0,
};

fn nonce_of(number: u64) -> u64 {
    number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x6465_6369_6465_2d31
}

/// A table of `1000 + number` pages (slice 039: sizes are whole 4 KiB
/// pages), with a nonce from its number.
fn meta(number: u64, smallest: &[u8], largest: &[u8]) -> TableMeta {
    TableMeta {
        number,
        size: (1000 + number) * 4096,
        smallest: smallest.to_vec(),
        largest: largest.to_vec(),
        min_seq: 1,
        max_seq: 2,
        entries: 3,
        nonce: nonce_of(number),
        store_uuid: IDENT.store_uuid,
        origin_shard: IDENT.origin_shard,
        rd: None,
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
                assert_eq!(m.size % 4096, 0, "fixture: size in whole pages");
                p.push(7);
                p.push(*level);
                put_u64(&mut p, m.number);
                p.extend_from_slice(&u32::try_from(m.size / 4096).unwrap().to_le_bytes());
                put_u64(&mut p, m.nonce);
                p.extend_from_slice(&m.store_uuid);
                p.extend_from_slice(&m.origin_shard.to_le_bytes());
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
            Ident(id) => {
                p.push(6);
                p.extend_from_slice(&id.store_uuid);
                p.extend_from_slice(&id.origin_shard.to_le_bytes());
                p.extend_from_slice(&[0; 4]);
                put_u64(&mut p, id.writer_epoch);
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

fn header_body(number: u64, nonce: u64) -> [u8; 0x38] {
    let mut b = [0u8; 0x38];
    b[..8].copy_from_slice(b"GLUONMAN");
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[0x10..0x18].copy_from_slice(&number.to_le_bytes());
    b[0x18..0x20].copy_from_slice(&nonce.to_le_bytes());
    b
}

fn header_bytes(number: u64) -> Vec<u8> {
    header_from(header_body(number, NONCE))
}

/// A frame-v1 record with arbitrary type, reserved bytes and index; its
/// `hcheck` and `pcheck` are correct for `nonce`.
fn record_raw(rtype: u8, zeros: [u8; 3], index: u64, payload: &[u8], nonce: u64) -> Vec<u8> {
    let mut r = u32::try_from(payload.len()).unwrap().to_le_bytes().to_vec();
    r.push(rtype);
    r.extend_from_slice(&zeros);
    put_u64(&mut r, index);
    let hcheck = xxh3(&r, nonce);
    put_u64(&mut r, hcheck);
    put_u64(&mut r, xxh3(payload, hcheck));
    r.extend_from_slice(payload);
    r
}

/// `header` then one type-1 record per edit, indexed from 0 and hashed with
/// the header's nonce; returns the bytes and the start of each record.
fn manifest_with_header(header: Vec<u8>, edits: &[Vec<Tag>]) -> (Vec<u8>, Vec<usize>) {
    let nonce = get_u64(&header, 0x18);
    let mut bytes = header;
    let mut starts = Vec::new();
    for (i, e) in edits.iter().enumerate() {
        starts.push(bytes.len());
        bytes.extend_from_slice(&record_raw(1, [0; 3], i as u64, &payload(e), nonce));
    }
    (bytes, starts)
}

fn manifest_nonce(number: u64, nonce: u64, edits: &[Vec<Tag>]) -> (Vec<u8>, Vec<usize>) {
    manifest_with_header(header_from(header_body(number, nonce)), edits)
}

fn manifest(number: u64, edits: &[Vec<Tag>]) -> (Vec<u8>, Vec<usize>) {
    manifest_nonce(number, NONCE, edits)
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

/// Slice FMT-A: `fs` is refused as another build's, naming its manifest, and
/// recovery changes nothing.
fn expect_unsupported_untouched(fs: &SimFs, ctx: &str) {
    let before = dir_image(fs);
    match recover_fs(fs) {
        Err(Error::UnsupportedVersion { path, .. }) => assert!(
            path.ends_with("MANIFEST-0000000000000009"),
            "{ctx}: names {}",
            path.display()
        ),
        r => panic!("{ctx}: expected UnsupportedVersion, got {r:?}"),
    }
    assert!(
        dir_image(fs) == before,
        "{ctx}: recovery changed the directory"
    );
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
            Ident(_) => panic!("fixture: the writer writes the Identity itself"),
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
        Ident(IDENT),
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

/// Slice FMT-A: the flags are feature bits a reader must understand.
#[test]
fn header_nonzero_flags_is_unsupported() {
    for flags in [1u32, 0x8000_0000, u32::MAX] {
        let mut body = header_body(9, NONCE);
        body[12..16].copy_from_slice(&flags.to_le_bytes());
        let (m, _) = manifest_with_header(header_from(body), &[base_snapshot()]);
        expect_unsupported_untouched(&build_store(9, &m), &format!("flags {flags:#x}"));
    }
}

/// Bytes 0x24..0x38 must be zero. Slice FMT-A: 0x20..0x24 are bits a reader
/// may ignore (`unsupported_version.rs`).
#[test]
fn header_nonzero_reserved_byte_is_corruption() {
    for at in 0x24..0x38 {
        for v in [0x01u8, 0x80, 0xFF] {
            let mut body = header_body(9, NONCE);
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
        identity: IDENT,
    }
}

/// The pinned tag order for `unsorted_snapshot` (slice 039: `Identity`
/// first).
fn pinned_tags() -> Vec<Tag> {
    vec![
        Ident(IDENT),
        LogNumber(7),
        NextFile(0x30),
        LastSeq(500),
        Add(0, meta(0x10, b"a", b"z")),
        Add(0, meta(0x12, b"k", b"q")),
        Add(2, meta(0x11, b"m", b"p")),
        Add(2, meta(0x15, b"a", b"c")),
    ]
}

/// The nonce `snapshot_encoding_is_pinned` fixes through `Fs::nonce`.
const PINNED_NONCE: u64 = 0x0011_2233_4455_6677;

/// XXH3-64 (seed 0) of the whole manifest `create` writes for
/// `unsorted_snapshot` as number 0x31 under `PINNED_NONCE`.
const PINNED_SNAPSHOT_FILE_XXH3: u64 = 0xb83a_4a78_09c5_7c2a;

#[test]
fn snapshot_encoding_is_pinned() {
    let fs = new_fs();
    let fixed: Arc<dyn Fs> = Arc::new(RecordingFs {
        inner: fs.clone(),
        log: Log::default(),
        nonce: Some(PINNED_NONCE),
    });
    ManifestWriter::create(&fixed, dir(), 0x31, &unsorted_snapshot()).unwrap();
    let file = fs.read_all(&path(&manifest_name(0x31))).unwrap();

    // Exactly one record, holding exactly the pinned tags, under the nonce.
    // The spec encoding is pinned first (slice 039 re-baseline: it holds
    // before the writer does).
    let (want, _) = manifest_nonce(0x31, PINNED_NONCE, &[pinned_tags()]);
    assert_eq!(
        xxh3(&want, 0),
        PINNED_SNAPSHOT_FILE_XXH3,
        "pinned spec fingerprint changed: {:#018x}",
        xxh3(&want, 0)
    );
    assert_eq!(get_u64(&file, 0x18), PINNED_NONCE, "header nonce");
    assert_eq!(file, want, "snapshot manifest bytes");
    // The frame, spelled out: index 0, then the two checksums.
    assert_eq!(
        &file[HDR + 4..HDR + 16],
        &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        get_u64(&file, HDR + 16),
        xxh3(&file[HDR..HDR + 16], PINNED_NONCE)
    );
    assert_eq!(
        get_u64(&file, HDR + 24),
        xxh3(&file[HDR + FRAME..], get_u64(&file, HDR + 16))
    );

    // The payload, spelled out, so the pin does not rest on the encoder.
    // Slice 039: `Identity` first (tag 6), tables as `AddTable2` (tag 7).
    let p = &file[HDR + FRAME..];
    let mut expect = vec![6];
    expect.extend_from_slice(&IDENT.store_uuid);
    expect.extend_from_slice(&[0; 16]);
    expect.extend_from_slice(&[1, 7, 0, 0, 0, 0, 0, 0, 0, 2, 0x30, 0, 0, 0, 0, 0, 0, 0, 3]);
    expect.extend_from_slice(&500u64.to_le_bytes());
    for (level, n, s, l) in [
        (0u8, 0x10u64, b"a", b"z"),
        (0, 0x12, b"k", b"q"),
        (2, 0x11, b"m", b"p"),
        (2, 0x15, b"a", b"c"),
    ] {
        expect.extend_from_slice(&[7, level]);
        expect.extend_from_slice(&n.to_le_bytes());
        expect.extend_from_slice(&(1000 + n as u32).to_le_bytes());
        expect.extend_from_slice(&nonce_of(n).to_le_bytes());
        expect.extend_from_slice(&IDENT.store_uuid);
        expect.extend_from_slice(&0u32.to_le_bytes());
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
            identity: IDENT,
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

/// Records the mutating operations, and optionally fixes the nonce.
#[derive(Debug)]
struct RecordingFs {
    inner: SimFs,
    log: Log,
    nonce: Option<u64>,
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
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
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
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.push(format!("sync_file {}", name(path)));
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.nonce.unwrap_or_else(|| self.inner.nonce())
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

/// The operations `create` performs, in order.
fn recorded_install(fs: SimFs, number: u64) -> Vec<String> {
    let log = Log::default();
    let rec: Arc<dyn Fs> = Arc::new(RecordingFs {
        inner: fs,
        log: log.clone(),
        nonce: None,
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
        nonce: None,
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
            vec![Add(3, meta(0x10, &[0x41; 1024], &[0x42; 1024]))],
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
/// damage, since valid records follow it: the scan of rule (b) finds a later
/// record that verifies with the nonce. (Decision 7's accepted limitation is
/// a destroyed *final* record, which reads as a torn tail.)
#[test]
fn zeroed_record_before_the_tail_is_corruption() {
    let (m, starts) = tail_fixture();
    let mut b = m.clone();
    b[starts[1]..starts[2]].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "record 1 zeroed");
    let mut b = m.clone();
    b[starts[1]..starts[1] + FRAME].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "frame of record 1 zeroed");
    // The record just before the final one: the final record is found.
    let mut b = m.clone();
    b[starts[2]..starts[2] + FRAME].fill(0);
    expect_corruption_untouched(&build_store(9, &b), "frame of record 2 zeroed");
}

/// A final record whose `hcheck` verifies is never a torn tail when its
/// frame is wrong (maintainer reading 1 on the round-1 red): non-zero
/// reserved bytes or an unexpected index there is corruption, and a type
/// other than 1 is another build's (slice FMT-A, ruling 5), even when the
/// payload is cut short: `hcheck` covers the type.
#[test]
fn final_record_with_authentic_but_bad_frame_is_corruption() {
    let (base, _) = manifest(9, &[base_snapshot()]);
    let p = payload(&[LogNumber(4)]);
    for (what, rtype, zeros, index) in [
        ("type 2", 2u8, [0u8; 3], 1u64),
        ("type 0", 0, [0; 3], 1),
        ("reserved byte 1", 1, [1, 0, 0], 1),
        ("reserved byte 3", 1, [0, 0, 0x80], 1),
        ("index 0 again", 1, [0; 3], 0),
        ("index 2, skipping 1", 1, [0; 3], 2),
        ("index u64::MAX", 1, [0; 3], u64::MAX),
    ] {
        let r = record_raw(rtype, zeros, index, &p, NONCE);
        for cut in [0, 1] {
            let mut b = base.clone();
            b.extend_from_slice(&r[..r.len() - cut]);
            let refused = if ["type 2", "type 0"].contains(&what) {
                expect_unsupported_untouched
            } else {
                expect_corruption_untouched
            };
            refused(&build_store(9, &b), &format!("{what}, cut {cut}"));
        }
    }
    // Control: the right frame recovers, and cut short it is a torn tail.
    let r = record_raw(1, [0; 3], 1, &p, NONCE);
    let mut b = base.clone();
    b.extend_from_slice(&r);
    assert_eq!(recover_fs(&build_store(9, &b)).unwrap().log_number, 4);
    b.pop();
    assert_eq!(recover_fs(&build_store(9, &b)).unwrap().log_number, 3);
}

/// Rule (a): an authentic frame whose payload ends exactly at EOF but whose
/// `pcheck` fails is the torn tail (lost sectors inside the payload); one
/// byte after it makes it corruption.
#[test]
fn rule_a_boundary_is_the_end_of_the_file() {
    let (m, starts) = tail_fixture();
    let mut b = m.clone();
    b[starts[3] + FRAME + 600] ^= 1;
    let v = recover_fs(&build_store(9, &b)).unwrap();
    assert_eq!(summary(&v), (vec![(0, 5), (1, 6)], 4, 0x20, 200));
    b.push(0);
    expect_corruption_untouched(&build_store(9, &b), "one byte after a damaged record");
}

/// Records hashed with another nonce than the header's are not authentic:
/// as the tail they read as torn, and in the middle of the file they are
/// damage before intact records.
#[test]
fn records_under_another_nonce_are_not_authentic() {
    let edits = [base_snapshot(), vec![LogNumber(4)], vec![LogNumber(5)]];
    let (m, starts) = manifest(9, &edits);
    let (other, _) = manifest_nonce(9, NONCE ^ 1, &edits);
    // Final record from the other file: torn tail.
    let mut b = m[..starts[2]].to_vec();
    b.extend_from_slice(&other[starts[2]..]);
    assert_eq!(recover_fs(&build_store(9, &b)).unwrap().log_number, 4);
    // Record 1 from the other file, record 2 intact: corruption.
    let mut b = m[..starts[1]].to_vec();
    b.extend_from_slice(&other[starts[1]..starts[2]]);
    b.extend_from_slice(&m[starts[2]..]);
    expect_corruption_untouched(&build_store(9, &b), "record 1 from another nonce");
}

/// The default `Fs::sync_file` fails closed: an `Fs` that does not implement
/// it reports `Unsupported` instead of skipping the sync.
#[test]
fn default_sync_file_is_unsupported() {
    #[derive(Debug)]
    struct Minimal(SimFs);
    impl Fs for Minimal {
        fn create_dir_all(&self, path: &Path) -> io::Result<()> {
            self.0.create_dir_all(path)
        }
        fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
            self.0.create(path)
        }
        fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
            self.0.open(path)
        }
        fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
            self.0.rename(from, to)
        }
        fn remove(&self, path: &Path) -> io::Result<()> {
            self.0.remove(path)
        }
        fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
            self.0.list(dir)
        }
        fn sync_dir(&self, dir: &Path) -> io::Result<()> {
            self.0.sync_dir(dir)
        }
        fn exists(&self, path: &Path) -> bool {
            self.0.exists(path)
        }
        fn nonce(&self) -> u64 {
            self.0.nonce()
        }
        fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
            self.0.lock(path)
        }
    }
    let fs = Minimal(new_fs());
    let mut f = fs.create(&path("x")).unwrap();
    f.append(b"x").unwrap();
    let e = fs.sync_file(&path("x")).unwrap_err();
    assert_eq!(e.kind(), io::ErrorKind::Unsupported);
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

/// The `SimFs` nonce counter (maintainer reading 3 on the round-1 red):
/// clones share it, and a crash image starts again at 0 rather than carrying
/// it over.
#[test]
fn simfs_nonce_counter_is_shared_by_clones_and_reset_by_crash() {
    let fresh: Vec<u64> = {
        let f = SimFs::new();
        (0..3).map(|_| f.nonce()).collect()
    };
    assert_eq!(fresh[0], SimRng::new(0).next_u64());
    let fs = new_fs();
    let clone = fs.clone();
    assert_eq!([fs.nonce(), clone.nonce(), fs.nonce()], fresh[..]);
    for kind in [CrashKind::Process, CrashKind::PowerLoss] {
        let img = fs.crash(kind, &mut SimRng::new(1));
        assert_eq!(img.nonce(), fresh[0], "{kind:?}");
    }
}

// ---------------------------------------------------------------------------
// Review round 2: rulings 12 and 13.
// ---------------------------------------------------------------------------

/// Ruling 13: the writer tracks removals across appends exactly as replay
/// does. Removing a table twice in separate appends is `InvalidArgument`
/// (replay would reject the second), and removing then re-adding it is
/// accepted and replays.
#[test]
fn writer_and_replay_agree_across_separate_appends() {
    let fs = new_fs();
    let snap = VersionState {
        levels: vec![
            vec![meta(5, b"apple", b"pear")],
            vec![meta(6, b"", &[0xFF; 8])],
        ],
        log_number: 3,
        next_file: 0x20,
        last_seq: 100,
        identity: IDENT,
    };
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap).unwrap();
    let file = path(&manifest_name(9));
    w.append(&edit_of(&[Remove(0, 5)])).unwrap();
    let len = fs.read_all(&file).unwrap().len();
    match w.append(&edit_of(&[Remove(0, 5)])) {
        Err(Error::InvalidArgument(_)) => {}
        r => panic!("second RemoveTable of table 5: expected InvalidArgument, got {r:?}"),
    }
    assert_eq!(fs.read_all(&file).unwrap().len(), len, "bytes written");
    let v = recover_fs(&fs).unwrap_or_else(|e| panic!("after remove: {e}"));
    assert_eq!(summary(&v), (vec![(1, 6)], 3, 0x20, 100));

    w.append(&edit_of(&[Add(1, meta(5, b"apple", b"pear"))]))
        .unwrap_or_else(|e| panic!("re-adding a removed table: {e}"));
    w.append(&edit_of(&[Remove(1, 5)]))
        .unwrap_or_else(|e| panic!("removing the re-added table: {e}"));
    w.append(&edit_of(&[Add(2, meta(5, b"apple", b"pear"))]))
        .unwrap_or_else(|e| panic!("re-adding it again: {e}"));
    let v = recover_fs(&fs).unwrap_or_else(|e| panic!("replay: {e}"));
    assert_eq!(summary(&v), (vec![(1, 6), (2, 5)], 3, 0x20, 100));
}

/// Snapshot, then `LogNumber` 4, 5 and 6 (records 0 to 3).
fn small_fixture() -> (Vec<u8>, Vec<usize>) {
    manifest(
        9,
        &[
            base_snapshot(),
            vec![LogNumber(4)],
            vec![LogNumber(5)],
            vec![LogNumber(6)],
        ],
    )
}

/// Ruling 12: after a damaged frame at P, an authentic frame with an index
/// above the expected one proves P was acknowledged, so it is `Corruption`
/// whether or not that frame's payload is intact or fits the file (media
/// damage to P together with a torn append of the next record).
#[test]
fn authentic_later_frame_with_bad_payload_is_corruption() {
    let (m, starts) = small_fixture();
    let mut damaged = m.clone();
    damaged[starts[2]..starts[2] + FRAME].fill(0);
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut b = damaged.clone();
    let last = b.len() - 1;
    b[last] ^= 0x01;
    cases.push(("bad pcheck", b));
    let mut b = damaged.clone();
    b.pop();
    cases.push(("declared length past EOF", b));
    let mut b = damaged.clone();
    b.truncate(starts[3] + FRAME);
    cases.push(("frame only", b));
    let mut b = damaged.clone();
    b.truncate(starts[3] + FRAME);
    b[starts[3]..starts[3] + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    let h = xxh3(&b[starts[3]..starts[3] + 16], NONCE);
    b[starts[3] + 16..starts[3] + 24].copy_from_slice(&h.to_le_bytes());
    cases.push(("authentic frame declaring u32::MAX bytes", b));
    for (what, b) in cases {
        expect_corruption_untouched(&build_store(9, &b), what);
    }
    // Control: the damaged frame with nothing after it is a torn tail.
    damaged.truncate(starts[3]);
    let v = recover_fs(&build_store(9, &damaged)).unwrap();
    assert_eq!(v.log_number, 4);
}

/// Ruling 12: an authentic frame after P whose index is at most the
/// expected one does not count; P is a torn tail.
#[test]
fn authentic_later_frame_with_index_not_above_expected_is_a_torn_tail() {
    let (m, starts) = small_fixture();
    let rec = |i: usize| m[starts[i]..starts.get(i + 1).copied().unwrap_or(m.len())].to_vec();
    let mut damaged = m[..starts[3]].to_vec();
    damaged[starts[2]..starts[2] + FRAME].fill(0);
    let index2 = record_raw(1, [0; 3], 2, &payload(&[LogNumber(5)]), NONCE);
    for (what, tail) in [
        ("a copy of record 0", rec(0)),
        ("a copy of record 1", rec(1)),
        ("a valid record with the expected index 2", index2.clone()),
        ("records 0, 1 and 2", [rec(0), rec(1), index2].concat()),
    ] {
        let mut b = damaged.clone();
        b.extend_from_slice(&tail);
        let v = recover_fs(&build_store(9, &b)).unwrap_or_else(|e| panic!("{what}: {e}"));
        assert_eq!(v.log_number, 4, "{what}");
    }
}

fn time_bound() -> Duration {
    if cfg!(debug_assertions) {
        Duration::from_secs(20)
    } else {
        Duration::from_secs(2)
    }
}

/// Runs `f` on a helper thread, failing as soon as `limit` passes.
fn within<T: Send + 'static>(
    what: &str,
    limit: Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> (T, Duration) {
    let (tx, rx) = mpsc::channel();
    let start = Instant::now();
    thread::spawn(move || {
        let r = f();
        let _ = tx.send((r, start.elapsed()));
    });
    match rx.recv_timeout(limit) {
        Ok(r) => r,
        Err(RecvTimeoutError::Timeout) => panic!("{what}: did not finish within {limit:?}"),
        Err(RecvTimeoutError::Disconnected) => panic!("{what}: panicked"),
    }
}

/// The round-2 quadratic case, built by someone who knows the nonce: a
/// damaged frame at P, then nonce-authentic frames every 32 bytes, each
/// claiming a payload that runs to EOF, with a wrong `pcheck`. With indexes
/// above the expected one this is `Corruption` (ruling 12); with indexes at
/// most the expected one it is a torn tail. Either way, a 4 MiB tail
/// recovers within 2 s in release.
#[test]
fn crafted_authentic_tail_scan_is_linear() {
    const TAIL: usize = 4 << 20;
    let (m, starts) = small_fixture();
    let mut base = m[..starts[3]].to_vec();
    base[starts[2]..starts[2] + FRAME].fill(0);
    let eof = base.len() + TAIL;
    for above in [true, false] {
        let mut b = base.clone();
        let mut k = 0u64;
        while b.len() < eof {
            let q = b.len();
            let len = u32::try_from(eof - q - FRAME).unwrap();
            let index = if above { 3 + k } else { k % 3 };
            let mut f = len.to_le_bytes().to_vec();
            f.extend_from_slice(&[1, 0, 0, 0]);
            f.extend_from_slice(&index.to_le_bytes());
            let h = xxh3(&f, NONCE);
            f.extend_from_slice(&h.to_le_bytes());
            f.extend_from_slice(&(!h).to_le_bytes());
            b.extend_from_slice(&f);
            k += 1;
        }
        assert_eq!(b.len(), eof);
        let fs = build_store(9, &b);
        let ctx = format!("authentic {TAIL}-byte tail, indexes above expected: {above}");
        let (r, took) = within(&ctx, time_bound(), move || recover_fs(&fs));
        if above {
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{ctx}: expected Corruption, got {r:?} after {took:?}"
            );
        } else {
            let v = r.unwrap_or_else(|e| panic!("{ctx}: {e} after {took:?}"));
            assert_eq!(v.log_number, 4, "{ctx}");
        }
    }
}
