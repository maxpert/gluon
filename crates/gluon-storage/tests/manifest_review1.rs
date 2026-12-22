//! Slice 004 (manifest), review round 1: regression tests for the findings
//! and rulings in `the design notes`, "Review round 1
//! rulings (binding)", decisions 7 to 10, and the amended `last_seq` rule.
//!
//! Each test is named after its finding. The file-format helpers below are a
//! spec encoder for frame v1 (decision 7), written without looking at
//! `manifest.rs`, plus an encoder for the old chained frame, which is used
//! only to build forgeries.
//!
//! Seeds: `GLUON_CRASH_SEEDS` sets the number of crash images per case
//! (default 128, never fewer than 64), and `GLUON_CRASH_SEED=n` replays one
//! image seed. A failure names its seed.
//!
//! Slice 039 re-baseline (design 03 §11.1): every snapshot starts with tag
//! 6 `Identity`, and tables are tag 7 `AddTable2` (whole 4 KiB pages, a
//! nonce, the writer's uuid and shard); the model carries the identity.
//!
//! Timing: two tests bound wall-clock time (decision 7's linear scan and
//! decision 8's linear replay). They run the work on a helper thread and
//! fail as soon as the bound passes, so a quadratic implementation fails
//! quickly instead of hanging. The bound is 2 s in release and generous in
//! debug.

use std::collections::BTreeMap;
use std::env;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::key::{MAX_SEQ, Seq};
use gluon_storage::manifest::{
    Identity, ManifestWriter, TableMeta, VersionEdit, VersionState, recover,
};

const SEED_FILE: u64 = u64::from_le_bytes(*b"GLNFILE-");
/// Manifest header length.
const HDR: usize = 64;
/// Frame v1: `u32 len, u8 type, 3 zero bytes, u64 index, u64 hcheck,
/// u64 pcheck`.
const FRAME: usize = 32;
/// The nonce of hand-built manifests.
const NONCE: u64 = 0x7265_7669_6577_2d31;
/// Media sector.
const SECTOR: usize = 512;

/// The wall-clock bound of decisions 7 and 8 in release; debug builds get a
/// generous one, since only release is specified.
fn time_bound() -> Duration {
    if cfg!(debug_assertions) {
        Duration::from_secs(20)
    } else {
        Duration::from_secs(2)
    }
}

// ---------------------------------------------------------------------------
// Spec encoder: frame v1 (decision 7).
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

fn get_u32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn get_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[derive(Debug, Clone, PartialEq, Eq)]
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
    store_uuid: *b"manifest-review1",
    origin_shard: 0,
    writer_epoch: 0,
};

/// A table of `1 + number` pages (slice 039: whole 4 KiB pages), with a
/// nonce from its number.
fn meta(number: u64, smallest: &[u8], largest: &[u8], min_seq: Seq, max_seq: Seq) -> TableMeta {
    TableMeta {
        number,
        size: (1 + number) * 4096,
        smallest: smallest.to_vec(),
        largest: largest.to_vec(),
        min_seq,
        max_seq,
        entries: 7,
        nonce: number.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x7265_7669_6577_2d31,
        store_uuid: IDENT.store_uuid,
        origin_shard: IDENT.origin_shard,
        rd: None,
    }
}

/// A table with keys derived from its number.
fn table(number: u64) -> TableMeta {
    let k = number.to_be_bytes();
    let mut l = k.to_vec();
    l.push(0xFF);
    meta(number, &k, &l, 1, 2)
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

/// Header bytes 0x00..0x38 of manifest `number` with `nonce`.
fn header_body(number: u64, nonce: u64) -> [u8; 0x38] {
    let mut b = [0u8; 0x38];
    b[..8].copy_from_slice(b"GLUONMAN");
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[0x10..0x18].copy_from_slice(&number.to_le_bytes());
    b[0x18..0x20].copy_from_slice(&nonce.to_le_bytes());
    b
}

/// A header from arbitrary bytes 0x00..0x38, with a correct checksum.
fn header_from(body: [u8; 0x38]) -> Vec<u8> {
    let mut h = body.to_vec();
    let ck = xxh3(&h, SEED_FILE);
    put_u64(&mut h, ck);
    h
}

fn header(number: u64, nonce: u64) -> Vec<u8> {
    header_from(header_body(number, nonce))
}

/// A frame-v1 record: `len, type 1, 0 0 0, index, hcheck, pcheck, payload`.
fn record(index: u64, payload: &[u8], nonce: u64) -> Vec<u8> {
    let mut r = u32::try_from(payload.len()).unwrap().to_le_bytes().to_vec();
    r.extend_from_slice(&[1, 0, 0, 0]);
    put_u64(&mut r, index);
    let hcheck = xxh3(&r, nonce);
    put_u64(&mut r, hcheck);
    put_u64(&mut r, xxh3(payload, hcheck));
    r.extend_from_slice(payload);
    r
}

/// A manifest file and where each record sits in it.
#[derive(Clone)]
struct Built {
    bytes: Vec<u8>,
    /// `(start, end)` of each record.
    recs: Vec<(usize, usize)>,
}

impl Built {
    /// The bytes of record `i`.
    fn rec(&self, i: usize) -> &[u8] {
        let (s, e) = self.recs[i];
        &self.bytes[s..e]
    }
}

/// `header`, then one record per payload, indexed from 0, hashed with the
/// nonce stored in `header`.
fn manifest_payloads(header: Vec<u8>, payloads: &[Vec<u8>]) -> Built {
    let nonce = get_u64(&header, 0x18);
    let mut bytes = header;
    let mut recs = Vec::new();
    for (i, p) in payloads.iter().enumerate() {
        let start = bytes.len();
        bytes.extend_from_slice(&record(i as u64, p, nonce));
        recs.push((start, bytes.len()));
    }
    Built { bytes, recs }
}

fn manifest_nonce(number: u64, nonce: u64, edits: &[Vec<Tag>]) -> Built {
    let payloads: Vec<Vec<u8>> = edits.iter().map(|e| payload(e)).collect();
    manifest_payloads(header(number, nonce), &payloads)
}

fn manifest(number: u64, edits: &[Vec<Tag>]) -> Built {
    manifest_nonce(number, NONCE, edits)
}

/// Strictly parses a frame-v1 manifest the writer produced: the nonce and
/// `(start, end)` of each record.
fn parse(b: &[u8], ctx: &str) -> (u64, Vec<(usize, usize)>) {
    assert!(b.len() >= HDR, "{ctx}: shorter than a header");
    let number = get_u64(b, 0x10);
    let nonce = get_u64(b, 0x18);
    assert_eq!(
        &b[..HDR],
        &header(number, nonce)[..],
        "{ctx}: header is not frame-v1 byte-exact"
    );
    let mut pos = HDR;
    let mut recs = Vec::new();
    while pos < b.len() {
        assert!(pos + FRAME <= b.len(), "{ctx}: truncated frame at {pos}");
        let len = get_u32(b, pos) as usize;
        let end = pos + FRAME + len;
        assert!(end <= b.len(), "{ctx}: record at {pos} runs past the end");
        assert_eq!(
            &b[pos..end],
            &record(recs.len() as u64, &b[pos + FRAME..end], nonce)[..],
            "{ctx}: record {} at {pos} is not frame-v1 byte-exact",
            recs.len()
        );
        recs.push((pos, end));
        pos = end;
    }
    (nonce, recs)
}

/// A record in the old chained format (`u32 len, u8 type, 3 zero bytes,
/// u64 checksum` over len, type and payload, seeded with `prev`), and its
/// checksum. Used only to build forgeries.
fn old_record(payload: &[u8], prev: u64) -> (Vec<u8>, u64) {
    let len = u32::try_from(payload.len()).unwrap().to_le_bytes();
    let ck = xxh3_parts(&[&len, &[1], payload], prev);
    let mut r = len.to_vec();
    r.extend_from_slice(&[1, 0, 0, 0]);
    put_u64(&mut r, ck);
    r.extend_from_slice(payload);
    (r, ck)
}

fn current_bytes(number: u64) -> Vec<u8> {
    let line = format!("MANIFEST-{number:016x}\n");
    let h = xxh3(line.as_bytes(), SEED_FILE);
    format!("{line}{h:016x}\n").into_bytes()
}

// ---------------------------------------------------------------------------
// Model: a version as a map from (level, number) to the table.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct Model {
    tables: BTreeMap<(u8, u64), TableMeta>,
    log_number: u64,
    next_file: u64,
    last_seq: Seq,
    /// Slice 039: the store's identity.
    identity: Identity,
}

impl Model {
    fn apply(&mut self, tags: &[Tag]) {
        for t in tags {
            match t {
                Ident(id) => self.identity = *id,
                LogNumber(v) => self.log_number = *v,
                NextFile(v) => self.next_file = *v,
                LastSeq(v) => self.last_seq = *v,
                Add(l, m) => {
                    assert!(self.tables.insert((*l, m.number), m.clone()).is_none());
                }
                Remove(l, n) => {
                    assert!(self.tables.remove(&(*l, *n)).is_some());
                }
            }
        }
    }

    fn applied(&self, tags: &[Tag]) -> Model {
        let mut m = self.clone();
        m.apply(tags);
        m
    }

    fn after(edits: &[Vec<Tag>]) -> Model {
        let mut m = Model::default();
        for e in edits {
            m.apply(e);
        }
        m
    }

    fn of(v: &VersionState) -> Model {
        let mut m = Model {
            log_number: v.log_number,
            next_file: v.next_file,
            last_seq: v.last_seq,
            identity: v.identity,
            ..Model::default()
        };
        for (l, ts) in v.levels.iter().enumerate() {
            for t in ts {
                let old = m
                    .tables
                    .insert((u8::try_from(l).unwrap(), t.number), t.clone());
                assert!(old.is_none(), "table {} listed twice", t.number);
            }
        }
        m
    }

    /// The writer's input: L0 newest first, deeper levels by smallest key.
    fn state(&self) -> VersionState {
        let depth = self
            .tables
            .keys()
            .map(|&(l, _)| usize::from(l) + 1)
            .max()
            .unwrap_or(0);
        let mut levels = vec![Vec::new(); depth];
        for (&(l, _), t) in &self.tables {
            levels[usize::from(l)].push(t.clone());
        }
        for (l, ts) in levels.iter_mut().enumerate() {
            if l == 0 {
                ts.reverse();
            } else {
                ts.sort_by(|a, b| a.smallest.cmp(&b.smallest));
            }
        }
        VersionState {
            levels,
            log_number: self.log_number,
            next_file: self.next_file,
            last_seq: self.last_seq,
            identity: self.identity,
        }
    }

    fn summary(&self) -> String {
        format!(
            "identity {:02x?} log_number {} next_file {} last_seq {} tables {:?} nonces {:x?}",
            self.identity.store_uuid,
            self.log_number,
            self.next_file,
            self.last_seq,
            self.tables.keys().collect::<Vec<_>>(),
            self.tables.values().map(|t| t.nonce).collect::<Vec<_>>()
        )
    }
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

/// A small snapshot: tables 5 (L0) and 6 (L1), `next_file` 0x20.
fn base_snapshot() -> Vec<Tag> {
    vec![
        Ident(IDENT),
        LogNumber(3),
        NextFile(0x20),
        LastSeq(100),
        Add(0, table(5)),
        Add(1, table(6)),
    ]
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

/// A file system holding exactly `files`, all durable.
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

fn describe(r: &gluon_storage::Result<VersionState>) -> String {
    match r {
        Ok(v) => format!("Ok({})", Model::of(v).summary()),
        Err(e) => format!("Err({e})"),
    }
}

fn expect_corruption(fs: &SimFs, ctx: &str) {
    let before = dir_image(fs);
    let r = recover_fs(fs);
    assert!(
        matches!(r, Err(Error::Corruption(_))),
        "{ctx}: expected Corruption, got {}",
        describe(&r)
    );
    assert!(
        dir_image(fs) == before,
        "{ctx}: recovery changed the directory"
    );
}

fn expect_state(fs: &SimFs, want: &Model, ctx: &str) {
    let r = recover_fs(fs);
    match &r {
        Ok(v) if Model::of(v) == *want => {}
        _ => panic!(
            "{ctx}: expected Ok({}), got {}",
            want.summary(),
            describe(&r)
        ),
    }
}

fn manifest_len(fs: &SimFs, number: u64) -> usize {
    fs.read_all(&path(&manifest_name(number))).unwrap().len()
}

/// Image seeds for the power-loss tests.
fn image_seeds() -> Vec<u64> {
    if let Ok(s) = env::var("GLUON_CRASH_SEED") {
        return vec![s.trim().parse().expect("GLUON_CRASH_SEED must be a u64")];
    }
    let n = env::var("GLUON_CRASH_SEEDS")
        .ok()
        .map(|s| {
            s.trim()
                .parse::<u64>()
                .expect("GLUON_CRASH_SEEDS must be a u64")
        })
        .unwrap_or(128)
        .max(64);
    (0..n).collect()
}

/// Runs `f` on a helper thread and returns its result, failing as soon as
/// `limit` passes. A timed-out thread is left running; the test binary's
/// exit ends it.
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

// ---------------------------------------------------------------------------
// Finding: a torn append whose keys are crafted reads as Corruption.
// ---------------------------------------------------------------------------

/// Frames an attacker can put in a key: old-format chained pairs and
/// seed-0 records (what defeated the old scan), and the best frame-v1
/// forgeries without the nonce: indexes at and just past the torn record's,
/// hashed with guessed nonces. A guess equal to the real nonce is left out:
/// an attacker who knows it is out of scope.
fn forged_frames(real_nonce: u64, number: u64, torn_index: u64) -> Vec<u8> {
    let p = payload(&[LogNumber(0x41)]);
    let mut b = Vec::new();
    // Old format: two records chained to each other, and one chained from 0
    // (the stored checksum of a zeroed frame).
    let (r1, ck1) = old_record(&p, 0x0123_4567_89ab_cdef);
    let (r2, _) = old_record(&p, ck1);
    b.extend_from_slice(&r1);
    b.extend_from_slice(&r2);
    b.extend_from_slice(&old_record(&p, 0).0);
    // Frame v1 with guessed nonces.
    let guesses = [0, 1, u64::MAX, SEED_FILE, number, NONCE, torn_index];
    for g in guesses.into_iter().filter(|&g| g != real_nonce) {
        for idx in torn_index..torn_index + 3 {
            b.extend_from_slice(&record(idx, &p, g));
        }
    }
    b
}

/// A key of `copies` forgeries, each shifted by one more byte, so that
/// forged frames sit at many offsets relative to the sectors.
fn forged_key(frames: &[u8], copies: usize) -> Vec<u8> {
    let mut k = Vec::new();
    for shift in 0..copies {
        k.extend(std::iter::repeat_n(0xA5, shift));
        k.extend_from_slice(frames);
    }
    k
}

/// A power loss between the append and the sync of an edit whose `AddTable`
/// keys hold forged frames: over many power-loss images (lost, whole, or
/// torn at sector granularity), recovery is never `Corruption` and returns
/// the acknowledged state S1 or the new state S2.
#[test]
fn crafted_key_torn_append_never_reads_as_corruption() {
    let seeds = image_seeds();
    // Earlier edits of different sizes move the forged frames across sector
    // boundaries.
    for prior in 0..4u64 {
        let fs = new_fs();
        let number = 0x40;
        let s0 = Model::after(&[base_snapshot()]);
        let mut w = ManifestWriter::create(&dynfs(&fs), dir(), number, &s0.state())
            .unwrap_or_else(|e| panic!("create: {e}"));
        let mut s1 = s0;
        for i in 0..prior {
            let mut t = table(0x10 + i);
            t.smallest
                .extend(std::iter::repeat_n(0x61, (i * 97) as usize));
            let e = vec![Add(2, t), LastSeq(100 + i)];
            w.append(&edit_of(&e)).unwrap();
            s1.apply(&e);
        }
        let len1 = manifest_len(&fs, number);
        let file = fs.read_all(&path(&manifest_name(number))).unwrap();
        let nonce = get_u64(&file, 0x18);

        // The snapshot is record 0, so the crafted edit is record prior + 1.
        let frames = forged_frames(nonce, number, prior + 1);
        let mut t = table(0x1f);
        t.smallest = forged_key(&frames, 5);
        t.largest = t.smallest.clone();
        t.largest.push(0xFF);
        let e2 = vec![Add(3, t)];
        let s2 = s1.applied(&e2);

        fs.cut_power_after(1);
        assert!(
            w.append(&edit_of(&e2)).is_err(),
            "prior {prior}: append acknowledged although its sync was cut"
        );
        assert!(fs.is_powered_off());

        let (mut lost, mut whole, mut torn) = (0, 0, 0);
        for &seed in &seeds {
            let ctx = format!("prior {prior}, power-loss image seed {seed}");
            let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
            let len = manifest_len(&img, number);
            let r = recover_fs(&img);
            match &r {
                Ok(v) if Model::of(v) == s1 => {
                    if len == len1 {
                        lost += 1;
                    } else {
                        torn += 1;
                    }
                }
                Ok(v) if Model::of(v) == s2 => whole += 1,
                _ => panic!(
                    "{ctx}: expected S1 ({}) or S2, got {} (replay with GLUON_CRASH_SEED={seed})",
                    s1.summary(),
                    describe(&r)
                ),
            }
        }
        let img = fs.crash(CrashKind::Process, &mut SimRng::new(0));
        let r = recover_fs(&img);
        assert!(
            matches!(&r, Ok(v) if Model::of(v) == s1 || Model::of(v) == s2),
            "prior {prior}, process crash: got {}",
            describe(&r)
        );
        if seeds.len() > 1 {
            assert!(
                torn > 0 && whole > 0 && lost > 0,
                "prior {prior}: images did not cover every outcome (lost {lost}, torn {torn}, whole {whole})"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Finding: one zeroed sector silently drops many acknowledged edits.
// ---------------------------------------------------------------------------

/// Writes a snapshot whose table key has `pad` bytes, then small edits until
/// the record holding byte `boundary` is written, then `after` more edits.
/// Returns the file, its records, and the index of the record holding byte
/// `boundary`.
fn small_edits_file(
    pad: usize,
    boundary: usize,
    after: usize,
) -> (Vec<u8>, Vec<(usize, usize)>, usize) {
    let fs = new_fs();
    let mut t = table(5);
    t.smallest = vec![0x61; pad];
    let snap = Model::after(&[vec![
        Ident(IDENT),
        LogNumber(1),
        NextFile(0x20),
        LastSeq(10),
        Add(0, t),
    ]]);
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 7, &snap.state()).unwrap();
    let mut k = 2;
    while manifest_len(&fs, 7) <= boundary {
        w.append(&edit_of(&[LogNumber(k)])).unwrap();
        k += 1;
    }
    for _ in 0..after {
        w.append(&edit_of(&[LogNumber(k)])).unwrap();
        k += 1;
    }
    let file = fs.read_all(&path(&manifest_name(7))).unwrap();
    let (_, recs) = parse(&file, &format!("pad {pad}"));
    let at = recs
        .iter()
        .position(|&(s, e)| s <= boundary && boundary < e)
        .unwrap();
    (file, recs, at)
}

/// A zeroed 512-byte sector over several acknowledged small edits, ending
/// inside the second-to-last record (at every offset of its frame, at its
/// start, and in its payload), with the final record intact after it.
#[test]
fn zeroed_sector_ending_in_second_to_last_record_is_corruption() {
    let end = 2 * SECTOR;
    let mut offsets = Vec::new();
    for pad in 0..48 {
        let (mut file, recs, at) = small_edits_file(pad, end, 1);
        assert_eq!(at, recs.len() - 2, "pad {pad}: layout");
        let lo = end - SECTOR;
        assert!(
            recs.iter().filter(|&&(s, e)| s >= lo && e <= end).count() >= 3,
            "pad {pad}: the sector should span several records"
        );
        let off = end - recs[at].0;
        offsets.push(off);
        file[lo..end].fill(0);
        expect_corruption(
            &build_store(7, &file),
            &format!(
                "pad {pad}: sector {lo}..{end} zeroed, ending {off} bytes into the second-to-last record"
            ),
        );
    }
    // Every offset in the frame of the second-to-last record was covered.
    for off in 1..FRAME {
        assert!(offsets.contains(&off), "offset {off} not covered");
    }
}

/// A zeroed sector in the middle of a file of acknowledged small edits, with
/// many intact records after it.
#[test]
fn zeroed_sector_mid_file_is_corruption() {
    for pad in 0..48 {
        let (file, recs, _) = small_edits_file(pad, 3 * SECTOR, 20);
        for s in 1..file.len() / SECTOR {
            let (lo, hi) = (s * SECTOR, (s + 1) * SECTOR);
            if hi > recs.last().unwrap().0 {
                break;
            }
            let mut b = file.clone();
            b[lo..hi].fill(0);
            expect_corruption(
                &build_store(7, &b),
                &format!("pad {pad}: sector {lo}..{hi} zeroed"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Decision 7's accepted limitation: a destroyed final header is a torn tail.
// ---------------------------------------------------------------------------

fn tail_edits() -> Vec<Vec<Tag>> {
    vec![
        base_snapshot(),
        vec![LogNumber(4)],
        vec![LastSeq(200)],
        vec![Add(3, meta(0x10, &[0x41; 1024], &[0x42; 1024], 1, 150))],
    ]
}

#[test]
fn destroyed_final_record_header_is_a_torn_tail() {
    let edits = tail_edits();
    let m = manifest(9, &edits);
    let want = Model::after(&edits[..3]);
    let (start, end) = m.recs[3];
    let mut rng = SimRng::new(0xD7);
    let garbage: Vec<u8> = (0..FRAME).map(|_| rng.next_u64() as u8).collect();
    let mut cases: Vec<(&str, Vec<u8>)> = Vec::new();
    let mut b = m.bytes.clone();
    b[start..start + FRAME].fill(0);
    cases.push(("frame zeroed", b));
    let mut b = m.bytes.clone();
    b[start..start + FRAME].copy_from_slice(&garbage);
    cases.push(("frame overwritten with garbage", b));
    let mut b = m.bytes.clone();
    b[start..start + 0x10].fill(0);
    cases.push(("len, type and index zeroed", b));
    let mut b = m.bytes.clone();
    b[start + 0x10..start + 0x18].fill(0xFF);
    cases.push(("hcheck destroyed", b));
    let mut b = m.bytes.clone();
    b[start..start + 4].copy_from_slice(&u32::MAX.to_le_bytes());
    cases.push(("len destroyed", b));
    let mut b = m.bytes.clone();
    b[start..end].fill(0);
    cases.push(("whole record zeroed", b));
    let mut b = m.bytes[..start].to_vec();
    b.extend_from_slice(&record(3, &payload(&edits[3]), NONCE ^ 1));
    cases.push(("record from a file with another nonce", b));
    for (what, b) in cases {
        expect_state(&build_store(9, &b), &want, what);
    }
}

// ---------------------------------------------------------------------------
// Decision 7 (a): an intact header with a damaged body and bytes after it.
// ---------------------------------------------------------------------------

#[test]
fn header_intact_damaged_record_with_bytes_after_it_is_corruption() {
    let edits = tail_edits();
    let m = manifest(9, &edits);
    let (start, end) = m.recs[3];
    let mut rng = SimRng::new(0xA7);
    let junk: Vec<u8> = (0..100).map(|_| rng.next_u64() as u8).collect();
    let damages: [(&str, usize); 3] = [
        ("payload byte", start + FRAME + 700),
        ("last payload byte", end - 1),
        ("pcheck", start + 0x18),
    ];
    let trailers: [(&str, Vec<u8>); 5] = [
        ("1 zero byte", vec![0]),
        ("31 zero bytes", vec![0; 31]),
        ("32 zero bytes", vec![0; 32]),
        ("a zero sector", vec![0; SECTOR]),
        ("100 garbage bytes", junk),
    ];
    for (dwhat, at) in damages {
        // Control: the same damage at the very end is a torn tail.
        let mut b = m.bytes.clone();
        b[at] ^= 0x10;
        expect_state(
            &build_store(9, &b),
            &Model::after(&edits[..3]),
            &format!("{dwhat} damaged, nothing after"),
        );
        for (twhat, t) in &trailers {
            let mut b = b.clone();
            b.extend_from_slice(t);
            expect_corruption(
                &build_store(9, &b),
                &format!("{dwhat} damaged, then {twhat}"),
            );
        }
    }
    // The same rule before the final record: the next record follows.
    let (s2, _) = m.recs[2];
    let mut b = m.bytes.clone();
    b[s2 + FRAME] ^= 0x01;
    expect_corruption(&build_store(9, &b), "record 2 payload damaged");
}

/// Order is enforced by `index` (decision 7): records swapped, duplicated or
/// skipped, with valid frames, are `Corruption` when more bytes follow.
#[test]
fn records_out_of_order_are_corruption() {
    let edits = vec![
        base_snapshot(),
        vec![LogNumber(4)],
        vec![Remove(0, 5)],
        vec![LogNumber(6)],
        vec![LogNumber(7)],
    ];
    let m = manifest(9, &edits);
    let hdr = m.bytes[..HDR].to_vec();
    let cat = |order: &[usize]| {
        let mut b = hdr.clone();
        for &i in order {
            b.extend_from_slice(m.rec(i));
        }
        b
    };
    for (what, order) in [
        ("records 2 and 3 swapped", vec![0, 1, 3, 2, 4]),
        ("record 2 twice", vec![0, 1, 2, 2, 3, 4]),
        ("record 2 skipped", vec![0, 1, 3, 4]),
        ("snapshot repeated", vec![0, 0, 1, 2, 3, 4]),
    ] {
        expect_corruption(&build_store(9, &cat(&order)), what);
    }
    // Control.
    expect_state(
        &build_store(9, &cat(&[0, 1, 2, 3, 4])),
        &Model::after(&edits),
        "in order",
    );
}

/// A record of another manifest (another nonce) spliced into the middle of a
/// file is `Corruption`: records are bound to their file by the nonce.
#[test]
fn record_from_another_manifest_is_corruption() {
    let edits = vec![
        base_snapshot(),
        vec![LogNumber(4)],
        vec![LogNumber(5)],
        vec![LogNumber(6)],
    ];
    let a = manifest_nonce(9, NONCE, &edits);
    let b = manifest_nonce(9, NONCE ^ 0x8000, &edits);
    let mut x = a.bytes[..a.recs[2].0].to_vec();
    x.extend_from_slice(b.rec(2));
    x.extend_from_slice(a.rec(3));
    expect_corruption(&build_store(9, &x), "record 2 from another nonce");
}

// ---------------------------------------------------------------------------
// Finding: the damage scan is quadratic. Decision 7 (b) is linear.
// ---------------------------------------------------------------------------

/// 2 MiB of frame-like garbage after a record whose frame is destroyed: the
/// scan finds no nonce-verified frame, so the damaged record is a torn tail,
/// and recovery is fast.
#[test]
fn hostile_tail_scan_is_linear() {
    const TAIL: usize = 2 << 20;
    let edits = vec![
        base_snapshot(),
        vec![LogNumber(4)],
        vec![LastSeq(300)],
        vec![LogNumber(5)],
    ];
    let m = manifest(9, &edits);
    let want = Model::after(&edits[..3]);
    let (start, _) = m.recs[3];
    let mut base = m.bytes.clone();
    base[start..start + FRAME].fill(0);
    let big = u32::try_from(TAIL / 2).unwrap();
    let mut rng = SimRng::new(0x5CA);

    // Old-format frames at every 16 bytes, each claiming a 1 MiB payload.
    let mut old = Vec::with_capacity(TAIL);
    while old.len() < TAIL {
        old.extend_from_slice(&big.to_le_bytes());
        old.extend_from_slice(&[1, 0, 0, 0]);
        put_u64(&mut old, rng.next_u64());
    }
    // Frame-v1 lookalikes at every 32 bytes: type 1, zero bytes, increasing
    // indexes past the damaged record, 1 MiB payloads, hashed without the
    // nonce.
    let mut v1 = Vec::with_capacity(TAIL);
    let mut idx = 4;
    while v1.len() < TAIL {
        let mut f = big.to_le_bytes().to_vec();
        f.extend_from_slice(&[1, 0, 0, 0]);
        put_u64(&mut f, idx);
        let h = xxh3(&f, 0);
        put_u64(&mut f, h);
        put_u64(&mut f, rng.next_u64());
        v1.extend_from_slice(&f);
        idx += 1;
    }
    // Both, interleaved at odd offsets.
    let mut mixed = Vec::with_capacity(TAIL);
    let mut i = 0;
    while mixed.len() < TAIL {
        mixed.extend_from_slice(&old[i..i + 16]);
        mixed.extend_from_slice(&v1[2 * i..2 * i + 32]);
        mixed.push(0x01);
        i += 16;
    }

    for (what, tail) in [("old-format", old), ("frame-v1", v1), ("mixed", mixed)] {
        let mut b = base.clone();
        b.extend_from_slice(&tail[..TAIL]);
        let fs = build_store(9, &b);
        let ctx = format!("{what} hostile tail of {TAIL} bytes");
        let (r, took) = within(&ctx, time_bound(), move || recover_fs(&fs));
        assert!(
            matches!(&r, Ok(v) if Model::of(v) == want),
            "{ctx}: expected the prefix ({}), got {} after {took:?}",
            want.summary(),
            describe(&r)
        );
    }
}

// ---------------------------------------------------------------------------
// Finding: replay clones the state per edit. Decision 8: linear replay.
// ---------------------------------------------------------------------------

#[test]
fn replay_of_100k_one_table_edits_is_linear() {
    const N: u64 = 100_000;
    let mut payloads = vec![payload(&[
        Ident(IDENT),
        LogNumber(1),
        NextFile(N + 0x100),
        LastSeq(5),
    ])];
    for i in 0..N {
        let level = (i % 7) as u8;
        payloads.push(payload(&[Add(level, table(0x10 + i))]));
    }
    let m = manifest_payloads(header(9, NONCE), &payloads);
    let fs = build_store(9, &m.bytes);
    let (r, took) = within("replay of 100k one-table edits", time_bound(), move || {
        recover_fs(&fs)
    });
    let v = r.unwrap_or_else(|e| panic!("replay of 100k edits failed after {took:?}: {e}"));
    let got = Model::of(&v);
    assert_eq!(got.tables.len() as u64, N);
    assert_eq!(got.next_file, N + 0x100);
    for i in [0, 1, N / 2, N - 1] {
        let level = (i % 7) as u8;
        assert_eq!(got.tables.get(&(level, 0x10 + i)), Some(&table(0x10 + i)));
    }
}

// ---------------------------------------------------------------------------
// Decision 9: sequence bounds.
// ---------------------------------------------------------------------------

/// Edits that break decision 9, after `base_snapshot` (`last_seq` 100).
fn seq_violations() -> Vec<(&'static str, Vec<Tag>)> {
    vec![
        ("LastSeq MAX_SEQ + 1", vec![LastSeq(MAX_SEQ + 1)]),
        ("LastSeq u64::MAX", vec![LastSeq(u64::MAX)]),
        (
            "LastSeq above MAX_SEQ inside an edit",
            vec![LastSeq(MAX_SEQ + 1), LastSeq(200)],
        ),
        (
            "AddTable max_seq MAX_SEQ + 1",
            vec![Add(2, meta(0x10, b"a", b"b", 1, MAX_SEQ + 1))],
        ),
        (
            "AddTable max_seq u64::MAX",
            vec![Add(2, meta(0x10, b"a", b"b", 1, u64::MAX))],
        ),
        (
            "AddTable min_seq and max_seq MAX_SEQ + 1",
            vec![Add(2, meta(0x10, b"a", b"b", MAX_SEQ + 1, MAX_SEQ + 1))],
        ),
        (
            "AddTable min_seq above max_seq",
            vec![Add(2, meta(0x10, b"a", b"b", 5, 4))],
        ),
        (
            "AddTable min_seq MAX_SEQ above max_seq 1",
            vec![Add(2, meta(0x10, b"a", b"b", MAX_SEQ, 1))],
        ),
    ]
}

#[test]
fn seq_bounds_are_corruption_on_replay() {
    for (what, bad) in seq_violations() {
        for last in [false, true] {
            let mut edits = vec![base_snapshot(), vec![LogNumber(4)], bad.clone()];
            if !last {
                edits.push(vec![LogNumber(5)]);
            }
            expect_corruption(
                &build_store(9, &manifest(9, &edits).bytes),
                &format!("{what}, final record: {last}"),
            );
        }
        // In the snapshot record itself.
        let mut snap = base_snapshot();
        snap.extend(bad.clone());
        expect_corruption(
            &build_store(9, &manifest(9, &[snap]).bytes),
            &format!("{what}, in the snapshot"),
        );
    }
    // Controls: the bounds themselves are valid.
    let edits = vec![
        base_snapshot(),
        vec![Add(2, meta(0x10, b"a", b"b", MAX_SEQ, MAX_SEQ))],
        vec![Add(2, meta(0x11, b"c", b"d", 1, MAX_SEQ)), LastSeq(MAX_SEQ)],
        vec![Add(2, meta(0x12, b"e", b"f", 7, 7))],
    ];
    expect_state(
        &build_store(9, &manifest(9, &edits).bytes),
        &Model::after(&edits),
        "MAX_SEQ bounds",
    );
}

fn base_state() -> VersionState {
    Model::after(&[base_snapshot()]).state()
}

#[test]
fn writer_refuses_seq_bounds_violations() {
    for (what, bad) in seq_violations() {
        // In an append: InvalidArgument, nothing written, writer usable.
        let fs = new_fs();
        let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &base_state()).unwrap();
        let len = manifest_len(&fs, 9);
        match w.append(&edit_of(&bad)) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!("{what}: append: expected InvalidArgument, got {r:?}"),
        }
        assert_eq!(manifest_len(&fs, 9), len, "{what}: bytes written");
        w.append(&edit_of(&[LogNumber(4)]))
            .unwrap_or_else(|e| panic!("{what}: writer unusable after a refused edit: {e}"));
        let want = Model::after(&[base_snapshot(), vec![LogNumber(4)]]);
        expect_state(&fs, &want, what);

        // In a snapshot: InvalidArgument, nothing written. (A dip inside an
        // edit has no snapshot form.)
        let mut snap = Model::after(&[base_snapshot()]);
        for t in &bad {
            match t {
                LastSeq(v) => snap.last_seq = *v,
                Add(l, m) => {
                    snap.tables.insert((*l, m.number), m.clone());
                }
                _ => unreachable!(),
            }
        }
        let violates = snap.last_seq > MAX_SEQ
            || snap
                .tables
                .values()
                .any(|t| t.min_seq > t.max_seq || t.max_seq > MAX_SEQ);
        if !violates {
            continue;
        }
        let fs = new_fs();
        let before = dir_image(&fs);
        match ManifestWriter::create(&dynfs(&fs), dir(), 9, &snap.state()) {
            Err(Error::InvalidArgument(_)) => {}
            r => panic!(
                "{what}: create: expected InvalidArgument, got {:?}",
                r.map(|w| w.number())
            ),
        }
        assert!(dir_image(&fs) == before, "{what}: create wrote something");
    }
}

// ---------------------------------------------------------------------------
// Decision 10: an append error propagates and poisons the writer.
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Fault {
    /// `append` fails and writes nothing.
    Fail,
    /// `append` writes the first half of its data, then fails.
    Short,
}

#[derive(Debug, Default)]
struct Plan {
    /// Appends performed so far, across every file.
    appends: u64,
    /// The append (by count) that faults, once.
    fault_at: Option<(u64, Fault)>,
}

/// A `SimFs` whose file appends can fault.
#[derive(Debug)]
struct FaultyFs {
    inner: SimFs,
    plan: Arc<Mutex<Plan>>,
}

#[derive(Debug)]
struct FaultyFile {
    inner: Box<dyn WritableFile>,
    plan: Arc<Mutex<Plan>>,
}

impl WritableFile for FaultyFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let fault = {
            let mut p = self.plan.lock().unwrap();
            let n = p.appends;
            p.appends += 1;
            match p.fault_at {
                Some((at, f)) if at == n => {
                    p.fault_at = None;
                    Some(f)
                }
                _ => None,
            }
        };
        match fault {
            None => self.inner.append(data),
            Some(Fault::Fail) => Err(io::Error::other("injected append failure")),
            Some(Fault::Short) => {
                let half = data.len() / 2;
                if half > 0 {
                    self.inner.append(&data[..half])?;
                }
                Err(io::Error::other("injected short write"))
            }
        }
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for FaultyFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        Ok(Box::new(FaultyFile {
            inner: self.inner.create(path)?,
            plan: self.plan.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

fn faulty(inner: &SimFs) -> (Arc<dyn Fs>, Arc<Mutex<Plan>>) {
    let plan = Arc::new(Mutex::new(Plan::default()));
    let fs: Arc<dyn Fs> = Arc::new(FaultyFs {
        inner: inner.clone(),
        plan: plan.clone(),
    });
    (fs, plan)
}

/// A store holding manifest 1 with `base_snapshot` and one edit.
fn old_store() -> (SimFs, Model) {
    let edits = vec![base_snapshot(), vec![LogNumber(4)]];
    (
        build_store(1, &manifest(1, &edits).bytes),
        Model::after(&edits),
    )
}

/// Recovery of `fs`, and of crash images of it, gives `want`.
fn expect_state_after_crashes(fs: &SimFs, want: &Model, ctx: &str) {
    expect_state(fs, want, &format!("{ctx}, live"));
    let img = fs.crash(CrashKind::Process, &mut SimRng::new(0));
    expect_state(&img, want, &format!("{ctx}, process crash"));
    for seed in 0..16 {
        let img = fs.crash(CrashKind::PowerLoss, &mut SimRng::new(seed));
        expect_state(&img, want, &format!("{ctx}, power-loss image seed {seed}"));
    }
}

/// Every append `create` makes, failing or short-writing: `create` returns
/// `Err` and `CURRENT` still names the old manifest.
#[test]
fn create_append_error_propagates() {
    let (probe, _) = old_store();
    let (fs, plan) = faulty(&probe);
    ManifestWriter::create(&fs, dir(), 0x30, &base_state()).unwrap();
    let appends = plan.lock().unwrap().appends;
    assert!(appends >= 2, "create made {appends} appends");

    for at in 0..appends {
        for fault in [Fault::Fail, Fault::Short] {
            let ctx = format!("create, append {at} of {appends}: {fault:?}");
            let (sim, old) = old_store();
            let (fs, plan) = faulty(&sim);
            plan.lock().unwrap().fault_at = Some((at, fault));
            if let Ok(w) = ManifestWriter::create(&fs, dir(), 0x30, &base_state()) {
                panic!("{ctx}: create returned Ok (manifest {})", w.number());
            }
            assert_eq!(
                sim.read_all(&path("CURRENT")).unwrap(),
                current_bytes(1),
                "{ctx}: CURRENT changed"
            );
            expect_state_after_crashes(&sim, &old, &ctx);
        }
    }
}

/// An append that fails or short-writes: `append` returns `Err`, the edit is
/// not recovered, and every later append is `Poisoned` and writes nothing.
#[test]
fn append_error_propagates_and_poisons_the_writer() {
    for fault in [Fault::Fail, Fault::Short] {
        let sim = new_fs();
        let (fs, plan) = faulty(&sim);
        let mut w = ManifestWriter::create(&fs, dir(), 9, &base_state()).unwrap();
        let e1 = vec![LogNumber(4)];
        w.append(&edit_of(&e1)).unwrap();
        let s1 = Model::after(&[base_snapshot(), e1]);

        let next = plan.lock().unwrap().appends;
        plan.lock().unwrap().fault_at = Some((next, fault));
        let e2 = vec![LogNumber(5), Add(2, table(0x10))];
        assert!(
            w.append(&edit_of(&e2)).is_err(),
            "{fault:?}: append returned Ok"
        );
        let len = manifest_len(&sim, 9);
        for e in [vec![LogNumber(6)], e2.clone()] {
            match w.append(&edit_of(&e)) {
                Err(Error::Poisoned) => {}
                r => {
                    panic!("{fault:?}: append after a failed append: expected Poisoned, got {r:?}")
                }
            }
        }
        assert_eq!(
            manifest_len(&sim, 9),
            len,
            "{fault:?}: a poisoned writer wrote"
        );
        expect_state_after_crashes(&sim, &s1, &format!("{fault:?}"));
    }
}

// ---------------------------------------------------------------------------
// Decision 10: empty levels are skipped in snapshots.
// ---------------------------------------------------------------------------

/// Tables only at L0, with empty levels after it (up to L6, and far past
/// L255): the snapshot lists no empty level, the bytes are those of the
/// L0-only version, and the state round-trips without empty levels.
#[test]
fn empty_high_levels_are_skipped_in_the_snapshot() {
    let l0 = vec![table(0x12), table(0x11)];
    let snapshot = |depth: usize| {
        let mut levels = vec![Vec::new(); depth];
        levels[0] = l0.clone();
        VersionState {
            levels,
            log_number: 2,
            next_file: 0x13,
            last_seq: 50,
            identity: IDENT,
        }
    };
    let tags = vec![
        Ident(IDENT),
        LogNumber(2),
        NextFile(0x13),
        LastSeq(50),
        Add(0, table(0x11)),
        Add(0, table(0x12)),
    ];
    let want = Model::after(std::slice::from_ref(&tags));
    for depth in [1, 7, 256, 257, 1000] {
        let ctx = format!("{depth} levels, tables only at L0");
        let fs = new_fs();
        ManifestWriter::create(&dynfs(&fs), dir(), 0x14, &snapshot(depth))
            .unwrap_or_else(|e| panic!("{ctx}: create: {e}"));
        let file = fs.read_all(&path(&manifest_name(0x14))).unwrap();
        let nonce = get_u64(&file, 0x18);
        assert!(
            file == manifest_nonce(0x14, nonce, std::slice::from_ref(&tags)).bytes,
            "{ctx}: snapshot bytes differ from the L0-only snapshot"
        );
        let v = recover_fs(&fs).unwrap_or_else(|e| panic!("{ctx}: recover: {e}"));
        assert_eq!(v.levels.len(), 1, "{ctx}: recovered levels");
        assert_eq!(Model::of(&v), want, "{ctx}");
    }
}

// ---------------------------------------------------------------------------
// The amended `last_seq` rule (ruling on decision 5).
// ---------------------------------------------------------------------------

#[test]
fn last_seq_may_dip_within_an_edit() {
    let edits = vec![
        base_snapshot(),
        vec![LastSeq(200)],
        vec![LastSeq(150), LastSeq(300)],
        vec![LastSeq(1), LastSeq(300)],
    ];
    expect_state(
        &build_store(9, &manifest(9, &edits).bytes),
        &Model::after(&edits),
        "dip inside an edit",
    );
    let fs = new_fs();
    let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &base_state()).unwrap();
    for e in &edits[1..] {
        w.append(&edit_of(e))
            .unwrap_or_else(|err| panic!("writer refused {e:?}: {err}"));
    }
    expect_state(&fs, &Model::after(&edits), "writer, dip inside an edit");
}

#[test]
fn last_seq_net_decrease_across_edits_is_corruption() {
    for bad in [
        vec![LastSeq(199)],
        vec![LastSeq(300), LastSeq(150)],
        vec![LastSeq(0)],
    ] {
        for last in [false, true] {
            let mut edits = vec![base_snapshot(), vec![LastSeq(200)], bad.clone()];
            if !last {
                edits.push(vec![LogNumber(9)]);
            }
            expect_corruption(
                &build_store(9, &manifest(9, &edits).bytes),
                &format!("{bad:?}, final record: {last}"),
            );
        }
        let fs = new_fs();
        let mut w = ManifestWriter::create(&dynfs(&fs), dir(), 9, &base_state()).unwrap();
        w.append(&edit_of(&[LastSeq(200)])).unwrap();
        assert!(
            matches!(w.append(&edit_of(&bad)), Err(Error::InvalidArgument(_))),
            "writer accepted {bad:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Decision 7: the nonce.
// ---------------------------------------------------------------------------

/// `SimFs::nonce` is deterministic: two fresh file systems give the same
/// sequence. Successive values differ (they come from a counter).
#[test]
fn simfs_nonce_sequence_is_deterministic() {
    let a = SimFs::new();
    let b = SimFs::new();
    let sa: Vec<u64> = (0..4).map(|_| a.nonce()).collect();
    let sb: Vec<u64> = (0..4).map(|_| b.nonce()).collect();
    assert_eq!(sa, sb, "two fresh SimFs give different nonce sequences");
    for i in 0..sa.len() {
        for j in 0..i {
            assert_ne!(sa[i], sa[j], "nonces {j} and {i} are equal: {sa:#x?}");
        }
    }
}

/// `SimFs::nonce` touches no crash RNG stream: crash images are the same
/// whether or not nonces were drawn, and the crash consumes the same
/// randomness.
#[test]
fn simfs_nonce_does_not_touch_crash_images() {
    let run = |draw: bool| {
        let fs = new_fs();
        let draw_nonces = || {
            if draw {
                let _ = fs.nonce();
                let _ = fs.nonce();
            }
        };
        draw_nonces();
        let mut f = fs.create(&path("a")).unwrap();
        f.append(&[7; 3000]).unwrap();
        draw_nonces();
        fs.sync_dir(dir()).unwrap();
        f.append(&[9; 2000]).unwrap();
        let mut g = fs.create(&path("b")).unwrap();
        g.append(&[3; 700]).unwrap();
        draw_nonces();
        (0..16)
            .map(|seed| {
                let mut rng = SimRng::new(seed);
                let img = fs.crash(CrashKind::PowerLoss, &mut rng);
                (dir_image(&img), rng.next_u64())
            })
            .collect::<Vec<_>>()
    };
    assert!(
        run(false) == run(true),
        "drawing nonces changed the crash images"
    );
}

/// `StdFs::nonce` is random: successive values differ.
#[test]
fn stdfs_nonces_differ() {
    let v: Vec<u64> = (0..4).map(|_| StdFs.nonce()).collect();
    for i in 0..v.len() {
        for j in 0..i {
            assert_ne!(v[i], v[j], "StdFs nonces {j} and {i} are equal");
        }
    }
}

/// Two manifests written on one file system get different nonces.
#[test]
fn each_manifest_gets_a_fresh_nonce() {
    let fs = new_fs();
    ManifestWriter::create(&dynfs(&fs), dir(), 1, &base_state()).unwrap();
    ManifestWriter::create(&dynfs(&fs), dir(), 2, &base_state()).unwrap();
    let n1 = get_u64(&fs.read_all(&path(&manifest_name(1))).unwrap(), 0x18);
    let n2 = get_u64(&fs.read_all(&path(&manifest_name(2))).unwrap(), 0x18);
    assert_ne!(n1, n2, "manifests 1 and 2 share nonce {n1:#x}");
}

/// Any nonce value is valid; it is only a hash seed.
#[test]
fn any_nonce_value_is_accepted() {
    let edits = vec![base_snapshot(), vec![LogNumber(4)], vec![LastSeq(101)]];
    for nonce in [0, 1, SEED_FILE, 1 << 63, u64::MAX] {
        expect_state(
            &build_store(9, &manifest_nonce(9, nonce, &edits).bytes),
            &Model::after(&edits),
            &format!("nonce {nonce:#x}"),
        );
    }
}

/// Header bytes 0x24..0x38 stay zero (decision 7 with decision 2). Slice
/// FMT-A: 0x20..0x24 are bits a reader may ignore.
#[test]
fn header_bytes_after_the_nonce_must_be_zero() {
    let p = vec![payload(&base_snapshot())];
    for at in 0x24..0x38 {
        for v in [0x01u8, 0x80, 0xFF] {
            let mut body = header_body(9, NONCE);
            body[at] = v;
            let m = manifest_payloads(header_from(body), &p);
            expect_corruption(
                &build_store(9, &m.bytes),
                &format!("header byte {at:#x} = {v:#x}"),
            );
        }
    }
}

/// The header checksum covers the nonce: a changed nonce with the old
/// checksum is `Corruption`, even when the records are hashed with the new
/// nonce.
#[test]
fn header_checksum_covers_the_nonce() {
    let edits = vec![base_snapshot(), vec![LogNumber(4)]];
    let other = NONCE ^ 0x0100;
    let mut b = manifest_nonce(9, other, &edits).bytes;
    let ck = get_u64(&header(9, NONCE), 0x38);
    b[0x38..0x40].copy_from_slice(&ck.to_le_bytes());
    expect_corruption(&build_store(9, &b), "nonce changed under the old checksum");
}

/// Frame offsets used above are those of decision 7.
#[test]
fn frame_constants_match_decision_7() {
    let r = record(5, b"ab", 9);
    assert_eq!(r.len(), FRAME + 2);
    assert_eq!(get_u32(&r, 0), 2);
    assert_eq!(&r[4..8], &[1, 0, 0, 0]);
    assert_eq!(get_u64(&r, 8), 5);
    assert_eq!(get_u64(&r, 0x10), xxh3(&r[..0x10], 9));
    assert_eq!(get_u64(&r, 0x18), xxh3(b"ab", get_u64(&r, 0x10)));
}
