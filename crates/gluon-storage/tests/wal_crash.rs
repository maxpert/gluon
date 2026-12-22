//! Slice 001 (WAL): tests for `the design notes`, against the
//! format and interface of `the design notes` §P1.
//!
//! - A spec encoder (`header_bytes`, `record_bytes`, `encode_chain`), written
//!   from P1 without looking at `wal.rs`. The reader tests build segments with
//!   it, so a reader bug cannot hide behind a matching writer bug, and the
//!   golden test checks the writer against it.
//! - Format and round trip: criteria 1 and 2.
//! - Reader tests over hand-built segments: criteria 4, 6, 8 and 9.
//! - Durability over `SimFs`: criteria 3, 5, 7 and the canaries of 10.
//!
//! Seeds: `GLUON_CRASH_SEEDS` sets the count (default 200), and
//! `GLUON_CRASH_SEED=n` replays one seed. A seeded failure names its seed.
//!
//! Interpretations of P1 these tests rely on (see the slice report):
//! - `WalWriter::len()`, `prev_end` and the tail's end are byte offsets in
//!   the segment file, header included, so an empty segment ends at 64.
//! - A successful `rollover` syncs the old segment, so it acknowledges every
//!   record appended before it, like `sync`.
//! - Recovery reads a non-tail segment only up to its successor's
//!   `prev_end`; bytes after that point are never read.
//!
//! Slice 033 (WAL v2): the spec encoder writes the v2 layout
//! (`the design notes`): segment header version 2, a
//! 32-byte record header with a u32 `synced_end` (64 for every record
//! here, as the writer gives records appended with no sync since the
//! segment's create) and a u32 `head_check` before the checksum, both
//! seeded with the segment's number N from its file name
//! (`SEED_WAL_HEAD ^ N` and `SEED_WAL ^ N`, the review round 1
//! amendment). The version cases now treat 2 as the valid
//! version; version 1 (a v1 segment) is refused with `InvalidArgument`,
//! which `tests/wal_v2.rs` covers, so the bad-version cases here use
//! versions 0 and 3. Keys are at most 1,024 bytes.
//!
//! Knobs (`GLUON_AUDIT_KNOBS`, see `tests/audit_util/mod.rs`), all off by
//! default, honoured by the seeded harness (`crash_cycles`):
//!
//! - `tears` (slice 030): zero extension on power loss, partial process
//!   writes and counted `create_dir_all` (G5, G6, G9);
//! - `stale`, `torn-sector` (slice 031): device models on the harness's
//!   `SimFs` (G4, G14): a dropped tail may hold a deleted segment's bytes,
//!   and a record may tear inside a sector;
//!
//! Not honoured, each for a reason:
//! - `reorder` (slice 031): a segment's create is synced, file and
//!   directory, before anything else happens in `wal/`, and the harness
//!   removes no segment, so two directory operations are never pending
//!   together and there is nothing to reorder (its firing counter stays 0;
//!   `crash.rs` and `durability_g3_reorder.rs` cover it at the engine
//!   level);
//! - `evict` (slice 031): no sync fails in the seeded harness, so a
//!   process image never holds a lost write to evict (the sync-failure
//!   canary is a fixed test; `durability_g7_evict.rs` covers eviction);
//! - `open-cut`: there is no `Db::open` here; the harness's reader writes
//!   nothing, and every writer call is already cut at random;
//! - `faults`: the harness's oracle models a failed call only as a power
//!   cut; one-off WAL faults are covered at the engine level by `crash.rs`
//!   and `table_cache_crash.rs` (`Target::Wal`);
//! - `rot`: the reader tests (criteria 4, 6, 8, 9) flip and truncate every
//!   byte of hand-built segments deterministically;
//! - `full`: the WAL writer has no `NoSpace` contract of its own; a full
//!   disk is covered at the engine level (`full_disk_*`, `crash.rs`).

#![allow(clippy::needless_range_loop)]

mod audit_util;
mod rdel_e2e_util;

use std::collections::BTreeMap;
use std::env;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::Error;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::wal::{Recovered, WalWriter, recover, seal_recovered, segment_path};

/// A record as the WAL sees it: the seq of op 0 and the batch body.
type Rec = (Seq, Vec<u8>);
/// Segment files by number.
type Segs = BTreeMap<u64, Vec<u8>>;

/// Segment header length.
const HDR: u64 = 64;
/// Record framing: 32-byte header (v2) plus 8-byte link.
const FRAME: u64 = 40;
const SEED_WAL: u64 = u64::from_le_bytes(*b"GLN-WAL-");
/// The v2 `head_check` seed (`src/coding.rs`, slice 033).
const SEED_WAL_HEAD: u64 = u64::from_le_bytes(*b"GLN-WALH");
/// The segment and record version.
const VERSION: u8 = 2;

// ---------------------------------------------------------------------------
// Spec encoder (P1), independent of wal.rs.
// ---------------------------------------------------------------------------

fn xxh3(b: &[u8], seed: u64) -> u64 {
    xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

enum Op {
    Put(Vec<u8>, Vec<u8>),
    Del(Vec<u8>),
    /// Slice 049a: op 3 (design 05 §2.1), `[start, end)`; `None` is no
    /// upper bound (`end_len = 0`).
    Range(Vec<u8>, Option<Vec<u8>>),
}

/// A `WriteBatch` body (batch.rs): `u32 count`, then per op
/// `u8 op, varint keyspace=0, varint key_len, [varint value_len], key, [value]`.
fn batch(ops: &[Op]) -> Vec<u8> {
    let mut b = (ops.len() as u32).to_le_bytes().to_vec();
    for op in ops {
        match op {
            Op::Put(k, v) => {
                b.push(1);
                put_varint(&mut b, 0);
                put_varint(&mut b, k.len() as u64);
                put_varint(&mut b, v.len() as u64);
                b.extend_from_slice(k);
                b.extend_from_slice(v);
            }
            Op::Del(k) => {
                b.push(2);
                put_varint(&mut b, 0);
                put_varint(&mut b, k.len() as u64);
                b.extend_from_slice(k);
            }
            Op::Range(s, e) => {
                b.push(3);
                put_varint(&mut b, 0);
                put_varint(&mut b, s.len() as u64);
                put_varint(&mut b, e.as_ref().map_or(0, |e| e.len() as u64));
                b.extend_from_slice(s);
                if let Some(e) = e {
                    b.extend_from_slice(e);
                }
            }
        }
    }
    b
}

fn put(k: &[u8], v: &[u8]) -> Op {
    Op::Put(k.to_vec(), v.to_vec())
}

fn del(k: &[u8]) -> Op {
    Op::Del(k.to_vec())
}

fn op_count(body: &[u8]) -> u64 {
    u64::from(u32::from_le_bytes(body[..4].try_into().unwrap()))
}

/// The seq the record after `r` gets: one per op.
fn seq_after(r: &Rec) -> Seq {
    r.0 + op_count(&r.1)
}

fn header_raw(
    magic: &[u8; 8],
    version: u32,
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
) -> Vec<u8> {
    let mut h = Vec::with_capacity(64);
    h.extend_from_slice(magic);
    h.extend_from_slice(&version.to_le_bytes());
    h.extend_from_slice(&0u32.to_le_bytes()); // flags
    for v in [number, prev, prev_end, first_seq, 0] {
        h.extend_from_slice(&v.to_le_bytes());
    }
    let c = xxh3(&h, SEED_WAL);
    h.extend_from_slice(&c.to_le_bytes());
    assert_eq!(h.len(), 64);
    h
}

fn header_bytes(number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> Vec<u8> {
    header_raw(
        b"GLUONWAL",
        u32::from(VERSION),
        number,
        prev,
        prev_end,
        first_seq,
    )
}

fn header_checksum(seg: &[u8]) -> u64 {
    u64::from_le_bytes(seg[56..64].try_into().unwrap())
}

/// One record with the given version and kind bytes (valid ones are 2 and 1),
/// chained to `prev_link`, with `synced_end` 64 (v2), in segment `seg_n`
/// (the number of its file): `head_check` is seeded with
/// `SEED_WAL_HEAD ^ seg_n` and the checksum with `SEED_WAL ^ seg_n` (slice
/// 033, review round 1 amendment). Returns the bytes and the record's link.
fn record_raw(
    version: u8,
    kind: u8,
    seq: Seq,
    body: &[u8],
    seg_n: u64,
    prev_link: u64,
) -> (Vec<u8>, u64) {
    let mut r = Vec::with_capacity(FRAME as usize + body.len());
    r.extend_from_slice(&(body.len() as u32).to_le_bytes());
    r.push(version);
    r.push(kind);
    r.extend_from_slice(&0u16.to_le_bytes()); // flags
    r.extend_from_slice(&seq.to_le_bytes());
    r.extend_from_slice(&(HDR as u32).to_le_bytes()); // synced_end
    let head_check = xxh3(&r, SEED_WAL_HEAD ^ seg_n) as u32;
    r.extend_from_slice(&head_check.to_le_bytes());
    let mut covered = r.clone();
    covered.extend_from_slice(body);
    let checksum = xxh3(&covered, SEED_WAL ^ seg_n);
    r.extend_from_slice(&checksum.to_le_bytes());
    r.extend_from_slice(body);
    let link = xxh3(&checksum.to_le_bytes(), prev_link);
    r.extend_from_slice(&link.to_le_bytes());
    (r, link)
}

/// A whole segment; `vk(i)` gives record `i`'s version and kind bytes.
fn segment_raw(
    number: u64,
    prev: u64,
    prev_end: u64,
    first_seq: Seq,
    recs: &[Rec],
    vk: impl Fn(usize) -> (u8, u8),
) -> Vec<u8> {
    let mut seg = header_bytes(number, prev, prev_end, first_seq);
    let mut link = header_checksum(&seg);
    for (i, (seq, body)) in recs.iter().enumerate() {
        let (v, k) = vk(i);
        let (bytes, l) = record_raw(v, k, *seq, body, number, link);
        seg.extend_from_slice(&bytes);
        link = l;
    }
    seg
}

fn segment_bytes(number: u64, prev: u64, prev_end: u64, first_seq: Seq, recs: &[Rec]) -> Vec<u8> {
    segment_raw(number, prev, prev_end, first_seq, recs, |_| (VERSION, 1))
}

/// End offset of each record of a segment holding `recs`.
fn rec_ends(recs: &[Rec]) -> Vec<u64> {
    let mut at = HDR;
    recs.iter()
        .map(|(_, b)| {
            at += FRAME + b.len() as u64;
            at
        })
        .collect()
}

/// `first_seq` of each group: its first record's seq, or for an empty group
/// the seq after everything before it.
fn first_seqs(groups: &[Vec<Rec>]) -> Vec<Seq> {
    let mut next = groups.iter().flatten().next().map(|r| r.0).unwrap_or(1);
    groups
        .iter()
        .map(|g| {
            let first = g.first().map(|r| r.0).unwrap_or(next);
            if let Some(last) = g.last() {
                next = seq_after(last);
            }
            first
        })
        .collect()
}

/// Segments `start, start + 1, ...`, one per group. The first has prev 0;
/// each later one points at its predecessor with `prev_end` = its full length.
fn encode_chain(start: u64, groups: &[Vec<Rec>]) -> Segs {
    let firsts = first_seqs(groups);
    let mut segs = Segs::new();
    let (mut prev, mut prev_end) = (0, 0);
    for (i, g) in groups.iter().enumerate() {
        let n = start + i as u64;
        let seg = segment_bytes(n, prev, prev_end, firsts[i], g);
        prev = n;
        prev_end = seg.len() as u64;
        segs.insert(n, seg);
    }
    segs
}

/// A single-op record at `seq` whose value is `vlen` bytes.
fn rec(seq: Seq, vlen: usize) -> Rec {
    let key = format!("key-{seq}");
    (
        seq,
        batch(&[put(key.as_bytes(), &vec![(seq as u8) ^ 0x5A; vlen])]),
    )
}

/// Single-op records with consecutive seqs from `first`.
fn recs(first: Seq, vlens: &[usize]) -> Vec<Rec> {
    vlens
        .iter()
        .enumerate()
        .map(|(i, &v)| rec(first + i as u64, v))
        .collect()
}

/// Three groups of records with sizes that cross 512-byte sectors.
fn three_groups() -> Vec<Vec<Rec>> {
    vec![
        recs(1, &[10, 700]),
        recs(3, &[0, 1100, 3]),
        recs(6, &[600, 5]),
    ]
}

// ---------------------------------------------------------------------------
// File-system helpers.
// ---------------------------------------------------------------------------

fn store() -> &'static Path {
    Path::new("/db")
}

/// The directory segments live in, whatever `segment_path` puts under the store.
fn wal_dir() -> PathBuf {
    segment_path(store(), 1)
        .parent()
        .expect("a segment path has a parent")
        .to_path_buf()
}

fn new_fs() -> SimFs {
    let fs = SimFs::new();
    fs.create_dir_all(&wal_dir()).unwrap();
    // The store and `wal/` directories are durable, as the engine makes them.
    let mut d = wal_dir();
    while d.pop() {
        fs.sync_dir(&d).unwrap();
    }
    fs
}

fn dynfs(fs: &SimFs) -> Arc<dyn Fs> {
    Arc::new(fs.clone())
}

/// A file system holding exactly `segs`, all durable.
fn build(segs: &Segs) -> SimFs {
    let fs = new_fs();
    for (n, bytes) in segs {
        let mut f = fs.create(&segment_path(store(), *n)).unwrap();
        if !bytes.is_empty() {
            f.append(bytes).unwrap();
        }
        f.sync().unwrap();
    }
    fs.sync_dir(&wal_dir()).unwrap();
    fs
}

/// Every segment file in `fs`.
fn read_segs(fs: &SimFs) -> Segs {
    let mut segs = Segs::new();
    for name in fs.list(&wal_dir()).unwrap() {
        let Some(stem) = name.strip_suffix(".log") else {
            continue;
        };
        if stem.len() != 16 {
            continue;
        }
        let Ok(n) = u64::from_str_radix(stem, 16) else {
            continue;
        };
        segs.insert(n, fs.read_all(&segment_path(store(), n)).unwrap());
    }
    segs
}

fn recover_fs(fs: &SimFs, floor: u64) -> gluon_storage::Result<Recovered> {
    recover(&dynfs(fs), store(), floor)
}

fn recover_ok(fs: &SimFs, floor: u64, ctx: &str) -> Recovered {
    recover_fs(fs, floor).unwrap_or_else(|e| panic!("{ctx}: recover failed: {e}"))
}

/// Slice FMT-A: authentic bytes of a newer build are refused as such.
fn expect_unsupported(r: gluon_storage::Result<Recovered>, n: u64, ctx: &str) {
    match r {
        Err(Error::UnsupportedVersion { path, .. }) => {
            let name = format!("{n:016x}.log");
            assert!(path.ends_with(&name), "{ctx}: names {}", path.display());
        }
        Err(e) => panic!("{ctx}: expected Error::UnsupportedVersion, got {e}"),
        Ok(r) => panic!(
            "{ctx}: expected Error::UnsupportedVersion, got Ok, tail {:?}",
            r.tail
        ),
    }
}

fn expect_corruption(r: gluon_storage::Result<Recovered>, ctx: &str) {
    match r {
        Err(Error::Corruption(_)) => {}
        Err(e) => panic!("{ctx}: expected Error::Corruption, got error {e}"),
        Ok(r) => panic!(
            "{ctx}: expected Error::Corruption, got Ok with {} records, tail {:?}",
            r.records.len(),
            r.tail
        ),
    }
}

fn sorted(mut v: Vec<u64>) -> Vec<u64> {
    v.sort_unstable();
    v
}

fn seqs(rs: &[Rec]) -> Vec<Seq> {
    rs.iter().map(|r| r.0).collect()
}

fn create(fs: &SimFs, number: u64, prev: u64, prev_end: u64, first_seq: Seq) -> WalWriter {
    WalWriter::create(&dynfs(fs), store(), number, prev, prev_end, first_seq)
        .unwrap_or_else(|e| panic!("create segment {number}: {e}"))
}

/// Writes `groups` with the writer: segment `start` first, a rollover before
/// each later group, a sync at the end. Returns `(number, len)` of each
/// segment as the writer reported it when it left that segment.
fn write_groups(fs: &SimFs, start: u64, groups: &[Vec<Rec>]) -> Vec<(u64, u64)> {
    let firsts = first_seqs(groups);
    let mut w = create(fs, start, 0, 0, firsts[0]);
    let mut out = Vec::new();
    for (i, g) in groups.iter().enumerate() {
        if i > 0 {
            out.push((w.number(), w.len()));
            w.rollover(start + i as u64, firsts[i]).unwrap();
        }
        for (seq, body) in g {
            w.append(*seq, body).unwrap();
        }
    }
    w.sync().unwrap();
    out.push((w.number(), w.len()));
    out
}

// ---------------------------------------------------------------------------
// Seeds and random workloads.
// ---------------------------------------------------------------------------

fn seeds() -> Vec<u64> {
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
        .unwrap_or(200);
    (0..n).collect()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
fn for_each_seed(test: &str, f: impl Fn(u64)) {
    for seed in seeds() {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            let msg = p
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
                .unwrap_or_default();
            panic!("{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {msg}");
        }
    }
}

fn rand_bytes(rng: &mut SimRng, n: u64) -> Vec<u8> {
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

fn rand_key(rng: &mut SimRng) -> Vec<u8> {
    match rng.below(5) {
        0 => Vec::new(),
        1 => vec![0xFF; 1 + rng.below(12) as usize],
        _ => {
            let n = 1 + rng.below(24);
            rand_bytes(rng, n)
        }
    }
}

/// A batch of 1 to 3 ops; about one value in six spans several sectors.
fn rand_body(rng: &mut SimRng) -> Vec<u8> {
    let n = 1 + rng.below(3);
    let ops: Vec<Op> = (0..n)
        .map(|_| {
            let k = rand_key(rng);
            if rng.chance(1, 5) {
                Op::Del(k)
            } else {
                let vlen = if rng.chance(1, 6) {
                    512 + rng.below(3000)
                } else {
                    rng.below(80)
                };
                Op::Put(k, rand_bytes(rng, vlen))
            }
        })
        .collect();
    batch(&ops)
}

/// What one life of the log attempted and what it was told is durable.
#[derive(Default)]
struct Life {
    /// Every record whose `append` was called, in order (the failing one too).
    attempted: Vec<Rec>,
    /// How many of `attempted` a successful `sync` or `rollover` covered.
    acked: usize,
}

/// Recovered records must be `durable` (what the previous recovery returned)
/// followed by a prefix of this life's attempted records that holds at least
/// every acknowledged one.
fn check_prefix(ctx: &str, got: &[Rec], durable: &[Rec], life: &Life) {
    assert!(
        got.len() >= durable.len() && got[..durable.len()] == *durable,
        "{ctx}: an earlier recovery returned seqs {:?}, now got {:?}",
        seqs(durable),
        seqs(got),
    );
    let new = &got[durable.len()..];
    assert!(
        new.len() <= life.attempted.len() && *new == life.attempted[..new.len()],
        "{ctx}: recovered records that are not a prefix of what this life appended \
         (resurrected or reordered): got seqs {:?} after the durable {}, attempted {:?}",
        seqs(new),
        durable.len(),
        seqs(&life.attempted),
    );
    assert!(
        new.len() >= life.acked,
        "{ctx}: lost acknowledged records: recovered {} of this life's {} acknowledged \
         (attempted {:?}, got {:?})",
        new.len(),
        life.acked,
        seqs(&life.attempted),
        seqs(new),
    );
}

/// Random appends, syncs and rollovers on `w`, after first re-appending
/// `retry` byte for byte. Stops at the first error (the power was cut).
fn drive(
    w: &mut WalWriter,
    rng: &mut SimRng,
    counter: &mut u64,
    seq: &mut Seq,
    retry: &[Rec],
    steps: u64,
    life: &mut Life,
) {
    for r in retry {
        assert_eq!(r.0, *seq, "test bug: retried record out of sequence");
        life.attempted.push(r.clone());
        if w.append(r.0, &r.1).is_err() {
            return;
        }
        *seq = seq_after(r);
    }
    for _ in 0..steps {
        match rng.below(10) {
            0..=5 => {
                let r = (*seq, rand_body(rng));
                *seq = seq_after(&r);
                life.attempted.push(r.clone());
                if w.append(r.0, &r.1).is_err() {
                    return;
                }
            }
            6 | 7 => {
                if w.sync().is_err() {
                    return;
                }
                life.acked = life.attempted.len();
            }
            _ => {
                *counter += 1;
                if w.rollover(*counter, *seq).is_err() {
                    return;
                }
                life.acked = life.attempted.len();
            }
        }
    }
}

/// `cycles` lives of the log on one seed. Each life opens a new segment after
/// the recovered tail (never appending to a recovered segment), sometimes
/// first retries the records the last crash lost with identical bytes, runs a
/// random workload, maybe with a power cut at a random op, and crashes.
/// Recovery after every crash must give the previous recovery's records plus
/// a prefix of what the life appended that covers every acknowledged record.
fn crash_cycles(seed: u64, cycles: usize, kind_of: impl Fn(&mut SimRng) -> CrashKind) {
    let mut rng = SimRng::new(seed);
    let mut fs = new_fs();
    audit_util::Knobs::from_env().apply(&fs);
    // As at the engine's first open: segment 1 is durable before the
    // manifest names it as the floor.
    let mut first = Some(create(&fs, 1, 0, 0, 1));
    let mut counter = 1;
    let mut seq: Seq = 1;
    let mut durable: Vec<Rec> = Vec::new();
    let mut tail = None;
    let mut retry: Vec<Rec> = Vec::new();
    for cycle in 0..cycles {
        let mut life = Life::default();
        if rng.chance(2, 3) {
            fs.cut_power_after(rng.below(150));
        }
        let steps = 5 + rng.below(35);
        let writer = match first.take() {
            Some(w) => Some(w),
            None => {
                let (prev, prev_end) = tail.expect("segment 1 is durable, so a tail exists");
                counter += 1;
                WalWriter::create(&dynfs(&fs), store(), counter, prev, prev_end, seq).ok()
            }
        };
        if let Some(mut w) = writer {
            drive(
                &mut w,
                &mut rng,
                &mut counter,
                &mut seq,
                &retry,
                steps,
                &mut life,
            );
        }
        let kind = kind_of(&mut rng);
        let img = fs.crash(kind, &mut rng);
        let ctx = format!("cycle {cycle} ({kind:?})");
        let r = recover_ok(&img, 1, &ctx);
        check_prefix(&ctx, &r.records, &durable, &life);
        let (tn, _) = r.tail.unwrap_or_else(|| panic!("{ctx}: no tail"));
        // Decision 12: the engine seals the recovered tail before anything
        // depends on it.
        seal_recovered(&dynfs(&img), store(), tn).unwrap_or_else(|e| panic!("{ctx}: seal: {e}"));
        assert!(
            r.chain.contains(&tn),
            "{ctx}: tail {tn} not in chain {:?}",
            r.chain
        );
        assert!(
            r.chain.contains(&1),
            "{ctx}: chain {:?} misses the floor",
            r.chain
        );
        assert!(
            r.chain.iter().all(|n| !r.garbage.contains(n)),
            "{ctx}: chain {:?} and garbage {:?} overlap",
            r.chain,
            r.garbage
        );

        let kept = r.records.len() - durable.len();
        let lost = &life.attempted[kept..];
        retry = if rng.chance(1, 2) {
            lost[..rng.below(lost.len() as u64 + 1) as usize].to_vec()
        } else {
            Vec::new()
        };
        durable = r.records;
        tail = r.tail;
        seq = durable.last().map(seq_after).unwrap_or(1);
        fs = img;
    }
}

// ---------------------------------------------------------------------------
// Criterion 1: format.
// ---------------------------------------------------------------------------

#[test]
fn segment_path_is_wal_dir_and_16_hex_digits() {
    let dir = segment_path(store(), 1).parent().map(Path::to_path_buf);
    for n in [1u64, 0xab, 0x0123_4567_89ab_cdef, u64::MAX] {
        let p = segment_path(store(), n);
        assert_eq!(
            p.file_name().and_then(|s| s.to_str()),
            Some(format!("{n:016x}.log").as_str()),
            "segment {n}"
        );
        assert!(
            p.starts_with(store()),
            "{} is not under the store",
            p.display()
        );
        assert_eq!(p.parent().map(Path::to_path_buf), dir, "segment {n}");
    }
}

#[test]
fn header_is_byte_exact() {
    let fs = new_fs();
    let (n, prev, prev_end, first) = (
        0x0123_4567_89AB_CDEF,
        0x0123_4567_89AB_CDEE,
        0xFEDC_BA98,
        0x00AB_CDEF_0123_4567,
    );
    let w = create(&fs, n, prev, prev_end, first);
    assert_eq!(w.number(), n);
    assert_eq!(w.len(), HDR);
    let file = fs.read_all(&segment_path(store(), n)).unwrap();
    assert_eq!(file.len(), 64);
    assert_eq!(&file[0x00..0x08], b"GLUONWAL", "magic");
    assert_eq!(file[0x08..0x0C], 2u32.to_le_bytes(), "version");
    assert_eq!(file[0x0C..0x10], 0u32.to_le_bytes(), "flags");
    assert_eq!(file[0x10..0x18], n.to_le_bytes(), "segment number");
    assert_eq!(file[0x18..0x20], prev.to_le_bytes(), "prev");
    assert_eq!(file[0x20..0x28], prev_end.to_le_bytes(), "prev_end");
    assert_eq!(file[0x28..0x30], first.to_le_bytes(), "first_seq");
    assert_eq!(file[0x30..0x38], 0u64.to_le_bytes(), "reserved");
    assert_eq!(
        file[0x38..0x40],
        xxh3(&file[..0x38], SEED_WAL).to_le_bytes(),
        "header checksum"
    );
    assert_eq!(file, header_bytes(n, prev, prev_end, first));
}

/// Golden bytes: a fixed segment, compared with the spec encoder and with a
/// fixed XXH3-64 (seed 0) of the whole file.
#[test]
fn golden_segment_bytes() {
    // Slice 033: the v2 layout, 32-byte record header (v1 was
    // 0x97DB_9295_A494_27F7), records seeded with the segment number
    // (review round 1; before it, 0x8464_0FC0_3E72_826F).
    const GOLDEN: u64 = 0x25C3_59BA_3F99_C158;
    let records: Vec<Rec> = vec![
        (100, batch(&[put(b"", b"")])),
        (101, batch(&[put(&[0xFF; 8], b"value"), del(b"k")])),
        (103, batch(&[del(&[0xFF; 3])])),
        (104, batch(&[put(b"wide", &[0xA7; 600])])),
    ];
    let expected = segment_bytes(7, 6, 0x1234, 100, &records);
    assert_eq!(
        xxh3(&expected, 0),
        GOLDEN,
        "spec encoder drifted from the pinned golden hash"
    );

    let fs = new_fs();
    let mut w = create(&fs, 7, 6, 0x1234, 100);
    for (seq, body) in &records {
        w.append(*seq, body).unwrap();
    }
    w.sync().unwrap();
    let file = fs.read_all(&segment_path(store(), 7)).unwrap();
    assert_eq!(w.len(), file.len() as u64);
    assert_eq!(file.len(), expected.len(), "segment length");
    if let Some(i) = (0..file.len()).find(|&i| file[i] != expected[i]) {
        panic!(
            "first differing byte at offset {i:#x}: wrote {:#04x}, P1 says {:#04x}",
            file[i], expected[i]
        );
    }
    assert_eq!(xxh3(&file, 0), GOLDEN);
}

// ---------------------------------------------------------------------------
// Criterion 2: round trip.
// ---------------------------------------------------------------------------

#[test]
fn round_trip_across_rollovers() {
    let groups = vec![
        recs(1, &[0, 10]),
        recs(3, &[700, 1500, 3]),
        Vec::new(), // a segment with no records
        recs(6, &[64, 65_536]),
    ];
    let fs = new_fs();
    let lens = write_groups(&fs, 1, &groups);
    assert_eq!(
        lens.iter().map(|l| l.0).collect::<Vec<_>>(),
        vec![1, 2, 3, 4],
        "number() after each rollover"
    );

    // Every segment, header included, is what P1 says: prev and prev_end
    // point at the predecessor's end, first_seq is the next seq.
    let segs = read_segs(&fs);
    let expected = encode_chain(1, &groups);
    assert_eq!(
        segs.keys().collect::<Vec<_>>(),
        expected.keys().collect::<Vec<_>>()
    );
    for (i, (n, len)) in lens.iter().enumerate() {
        assert_eq!(*len, segs[n].len() as u64, "len() of segment {n}");
        assert!(
            segs[n] == expected[n],
            "segment {n} (group {i}) bytes differ from P1"
        );
    }

    let all: Vec<Rec> = groups.concat();
    for floor in [0, 1] {
        let ctx = format!("floor {floor}");
        let r = recover_ok(&fs, floor, &ctx);
        assert!(r.records == all, "{ctx}: got seqs {:?}", seqs(&r.records));
        assert_eq!(r.tail, Some(lens[3]), "{ctx}: tail");
        assert_eq!(sorted(r.chain), vec![1, 2, 3, 4], "{ctx}: chain");
        assert!(r.garbage.is_empty(), "{ctx}: garbage {:?}", r.garbage);
        assert_eq!(r.max_seq, 7, "{ctx}: max_seq");
    }
}

#[test]
fn round_trip_edge_bodies() {
    let bodies = vec![
        batch(&[put(b"", b"")]),
        batch(&[put(&[0xFF; 1024], &[0xFF; 10])]),
        batch(&[del(&[0xFF])]),
        batch(&[put(b"a", b"1"), del(b"a"), put(b"a", b"2")]),
        batch(&[put(b"big", &vec![0x3C; 1 << 20])]),
        batch(&[del(b"")]),
    ];
    let mut seq = 1;
    let records: Vec<Rec> = bodies
        .into_iter()
        .map(|b| {
            let r = (seq, b);
            seq = seq_after(&r);
            r
        })
        .collect();
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    for (s, b) in &records {
        w.append(*s, b).unwrap();
    }
    w.sync().unwrap();
    let end = w.len();
    let r = recover_ok(&fs, 1, "edge bodies");
    assert!(r.records == records, "got seqs {:?}", seqs(&r.records));
    assert_eq!(r.tail, Some((1, end)));
    assert_eq!(end, *rec_ends(&records).last().unwrap());
}

#[test]
fn empty_log_recovers_nothing() {
    let fs = new_fs();
    let r = recover_ok(&fs, 0, "empty wal dir");
    assert!(r.records.is_empty());
    assert_eq!(r.tail, None);
    assert!(r.chain.is_empty());
    assert!(r.garbage.is_empty());
}

/// Differential: random appends, syncs and rollovers, then recovery on the
/// live file system equals the model exactly.
#[test]
fn random_round_trip_matches_model() {
    for_each_seed("random_round_trip_matches_model", |seed| {
        let mut rng = SimRng::new(seed ^ 0xD1FF);
        let fs = new_fs();
        let mut w = create(&fs, 1, 0, 0, 1);
        let mut model: Vec<Rec> = Vec::new();
        let mut seq = 1;
        let mut n = 1;
        for _ in 0..rng.below(60) {
            match rng.below(10) {
                0..=6 => {
                    let r = (seq, rand_body(&mut rng));
                    seq = seq_after(&r);
                    w.append(r.0, &r.1).unwrap();
                    model.push(r);
                }
                7 | 8 => w.sync().unwrap(),
                _ => {
                    n += 1;
                    w.rollover(n, seq).unwrap();
                    assert_eq!(w.number(), n);
                    assert_eq!(w.len(), HDR);
                }
            }
        }
        w.sync().unwrap();
        let r = recover_ok(&fs, 1, "live fs");
        assert!(
            r.records == model,
            "got seqs {:?}, model {:?}",
            seqs(&r.records),
            seqs(&model)
        );
        assert_eq!(r.tail, Some((n, w.len())));
        assert_eq!(sorted(r.chain), (1..=n).collect::<Vec<_>>());
        assert!(r.garbage.is_empty());
    });
}

// ---------------------------------------------------------------------------
// Criterion 3: rollover and creation order. Canaries of criterion 10.
// ---------------------------------------------------------------------------

/// `create` returns only after the header is synced and the directory entry is
/// durable, so every power-loss image has the segment with a valid header.
/// Canary: deleting the `sync_dir` after creating a segment fails this.
#[test]
fn create_is_durable_when_it_returns() {
    let fs = new_fs();
    let w = create(&fs, 1, 0, 0, 1);
    assert_eq!(w.len(), HDR);
    let mut rng = SimRng::new(0xC4EA7E);
    for i in 0..64 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let ctx = format!("power-loss image {i}");
        let r = recover_ok(&img, 1, &ctx);
        assert_eq!(
            r.tail,
            Some((1, HDR)),
            "{ctx}: segment 1 not durable after create returned"
        );
        assert_eq!(r.chain, vec![1], "{ctx}");
        assert!(r.records.is_empty() && r.garbage.is_empty(), "{ctx}");
    }
}

/// After `rollover` returns, segment N holds every record appended to it and
/// segment N+1 exists with a valid header, in every power-loss image.
/// Canaries: deleting the `sync` of segment N in rollover, or the `sync_dir`
/// after creating N+1, fails this.
#[test]
fn rollover_is_durable_when_it_returns() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let rs = recs(1, &[300, 1500, 40, 900]);
    for (s, b) in &rs {
        w.append(*s, b).unwrap(); // not synced
    }
    let end1 = w.len();
    assert_eq!(
        end1,
        *rec_ends(&rs).last().unwrap(),
        "len() counts header and records"
    );
    w.rollover(2, 5).unwrap();
    assert_eq!(w.number(), 2);
    assert_eq!(w.len(), HDR);
    let mut rng = SimRng::new(0x2011);
    for i in 0..64 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let ctx = format!("power-loss image {i}");
        let r = recover_ok(&img, 1, &ctx);
        assert!(
            r.records == rs,
            "{ctx}: segment 1 not durable after rollover: got seqs {:?}",
            seqs(&r.records)
        );
        assert_eq!(
            r.tail,
            Some((2, HDR)),
            "{ctx}: segment 2 not durable after rollover"
        );
        assert_eq!(sorted(r.chain), vec![1, 2], "{ctx}");
        assert!(r.garbage.is_empty(), "{ctx}: garbage {:?}", r.garbage);
        let seg1 = img.read_all(&segment_path(store(), 1)).unwrap();
        assert_eq!(seg1.len() as u64, end1, "{ctx}: segment 1 length");
    }
}

/// Cuts power after every possible number of fs operations of a script with
/// two rollovers, then checks process-crash and power-loss images: recovery
/// succeeds and returns a prefix that holds every acknowledged record. Fails
/// if N+1's header and entry can become durable before N's records.
#[test]
fn power_cut_at_every_op_of_rollovers() {
    let rs: Vec<Rec> = recs(1, &[20, 1200, 30, 2000, 8, 700, 50]);
    let script = |fs: &SimFs, life: &mut Life| -> Option<()> {
        let mut w = WalWriter::create(&dynfs(fs), store(), 1, 0, 0, 1).ok()?;
        let app = |w: &mut WalWriter, life: &mut Life, i: usize| -> Option<()> {
            life.attempted.push(rs[i].clone());
            w.append(rs[i].0, &rs[i].1).ok()
        };
        app(&mut w, life, 0)?;
        app(&mut w, life, 1)?;
        w.sync().ok()?;
        life.acked = 2;
        app(&mut w, life, 2)?;
        app(&mut w, life, 3)?;
        w.rollover(2, 5).ok()?;
        life.acked = 4;
        app(&mut w, life, 4)?;
        w.sync().ok()?;
        life.acked = 5;
        app(&mut w, life, 5)?;
        w.rollover(3, 7).ok()?;
        life.acked = 6;
        app(&mut w, life, 6)?;
        w.sync().ok()?;
        life.acked = 7;
        Some(())
    };
    let mut rng = SimRng::new(0x5EE9);
    for k in 0.. {
        assert!(k < 10_000, "script never finished");
        let fs = new_fs();
        fs.cut_power_after(k);
        let mut life = Life::default();
        let finished = script(&fs, &mut life).is_some();
        for i in 0..25 {
            let kind = if i == 0 {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            };
            let img = fs.crash(kind, &mut rng);
            let ctx = format!("power cut after {k} ops, image {i} ({kind:?})");
            // Floor 0: the cut may come before segment 1 is durable.
            let r = recover_ok(&img, 0, &ctx);
            check_prefix(&ctx, &r.records, &[], &life);
            if finished {
                assert!(
                    r.records == rs,
                    "{ctx}: script finished but records are missing"
                );
            }
        }
        if finished {
            break;
        }
    }
}

/// `sync` makes every earlier record durable; later unsynced ones may tear.
#[test]
fn sync_covers_every_earlier_record() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let rs = recs(1, &[5, 1800, 0, 513, 40, 2500]);
    for (s, b) in &rs[..4] {
        w.append(*s, b).unwrap();
    }
    w.sync().unwrap();
    for (s, b) in &rs[4..] {
        w.append(*s, b).unwrap();
    }
    let life = Life {
        attempted: rs.clone(),
        acked: 4,
    };
    let mut rng = SimRng::new(0x5C);
    for i in 0..64 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let ctx = format!("power-loss image {i}");
        let r = recover_ok(&img, 1, &ctx);
        check_prefix(&ctx, &r.records, &[], &life);
    }
}

/// A failed sync is reported, and what it covered is not assumed durable.
#[test]
fn failed_sync_is_an_error() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let rs = recs(1, &[100, 900]);
    w.append(rs[0].0, &rs[0].1).unwrap();
    w.sync().unwrap();
    w.append(rs[1].0, &rs[1].1).unwrap();
    fs.set_fail_syncs(true);
    assert!(w.sync().is_err(), "sync must report the simulated failure");
    let life = Life {
        attempted: rs.clone(),
        acked: 1,
    };
    let mut rng = SimRng::new(0xFA11);
    for i in 0..32 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let ctx = format!("power-loss image {i}");
        let r = recover_ok(&img, 1, &ctx);
        check_prefix(&ctx, &r.records, &[], &life);
    }
}

// ---------------------------------------------------------------------------
// Criterion 4: the torn tail.
// ---------------------------------------------------------------------------

/// Truncating the tail at every offset recovers exactly the complete records
/// before the cut. A cut inside the header leaves the tail invalid: it is
/// garbage and the predecessor becomes the tail.
#[test]
fn tail_truncated_at_every_offset() {
    let groups = vec![recs(1, &[10, 700]), recs(3, &[0, 1100, 3, 600])];
    let segs = encode_chain(1, &groups);
    let ends = rec_ends(&groups[1]);
    let tail = segs[&2].clone();
    for t in 0..=tail.len() {
        let mut m = segs.clone();
        m.insert(2, tail[..t].to_vec());
        let ctx = format!("tail truncated to {t} bytes");
        let r = recover_ok(&build(&m), 1, &ctx);
        if (t as u64) < HDR {
            assert!(
                r.records == groups[0],
                "{ctx}: got seqs {:?}",
                seqs(&r.records)
            );
            assert_eq!(r.tail, Some((1, segs[&1].len() as u64)), "{ctx}");
            assert_eq!(r.chain, vec![1], "{ctx}");
            assert_eq!(r.garbage, vec![2], "{ctx}");
        } else {
            let k = ends.iter().filter(|&&e| e <= t as u64).count();
            let want: Vec<Rec> = groups[0].iter().chain(&groups[1][..k]).cloned().collect();
            assert!(r.records == want, "{ctx}: got seqs {:?}", seqs(&r.records));
            let end = if k == 0 { HDR } else { ends[k - 1] };
            assert_eq!(r.tail, Some((2, end)), "{ctx}");
            assert_eq!(sorted(r.chain), vec![1, 2], "{ctx}");
            assert!(r.garbage.is_empty(), "{ctx}: garbage {:?}", r.garbage);
        }
    }
}

/// The same for a log of one segment, from a complete header on.
#[test]
fn only_segment_truncated_at_every_offset() {
    let rs = recs(1, &[1, 513, 0, 40]);
    let seg = segment_bytes(1, 0, 0, 1, &rs);
    let ends = rec_ends(&rs);
    for t in HDR as usize..=seg.len() {
        let ctx = format!("segment truncated to {t} bytes");
        let r = recover_ok(&build(&Segs::from([(1, seg[..t].to_vec())])), 1, &ctx);
        let k = ends.iter().filter(|&&e| e <= t as u64).count();
        assert!(
            r.records == rs[..k],
            "{ctx}: got seqs {:?}",
            seqs(&r.records)
        );
        assert_eq!(
            r.tail,
            Some((1, if k == 0 { HDR } else { ends[k - 1] })),
            "{ctx}"
        );
        assert_eq!(
            r.max_seq,
            if k == 0 { 0 } else { rs[k - 1].0 },
            "{ctx}: max_seq"
        );
    }
}

/// A flipped byte anywhere in the tail stops recovery before the damaged
/// record (or, in the header, makes the tail garbage). Never an error.
#[test]
fn tail_byte_flip_stops_before_the_damaged_record() {
    let groups = vec![recs(1, &[10]), recs(2, &[0, 900, 3])];
    let segs = encode_chain(1, &groups);
    let ends = rec_ends(&groups[1]);
    let tail = segs[&2].clone();
    for i in 0..tail.len() {
        let mut m = segs.clone();
        m.get_mut(&2).unwrap()[i] ^= 1 << (i % 8);
        let ctx = format!("tail byte {i} flipped");
        let r = recover_ok(&build(&m), 1, &ctx);
        if (i as u64) < HDR {
            assert!(
                r.records == groups[0],
                "{ctx}: got seqs {:?}",
                seqs(&r.records)
            );
            assert_eq!(r.tail, Some((1, segs[&1].len() as u64)), "{ctx}");
            assert_eq!(r.garbage, vec![2], "{ctx}");
        } else {
            let j = ends.iter().filter(|&&e| e <= i as u64).count(); // damaged record
            let want: Vec<Rec> = groups[0].iter().chain(&groups[1][..j]).cloned().collect();
            assert!(r.records == want, "{ctx}: got seqs {:?}", seqs(&r.records));
            assert_eq!(
                r.tail,
                Some((2, if j == 0 { HDR } else { ends[j - 1] })),
                "{ctx}"
            );
        }
    }
}

/// A record with a valid checksum and link but a version other than 2 or a
/// kind other than 1 is another build's, not a tear (slice FMT-A).
#[test]
fn tail_record_with_bad_version_or_kind_is_unsupported() {
    let groups = three_groups();
    let firsts = first_seqs(&groups);
    for (what, vk) in [
        ("version 1", (1u8, 1u8)),
        ("version 3", (3, 1)),
        ("version 0", (0, 1)),
        ("kind 2", (VERSION, 2)),
        ("kind 0", (VERSION, 0)),
    ] {
        for bad in 0..groups[2].len() {
            let mut segs = encode_chain(1, &groups);
            let prev_end = segs[&2].len() as u64;
            let seg3 = segment_raw(3, 2, prev_end, firsts[2], &groups[2], |i| {
                if i == bad { vk } else { (VERSION, 1) }
            });
            segs.insert(3, seg3);
            let ctx = format!("tail record {bad} with {what}");
            expect_unsupported(recover_fs(&build(&segs), 1), 3, &ctx);
        }
    }
}

// ---------------------------------------------------------------------------
// Criterion 6: corruption before a successor's prev_end.
// ---------------------------------------------------------------------------

#[test]
fn non_tail_byte_flip_is_corruption() {
    let segs = encode_chain(1, &three_groups());
    for n in [1u64, 2] {
        for i in 0..segs[&n].len() {
            let mut m = segs.clone();
            m.get_mut(&n).unwrap()[i] ^= 1 << (i % 8);
            expect_corruption(
                recover_fs(&build(&m), 1),
                &format!("segment {n} byte {i} flipped"),
            );
        }
    }
}

/// A non-tail segment shorter than its successor's prev_end lost synced data.
#[test]
fn non_tail_truncation_is_corruption() {
    let segs = encode_chain(1, &three_groups());
    for n in [1u64, 2] {
        for t in 0..segs[&n].len() {
            let mut m = segs.clone();
            m.get_mut(&n).unwrap().truncate(t);
            expect_corruption(
                recover_fs(&build(&m), 1),
                &format!("segment {n} truncated to {t} bytes"),
            );
        }
    }
}

#[test]
fn missing_segment_on_the_chain_is_corruption() {
    let segs = encode_chain(1, &three_groups());
    for n in [1u64, 2] {
        let mut m = segs.clone();
        m.remove(&n);
        expect_corruption(recover_fs(&build(&m), 1), &format!("segment {n} missing"));
    }
}

/// Header and record checks other than the checksum also apply on the chain:
/// a magic that is wrong under a valid checksum is corruption; a version or
/// kind is another build's (slice FMT-A).
#[test]
fn non_tail_bad_magic_is_corruption_and_version_or_kind_unsupported() {
    let groups = three_groups();
    let firsts = first_seqs(&groups);
    let segs = encode_chain(1, &groups);
    let len1 = segs[&1].len() as u64;

    let bad_header = |h: Vec<u8>| {
        let mut m = segs.clone();
        // Records chain from the header checksum, so re-encode them too.
        let mut link = header_checksum(&h);
        let mut seg2 = h;
        for (s, b) in &groups[1] {
            // Segment 2's records: seeded with its number.
            let (bytes, l) = record_raw(VERSION, 1, *s, b, 2, link);
            seg2.extend_from_slice(&bytes);
            link = l;
        }
        m.insert(2, seg2);
        recover_fs(&build(&m), 1)
    };
    let what = "segment 2 header version 3";
    let h = header_raw(b"GLUONWAL", 3, 2, 1, len1, firsts[1]);
    expect_unsupported(bad_header(h), 2, what);
    let what = "segment 2 header magic";
    let h = header_raw(b"GLUONWAX", 2, 2, 1, len1, firsts[1]);
    expect_corruption(bad_header(h), what);

    for (what, vk) in [("version 1", (1u8, 1u8)), ("kind 2", (VERSION, 2))] {
        for bad in 0..groups[1].len() {
            let mut m = segs.clone();
            m.insert(
                2,
                segment_raw(2, 1, len1, firsts[1], &groups[1], |i| {
                    if i == bad { vk } else { (VERSION, 1) }
                }),
            );
            // Segment 3's prev_end still covers every record of segment 2.
            assert_eq!(m[&2].len(), segs[&2].len());
            expect_unsupported(
                recover_fs(&build(&m), 1),
                2,
                &format!("segment 2 record {bad} with {what}"),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Criterion 7: no resurrection.
// ---------------------------------------------------------------------------

/// Bytes after the successor's prev_end are never read, even valid records.
#[test]
fn records_past_prev_end_are_never_read() {
    let a = recs(1, &[10, 700, 30]); // A, B, C
    let end_b = rec_ends(&a)[1];
    let d = rec(3, 55); // D reuses C's seq, as a write after recovery would
    for junk in [false, true] {
        let mut seg1 = segment_bytes(1, 0, 0, 1, &a);
        if junk {
            for (i, b) in seg1[end_b as usize..].iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(37) ^ 0xC3;
            }
        }
        let seg2 = segment_bytes(2, 1, end_b, 3, std::slice::from_ref(&d));
        let segs = Segs::from([(1, seg1), (2, seg2)]);
        let ctx = format!(
            "past prev_end: {}",
            if junk { "junk" } else { "valid record C" }
        );
        let r = recover_ok(&build(&segs), 1, &ctx);
        let want = vec![a[0].clone(), a[1].clone(), d.clone()];
        assert!(r.records == want, "{ctx}: got seqs {:?}", seqs(&r.records));
        assert_eq!(r.tail, Some((2, HDR + FRAME + d.1.len() as u64)), "{ctx}");
        assert_eq!(sorted(r.chain), vec![1, 2], "{ctx}");
    }
}

/// Review finding B1: B lost, C persisted; recovery drops both. The client
/// retries B with identical bytes and seq, into a new segment. C must not
/// come back, even though it is intact in segment 1.
#[test]
fn identical_retry_after_a_non_prefix_tear_does_not_resurrect() {
    let fs = new_fs();
    let mut w = create(&fs, 1, 0, 0, 1);
    let rs = recs(1, &[40, 1500, 20]); // A, B, C
    w.append(rs[0].0, &rs[0].1).unwrap();
    w.sync().unwrap();
    w.append(rs[1].0, &rs[1].1).unwrap();
    w.append(rs[2].0, &rs[2].1).unwrap();
    w.sync().unwrap();

    // The tear: B's bytes never reached the disk, C's did.
    let ends = rec_ends(&rs);
    let mut segs = read_segs(&fs);
    segs.get_mut(&1).unwrap()[ends[0] as usize..ends[1] as usize].fill(0);
    let fs = build(&segs);

    let r1 = recover_ok(&fs, 1, "first recovery");
    assert!(
        r1.records == rs[..1],
        "first recovery: got seqs {:?}",
        seqs(&r1.records)
    );
    assert_eq!(r1.tail, Some((1, ends[0])));

    let mut w = create(&fs, 2, 1, ends[0], rs[1].0);
    w.append(rs[1].0, &rs[1].1).unwrap();
    w.sync().unwrap();
    let want = rs[..2].to_vec();
    let r2 = recover_ok(&fs, 1, "second recovery");
    assert!(
        r2.records == want,
        "second recovery: got seqs {:?}",
        seqs(&r2.records)
    );
    let mut rng = SimRng::new(0xB1);
    for i in 0..16 {
        let img = fs.crash(CrashKind::PowerLoss, &mut rng);
        let r = recover_ok(&img, 1, &format!("power-loss image {i}"));
        assert!(
            r.records == want,
            "image {i}: got seqs {:?}",
            seqs(&r.records)
        );
    }
}

// ---------------------------------------------------------------------------
// Criterion 8: garbage.
// ---------------------------------------------------------------------------

#[test]
fn newest_segment_with_invalid_header_is_garbage() {
    let groups = three_groups();
    let segs = encode_chain(1, &groups);
    let mut junk = vec![0u8; 100];
    for (i, b) in junk.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(91) ^ 0x17;
    }
    let mut zeroed = segs[&2].clone();
    zeroed[..64].fill(0);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty file", Vec::new()),
        (
            "partial header",
            header_bytes(4, 3, segs[&3].len() as u64, 8)[..40].to_vec(),
        ),
        ("junk", junk),
        ("zeroed header over valid records", zeroed),
    ];
    let all: Vec<Rec> = groups.concat();
    for (what, bytes) in cases {
        let mut m = segs.clone();
        m.insert(4, bytes);
        let r = recover_ok(&build(&m), 1, what);
        assert!(r.records == all, "{what}: got seqs {:?}", seqs(&r.records));
        assert_eq!(r.tail, Some((3, segs[&3].len() as u64)), "{what}");
        assert_eq!(sorted(r.chain), vec![1, 2, 3], "{what}");
        assert_eq!(r.garbage, vec![4], "{what}");
    }
}

/// Segments off the chain, with a valid header and valid records or with an
/// invalid header, are garbage and their records are ignored.
#[test]
fn segments_off_the_chain_are_garbage() {
    let a = recs(1, &[10, 700]);
    let len1 = *rec_ends(&a).last().unwrap();
    let seg1 = segment_bytes(1, 0, 0, 1, &a);
    let b = recs(3, &[1, 2, 3]);
    let c = recs(3, &[900, 4]);
    let seg3 = segment_bytes(3, 1, len1, 3, &c);
    let cases: Vec<(&str, Vec<u8>)> = vec![
        ("valid header and records", segment_bytes(2, 1, len1, 3, &b)),
        ("invalid header", {
            let mut s = segment_bytes(2, 1, len1, 3, &b);
            s[0x10] ^= 0xFF;
            s
        }),
        ("empty file", Vec::new()),
    ];
    let want: Vec<Rec> = a.iter().chain(&c).cloned().collect();
    for (what, seg2) in cases {
        let segs = Segs::from([(1, seg1.clone()), (2, seg2), (3, seg3.clone())]);
        let r = recover_ok(&build(&segs), 1, what);
        assert!(r.records == want, "{what}: got seqs {:?}", seqs(&r.records));
        assert_eq!(sorted(r.chain), vec![1, 3], "{what}");
        assert_eq!(r.garbage, vec![2], "{what}");
        assert_eq!(r.tail, Some((3, *rec_ends(&c).last().unwrap())), "{what}");
    }
}

// ---------------------------------------------------------------------------
// Criterion 9: the floor.
// ---------------------------------------------------------------------------

/// Segments below the floor are not read: whatever state they are in, the
/// result is the chain from the floor up.
#[test]
fn segments_below_the_floor_are_not_read() {
    let groups = three_groups();
    let segs = encode_chain(2, &groups); // segments 2, 3, 4
    let want: Vec<Rec> = groups[1].iter().chain(&groups[2]).cloned().collect();
    let mut cases: Vec<(&str, Segs)> = vec![("intact", segs.clone())];
    let mut m = segs.clone();
    m.remove(&2);
    cases.push(("deleted", m));
    let mut m = segs.clone();
    m.get_mut(&2).unwrap().truncate(70);
    cases.push(("truncated", m));
    let mut m = segs.clone();
    m.get_mut(&2).unwrap()[100] ^= 0x40;
    cases.push(("flipped byte", m));
    let mut m = segs.clone();
    m.get_mut(&2).unwrap()[0x20] ^= 0x01;
    cases.push(("flipped header", m));
    let mut m = segs.clone();
    m.insert(1, b"not a segment".to_vec());
    cases.push(("junk segment 1", m));

    for (what, m) in cases {
        let ctx = format!("segment 2 {what}, floor 3");
        let r = recover_ok(&build(&m), 3, &ctx);
        assert!(r.records == want, "{ctx}: got seqs {:?}", seqs(&r.records));
        assert_eq!(sorted(r.chain), vec![3, 4], "{ctx}");
        assert_eq!(r.tail, Some((4, segs[&4].len() as u64)), "{ctx}");
    }

    // Control: with the floor at 2, the damage is on the chain.
    let mut m = segs.clone();
    m.get_mut(&2).unwrap().truncate(70);
    expect_corruption(recover_fs(&build(&m), 2), "segment 2 truncated, floor 2");
}

// ---------------------------------------------------------------------------
// Corrupt input never panics.
// ---------------------------------------------------------------------------

/// Random damage to a chain of segments: flips, truncations, junk appended,
/// segments deleted or replaced. Recovery returns an error or a prefix of the
/// records, and never panics.
#[test]
fn damaged_segments_never_panic() {
    for_each_seed("damaged_segments_never_panic", |seed| {
        let mut rng = SimRng::new(seed ^ 0xBAD);
        let mut groups = Vec::new();
        let mut seq = 1;
        for _ in 0..3 {
            let g: Vec<Rec> = (0..rng.below(4))
                .map(|_| {
                    let r = (seq, rand_body(&mut rng));
                    seq = seq_after(&r);
                    r
                })
                .collect();
            groups.push(g);
        }
        let all: Vec<Rec> = groups.concat();
        let mut segs = encode_chain(1, &groups);
        for _ in 0..1 + rng.below(4) {
            let n = 1 + rng.below(3);
            let Some(s) = segs.get_mut(&n) else { continue };
            match rng.below(6) {
                0 | 1 if !s.is_empty() => {
                    let i = rng.below(s.len() as u64) as usize;
                    s[i] ^= 1 << rng.below(8);
                }
                2 => {
                    let t = rng.below(s.len() as u64 + 1) as usize;
                    s.truncate(t);
                }
                3 => {
                    let k = rng.below(200);
                    s.extend(rand_bytes(&mut rng, k));
                }
                4 => {
                    segs.remove(&n);
                }
                _ => {
                    let k = rng.below(300);
                    *s = rand_bytes(&mut rng, k);
                }
            }
        }
        if let Ok(r) = recover_fs(&build(&segs), 1) {
            assert!(
                r.records.len() <= all.len() && r.records == all[..r.records.len()],
                "recovered records that are not a prefix: got seqs {:?}, wrote {:?}",
                seqs(&r.records),
                seqs(&all)
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Criteria 5 and 7: power loss over many seeds.
// ---------------------------------------------------------------------------

/// Criterion 5: one power loss at a random point of a random workload, with
/// non-prefix tears. Recovery returns a prefix holding every acked record.
#[test]
fn power_loss_recovers_an_acknowledged_prefix() {
    for_each_seed("power_loss_recovers_an_acknowledged_prefix", |seed| {
        crash_cycles(seed, 1, |_| CrashKind::PowerLoss);
    });
}

/// Criterion 7: four lives per seed (three recover-write-crash cycles after
/// the first crash), with identical retries of lost records.
#[test]
fn power_loss_cycles_never_resurrect() {
    for_each_seed("power_loss_cycles_never_resurrect", |seed| {
        crash_cycles(seed.wrapping_add(1 << 32), 4, |_| CrashKind::PowerLoss);
    });
}

/// The same cycles with process crashes mixed in.
#[test]
fn mixed_crash_cycles_never_resurrect() {
    for_each_seed("mixed_crash_cycles_never_resurrect", |seed| {
        crash_cycles(seed.wrapping_add(2 << 32), 4, |rng| {
            if rng.chance(1, 2) {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            }
        });
    });
    // Slice 031 (review L5): what the new knobs changed (counted over this
    // binary's tests so far).
    eprintln!("wal_crash: knob firings: {}", audit_util::knob_firings());
}

// ---------------------------------------------------------------------------
// Slice 049a: records holding batch op 3 (design 05 §2.1). The WAL's rules
// do not change (no `RECORD_VERSION` bump, §7); these check that records
// holding op 3 are appended, recovered intact and torn or lost by today's
// rules.
// ---------------------------------------------------------------------------

/// A batch of 1 to 3 ops, at least one of them op 3: bounded (start below
/// end) or unbounded, empty starts, `FF` keys and 1,024-byte bounds among
/// them; puts and deletes beside.
fn rand_range_body(rng: &mut SimRng) -> Vec<u8> {
    let n = 1 + rng.below(3);
    let at = rng.below(n);
    let ops: Vec<Op> = (0..n)
        .map(|i| {
            if i == at || rng.chance(1, 3) {
                let mut s = rand_key(rng);
                if rng.chance(1, 10) {
                    s = vec![0xFF; 1024];
                }
                let e = if rng.chance(1, 4) || s == vec![0xFF; 1024] {
                    None
                } else {
                    // An end above the start: the start with a byte after it.
                    let mut e = s.clone();
                    if e.len() < 1024 {
                        e.push(rng.next_u64() as u8);
                    } else {
                        e = vec![0xFF; 1024];
                        if s == e {
                            return Op::Range(s, None);
                        }
                    }
                    Some(e)
                };
                Op::Range(s, e)
            } else if rng.chance(1, 4) {
                Op::Del(rand_key(rng))
            } else {
                let vlen = rng.below(80);
                Op::Put(rand_key(rng), rand_bytes(rng, vlen))
            }
        })
        .collect();
    batch(&ops)
}

/// [`crash_cycles`] with every appended record holding op 3.
fn range_crash_cycles(seed: u64, cycles: usize, kind_of: impl Fn(&mut SimRng) -> CrashKind) {
    let mut rng = SimRng::new(seed ^ 0x049A_0000);
    let mut fs = new_fs();
    audit_util::Knobs::from_env().apply(&fs);
    let mut first = Some(create(&fs, 1, 0, 0, 1));
    let mut counter = 1;
    let mut seq: Seq = 1;
    let mut durable: Vec<Rec> = Vec::new();
    let mut tail = None;
    for cycle in 0..cycles {
        let mut life = Life::default();
        if rng.chance(2, 3) {
            fs.cut_power_after(rng.below(150));
        }
        let steps = 5 + rng.below(35);
        let writer = match first.take() {
            Some(w) => Some(w),
            None => {
                let (prev, prev_end) = tail.expect("segment 1 is durable, so a tail exists");
                counter += 1;
                WalWriter::create(&dynfs(&fs), store(), counter, prev, prev_end, seq).ok()
            }
        };
        if let Some(mut w) = writer {
            for _ in 0..steps {
                match rng.below(10) {
                    0..=5 => {
                        let r = (seq, rand_range_body(&mut rng));
                        seq = seq_after(&r);
                        life.attempted.push(r.clone());
                        match w.append(r.0, &r.1) {
                            Ok(()) => {}
                            Err(Error::InvalidArgument(m)) => {
                                panic!("cycle {cycle}: a well-formed op 3 refused at append: {m}")
                            }
                            Err(_) => break,
                        }
                    }
                    6 | 7 => {
                        if w.sync().is_err() {
                            break;
                        }
                        life.acked = life.attempted.len();
                    }
                    _ => {
                        counter += 1;
                        if w.rollover(counter, seq).is_err() {
                            break;
                        }
                        life.acked = life.attempted.len();
                    }
                }
            }
        }
        let kind = kind_of(&mut rng);
        let img = fs.crash(kind, &mut rng);
        let ctx = format!("cycle {cycle} ({kind:?})");
        let r = recover_ok(&img, 1, &ctx);
        check_prefix(&ctx, &r.records, &durable, &life);
        let (tn, _) = r.tail.unwrap_or_else(|| panic!("{ctx}: no tail"));
        seal_recovered(&dynfs(&img), store(), tn).unwrap_or_else(|e| panic!("{ctx}: seal: {e}"));
        durable = r.records;
        tail = r.tail;
        seq = durable.last().map(seq_after).unwrap_or(1);
        fs = img;
    }
}

/// Slice 049a §4.1: records holding op 3 under power loss and process
/// crashes, several lives per seed: recovery returns an acknowledged prefix,
/// never a resurrected or reordered record. `GLUON_CRASH_SEEDS` seeds (20
/// in Small).
#[test]
fn range_records_crash_cycles() {
    for_each_seed("range_records_crash_cycles", |seed| {
        range_crash_cycles(seed, 4, |rng| {
            if rng.chance(1, 2) {
                CrashKind::Process
            } else {
                CrashKind::PowerLoss
            }
        });
    });
}

/// Slice 049a §4.1: a tail of records holding op 3, truncated at every
/// offset, recovers exactly the complete records before the cut; a flipped
/// byte stops recovery before the damaged record.
#[test]
fn range_records_torn_or_flipped() {
    let bodies = [
        batch(&[Op::Range(b"a".to_vec(), Some(b"c".to_vec()))]),
        batch(&[put(b"k", &[7; 600]), Op::Range(Vec::new(), None)]),
        batch(&[Op::Range(vec![0xFF; 1024], None), del(b"k")]),
    ];
    let mut rs: Vec<Rec> = Vec::new();
    let mut s = 1;
    for b in &bodies {
        rs.push((s, b.clone()));
        s += op_count(b);
    }
    let seg = segment_bytes(1, 0, 0, 1, &rs);
    let ends = rec_ends(&rs);
    let r = recover_ok(&build(&Segs::from([(1, seg.clone())])), 1, "intact");
    assert!(r.records == rs, "intact: got seqs {:?}", seqs(&r.records));
    for t in HDR as usize..=seg.len() {
        let ctx = format!("truncated to {t}");
        let r = recover_ok(&build(&Segs::from([(1, seg[..t].to_vec())])), 1, &ctx);
        let k = ends.iter().filter(|&&e| e <= t as u64).count();
        assert!(
            r.records == rs[..k],
            "{ctx}: got seqs {:?}",
            seqs(&r.records)
        );
    }
    for i in HDR as usize..seg.len() {
        let mut b = seg.clone();
        b[i] ^= 1 << (i % 8);
        let ctx = format!("byte {i} flipped");
        let r = recover_ok(&build(&Segs::from([(1, b)])), 1, &ctx);
        let j = ends.iter().filter(|&&e| e <= i as u64).count();
        assert!(
            r.records == rs[..j],
            "{ctx}: got seqs {:?}",
            seqs(&r.records)
        );
    }
}

// ---------------------------------------------------------------------------
// Slice 049d §4.8: range deletes (new functions only; the cases live in
// `rdel_e2e_util::crash_cases`). Seeds: `GLUON_CRASH_SEEDS` (default 20),
// `GLUON_CRASH_SEED=n`.

/// Slice 049d §4.8 `wal_crash`: torn and damaged records holding op 3, now replayed by `Db::open`.
#[test]
fn range_deletes_op3_records_torn_or_damaged_replay() {
    rdel_e2e_util::crash_cases::op3_records_torn_or_damaged();
}
