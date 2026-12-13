//! Shared helpers for the slice 026 tests (`tests/store_safety_*.rs`):
//! store safety at open and close (the store lock, `lost+found`, and
//! `close` syncing the WAL).
//!
//! - Seeds: `GLUON_CRASH_SEEDS` (count) and `GLUON_CRASH_SEED` (replay one),
//!   as the other crash harnesses. Every failure names its seed.
//! - Scratch directories for `StdFs`: `$TMPDIR/gluon-026-<name>-<random>`.
//! - Child processes: [`run_child`] re-executes this test binary on one
//!   test, as slice 024's `get_chain_util::run_child`.
//! - File trees and table sets through the `Fs` API, so the same checks
//!   run over `SimFs` and `StdFs`.
//! - A reader of the manifest's accepted records (decision 7, the frame v1
//!   rules), to know which tables a `RemoveTable` edit in the recovered
//!   manifest names: the "provably dead" rule (a) of the slice.

#![allow(dead_code)]

use std::collections::hash_map::RandomState;
use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::hash::BuildHasher;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::manifest::recover;
use gluon_storage::{Db, WriteBatch};
use xxhash_rust::xxh3::xxh3_64_with_seed;

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// The name of the directory under the store directory that holds lost files (`lost/`).
pub const LOST_DIR: &str = "lost";

// ---------------------------------------------------------------------------
// Seeds

/// `GLUON_CRASH_SEED=n` replays seed `n`; else `GLUON_CRASH_SEEDS` seeds
/// (default `default`) from 0.
pub fn seeds(default: u64) -> Vec<u64> {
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
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}

/// Runs `f` for every seed; a failure names the seed and how to replay it.
pub fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_CRASH_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Crash images

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum End {
    PowerLoss,
    Process,
    ProcessThenPowerLoss,
}

impl End {
    pub fn pick(rng: &mut SimRng) -> End {
        match rng.below(3) {
            0 => End::PowerLoss,
            1 => End::Process,
            _ => End::ProcessThenPowerLoss,
        }
    }
}

pub fn crash_image(fs: &SimFs, end: End, rng: &mut SimRng) -> SimFs {
    match end {
        End::PowerLoss => fs.crash(CrashKind::PowerLoss, rng),
        End::Process => fs.crash(CrashKind::Process, rng),
        End::ProcessThenPowerLoss => fs
            .crash(CrashKind::Process, rng)
            .crash(CrashKind::PowerLoss, rng),
    }
}

// ---------------------------------------------------------------------------
// Scratch directories and child processes

/// A fresh directory `$TMPDIR/gluon-026-<name>-<random>`, removed on drop
/// unless the thread is panicking. The random part only keeps concurrent
/// runs apart; no result depends on it.
#[derive(Debug)]
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = env::temp_dir().join(format!("gluon-026-{name}-{r:016x}"));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

/// Runs the test `name` of this test binary in a child process with `env`,
/// ignored or not, and returns its output. Fails, with the child's output,
/// unless exactly that one test ran and passed.
pub fn run_child(name: &str, env: &[(&str, &str)]) -> String {
    let exe = env::current_exe().unwrap();
    let mut cmd = Command::new(exe);
    cmd.args([
        name,
        "--exact",
        "--include-ignored",
        "--nocapture",
        "--test-threads=1",
    ]);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(
        out.status.success() && text.contains("1 passed"),
        "child `{name}` with {env:?} failed ({}):\n{text}",
        out.status
    );
    text
}

// ---------------------------------------------------------------------------
// Trees and table sets

/// Every file and directory under `dir` (recursively), with each file's
/// bytes (`None` for a directory). Built through the `Fs` API.
pub fn tree(fs: &dyn Fs, dir: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut out = BTreeMap::new();
    walk(fs, dir, &mut out);
    out
}

fn walk(fs: &dyn Fs, dir: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
    let Ok(names) = fs.list(dir) else {
        return;
    };
    for n in names {
        let p = dir.join(&n);
        if fs.list(&p).is_ok() {
            out.insert(p.clone(), None);
            walk(fs, &p, out);
        } else {
            let bytes = fs
                .read_all(&p)
                .unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
            out.insert(p, Some(bytes));
        }
    }
}

/// A short description of how two trees differ.
pub fn tree_diff(
    a: &BTreeMap<PathBuf, Option<Vec<u8>>>,
    b: &BTreeMap<PathBuf, Option<Vec<u8>>>,
) -> String {
    let mut out = Vec::new();
    for (p, v) in a {
        match b.get(p) {
            None => out.push(format!("{} removed", p.display())),
            Some(w) if w != v => out.push(format!("{} changed", p.display())),
            _ => {}
        }
    }
    for p in b.keys() {
        if !a.contains_key(p) {
            out.push(format!("{} added", p.display()));
        }
    }
    out.join("; ")
}

/// `{n:016x}.gtb`.
pub fn table_name(n: u64) -> String {
    format!("{n:016x}.gtb")
}

/// The number of a table file name, if it is one.
pub fn table_number(name: &str) -> Option<u64> {
    let hex = name.strip_suffix(".gtb")?;
    if hex.len() != 16 || !hex.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f')) {
        return None;
    }
    u64::from_str_radix(hex, 16).ok()
}

/// The table files (`*.gtb`) directly in `dir`, by name, with their bytes.
pub fn tables(fs: &dyn Fs, dir: &Path) -> BTreeMap<String, Vec<u8>> {
    fs.list(dir)
        .unwrap_or_else(|e| panic!("list {}: {e}", dir.display()))
        .into_iter()
        .filter(|n| table_number(n).is_some())
        .map(|n| {
            let b = fs
                .read_all(&dir.join(&n))
                .unwrap_or_else(|e| panic!("read {n}: {e}"));
            (n, b)
        })
        .collect()
}

/// Every file in `<dir>/lost+found/`, by name, with its bytes; empty if the
/// directory does not exist.
pub fn lost_found_files(fs: &dyn Fs, dir: &Path) -> BTreeMap<String, Vec<u8>> {
    let lf = dir.join(LOST_DIR);
    let Ok(names) = fs.list(&lf) else {
        return BTreeMap::new();
    };
    names
        .into_iter()
        .map(|n| {
            let b = fs
                .read_all(&lf.join(&n))
                .unwrap_or_else(|e| panic!("read lost+found/{n}: {e}"));
            (n, b)
        })
        .collect()
}

/// Replaces the file at `p` with `bytes`, durably.
pub fn rewrite(fs: &dyn Fs, p: &Path, bytes: &[u8]) {
    if fs.exists(p) {
        fs.remove(p).unwrap();
    }
    let mut f = fs.create(p).unwrap();
    f.append(bytes).unwrap();
    f.sync().unwrap();
    drop(f);
    fs.sync_dir(p.parent().unwrap()).unwrap();
}

/// Creates `p` with `bytes` (its directory too), durably.
pub fn plant(fs: &dyn Fs, p: &Path, bytes: &[u8]) {
    let d = p.parent().unwrap();
    fs.create_dir_all(d).unwrap();
    if let Some(pp) = d.parent() {
        fs.sync_dir(pp).unwrap();
    }
    rewrite(fs, p, bytes);
}

/// Every number used by a store file name in `dir`, `dir/wal` and
/// `dir/lost+found` (tables, manifests, segments, seals).
pub fn used_numbers(fs: &dyn Fs, dir: &Path) -> BTreeSet<u64> {
    let mut out = BTreeSet::new();
    for d in [dir.to_path_buf(), dir.join("wal"), dir.join(LOST_DIR)] {
        for n in fs.list(&d).unwrap_or_default() {
            let stem = n
                .strip_prefix("MANIFEST-")
                .or_else(|| n.strip_suffix(".gtb"))
                .or_else(|| n.strip_suffix(".log"))
                .or_else(|| n.strip_suffix(".seal"));
            if let Some(h) = stem
                && let Ok(x) = u64::from_str_radix(h, 16)
            {
                out.insert(x);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// The manifest's accepted records

/// One record recovery accepts: where it starts and ends in the file, and
/// its payload.
#[derive(Debug, Clone)]
pub struct Rec {
    pub start: usize,
    pub end: usize,
    pub payload: Vec<u8>,
}

/// The manifest `CURRENT` names in `dir`.
pub fn current_manifest(fs: &dyn Fs, dir: &Path) -> PathBuf {
    let cur = fs.read_all(&dir.join("CURRENT")).expect("read CURRENT");
    let line = std::str::from_utf8(&cur)
        .expect("CURRENT is text")
        .lines()
        .next()
        .expect("CURRENT has a line")
        .to_owned();
    dir.join(line)
}

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn u64_at(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

const HEADER: usize = 64;
const FRAME: usize = 32;

/// The valid prefix of a manifest's records (frame v1: `hcheck` with the
/// header nonce, the expected index, the payload in the file, `pcheck`).
/// When `manifest::recover` accepts the file, these are exactly the records
/// it replays.
pub fn accepted_records(b: &[u8]) -> Vec<Rec> {
    let mut out = Vec::new();
    if b.len() < HEADER {
        return out;
    }
    let nonce = u64_at(b, 0x18);
    let mut pos = HEADER;
    let mut index = 0u64;
    while pos + FRAME <= b.len() {
        let hc = xxh3_64_with_seed(&b[pos..pos + 16], nonce);
        if hc != u64_at(b, pos + 16) || u64_at(b, pos + 8) != index {
            break;
        }
        let end = pos + FRAME + u32_at(b, pos) as usize;
        if end > b.len() || xxh3_64_with_seed(&b[pos + FRAME..end], hc) != u64_at(b, pos + 24) {
            break;
        }
        out.push(Rec {
            start: pos,
            end,
            payload: b[pos + FRAME..end].to_vec(),
        });
        pos = end;
        index += 1;
    }
    out
}

/// The table numbers a payload adds and removes (tags 4 and 7, and 5).
pub fn payload_tables(p: &[u8]) -> (Vec<u64>, Vec<u64>) {
    fn leb(p: &[u8], at: &mut usize) -> u64 {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let b = p[*at];
            *at += 1;
            v |= u64::from(b & 0x7f) << shift;
            if b & 0x80 == 0 {
                return v;
            }
            shift += 7;
        }
    }
    let (mut adds, mut removes) = (Vec::new(), Vec::new());
    let mut at = 0;
    while at < p.len() {
        let tag = p[at];
        at += 1;
        match tag {
            1..=3 => at += 8,
            4 => {
                at += 1;
                adds.push(u64_at(p, at));
                at += 16;
                for _ in 0..2 {
                    let n = leb(p, &mut at) as usize;
                    at += n;
                }
                at += 24;
            }
            5 => {
                at += 1;
                removes.push(u64_at(p, at));
                at += 8;
            }
            // Slice 039: `Identity` (32 bytes) and `AddTable2` (level,
            // number, u32 pages, nonce, 16 B uuid, u32 shard, two keys,
            // three u64s).
            6 => at += 32,
            7 => {
                at += 1;
                adds.push(u64_at(p, at));
                at += 8 + 4 + 8 + 16 + 4;
                for _ in 0..2 {
                    let n = leb(p, &mut at) as usize;
                    at += n;
                }
                at += 24;
            }
            t => panic!("manifest payload: unknown tag {t}"),
        }
    }
    (adds, removes)
}

/// What open may conclude about the tables of a store image, from the
/// manifest recovery accepts.
#[derive(Debug, Clone, Default)]
pub struct Verdict {
    /// The tables of the recovered version.
    pub live: BTreeSet<u64>,
    /// Tables a `RemoveTable` edit in the recovered manifest names.
    pub removed: BTreeSet<u64>,
}

/// The verdict for the store in `dir`, or `None` if recovery fails (or
/// there is no `CURRENT`).
pub fn verdict(fs: &Arc<dyn Fs>, dir: &Path) -> Option<Verdict> {
    if !fs.exists(&dir.join("CURRENT")) {
        return None;
    }
    let state = recover(fs, dir).ok()?;
    let live = state.levels.iter().flatten().map(|t| t.number).collect();
    let b = fs.read_all(&current_manifest(&**fs, dir)).ok()?;
    let mut removed = BTreeSet::new();
    for r in accepted_records(&b) {
        removed.extend(payload_tables(&r.payload).1);
    }
    Some(Verdict { live, removed })
}

/// Everything about a store image that the lost+found rule depends on,
/// taken just before an open.
#[derive(Debug, Clone)]
pub struct PreOpen {
    pub tables: BTreeMap<String, Vec<u8>>,
    pub lost_found: BTreeMap<String, Vec<u8>>,
    pub verdict: Verdict,
}

pub fn pre_open(fs: &Arc<dyn Fs>, dir: &Path) -> PreOpen {
    PreOpen {
        tables: tables(&**fs, dir),
        lost_found: lost_found_files(&**fs, dir),
        verdict: verdict(fs, dir).expect("the image's manifest recovers"),
    }
}

/// A table v2's page size.
pub const TABLE_PAGE: usize = 4096;

/// Whether `a` and `b` are the same table for F6: the same length, and,
/// when they are whole 4 KiB pages, equal but for what binds a table v2 to
/// one object (slice 040 re-baseline; v1 left out the footer's file number
/// and checksum, its last 16 bytes): in every page the trailer's
/// `object_id` (`0xFE8..0xFF0`) and checksum (`0xFF8..0x1000`), and in the
/// footer (the last page) `object_id` and `nonce` (`0x10..0x20`); otherwise
/// wholly equal.
pub fn same_table_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    if a.is_empty() || !a.len().is_multiple_of(TABLE_PAGE) {
        return a == b;
    }
    let last = a.len() / TABLE_PAGE - 1;
    a.chunks(TABLE_PAGE)
        .zip(b.chunks(TABLE_PAGE))
        .enumerate()
        .all(|(i, (x, y))| {
            let masked = |o: usize| {
                (0xFE8..0xFF0).contains(&o)
                    || (0xFF8..0x1000).contains(&o)
                    || (i == last && (0x10..0x20).contains(&o))
            };
            (0..TABLE_PAGE).all(|o| masked(o) || x[o] == y[o])
        })
}

/// Checks the rule of slice 026 after a successful open of the image `pre`
/// describes:
///
/// - a table of the recovered version stays, byte-identical;
/// - an unreferenced table that a `RemoveTable` edit of the recovered
///   manifest names is deleted (not moved);
/// - every other unreferenced table is moved to `lost+found/<name>`,
///   byte-identical, and is no longer in the store directory; except
///   (slice 030, F6) one that `lost+found` already holds: a file there
///   before the open, or one this open moved, of the same length and
///   equal to it but for what binds it to one object
///   ([`same_table_bytes`]), may be
///   deleted instead, and is then not listed;
/// - what `lost+found` held is untouched;
/// - `Db::lost_found` lists exactly the tables this open moved.
pub fn check_open(fs: &Arc<dyn Fs>, dir: &Path, db: &Db, pre: &PreOpen, ctx: &str) {
    check_open_with_wal_copies(fs, dir, db, pre, ctx, &[]);
}

/// [`check_open`], where the open may also have copied the WAL segments
/// `wal` (names in `lost+found`) there: slice 031, ruling 1, an open with
/// `paranoid_checks` off after a WAL v1 tail refusal copies the refused
/// segment (`RecoveryReport::damaged_wal`). Those names may appear in
/// `lost+found` and in `Db::lost_found`, besides the tables.
pub fn check_open_with_wal_copies(
    fs: &Arc<dyn Fs>,
    dir: &Path,
    db: &Db,
    pre: &PreOpen,
    ctx: &str,
    wal: &[String],
) {
    let after = tables(&**fs, dir);
    let lf = lost_found_files(&**fs, dir);
    let mut moved = Vec::new();
    let mut deduped = Vec::new();
    for (name, bytes) in &pre.tables {
        let n = table_number(name).unwrap();
        if pre.verdict.live.contains(&n) {
            assert!(
                after.get(name) == Some(bytes),
                "{ctx}: live table {name} is missing or changed after open"
            );
            assert!(
                !lf.contains_key(name) || pre.lost_found.contains_key(name),
                "{ctx}: live table {name} was copied to lost+found"
            );
        } else if pre.verdict.removed.contains(&n) {
            assert!(
                !after.contains_key(name),
                "{ctx}: table {name}, named by a RemoveTable edit, is still in the store directory"
            );
            assert!(
                !lf.contains_key(name) || pre.lost_found.contains_key(name),
                "{ctx}: table {name}, named by a RemoveTable edit, was moved to lost+found \
                 instead of deleted"
            );
        } else {
            assert!(
                !after.contains_key(name),
                "{ctx}: unreferenced table {name} is still in the store directory"
            );
            match lf.get(name) {
                Some(b) if b == bytes => moved.push(name.clone()),
                Some(b) if pre.lost_found.get(name) == Some(b) => deduped.push(name),
                Some(_) => panic!("{ctx}: lost+found/{name} differs from the table it holds"),
                None => deduped.push(name),
            }
        }
    }
    // F6: a deleted unreferenced table must have a copy in lost+found, one
    // that was there before the open or one this open moved there.
    for name in deduped {
        let bytes = &pre.tables[name];
        let held = pre
            .lost_found
            .values()
            .chain(moved.iter().map(|m| &pre.tables[m]))
            .any(|b| same_table_bytes(bytes, b));
        assert!(
            held,
            "{ctx}: unreferenced table {name} was deleted; no RemoveTable edit names it and \
             lost+found holds no copy of it, so it must be in lost+found"
        );
    }
    for name in after.keys() {
        let n = table_number(name).unwrap();
        assert!(
            pre.tables.contains_key(name) && pre.verdict.live.contains(&n),
            "{ctx}: table {name} in the store directory after open is not a table of the version"
        );
    }
    for (name, bytes) in &pre.lost_found {
        assert!(
            lf.get(name) == Some(bytes),
            "{ctx}: lost+found/{name} was deleted or changed by open"
        );
    }
    for name in lf.keys() {
        assert!(
            pre.lost_found.contains_key(name) || moved.contains(name) || wal.contains(name),
            "{ctx}: lost+found/{name} appeared from nowhere"
        );
    }
    let listed: Vec<String> = db
        .lost_files()
        .into_iter()
        .filter(|n| !wal.contains(n))
        .collect();
    assert_eq!(
        listed, moved,
        "{ctx}: Db::lost_found must list exactly the tables this open moved"
    );
}

// ---------------------------------------------------------------------------
// Keys, values, models

/// Keys: hot ones, edge keys (empty, `00`, `FF` runs, a long key), cold
/// ones.
pub fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..6).map(|i| format!("hot{i}").into_bytes()).collect();
    u.extend([
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ]);
    for i in 0..25 {
        u.push(format!("cold{i:02}").into_bytes());
    }
    u
}

pub fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(1, 2) { 6 } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

pub fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(10) {
        0 => 0,
        1 => 100 + rng.below(200),
        _ => 1 + rng.below(40),
    };
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// A random batch of 1..=3 ops (puts 80%), and the model after it.
pub fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], m: &Model) -> (WriteBatch, Model) {
    let mut b = WriteBatch::new();
    let mut after = m.clone();
    for _ in 0..1 + rng.below(3) {
        let k = rand_key(rng, u);
        if rng.chance(4, 5) {
            let v = rand_value(rng);
            b.put(&k, &v);
            after.insert(k, v);
        } else {
            b.delete(&k);
            after.remove(&k);
        }
    }
    (b, after)
}

pub fn pairs(m: &Model) -> Pairs {
    m.iter().map(|(k, v)| (k.clone(), v.clone())).collect()
}

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

pub fn diff(got: &Pairs, want: &Pairs) -> String {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            return format!(
                "first difference at {i}: got ({}, {} B), want ({}, {} B)",
                show(&g.0),
                g.1.len(),
                show(&w.0),
                w.1.len()
            );
        }
    }
    format!("got {} pairs, want {}", got.len(), want.len())
}

/// Asserts that a full scan and a `get` of every key of `u` match `m`.
pub fn assert_db_eq(db: &Db, m: &Model, u: &[Vec<u8>], ctx: &str) {
    let got = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    let want = pairs(m);
    assert!(got == want, "{ctx}: full scan: {}", diff(&got, &want));
    for k in m.keys().chain(u) {
        let g = db
            .get(k)
            .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
        assert_eq!(g.as_ref(), m.get(k), "{ctx}: get {}", show(k));
    }
}
