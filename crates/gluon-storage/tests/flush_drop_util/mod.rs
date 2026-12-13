//! Shared helpers for the slice 022 tests (`tests/flush_drop_*.rs`): a
//! flush drops the versions that a newer one shadows for every reader.
//!
//! # The rule (slice 022, requirement 1)
//!
//! With `oldest` the oldest seq any reader can still read at (the oldest
//! live snapshot, or `visible`), per user key, newest first:
//! - every version above `oldest` is kept;
//! - of the versions at or below `oldest`, the newest is kept (a tombstone
//!   too) and the rest are dropped, tombstones among them;
//! - a flush never drops the newest version at or below `oldest`, even a
//!   tombstone (compaction's `bottom` drop does not apply to a flush).
//!
//! [`expected`] computes the rule over a memtable's versions. Every version
//! is either required or must be absent.
//!
//! **maintainer ruling (slice 022 red tests).** A tombstone shadowed by a
//! newer version at or below `oldest` is dropped, as compaction drops it.
//! Acceptance 2's "tombstones are never dropped by a flush" means only the
//! newest version at or below `oldest`: a flush has no `bottom` exception.
//! The tests are strict both ways.
//!
//! # The model
//!
//! [`History`] keeps every version ever written (key, seq, value or
//! tombstone). A read at seq `s` of key `k` must return the newest version
//! of `k` at or below `s`. Seqs come from what `Db::write` returns; a batch
//! of `n` ops returning `s` used seqs `s - n + 1 ..= s` in order.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimRng};
use gluon_storage::key::{Kind, Seq};
use gluon_storage::manifest::{TableMeta, VersionState, recover};
use gluon_storage::table2::{EntryRef, ObjectIdentity, PAGE_SIZE, Table2, ValueKind};
use gluon_storage::{Db, WriteBatch};

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;
/// One key's versions: (seq, value or `None` for a tombstone).
pub type KeyVersions = Vec<(Seq, Option<Vec<u8>>)>;
/// A batch's ops: (key, value or `None` for a delete).
pub type Ops = Vec<(Vec<u8>, Option<Vec<u8>>)>;

/// One version: a value, or `None` for a tombstone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct V {
    pub key: Vec<u8>,
    pub seq: Seq,
    pub value: Option<Vec<u8>>,
}

impl V {
    pub fn kind(&self) -> Kind {
        if self.value.is_some() {
            Kind::Value
        } else {
            Kind::Tombstone
        }
    }

    fn from_entry(e: &EntryRef<'_>) -> V {
        V {
            key: e.key.to_vec(),
            seq: e.seq,
            value: (e.kind != ValueKind::Tombstone).then(|| e.value.to_vec()),
        }
    }
}

/// Every version written, per key, oldest first.
#[derive(Debug, Clone, Default)]
pub struct History {
    pub keys: BTreeMap<Vec<u8>, KeyVersions>,
    /// The largest seq recorded.
    pub last: Seq,
}

impl History {
    pub fn record(&mut self, key: &[u8], seq: Seq, value: Option<&[u8]>) {
        let vs = self.keys.entry(key.to_vec()).or_default();
        assert!(
            vs.last().is_none_or(|&(s, _)| s < seq),
            "history: seq {seq} for {} is not above the key's last",
            show(key)
        );
        vs.push((seq, value.map(<[u8]>::to_vec)));
        self.last = self.last.max(seq);
    }

    /// Records a batch acknowledged with seq `last`.
    pub fn record_batch(&mut self, ops: &[(Vec<u8>, Option<Vec<u8>>)], last: Seq) {
        let first = last + 1 - ops.len() as u64;
        for (i, (k, v)) in ops.iter().enumerate() {
            self.record(k, first + i as u64, v.as_deref());
        }
    }

    /// The value of `key` a read at `seq` must return.
    pub fn get_at(&self, key: &[u8], seq: Seq) -> Option<&Vec<u8>> {
        self.keys
            .get(key)?
            .iter()
            .rev()
            .find(|(s, _)| *s <= seq)
            .and_then(|(_, v)| v.as_ref())
    }

    /// The whole store as a read at `seq` must see it.
    pub fn view_at(&self, seq: Seq) -> Model {
        self.keys
            .keys()
            .filter_map(|k| self.get_at(k, seq).map(|v| (k.clone(), v.clone())))
            .collect()
    }

    pub fn latest(&self) -> Model {
        self.view_at(self.last)
    }

    /// The versions with `lo < seq <= hi`, in table order: key ascending,
    /// seq descending.
    pub fn versions_in(&self, lo: Seq, hi: Seq) -> Vec<V> {
        let mut out = Vec::new();
        for (k, vs) in &self.keys {
            for (s, v) in vs.iter().rev() {
                if *s > lo && *s <= hi {
                    out.push(V {
                        key: k.clone(),
                        seq: *s,
                        value: v.clone(),
                    });
                }
            }
        }
        out
    }

    /// Versions of `key` with seq at most `hi`, newest first.
    pub fn versions_of(&self, key: &[u8], hi: Seq) -> KeyVersions {
        self.keys
            .get(key)
            .map(|vs| vs.iter().rev().filter(|(s, _)| *s <= hi).cloned().collect())
            .unwrap_or_default()
    }
}

/// What a flush of some versions at `oldest` must write.
#[derive(Debug, Clone, Default)]
pub struct Expected {
    /// Versions the table must hold.
    pub required: Vec<V>,
    /// Versions it must not hold.
    pub dropped: Vec<V>,
}

/// The rule of requirement 1 over `versions` (table order), at `oldest`.
pub fn expected(versions: &[V], oldest: Seq) -> Expected {
    let mut e = Expected::default();
    let mut cur: Option<&[u8]> = None;
    let mut seen_old = false;
    for v in versions {
        if cur != Some(v.key.as_slice()) {
            cur = Some(v.key.as_slice());
            seen_old = false;
        }
        if v.seq > oldest {
            e.required.push(v.clone());
        } else if !seen_old {
            seen_old = true;
            e.required.push(v.clone());
        } else {
            // Shadowed for every reader, a tombstone too (the ruling).
            e.dropped.push(v.clone());
        }
    }
    e
}

/// The planted bug: drop every shadowed version at or below `visible`,
/// ignoring snapshots. Returns the versions such a flush would keep.
pub fn mutant_ignoring_snapshots(versions: &[V], visible: Seq) -> Vec<V> {
    expected(versions, visible).required
}

/// Checks a flushed table's entries against the rule: every required
/// version present, nothing dropped present, nothing else at all. Returns
/// how many versions the table dropped relative to `versions`; panics
/// with the first problems found.
pub fn check_table(actual: &[V], versions: &[V], oldest: Seq, ctx: &str) -> usize {
    table_against_rule(actual, versions, oldest).unwrap_or_else(|p| panic!("{ctx}: {p}"))
}

/// [`check_table`] that returns the problems instead of panicking, for
/// tests that finish their run before failing on them.
pub fn table_against_rule(actual: &[V], versions: &[V], oldest: Seq) -> Result<usize, String> {
    const SHOWN: usize = 12;
    let e = expected(versions, oldest);
    let mut problems = Vec::new();
    for v in &e.required {
        if !actual.contains(v) {
            problems.push(format!(
                "missing required {}@{} ({})",
                show(&v.key),
                v.seq,
                kind_name(v)
            ));
        }
    }
    for v in actual {
        if e.dropped.contains(v) {
            problems.push(format!(
                "kept shadowed {}@{} ({}), newest at or below oldest {oldest} is newer",
                show(&v.key),
                v.seq,
                kind_name(v)
            ));
        } else if !e.required.contains(v) {
            problems.push(format!(
                "holds {}@{} ({}), not a version of this memtable",
                show(&v.key),
                v.seq,
                kind_name(v)
            ));
        }
    }
    if problems.is_empty() {
        return Ok(versions.len() - actual.len());
    }
    let mut msg = format!(
        "flushed table breaks the drop rule (oldest {oldest}; {} versions in the memtable, {} \
         required, {} droppable, table holds {}; {} problems):",
        versions.len(),
        e.required.len(),
        e.dropped.len(),
        actual.len(),
        problems.len()
    );
    for p in problems.iter().take(SHOWN) {
        let _ = write!(msg, "\n  {p}");
    }
    if problems.len() > SHOWN {
        let _ = write!(msg, "\n  ...");
    }
    Err(msg)
}

fn kind_name(v: &V) -> &'static str {
    if v.value.is_some() {
        "value"
    } else {
        "tombstone"
    }
}

pub fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{}..({} B)", k[..24].escape_ascii(), k.len())
    } else {
        format!("\"{}\"", k.escape_ascii())
    }
}

// ---------------------------------------------------------------------------
// Reading the store's files

/// The manifest as recovered now (the store may be open).
pub fn manifest(fs: &Arc<dyn Fs>, dir: &Path) -> VersionState {
    recover(fs, dir).unwrap_or_else(|e| panic!("recover the manifest: {e}"))
}

/// L0's tables, newest first, from the manifest.
pub fn l0_metas(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<TableMeta> {
    manifest(fs, dir)
        .levels
        .first()
        .cloned()
        .unwrap_or_default()
}

/// The path of table `number` in `dir`.
pub fn table_path(dir: &Path, number: u64) -> PathBuf {
    dir.join(format!("{number:016x}.gtb"))
}

/// Every entry of table `number`, in order, read through `fs` directly.
/// Slice 040 re-baseline: the table is opened as a table v2, under the
/// identity the manifest records for it.
pub fn table_entries(fs: &Arc<dyn Fs>, dir: &Path, number: u64) -> Vec<V> {
    let path = table_path(dir, number);
    let m = manifest(fs, dir)
        .levels
        .into_iter()
        .flatten()
        .find(|m| m.number == number)
        .unwrap_or_else(|| panic!("table {number} is not in the manifest"));
    let pages = u32::try_from(m.size / PAGE_SIZE as u64).unwrap();
    let id = ObjectIdentity {
        store_uuid: m.store_uuid,
        origin_shard: m.origin_shard,
        object_id: m.number,
        nonce: m.nonce,
    };
    let t = Table2::open(fs, &path, pages, id)
        .unwrap_or_else(|e| panic!("open table {}: {e}", path.display()));
    let mut it = t.iter();
    let mut out = Vec::new();
    while let Some(e) = it
        .next()
        .unwrap_or_else(|e| panic!("read table {}: {e}", path.display()))
    {
        out.push(V::from_entry(&e));
    }
    out
}

/// The whole file's bytes.
pub fn file_bytes(fs: &Arc<dyn Fs>, path: &Path) -> Vec<u8> {
    let f = fs
        .open(path)
        .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
    let mut b = vec![0u8; f.len() as usize];
    f.read_exact_at(0, &mut b)
        .unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    b
}

// ---------------------------------------------------------------------------
// Checking reads

/// Every read at `seq` (`get` of each key in `keys`, a full scan, and the
/// scans from each key) through `get`/`scan` (`snap` = `None`) or
/// `get_at`/`scan_at`.
pub fn check_reads_at(
    db: &Db,
    snap: Option<&gluon_storage::Snapshot>,
    seq: Seq,
    h: &History,
    keys: &[Vec<u8>],
    ctx: &str,
) {
    let want = h.view_at(seq);
    let got = match snap {
        Some(s) => db.scan_at(s, b"", None, usize::MAX),
        None => db.scan(b"", None, usize::MAX),
    }
    .unwrap_or_else(|e| panic!("{ctx}: scan at {seq}: {e}"));
    let want_pairs: Vec<(Vec<u8>, Vec<u8>)> =
        want.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    if got != want_pairs {
        panic!(
            "{ctx}: full scan at seq {seq} ({}): {}",
            if snap.is_some() { "snapshot" } else { "latest" },
            diff(&got, &want_pairs)
        );
    }
    for k in keys {
        let g = match snap {
            Some(s) => db.get_at(s, k),
            None => db.get(k),
        }
        .unwrap_or_else(|e| panic!("{ctx}: get {} at {seq}: {e}", show(k)));
        assert_eq!(
            g.as_ref(),
            h.get_at(k, seq),
            "{ctx}: get {} at seq {seq} ({})",
            show(k),
            if snap.is_some() { "snapshot" } else { "latest" }
        );
    }
}

pub fn diff(got: &[(Vec<u8>, Vec<u8>)], want: &[(Vec<u8>, Vec<u8>)]) -> String {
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

// ---------------------------------------------------------------------------
// Keys, values, seeds

/// The keys the tests write: a few hot keys (overwritten often), edge keys
/// (empty, `00`, `FF` runs, a long key) and some cold ones.
pub fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = (0..6).map(|i| format!("hot{i}").into_bytes()).collect();
    u.extend([
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\xff".to_vec(),
        vec![0xFF; 8],
        vec![b'm'; 300],
    ]);
    for i in 0..13 {
        u.push(format!("cold{i:02}").into_bytes());
    }
    u
}

/// Hot keys are the first 6 of [`universe`].
pub const HOT: usize = 6;

pub fn rand_key(rng: &mut SimRng, u: &[Vec<u8>]) -> Vec<u8> {
    let n = if rng.chance(7, 10) { HOT } else { u.len() };
    u[rng.below(n as u64) as usize].clone()
}

pub fn rand_value(rng: &mut SimRng) -> Vec<u8> {
    let n = match rng.below(12) {
        0 => 0,
        1 => 200 + rng.below(300),
        _ => 1 + rng.below(40),
    };
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// A random batch of 1..=4 ops (puts 70%, deletes 30%), as ops and a
/// `WriteBatch`.
pub fn rand_batch(rng: &mut SimRng, u: &[Vec<u8>], max_ops: u64) -> (Ops, WriteBatch) {
    let mut b = WriteBatch::new();
    let mut ops = Vec::new();
    for _ in 0..1 + rng.below(max_ops) {
        let k = rand_key(rng, u);
        if rng.chance(7, 10) {
            let v = rand_value(rng);
            b.put(&k, &v);
            ops.push((k, Some(v)));
        } else {
            b.delete(&k);
            ops.push((k, None));
        }
    }
    (ops, b)
}

/// Seeds from `one` (replay one) or `count` (how many, default `default`).
pub fn seeds(count: &str, one: &str, default: u64) -> Vec<u64> {
    if let Ok(s) = std::env::var(one) {
        return vec![s.trim().parse().expect("seed must be a u64")];
    }
    let n = std::env::var(count)
        .ok()
        .map(|s| s.trim().parse::<u64>().expect("seed count must be a u64"))
        .unwrap_or(default);
    (0..n).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    p.downcast_ref::<String>()
        .cloned()
        .or_else(|| p.downcast_ref::<&str>().map(|s| (*s).to_owned()))
        .unwrap_or_default()
}
