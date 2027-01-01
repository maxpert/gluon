//! Shared helpers for `tests/rdel_gc_*.rs`. They share no code with
//! `range_del` or `compaction`: every expectation is computed on plain data.
//!
//! - **The kept set** ([`kept_set`], [`kept_by_gc`]): from the multi-version
//!   model of `rdel_e2e_util::model`, a version `(k, p)` is written exactly
//!   when `p > oldest`, or `p` is `k`'s newest version at or below `oldest`,
//!   `gc(k) < p`, and it is not a point tombstone with `bottom` set; `gc(k)`
//!   is the newest range op at or below `oldest` that holds `k`.
//! - **The output list** ([`expected_gc`]): `canonical(prune(merge(tombs),
//!   oldest, drop floor where beneath(start, end) is false))`, by brute force
//!   over raw tombstones. `merge` splits at every edge of every tombstone and
//!   keeps every piece apart, as `range_del::merge` does (its output is not
//!   canonical): the floor decision is per fragment of the merged list `M`,
//!   before `canonical`. A caller that passes the inputs' fragments as the
//!   tombstones gets exactly the engine's `M`.
//! - **"Nothing beneath"** ([`meets`], [`deeper`], [`beneath_of`]): from
//!   the manifest (`disk::tables`), each deeper table's extended bounds
//!   (tag 8's `bound_flags`: inclusive, exclusive or unbounded end).
//! - **What the store holds** ([`entries`], [`table_versions`],
//!   [`check_sections`]): the manifest's entry counts, each table's
//!   versions read with a decoder of its own (`tests/frame_util`), and each output's section against
//!   `clip(want, cut[i-1], cut[i])`.
//! - **A counting file system** ([`CountingFs`]): opens and reads per file
//!   name, over a `SimFs`, to show that a skipped input is never read.
//!
//! Every binary that includes this module also includes `rdel_e2e_util`
//! and `rdel_util`.
//!
//! # The interface under test
//!
//! ```text
//! db::RangeDelStats { .., gc_versions_dropped, gc_floors_dropped, inputs_skipped }
//! page::canary::Canary::{DropWithDataBeneath, GcIgnoresOldest, SkipIgnoresSnapshot,
//!   GcAfterFloorDrop, SkipIgnoresRdSeq}
//! ```
//!
//! **Seeds:** `GLUON_RDEL_SEEDS` (default 50; a fifth in debug builds),
//! `GLUON_RDEL_SEED=n` replays one; the crash cases use
//! `GLUON_CRASH_SEEDS` / `GLUON_CRASH_SEED`.

#![allow(dead_code, unused_imports)]

#[path = "../frame_util/mod.rs"]
mod format;

use std::collections::BTreeMap;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use gluon_storage::budget::MemoryUsage;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimFs, WritableFile};
use gluon_storage::key::Seq;
use gluon_storage::manifest::TableMeta;
use gluon_storage::page::ObjectIdentity;
use gluon_storage::{Db, Options};

use crate::rdel_e2e_util::disk;
use crate::rdel_e2e_util::model::{Model, holds, show};
use crate::rdel_util::oracle::{Frag, Tomb, canon};

// ---------------------------------------------------------------------------
// The kept set

/// Every point version of `k` in `m`, newest first: `(seq, is a point
/// tombstone)`.
pub fn versions(m: &Model, k: &[u8]) -> Vec<(Seq, bool)> {
    let mut out = Vec::new();
    let mut s = m.last;
    while let Some((q, v)) = m.point(k, s) {
        out.push((q, v.is_none()));
        if q == 0 {
            break;
        }
        s = q - 1;
    }
    out
}

/// `gc(k)`: the newest range op at or below `oldest` holding `k`, or 0 (for a
/// compaction whose inputs hold every range op of `m`). The maximum over every
/// range op, whatever the order they were applied in.
pub fn gc_of(m: &Model, k: &[u8], oldest: Seq) -> Seq {
    m.ranges()
        .iter()
        .filter(|r| r.seq <= oldest && holds(&r.start, r.end.as_deref(), k))
        .map(|r| r.seq)
        .max()
        .unwrap_or(0)
}

/// The kept set for a compaction of every version and every range op of `m` at
/// `oldest`: per key, the sequences written, newest first.
pub fn kept_set(m: &Model, oldest: Seq, bottom: bool) -> BTreeMap<Vec<u8>, Vec<Seq>> {
    let mut out = BTreeMap::new();
    for k in m.keys() {
        let gc = gc_of(m, k, oldest);
        let mut kept = Vec::new();
        let mut seen_old = false;
        for (p, tomb) in versions(m, k) {
            if p > oldest {
                kept.push(p);
            } else if !seen_old {
                seen_old = true;
                if gc < p && !(tomb && bottom) {
                    kept.push(p);
                }
            }
        }
        if !kept.is_empty() {
            out.insert(k.clone(), kept);
        }
    }
    out
}

/// The size of [`kept_set`]: what the outputs' `entries` sum to.
pub fn kept_by_gc(m: &Model, oldest: Seq, bottom: bool) -> u64 {
    kept_set(m, oldest, bottom)
        .values()
        .map(|v| v.len() as u64)
        .sum()
}

/// The covered versions a compaction of every version of `m` drops at
/// `oldest`: `(k, p)` with `gc(k) > p`.
pub fn gc_dropped(m: &Model, oldest: Seq) -> u64 {
    let mut n = 0;
    for k in m.keys() {
        let gc = gc_of(m, k, oldest);
        n += versions(m, k).iter().filter(|(p, _)| gc > *p).count() as u64;
    }
    n
}

// ---------------------------------------------------------------------------
// The output list

/// The range ops of `m` above `after` as raw tombstones.
pub fn model_tombs(m: &Model, after: Seq) -> Vec<Tomb> {
    m.ranges()
        .iter()
        .filter(|r| r.seq > after)
        .map(|r| Tomb {
            start: r.start.clone(),
            end: r.end.clone(),
            seq: r.seq,
        })
        .collect()
}

/// Every sequence of every fragment as a raw tombstone over the
/// fragment's range (a table's or a spec's list).
pub fn tombs_of_frags<'a>(frags: impl IntoIterator<Item = &'a Frag>) -> Vec<Tomb> {
    let mut v = Vec::new();
    for f in frags {
        for &q in &f.seqs {
            v.push(Tomb {
                start: f.start.clone(),
                end: f.end.clone(),
                seq: q,
            });
        }
    }
    v
}

/// `M` before pruning: one piece per elementary interval between the
/// tombstones' edges, with the descending union of the sequences that
/// hold it (each once). Not canonical.
pub fn merged(tombs: &[Tomb]) -> Vec<Frag> {
    let mut edges: Vec<&[u8]> = Vec::new();
    for t in tombs {
        edges.push(&t.start);
        if let Some(e) = &t.end {
            edges.push(e);
        }
    }
    edges.sort_unstable();
    edges.dedup();
    let mut out = Vec::new();
    for (i, b) in edges.iter().enumerate() {
        let next = edges.get(i + 1).map(|n| n.to_vec());
        let mut seqs: Vec<Seq> = tombs
            .iter()
            .filter(|t| holds(&t.start, t.end.as_deref(), b))
            .map(|t| t.seq)
            .collect();
        seqs.sort_unstable_by(|a, b| b.cmp(a));
        seqs.dedup();
        if seqs.is_empty() {
            continue;
        }
        out.push(Frag {
            start: b.to_vec(),
            end: next,
            seqs,
        });
    }
    out
}

/// One fragment of `M` pruned: every sequence above `oldest`, and the
/// newest at or below it (its floor, `gc`) unless `drop_floor`.
fn prune_one(f: &Frag, oldest: Seq, drop_floor: bool) -> Vec<Seq> {
    let above = f.seqs.iter().take_while(|&&q| q > oldest).count();
    let keep = if above < f.seqs.len() && !drop_floor {
        above + 1
    } else {
        above
    };
    f.seqs[..keep].to_vec()
}

/// The output list, `canonical(prune(M, oldest, nothing_beneath))`, where
/// `beneath(start, end)` says a deeper table meets `[start, end)` (so the
/// floor stays).
pub fn expected_gc(
    tombs: &[Tomb],
    oldest: Seq,
    beneath: impl Fn(&[u8], Option<&[u8]>) -> bool,
) -> Vec<Frag> {
    let out: Vec<Frag> = merged(tombs)
        .into_iter()
        .filter_map(|f| {
            let seqs = prune_one(&f, oldest, !beneath(&f.start, f.end.as_deref()));
            (!seqs.is_empty()).then_some(Frag {
                start: f.start,
                end: f.end,
                seqs,
            })
        })
        .collect();
    canon(out)
}

/// `O` at the bottom: nothing beneath any fragment.
pub fn expected_bottom(tombs: &[Tomb], oldest: Seq) -> Vec<Frag> {
    expected_gc(tombs, oldest, |_, _| false)
}

/// The fragments of `M` whose floor is dropped (`gc_floors_dropped`'s expected
/// rise): those holding a sequence at or below `oldest` that no deeper table
/// meets.
pub fn floors_dropped(
    tombs: &[Tomb],
    oldest: Seq,
    beneath: impl Fn(&[u8], Option<&[u8]>) -> bool,
) -> u64 {
    merged(tombs)
        .iter()
        .filter(|f| f.seqs.iter().any(|&q| q <= oldest) && !beneath(&f.start, f.end.as_deref()))
        .count() as u64
}

/// `range_del::clip` on plain data.
pub fn clip(frags: &[Frag], lo: Option<&[u8]>, hi: Option<&[u8]>) -> Vec<Frag> {
    frags
        .iter()
        .filter_map(|f| {
            let s = match lo {
                Some(l) if l > f.start.as_slice() => l.to_vec(),
                _ => f.start.clone(),
            };
            let e = match (f.end.as_deref(), hi) {
                (None, h) => h.map(<[u8]>::to_vec),
                (Some(e), None) => Some(e.to_vec()),
                (Some(e), Some(h)) => Some(e.min(h).to_vec()),
            };
            e.as_ref().is_none_or(|e| s < *e).then_some(Frag {
                start: s,
                end: e,
                seqs: f.seqs.clone(),
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// "Nothing beneath"

/// Whether table `t`'s extended bounds (tag 8's `bound_flags`: bit 0 an
/// exclusive `largest`, bit 1 no upper bound; a tag 7 record is inclusive)
/// meet `[start, end)` (`end = None`: unbounded).
pub fn meets(t: &TableMeta, start: &[u8], end: Option<&[u8]>) -> bool {
    let flags = t.rd.map_or(0, |r| r.bound_flags);
    let below_end = end.is_none_or(|e| t.smallest.as_slice() < e);
    let above_start = match flags {
        0 => start <= t.largest.as_slice(),
        1 => start < t.largest.as_slice(),
        _ => true,
    };
    below_end && above_start
}

/// The manifest's tables at levels deeper than `level`.
pub fn deeper(fs: &SimFs, level: usize) -> Vec<TableMeta> {
    disk::tables(fs)
        .into_iter()
        .filter(|(l, _)| *l > level)
        .map(|(_, t)| t)
        .collect()
}

/// `beneath(start, end)`: some table of `tables` meets `[start, end)`.
pub fn beneath_of(tables: Vec<TableMeta>) -> impl Fn(&[u8], Option<&[u8]>) -> bool {
    move |s, e| tables.iter().any(|t| meets(t, s, e))
}

// ---------------------------------------------------------------------------
// What the store holds

/// The manifest's entries, summed over every table.
pub fn entries(fs: &SimFs) -> u64 {
    disk::tables(fs).iter().map(|(_, t)| t.entries).sum()
}

/// One table's versions read with a decoder of its own (`tests/frame_util`): `(key, seq, is a point
/// tombstone)`, in the table's order.
pub fn table_versions(fs: &SimFs, t: &TableMeta) -> Vec<(Vec<u8>, Seq, bool)> {
    let id = ObjectIdentity {
        store_uuid: t.store_uuid,
        origin_shard: t.origin_shard,
        object_id: t.number,
        nonce: t.nonce,
    };
    let b = fs.read_all(&disk::table_path(t.number)).unwrap();
    let table =
        format::TableFile::read(&b, &id).unwrap_or_else(|e| panic!("table {}: {e}", t.number));
    let row = |r: &format::Row| (r.key.clone(), r.seq, r.value.is_none());
    table.rows().map(row).collect()
}

/// Every version every table of the manifest holds, per key, newest
/// first.
pub fn store_versions(fs: &SimFs) -> BTreeMap<Vec<u8>, Vec<Seq>> {
    let mut out: BTreeMap<Vec<u8>, Vec<Seq>> = BTreeMap::new();
    for (_, t) in disk::tables(fs) {
        for (k, q, _) in table_versions(fs, &t) {
            out.entry(k).or_default().push(q);
        }
    }
    for v in out.values_mut() {
        v.sort_unstable_by(|a, b| b.cmp(a));
    }
    out
}

/// Table `t`'s fragments as plain data.
pub fn frags(fs: &SimFs, t: &TableMeta) -> Vec<Frag> {
    disk::table_frags(fs, t)
        .into_iter()
        .map(|f| Frag {
            start: f.start,
            end: f.end,
            seqs: f.seqs,
        })
        .collect()
}

/// The outputs' sections against `want` (the canonical list `O`): output
/// `i` of `outs` (sorted by smallest key) holds `clip(want, cut[i-1],
/// cut[i])`, the first open below and the last open above, `cut[i]` being
/// output `i+1`'s smallest; and the outputs' sections joined are `want`.
/// The failure names `ctx`, the output and its table.
#[track_caller]
pub fn check_sections(fs: &SimFs, outs: &[TableMeta], want: &[Frag], ctx: &str) {
    let mut outs = outs.to_vec();
    outs.sort_by(|a, b| a.smallest.cmp(&b.smallest));
    let n = outs.len();
    let mut joined = Vec::new();
    for (i, t) in outs.iter().enumerate() {
        let got = frags(fs, t);
        let lo = (i > 0).then_some(t.smallest.as_slice());
        let hi = outs.get(i + 1).map(|x| x.smallest.as_slice());
        let piece = clip(want, lo, hi);
        assert!(
            got == piece,
            "{ctx}: output {i} of {n} (table {}): section\n  got  {got:?}\n  want {piece:?} \
             (clip of the expected list at [{}, {}))",
            t.number,
            lo.map_or_else(|| "-inf".into(), show),
            hi.map_or_else(|| "inf".into(), show)
        );
        assert_eq!(
            t.rd.is_some(),
            !got.is_empty(),
            "{ctx}: table {}: a tag 8 record exactly when it has fragments",
            t.number
        );
        joined.extend(got);
    }
    assert!(
        canon(joined.clone()) == want,
        "{ctx}: the outputs' sections joined\n  got  {:?}\n  want {want:?}",
        canon(joined)
    );
}

/// Every share within its limit and the total within the budget.
#[track_caller]
pub fn within_budget(u: &MemoryUsage, at: &str) {
    for (name, s) in [
        ("memtables", u.memtables),
        ("block cache", u.block_cache),
        ("background", u.background),
        ("metadata", u.metadata),
    ] {
        assert!(
            s.live <= s.limit,
            "{at}: the {name} share holds {} B, over its {} B limit ({u:?})",
            s.live,
            s.limit
        );
    }
    let live = total_live(u);
    assert!(
        live <= u.budget,
        "{at}: {live} B live, over the {} B budget",
        u.budget
    );
}

pub fn total_live(u: &MemoryUsage) -> u64 {
    u.memtables.live + u.block_cache.live + u.background.live + u.metadata.live
}

/// No fragment anywhere: no table with fragments, every memtable list 0.
#[track_caller]
pub fn no_fragments(db: &Db, ctx: &str) {
    let s = db.range_del_stats();
    assert!(
        s.tables.is_empty(),
        "{ctx}: tables with fragments remain: {:?}",
        s.tables
            .iter()
            .map(|t| (
                t.level,
                t.number,
                t.rd_fragments,
                t.rd_min_seq,
                t.rd_max_seq
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        s.memtables.iter().all(|&b| b == 0),
        "{ctx}: memtable lists remain: {:?}",
        s.memtables
    );
}

// ---------------------------------------------------------------------------
// The watchdog

/// The step a watched body is at, printed if it hangs.
#[derive(Clone, Default)]
pub struct Step(Arc<Mutex<String>>);

impl Step {
    pub fn at(&self, what: impl Into<String>) {
        *self.0.lock().unwrap() = what.into();
    }
    pub fn now(&self) -> String {
        self.0.lock().unwrap().clone()
    }
}

/// Runs `f` on its own thread and waits for it at most `limit` (a
/// condition wait on a channel, never a sleep). A body that blocks fails
/// the test naming `name` and the step it was at; a panic in it fails the
/// test with its text. A hung body's thread keeps its store, so no store
/// is dropped (joined) while a worker or a writer waits.
pub fn watch(name: &str, limit: Duration, f: impl FnOnce(&Step) + Send + 'static) {
    let step = Step::default();
    let s = step.clone();
    let (tx, rx) = channel();
    let t0 = Instant::now();
    std::thread::Builder::new()
        .name(format!("watched: {name}"))
        .spawn(move || {
            let _ = tx.send(std::panic::catch_unwind(std::panic::AssertUnwindSafe(
                || f(&s),
            )));
        })
        .unwrap();
    match rx.recv_timeout(limit) {
        Ok(Ok(())) => eprintln!("{name}: done in {:?}", t0.elapsed()),
        Ok(Err(e)) => panic!("{name}: {}", crate::rdel_e2e_util::panic_text(&*e)),
        Err(RecvTimeoutError::Timeout) => panic!(
            "{name}: blocked for {limit:?} at step `{}` (a hang)",
            step.now()
        ),
        Err(RecvTimeoutError::Disconnected) => panic!("{name}: the thread vanished"),
    }
}

// ---------------------------------------------------------------------------
// A counting file system

/// Opens and reads per file name.
#[derive(Debug, Default)]
pub struct Reads {
    by_file: Mutex<BTreeMap<String, (u64, u64)>>,
}

impl Reads {
    fn open(&self, name: &str) {
        self.by_file
            .lock()
            .unwrap()
            .entry(name.to_owned())
            .or_default()
            .0 += 1;
    }

    fn read(&self, name: &str) {
        self.by_file
            .lock()
            .unwrap()
            .entry(name.to_owned())
            .or_default()
            .1 += 1;
    }

    /// `(opens, reads)` of the file `name` since the last [`Reads::reset`].
    pub fn of(&self, name: &str) -> (u64, u64) {
        self.by_file
            .lock()
            .unwrap()
            .get(name)
            .copied()
            .unwrap_or_default()
    }

    /// `(opens, reads)` of table `number`'s file.
    pub fn of_table(&self, number: u64) -> (u64, u64) {
        self.of(&format!("{number:016x}.gtb"))
    }

    pub fn reset(&self) {
        self.by_file.lock().unwrap().clear();
    }
}

/// A `SimFs` that counts, per file name, every `open` and every read
/// (`read_exact_at`, `read_block`). Forwards every method.
#[derive(Debug, Clone)]
pub struct CountingFs {
    pub inner: SimFs,
    pub reads: Arc<Reads>,
}

impl CountingFs {
    pub fn new(inner: SimFs) -> CountingFs {
        CountingFs {
            inner,
            reads: Arc::new(Reads::default()),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

fn file_name(p: &Path) -> String {
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[derive(Debug)]
struct CountingRead {
    inner: Arc<dyn ReadableFile>,
    name: String,
    reads: Arc<Reads>,
}

impl ReadableFile for CountingRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.read(&self.name);
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.reads.read(&self.name);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let name = file_name(path);
        self.reads.open(&name);
        Ok(Arc::new(CountingRead {
            inner: self.inner.open(path)?,
            name,
            reads: Arc::clone(&self.reads),
        }))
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
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// A probe file system: samples the store at every table file create,
// append and sync while armed

/// The peaks the samples saw while armed.
#[derive(Debug, Default, Clone)]
pub struct Peaks {
    pub samples: u64,
    pub bg: u64,
    pub bg_at: String,
    pub meta: u64,
    pub meta_at: String,
    pub total: u64,
    pub total_at: String,
    /// The first sample's usage (at the job's first table create).
    pub first: Option<MemoryUsage>,
}

#[derive(Default)]
pub struct Probe {
    pub db: Mutex<Option<std::sync::Weak<Db>>>,
    pub armed: AtomicBool,
    pub peaks: Mutex<Peaks>,
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

impl Probe {
    fn sample(&self, at: &str) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        let Some(db) = self.db.lock().unwrap().as_ref().and_then(|w| w.upgrade()) else {
            return;
        };
        let u = db.memory_usage();
        let mut p = self.peaks.lock().unwrap();
        p.samples += 1;
        if p.first.is_none() {
            p.first = Some(u);
        }
        if u.background.live > p.bg {
            p.bg = u.background.live;
            p.bg_at = at.to_owned();
        }
        if u.metadata.live > p.meta {
            p.meta = u.metadata.live;
            p.meta_at = at.to_owned();
        }
        let t = total_live(&u);
        if t > p.total {
            p.total = t;
            p.total_at = at.to_owned();
        }
    }

    pub fn arm(&self) {
        *self.peaks.lock().unwrap() = Peaks::default();
        self.armed.store(true, Ordering::Release);
    }

    pub fn disarm(&self) -> Peaks {
        self.armed.store(false, Ordering::Release);
        self.peaks.lock().unwrap().clone()
    }
}

/// A `SimFs` whose table files' creates, appends and syncs sample the
/// store through [`Probe`].
#[derive(Debug, Clone)]
pub struct ProbeFs {
    pub inner: SimFs,
    pub probe: Arc<Probe>,
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

#[derive(Debug)]
struct ProbeWrite {
    inner: Box<dyn WritableFile>,
    name: String,
    probe: Arc<Probe>,
}

impl WritableFile for ProbeWrite {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        let r = self.inner.append(data);
        self.probe.sample(&format!("append to {}", self.name));
        r
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.probe.sample(&format!("sync of {}", self.name));
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for ProbeFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir(path)
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.inner.remove_dir(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let f = self.inner.create(path)?;
        if !is_table(path) {
            return Ok(f);
        }
        let name = file_name(path);
        self.probe.sample(&format!("create of {name}"));
        Ok(Box::new(ProbeWrite {
            inner: f,
            name,
            probe: Arc::clone(&self.probe),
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
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock_existing(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

/// Opens a store at `rdel_e2e_util::DIR` over `fs` through a [`ProbeFs`].
pub fn open_probed(fs: &SimFs, o: &Options, ctx: &str) -> (Arc<Db>, Arc<Probe>) {
    let probe = Arc::new(Probe::default());
    let pfs: Arc<dyn Fs> = Arc::new(ProbeFs {
        inner: fs.clone(),
        probe: Arc::clone(&probe),
    });
    let db = Arc::new(
        Db::open(pfs, crate::rdel_e2e_util::dir(), o.clone())
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}")),
    );
    *probe.db.lock().unwrap() = Some(Arc::downgrade(&db));
    (db, probe)
}

// ---------------------------------------------------------------------------
// Keys

/// `d{i:08}{c}`: the keys of the disjoint-delete fixtures.
pub fn dkey(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("d{i:08}").into_bytes();
    k.push(c);
    k
}

/// `0..n` in a seeded random order.
pub fn shuffled(n: u64, seed: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n).collect();
    let mut rng = gluon_storage::fs::SimRng::new(seed);
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
    v
}
