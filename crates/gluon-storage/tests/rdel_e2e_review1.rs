//! Slice 049d, review 1 (`the design notes`
//! §10, "Review 1 rulings"): the regression tests, red on `4811241`.
//!
//! - **H1, the section cap loops forever** (design 05 §6.4): a carried
//!   fragment whose record alone passes `table_range_del_bytes`, with
//!   another fragment after it. `h1_*`: the reviewer's case (600 ×
//!   `delete_range(k, k\0)` under a snapshot, then `[z, inf)`, cap 4 KiB)
//!   with ends `k\0` and with start `a`, under `Manual` and `Threads`
//!   (writes go on past L0's stop trigger). Each finishes within its
//!   watchdog, the over-cap fragment is written whole in one output, and
//!   every read equals the model. Controls (10 deletes; 600 deletes with a
//!   16 MiB cap) pass on `4811241`.
//! - **Test gap (`wait_for_l0`'s `work.notify_all()`):**
//!   `refusal_ended_by_snapshot_drop_wakes_worker`, `Threads`: the refused
//!   L0 pick at the stop trigger (a write returns `OverBudget`, decision
//!   3); the snapshot drops; the next write stalls on L0 and completes
//!   with no `compact()`, `compact_all()` or `run_background_once()` call:
//!   only the stalled writer can ask the worker to retry the pick.
//! - **L1, list growth admitted** (decision 2): `l1_growth_admitted_*`: a
//!   memtables share nearly full; a range op whose entry charge fits the
//!   headroom but whose list growth does not. The batch must not be
//!   applied over the share: `memory_usage().memtables` stays within its
//!   limit after it, in `Manual` and in `Threads` (flushes parked at a gate
//!   in the test's file system, so the share stays full).
//! - **L2, clip pieces within the admitted charge:**
//!   `l2_clip_pieces_within_background_share`: a carry of about 60% of the
//!   background share, clipped into one output piece; the background share
//!   is sampled at every create and append of a table file during
//!   `compact_all` (a wrapper `Fs`, no engine hook). It never passes its
//!   limit: the job either fits or is refused before any output (decision
//!   3's `OverBudget`, store not poisoned).
//!
//! Every test body runs under a watchdog (a spawned thread and a channel's
//! `recv_timeout`, no sleeps) that names the step that hung. A hung body's
//! thread keeps its `Arc<Db>`, so the store is never dropped (joined)
//! while a worker spins.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_review1`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

#[path = "rdel_e2e_util/built.rs"]
mod built;
#[path = "rdel_e2e_util/carry_cases.rs"]
mod carry_cases;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::time::{Duration, Instant};

use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, WritableFile};
use gluon_storage::range_del::FragList;
use gluon_storage::{Db, Error, Options};

use carry_cases::{Out, check_outputs, expected, model_tombs};
use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::disk;
use rdel_e2e_util::model::{Model, Op, show};
use rdel_e2e_util::{dir, open_ok};
use rdel_fmt_util::store;
use rdel_util::oracle::Frag;

const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// The watchdog

/// The step a watched body is at, printed if it hangs.
#[derive(Clone, Default)]
struct Step(Arc<Mutex<String>>);

impl Step {
    fn at(&self, what: impl Into<String>) {
        *self.0.lock().unwrap() = what.into();
    }
    fn now(&self) -> String {
        self.0.lock().unwrap().clone()
    }
}

/// Runs `f` on its own thread and waits for it at most `limit` (a
/// condition wait, not a sleep). A body that blocks fails the test with
/// the step it was at; a panic in it fails the test with its message.
fn watch(name: &str, limit: Duration, f: impl FnOnce(&Step) + Send + 'static) {
    let step = Step::default();
    let s = step.clone();
    let (tx, rx) = channel();
    let t0 = Instant::now();
    std::thread::Builder::new()
        .name(format!("watched: {name}"))
        .spawn(move || {
            let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&s)));
            let _ = tx.send(r);
        })
        .unwrap();
    match rx.recv_timeout(limit) {
        Ok(Ok(())) => eprintln!("{name}: done in {:?}", t0.elapsed()),
        Ok(Err(e)) => panic!("{name}: {}", rdel_e2e_util::panic_text(&*e)),
        Err(RecvTimeoutError::Timeout) => panic!(
            "{name}: blocked for {limit:?} at step `{}` (a hang)",
            step.now()
        ),
        Err(RecvTimeoutError::Disconnected) => panic!("{name}: the thread vanished"),
    }
}

fn is_over_budget<T: std::fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::OverBudget(_)))
}

// ---------------------------------------------------------------------------
// A wrapper file system: a gate on table creates, and memory samples

/// What [`ProbeFs`] shares with its test.
#[derive(Default)]
struct Probe {
    /// While set, a table file's `create` (a flush's or a compaction's
    /// output) waits.
    closed: Mutex<bool>,
    cv: Condvar,
    /// The store sampled while `armed`.
    db: Mutex<Option<Weak<Db>>>,
    armed: AtomicBool,
    /// The most the background share held at a sample, its limit, and the
    /// number of samples.
    peak: AtomicU64,
    limit: AtomicU64,
    samples: AtomicU64,
    /// Where the peak was seen.
    peak_at: Mutex<String>,
}

impl Probe {
    fn close(&self) {
        *self.closed.lock().unwrap() = true;
    }
    fn open(&self) {
        *self.closed.lock().unwrap() = false;
        self.cv.notify_all();
    }
    fn pass(&self) {
        let mut g = self.closed.lock().unwrap();
        while *g {
            g = self.cv.wait(g).unwrap();
        }
    }
    fn sample(&self, at: &str) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        let Some(db) = self.db.lock().unwrap().as_ref().and_then(Weak::upgrade) else {
            return;
        };
        let u = db.memory_usage();
        drop(db);
        self.samples.fetch_add(1, Ordering::Relaxed);
        self.limit.store(u.background.limit, Ordering::Relaxed);
        if self.peak.fetch_max(u.background.live, Ordering::Relaxed) < u.background.live {
            *self.peak_at.lock().unwrap() = at.to_owned();
        }
    }
}

/// Opens the gate when dropped: declared after the store, so a failing
/// body never drops (joins) a store whose worker waits at the gate.
struct Opener(Arc<Probe>);

impl Drop for Opener {
    fn drop(&mut self) {
        self.0.open();
    }
}

#[derive(Debug, Clone)]
struct ProbeFs {
    inner: SimFs,
    probe: Arc<Probe>,
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

fn is_table(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "gtb")
}

#[derive(Debug)]
struct ProbeWriter {
    inner: Box<dyn WritableFile>,
    probe: Arc<Probe>,
    name: String,
}

impl WritableFile for ProbeWriter {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.probe.sample(&format!("append to {}", self.name));
        self.inner.append(data)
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
        if !is_table(path) {
            return self.inner.create(path);
        }
        let name = path.display().to_string();
        self.probe.sample(&format!("create of {name}"));
        self.probe.pass();
        let inner = self.inner.create(path)?;
        Ok(Box::new(ProbeWriter {
            inner,
            probe: Arc::clone(&self.probe),
            name,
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

/// A store over a [`ProbeFs`] on `fs`, its probe set to sample it.
fn open_probed(fs: &SimFs, probe: &Arc<Probe>, o: &Options, ctx: &str) -> Arc<Db> {
    let pfs: Arc<dyn Fs> = Arc::new(ProbeFs {
        inner: fs.clone(),
        probe: Arc::clone(probe),
    });
    let db =
        Arc::new(Db::open(pfs, dir(), o.clone()).unwrap_or_else(|e| panic!("{ctx}: open: {e}")));
    *probe.db.lock().unwrap() = Some(Arc::downgrade(&db));
    db
}

// ---------------------------------------------------------------------------
// Plain-data helpers

fn plain(d: Vec<disk::Frag>) -> Vec<Frag> {
    d.into_iter()
        .map(|f| Frag {
            start: f.start,
            end: f.end,
            seqs: f.seqs,
        })
        .collect()
}

fn as_disk(f: &[Frag]) -> Vec<disk::Frag> {
    f.iter()
        .map(|f| disk::Frag {
            start: f.start.clone(),
            end: f.end.clone(),
            seqs: f.seqs.clone(),
        })
        .collect()
}

fn range_op(db: &Db, m: &mut Model, s: &[u8], e: Option<&[u8]>, ctx: &str) {
    let seq = db
        .delete_range(s, e)
        .unwrap_or_else(|err| panic!("{ctx}: delete_range({}, {e:?}): {err}", show(s)));
    m.apply(&Op::Range(s.to_vec(), e.map(<[u8]>::to_vec)), seq);
}

fn put_op(db: &Db, m: &mut Model, k: &[u8], v: &[u8], ctx: &str) {
    let seq = db
        .put(k, v)
        .unwrap_or_else(|err| panic!("{ctx}: put({}): {err}", show(k)));
    m.apply(&Op::Put(k.to_vec(), v.to_vec()), seq);
}

// ---------------------------------------------------------------------------
// H1: an over-cap single fragment, with another fragment after it

/// The watchdog of an H1 case: every step of the fixed case takes far
/// below a second once the loop is gone.
const H1_WATCHDOG: Duration = Duration::from_secs(10);

/// The H1 options: 049a's `store::opts()` (`compact_all` moves everything
/// into L1 in one step) in `mode`, with the section cap `cap`.
fn h1_opts(mode: Background, cap: u64) -> Options {
    let mut o = store::opts();
    o.background = mode;
    o.table_range_del_bytes = cap;
    o
}

/// The checks after the H1 store's last `compact_all`: the outputs' sections
/// (`check_outputs`, when every table is in one level), the big fragment
/// written whole in one output, every section within `cap` unless it holds
/// one fragment alone, and every read against the model.
fn h1_check(fs: &SimFs, db: &Db, m: &Model, snap: &gluon_storage::Snapshot, cap: u64, ctx: &str) {
    let want = expected(&model_tombs(m, 0), snap.seq());
    let big = want[0].clone();
    let tables = disk::tables(fs);
    let levels: std::collections::BTreeSet<usize> = tables.iter().map(|(l, _)| *l).collect();
    let outs: Vec<Out> = if levels.len() == 1 {
        let l = *levels.iter().next().unwrap();
        check_outputs(fs, l, &want, ctx)
    } else {
        tables
            .into_iter()
            .map(|(_, t)| {
                let frags = plain(disk::table_frags(fs, &t));
                Out { meta: t, frags }
            })
            .collect()
    };
    let holders: Vec<u64> = outs
        .iter()
        .filter(|o| o.frags.contains(&big))
        .map(|o| o.meta.number)
        .collect();
    assert_eq!(
        holders.len(),
        1,
        "{ctx}: the fragment [{}, {}) with its {} sequences is written whole in exactly one \
         output (design 05 §6.4); tables holding it whole: {holders:?}; sections: {:?}",
        show(&big.start),
        big.end.as_deref().map_or_else(|| "inf".into(), show),
        big.seqs.len(),
        outs.iter()
            .map(|o| (o.meta.number, o.frags.len()))
            .collect::<Vec<_>>()
    );
    for o in &outs {
        let bytes = disk::stream_bytes(&as_disk(&o.frags));
        assert!(
            bytes <= cap || o.frags.len() == 1,
            "{ctx}: table {}: a section of {bytes} B over the {cap} B cap with {} fragments",
            o.meta.number,
            o.frags.len()
        );
    }
    check::full(db, m, At::snap(snap), &format!("{ctx}: at the snapshot"));
    check::full(db, m, At::latest(db), &format!("{ctx}: latest"));
}

/// The reviewer's case, `Manual`: `put(k)`, a snapshot, `n` ×
/// `delete_range(start, k\0)` (one fragment of `n` sequences, all kept by
/// the snapshot), `delete_range(z, None)`, `flush`, `compact_all`.
fn h1_manual(name: &str, start: &'static [u8], n: u64, cap: u64, over_cap: bool) {
    let name = name.to_owned();
    watch(&name.clone(), H1_WATCHDOG, move |step| {
        let ctx = name.as_str();
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &h1_opts(Background::Manual, cap), ctx));
        let mut m = Model::default();
        step.at("writes");
        put_op(&db, &mut m, b"k", b"v", ctx);
        let snap = db.snapshot();
        for _ in 0..n {
            range_op(&db, &mut m, start, Some(b"k\0"), ctx);
        }
        range_op(&db, &mut m, b"z", None, ctx);
        let want = expected(&model_tombs(&m, 0), snap.seq());
        let rec = disk::record_bytes(&as_disk(&want[..1])[0]);
        assert_eq!(
            rec > cap,
            over_cap,
            "{ctx}: fixture: the first fragment's record is {rec} B against the {cap} B cap"
        );
        step.at("flush");
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        step.at("compact_all (H1: the section cap loop)");
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        step.at("checks");
        h1_check(&fs, &db, &m, &snap, cap, ctx);
    });
}

/// H1, the reviewer's reproduction: `[k, k\0)` of 600 sequences (a 4.8 KB
/// record) over a 4 KiB cap, then `[z, inf)`.
#[test]
fn h1_single_key_fragment_over_cap_manual() {
    h1_manual(
        "H1 [k, k\\0) x600, cap 4 KiB (Manual)",
        b"k",
        600,
        4096,
        true,
    );
}

/// H1 with start `a`: `[a, k\0)` of 600 sequences holds the point key `k`.
#[test]
fn h1_wide_fragment_over_cap_manual() {
    h1_manual(
        "H1 [a, k\\0) x600, cap 4 KiB (Manual)",
        b"a",
        600,
        4096,
        true,
    );
}

/// Control: 10 deletes, under the cap. Passes on `4811241`.
#[test]
fn h1_control_under_cap() {
    h1_manual("H1 control [k, k\\0) x10, cap 4 KiB", b"k", 10, 4096, false);
}

/// Control: 600 deletes, 16 MiB cap. Passes on `4811241`.
#[test]
fn h1_control_large_cap() {
    h1_manual(
        "H1 control [k, k\\0) x600, cap 16 MiB",
        b"k",
        600,
        16 * MIB,
        false,
    );
}

/// H1 under `Threads`: the same fragments, then writes and flushes go on
/// past L0's stop trigger (4) while the triggered compactions (trigger 2)
/// carry the over-cap fragment. Every write and flush returns; then
/// `compact_all`; then the checks.
fn h1_threads(name: &str, start: &'static [u8]) {
    let name = name.to_owned();
    watch(&name.clone(), H1_WATCHDOG, move |step| {
        let ctx = name.as_str();
        let mut o = h1_opts(Background::Threads, 4096);
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 4;
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &o, ctx));
        let mut m = Model::default();
        step.at("writes");
        put_op(&db, &mut m, b"k", b"v", ctx);
        let snap = db.snapshot();
        for _ in 0..600 {
            range_op(&db, &mut m, start, Some(b"k\0"), ctx);
        }
        range_op(&db, &mut m, b"z", None, ctx);
        step.at("flush of the fragments");
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        for j in 0..8u64 {
            step.at(format!("write {j} (L0 {:?})", db.shape().tables.first()));
            put_op(&db, &mut m, format!("c{j}").as_bytes(), b"v", ctx);
            step.at(format!("flush {j} (L0 {:?})", db.shape().tables.first()));
            db.flush()
                .unwrap_or_else(|e| panic!("{ctx}: flush {j}: {e}"));
        }
        step.at("compact_all");
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        step.at("checks");
        h1_check(&fs, &db, &m, &snap, 4096, ctx);
    });
}

#[test]
fn h1_single_key_fragment_over_cap_threads() {
    h1_threads(
        "H1 [k, k\\0) x600, cap 4 KiB (Threads, past the L0 stop)",
        b"k",
    );
}

#[test]
fn h1_wide_fragment_over_cap_threads() {
    h1_threads(
        "H1 [a, k\\0) x600, cap 4 KiB (Threads, past the L0 stop)",
        b"a",
    );
}

// ---------------------------------------------------------------------------
// Test gap: the refusal ends by a snapshot drop; the stalled writer wakes
// the worker

/// `Threads`, decision 3's store (`carry_cases::refusal_fixture`; slice
/// 049e: one fragment over the room, `TABLES` L0 tables): L0's pick
/// refused while the snapshot holds, L0 at its stop trigger
/// (`TABLES` + 2), a write returns `OverBudget`. The snapshot drops: nothing else runs (no
/// `compact()`, `compact_all()` or `run_background_once()` from here; a
/// snapshot's drop wakes no worker). The next write finds L0 at the stop
/// trigger and the refusal no longer holding (`oldest` rose), so it must
/// ask the worker to retry the pick (`wait_for_l0`'s `work.notify_all()`),
/// and completes once the compaction frees L0.
#[test]
fn refusal_ended_by_snapshot_drop_wakes_worker() {
    let name = "refusal ended by a snapshot drop (Threads)";
    watch(name, Duration::from_secs(20), move |step| {
        let ctx = name;
        let fs = SimFs::new();
        let db = Arc::new(open_ok(
            &fs,
            &carry_cases::refusal_opts(Background::Threads),
            ctx,
        ));
        let mut m = Model::default();
        step.at("the refusal fixture");
        let snap = carry_cases::refusal_fixture(&db, &mut m, ctx);
        step.at("compact (refused)");
        let r = db.compact();
        assert!(
            carry_cases::is_over_budget(&r),
            "{ctx}: compact() returns the refusal: {r:?}"
        );
        for j in 0..2u64 {
            step.at(format!("L0 table {j}"));
            put_op(&db, &mut m, format!("c{j}").as_bytes(), b"v", ctx);
            let r = db.flush();
            assert!(
                r.is_ok() || carry_cases::is_over_budget(&r),
                "{ctx}: flush {j}: {r:?}"
            );
        }
        let stop = carry_cases::TABLES as usize + 2;
        assert_eq!(
            db.shape().tables.first().copied(),
            Some(stop),
            "{ctx}: fixture: L0 at its stop trigger"
        );
        step.at("a write behind the refused pick");
        let r = db.put(b"refused", b"v");
        assert!(
            is_over_budget(&r),
            "{ctx}: a write behind the refused L0 pick returns OverBudget (decision 3): {r:?}"
        );
        drop(snap);
        let l0 = db.shape().tables.first().copied();
        eprintln!("{ctx}: L0 after the snapshot dropped, before the write: {l0:?}");
        step.at(format!(
            "the write after the snapshot dropped (L0 {l0:?}; no compact call): stalled on L0, \
             nothing woke the worker"
        ));
        put_op(&db, &mut m, b"after", b"v", ctx);
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(
            l0 < stop,
            "{ctx}: L0 below its stop trigger after the write: {l0}"
        );
        step.at("checks");
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: after"));
    });
}

// ---------------------------------------------------------------------------
// L1: a range batch's list growth is admitted against the memtables share

/// The L1 store: 1 MiB memtables, `max_imms` 2 (a 3 MiB share), a 128 KiB
/// list cap; no compaction.
fn l1_opts(mode: Background) -> Options {
    let mut o = Options::default();
    o.background = mode;
    o.reserve_bytes = Some(0);
    o.memtable_bytes = MIB as usize;
    o.max_imms = 2;
    o.memtable_range_del_bytes = 128 * KIB;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

/// Disjoint fragments `[f{2i}, f{2i+1})`, `N` of them, and the op that
/// spans them all, `[f, g)`: on their list (under a snapshot, so every
/// sequence stays) it adds a sequence to each and a fragment per gap.
const L1_FRAGS: u64 = 1000;

fn l1_frag(i: u64) -> (Vec<u8>, Vec<u8>) {
    (
        format!("f{:05}", 2 * i).into_bytes(),
        format!("f{:05}", 2 * i + 1).into_bytes(),
    )
}

const SPAN: (&[u8], &[u8]) = (b"f", b"g");

/// What the spanning op adds to the memtables share: on a fresh store's
/// empty list (`frags` false), or on the list of `L1_FRAGS` fragments held
/// by a snapshot. A `Manual` twin store, far from its share.
fn l1_growth(frags: bool) -> u64 {
    let fs = SimFs::new();
    let db = open_ok(&fs, &l1_opts(Background::Manual), "L1 twin");
    let mut m = Model::default();
    put_op(&db, &mut m, b"a", b"v", "L1 twin");
    let _snap = db.snapshot();
    if frags {
        for i in 0..L1_FRAGS {
            let (s, e) = l1_frag(i);
            range_op(&db, &mut m, &s, Some(&e), "L1 twin");
        }
    }
    let before = db.memory_usage().memtables.live;
    range_op(&db, &mut m, SPAN.0, Some(SPAN.1), "L1 twin");
    db.memory_usage().memtables.live - before
}

/// The L1 case in `mode`:
///
/// 1. one put of about `limit - memtable_bytes / 2`, which the next write
///    seals (in `Threads` its flush waits at the gate, so its bytes stay);
/// 2. a snapshot and `L1_FRAGS` fragments in the new memtable;
/// 3. puts until the share's headroom is halfway between the spanning op's
///    charge on an empty list (`small`) and on this list (`big`);
/// 4. the spanning op. Its entry charge fits; its growth on this list does
///    not. Applied as is (red on `4811241`), the share passes its limit;
///    admitted (sealing first, as a point batch over the share would), it
///    lands on an empty list and fits.
///
/// After it, `memory_usage().memtables.live <= limit`, and every read
/// equals the model.
fn l1_case(mode: Background) {
    let name = format!("L1 range batch growth admitted ({mode:?})");
    watch(&name.clone(), Duration::from_secs(30), move |step| {
        let ctx = name.as_str();
        step.at("twin stores");
        let small = l1_growth(false);
        let big = l1_growth(true);
        assert!(
            big > small + 16 * KIB,
            "{ctx}: fixture: the spanning op adds {big} B on the list, {small} B on an empty one"
        );
        let o = l1_opts(mode);
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        if mode == Background::Threads {
            probe.close();
        }
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        let limit = db.memory_usage().memtables.limit;
        assert_eq!(limit, 3 * MIB, "{ctx}: fixture: the memtables share");
        let mut m = Model::default();
        step.at("the sealed memtable");
        let a_len = (limit - MIB / 2) as usize;
        put_op(&db, &mut m, b"a", &vec![b'x'; a_len], ctx);
        let snap = db.snapshot();
        step.at("the fragments");
        for i in 0..L1_FRAGS {
            let (s, e) = l1_frag(i);
            range_op(&db, &mut m, &s, Some(&e), ctx);
        }
        assert_eq!(
            db.shape().imms,
            1,
            "{ctx}: fixture: the big memtable sealed"
        );
        step.at("padding");
        let target = small + (big - small) / 2;
        let live = db.memory_usage().memtables.live;
        let before = live;
        put_op(&db, &mut m, b"p0", &[b'p'; 100], ctx);
        let probe_charge = db.memory_usage().memtables.live - before;
        let over = probe_charge - 100;
        let live = db.memory_usage().memtables.live;
        let pad = (limit - target - live)
            .checked_sub(over)
            .unwrap_or_else(|| panic!("{ctx}: fixture: no room to pad: live {live} B"));
        put_op(&db, &mut m, b"p1", &vec![b'p'; pad as usize], ctx);
        let u = db.memory_usage().memtables;
        let room = limit - u.live;
        assert!(
            room > small + 1024 && room + 1024 < big,
            "{ctx}: fixture: headroom {room} B, between the op's charge on an empty list \
             ({small} B) and on the list ({big} B)"
        );
        assert_eq!(db.shape().imms, 1, "{ctx}: fixture: no seal while padding");
        let rd = db.range_del_stats();
        eprintln!(
            "{ctx}: share {} of {} B, headroom {room} B; the op adds {small} B on an empty list, \
             {big} B on this one; memtable lists {:?}",
            u.live, u.limit, rd.memtables
        );
        step.at("the spanning range op (L1: its list growth admitted)");
        range_op(&db, &mut m, SPAN.0, Some(SPAN.1), ctx);
        let u = db.memory_usage().memtables;
        assert!(
            u.live <= u.limit,
            "{ctx}: the memtables share holds {} B after the range batch, over its {} B limit: \
             the list growth ({big} B on the open memtable's list, headroom {room} B) was \
             applied without being admitted (decision 2: the growth joins the batch's charge)",
            u.live,
            u.limit
        );
        step.at("checks");
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: latest"));
        check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at the snapshot"));
        drop(snap);
    });
}

#[test]
fn l1_growth_admitted_manual() {
    l1_case(Background::Manual);
}

#[test]
fn l1_growth_admitted_threads() {
    l1_case(Background::Threads);
}

// ---------------------------------------------------------------------------
// L2: the carry's clip pieces within the background share

/// 1,000-byte bounds, so few ops make a large list.
const L2_KEY: usize = 1000;

fn l2_frag(i: u64) -> (Vec<u8>, Vec<u8>) {
    let mut s = format!("r{i:06}").into_bytes();
    s.resize(L2_KEY, b'a');
    let mut e = s.clone();
    e[L2_KEY - 1] = b'b';
    (s, e)
}

/// `Manual`; 8 MiB memtables with a 1 MiB list cap (no list seals); a 16
/// MiB section cap, so the carry goes to one output as one piece; 64 KiB
/// tables, so the background share is small.
fn l2_opts() -> Options {
    let mut o = store::opts();
    o.background = Background::Manual;
    o.memtable_bytes = 8 << 20;
    o.memtable_range_del_bytes = MIB;
    o.table_bytes = 64 << 10;
    o.table_range_del_bytes = 16 * MIB;
    o
}

/// L2: about 60% of the background share in single-sequence disjoint
/// fragments over several L0 tables (under a snapshot, slice 049e), then
/// `compact_all`. The carry's
/// merged list is admitted (it fits); writing its one output piece takes
/// a second charge of about the list's size (`Sections::take`'s `set`,
/// red on `4811241`). Sampled at every create, append and sync of a table
/// file during `compact_all`, the background share never passes its
/// limit. Either the job fits or it is refused before any output
/// (`OverBudget`, decision 3: not poisoned, the refusal counted).
#[test]
fn l2_clip_pieces_within_background_share() {
    let name = "L2 clip pieces within the background share (Manual)";
    watch(name, Duration::from_secs(30), move |step| {
        let ctx = name;
        let o = l2_opts();
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        // Slice 049e (§5.10): a snapshot below every delete keeps the carry
        // (with none, the bottom drops every floor).
        let _snap = db.snapshot();
        let limit = db.memory_usage().background.limit;
        // Fragments whose list columns are about 60% of the share.
        let per = FragList::column_bytes(1, 1, 2 * L2_KEY as u64);
        let n = limit * 6 / 10 / per;
        let cols = FragList::column_bytes(n, n, n * 2 * L2_KEY as u64);
        assert!(
            cols > limit / 2 && cols + cols / 8 < limit,
            "{ctx}: fixture: {n} fragments take {cols} B of columns against the {limit} B share"
        );
        let mut m = Model::default();
        step.at("writes");
        put_op(&db, &mut m, b"q", b"v", ctx);
        for i in 0..n {
            let (s, e) = l2_frag(i);
            range_op(&db, &mut m, &s, Some(&e), ctx);
            if i % 300 == 299 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 >= 2, "{ctx}: fixture: {l0} L0 tables");
        let refusals = db.memory_usage().carry_refusals;
        step.at("compact_all (sampled)");
        probe.armed.store(true, Ordering::Release);
        let r = db.compact_all();
        probe.armed.store(false, Ordering::Release);
        let peak = probe.peak.load(Ordering::Relaxed);
        let samples = probe.samples.load(Ordering::Relaxed);
        eprintln!(
            "{ctx}: {n} fragments, {cols} B of columns; background share {limit} B; peak {peak} B \
             over {samples} samples (at {}); compact_all: {r:?}",
            probe.peak_at.lock().unwrap()
        );
        assert!(
            r.is_ok() || is_over_budget(&r),
            "{ctx}: compact_all fits or is refused (decision 3): {r:?}"
        );
        assert!(
            peak <= limit,
            "{ctx}: the background share held {peak} B during compact_all (at {}), over its \
             {limit} B limit: the carry's output piece was charged past what gather admitted \
             (L2)",
            probe.peak_at.lock().unwrap()
        );
        if r.is_ok() {
            assert!(samples > 0, "{ctx}: no sample: no table file written");
        } else {
            assert!(
                db.memory_usage().carry_refusals > refusals,
                "{ctx}: the refusal is counted"
            );
            put_op(&db, &mut m, b"after", b"v", ctx);
        }
        step.at("checks");
        check::full(
            &db,
            &m,
            At::latest(&db),
            &format!("{ctx}: after compact_all"),
        );
    });
}

// ---------------------------------------------------------------------------
// Added by the implementer (review 1 fix round; test-author answer 4, "L2
// extended"): the carry's up-front admission covers the output builder's
// reserve, so the held list, its pieces and the builder never pass the
// background share.

/// `n` disjoint single-sequence fragments with 1,000-byte bounds over at
/// least two L0 tables (`l2_opts`), then a sampled `compact_all`. Returns
/// its result (a snapshot held below the deletes until it ends, slice
/// 049e), the background peak sampled at every table file create,
/// append and sync during it, the share's limit, the compaction builder's
/// reserve (`budget::reserve_terms`), whether the refusal counter moved,
/// and the model.
fn l2_reserve_case(
    n_of: impl FnOnce(u64, u64, u64) -> u64,
    step: &Step,
    ctx: &str,
) -> (
    gluon_storage::Result<()>,
    u64,
    u64,
    u64,
    bool,
    Arc<Db>,
    Model,
) {
    l2_reserve_case_with(l2_opts(), n_of, |_| {}, step, ctx)
}

/// [`l2_reserve_case`] with options `o`; `before` sees the store after the
/// writes and their flushes, just before `compact_all`.
fn l2_reserve_case_with(
    o: Options,
    n_of: impl FnOnce(u64, u64, u64) -> u64,
    before: impl FnOnce(&Db),
    step: &Step,
    ctx: &str,
) -> (
    gluon_storage::Result<()>,
    u64,
    u64,
    u64,
    bool,
    Arc<Db>,
    Model,
) {
    let builder = gluon_storage::budget::reserve_terms(&o).1;
    let fs = SimFs::new();
    let probe = Arc::new(Probe::default());
    let db = open_probed(&fs, &probe, &o, ctx);
    let _opener = Opener(Arc::clone(&probe));
    // Slice 049e (§5.10): a snapshot below every delete keeps the carry.
    let snap = db.snapshot();
    let limit = db.memory_usage().background.limit;
    let per = FragList::column_bytes(1, 1, 2 * L2_KEY as u64);
    let n = n_of(limit, builder, per);
    let mut m = Model::default();
    step.at("writes");
    put_op(&db, &mut m, b"q", b"v", ctx);
    let every = (n / 3).max(1);
    for i in 0..n {
        let (s, e) = l2_frag(i);
        range_op(&db, &mut m, &s, Some(&e), ctx);
        if i % every == every - 1 {
            db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        }
    }
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    let l0 = db.shape().tables.first().copied().unwrap_or(0);
    assert!(l0 >= 2, "{ctx}: fixture: {l0} L0 tables");
    let refusals = db.memory_usage().carry_refusals;
    before(&db);
    step.at("compact_all (sampled)");
    probe.armed.store(true, Ordering::Release);
    let r = db.compact_all();
    probe.armed.store(false, Ordering::Release);
    let peak = probe.peak.load(Ordering::Relaxed);
    eprintln!(
        "{ctx}: {n} fragments; background share {limit} B, builder reserve {builder} B; peak \
         {peak} B over {} samples (at {}); compact_all: {r:?}",
        probe.samples.load(Ordering::Relaxed),
        probe.peak_at.lock().unwrap()
    );
    let counted = db.memory_usage().carry_refusals > refusals;
    drop(snap);
    (r, peak, limit, builder, counted, db, m)
}

/// Slice 049e (§5.10, ruling 1): under a streaming merge the carry holds
/// one piece at a time, so 049d's window (a list and its piece that fit
/// the share, but not beside the builder's reserve) no longer refuses.
/// What is refused is a single fragment whose own list does not fit:
/// here one fragment `[a, z)` of `Q` sequences (identical deletes under a
/// snapshot, over several L0 tables), its list's columns between the
/// share less the builder's reserve and the whole share, with the
/// metadata share capped at 1 B (nothing to borrow). Refused up front
/// (decision 3's `OverBudget`, counted, not poisoned), never written over
/// the share.
#[test]
fn l2_carry_refused_when_builder_reserve_does_not_fit() {
    let name = "L2 extended (049e): one fragment fits the share, not beside the builder reserve \
                (Manual)";
    watch(name, Duration::from_secs(30), move |step| {
        let ctx = name;
        let mut o = l2_opts();
        o.metadata_limit = Some(1);
        let builder = gluon_storage::budget::reserve_terms(&o).1;
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        let snap = db.snapshot();
        let limit = db.memory_usage().background.limit;
        // Midway between `limit - builder` and `limit`, 8 bytes a sequence.
        let q = (limit - builder / 2) / 8;
        let cols = FragList::column_bytes(1, q, 2);
        assert!(
            cols > limit - builder && cols < limit,
            "{ctx}: fixture: {cols} B of columns for {q} sequences, not between {limit} - \
             {builder} and {limit}"
        );
        let mut m = Model::default();
        step.at("writes");
        put_op(&db, &mut m, b"q", b"v", ctx);
        let ops: Vec<Op> = (0..1_000)
            .map(|_| Op::Range(b"a".to_vec(), Some(b"z".to_vec())))
            .collect();
        let mut done = 0;
        while done < q {
            let n = (q - done).min(1_000) as usize;
            rdel_e2e_util::write(&db, &mut m, &ops[..n], false, ctx);
            done += n as u64;
            // 100,000 sequences (800 KB) a memtable, below its 1 MiB cap.
            if done % 100_000 == 0 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 >= 2, "{ctx}: fixture: {l0} L0 tables");
        let refusals = db.memory_usage().carry_refusals;
        step.at("compact_all (sampled)");
        probe.armed.store(true, Ordering::Release);
        let r = db.compact_all();
        probe.armed.store(false, Ordering::Release);
        let peak = probe.peak.load(Ordering::Relaxed);
        eprintln!(
            "{ctx}: one fragment of {q} sequences ({cols} B of columns); background share \
             {limit} B, builder reserve {builder} B; peak {peak} B; compact_all: {r:?}"
        );
        assert!(
            is_over_budget(&r),
            "{ctx}: the fragment ({cols} B) with the builder's reserve ({builder} B) passes \
             the {limit} B share: refused before any output: {r:?}"
        );
        assert!(
            db.memory_usage().carry_refusals > refusals,
            "{ctx}: the refusal is counted"
        );
        assert!(
            peak <= limit,
            "{ctx}: peak {peak} B over the {limit} B share"
        );
        step.at("a write after the refusal (not poisoned)");
        put_op(&db, &mut m, b"after", b"v", ctx);
        step.at("checks");
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: after"));
        check::full(&db, &m, At::snap(&snap), &format!("{ctx}: at the snapshot"));
    });
}

/// Control: a carry well below `(limit - builder) / 2` fits with its piece
/// and the builder's reserve; the job runs, within the share.
#[test]
fn l2_carry_fits_with_builder_reserve() {
    let name = "L2 extended control: list + piece + builder reserve fit (Manual)";
    watch(name, Duration::from_secs(30), move |step| {
        let ctx = name;
        let mut cols = 0;
        let (r, peak, limit, builder, _, db, m) = l2_reserve_case(
            |limit, builder, per| {
                // Half of the room: the list, its piece and both fences.
                let n = (limit - builder) / 4 / per;
                cols = FragList::column_bytes(n, n, n * 2 * L2_KEY as u64);
                n
            },
            step,
            ctx,
        );
        assert!(
            2 * (cols + cols / 8) + 4 * KIB + builder < limit,
            "{ctx}: fixture: {cols} B of columns do not fit beside the {builder} B reserve in \
             the {limit} B share"
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        assert!(
            peak <= limit,
            "{ctx}: peak {peak} B over the {limit} B share"
        );
        step.at("checks");
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: after"));
    });
}

// ---------------------------------------------------------------------------
// Added by the implementer (speed-fix round; "Review 1 fix round" ruling on
// decision 1): the carry's admission may borrow the budget's unused
// headroom, the way `memtables_headroom` borrows the metadata share's
// unused bytes. The builder reserve stays free, and no share passes its
// limit, so the live bytes stay within the budget.

/// Every share within its limit, and their sum within the budget.
fn within_budget(db: &Db, at: &str) {
    let u = db.memory_usage();
    for (name, s) in [
        ("memtables", u.memtables),
        ("block cache", u.block_cache),
        ("background", u.background),
        ("metadata", u.metadata),
    ] {
        assert!(
            s.live <= s.limit,
            "{at}: the {name} share holds {} B, over its {} B limit",
            s.live,
            s.limit
        );
    }
    let live = u.memtables.live + u.block_cache.live + u.background.live + u.metadata.live;
    assert!(
        live <= u.budget,
        "{at}: {live} B live, over the {} B budget",
        u.budget
    );
}

/// Default options (`Inline`), a snapshot taken after the puts and held
/// below every delete (slice 049e, §5.10: with none, the bottom would drop
/// every fragment): 50,000 disjoint range deletes,
/// each its own write, flushed as their lists reach the cap and compacted
/// inline as L0 fills, then `flush` and `compact_all`. The carried list
/// (no fragment is ever dropped in 049d) grows past what the background
/// share holds beside the builder's reserve (about 0.7 MiB at the
/// defaults), so it borrows. No write, flush or compaction is refused,
/// the background share never passes its limit (sampled at every table
/// file create, append and sync during `compact_all`), and every share
/// stays within its limit. Red on `00b89ad`: the carry is refused, L0
/// fills, and a write returns `OverBudget`.
#[test]
fn carry_borrows_unused_headroom_at_defaults() {
    let name = "carry headroom: 50,000 disjoint range deletes, default options";
    watch(name, Duration::from_secs(120), move |step| {
        let ctx = name;
        const N: u64 = 50_000;
        let o = Options::default();
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        let del = |i: u64| {
            (
                format!("d{i:08}a").into_bytes(),
                format!("d{i:08}b").into_bytes(),
            )
        };
        step.at("puts");
        // A key under every 100th delete (covered) and one beside it (live).
        for i in (0..N).step_by(100) {
            db.put(format!("d{i:08}a").as_bytes(), b"dead")
                .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
            db.put(format!("d{i:08}c").as_bytes(), b"live")
                .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        }
        let _snap = db.snapshot();
        step.at("range deletes");
        for i in 0..N {
            let (s, e) = del(i);
            db.delete_range(&s, Some(&e))
                .unwrap_or_else(|err| panic!("{ctx}: delete_range {i}: {err}"));
            if i % 5_000 == 4_999 {
                within_budget(&db, &format!("{ctx}: after {} deletes", i + 1));
            }
        }
        step.at("flush");
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        within_budget(&db, &format!("{ctx}: after flush"));
        step.at("compact_all (sampled)");
        probe.armed.store(true, Ordering::Release);
        let r = db.compact_all();
        probe.armed.store(false, Ordering::Release);
        let peak = probe.peak.load(Ordering::Relaxed);
        let limit = db.memory_usage().background.limit;
        eprintln!(
            "{ctx}: background share {limit} B; peak {peak} B over {} samples (at {}); \
             compact_all: {r:?}; {:?}",
            probe.samples.load(Ordering::Relaxed),
            probe.peak_at.lock().unwrap(),
            db.memory_usage()
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        assert_eq!(
            db.memory_usage().carry_refusals,
            0,
            "{ctx}: no carry was refused"
        );
        assert!(
            peak <= limit,
            "{ctx}: the background share held {peak} B during compact_all, over its {limit} B \
             limit"
        );
        within_budget(&db, &format!("{ctx}: after compact_all"));
        let rd = db.range_del_stats();
        let carried: u64 = rd.tables.iter().map(|t| u64::from(t.rd_fragments)).sum();
        assert!(
            carried >= N,
            "{ctx}: {carried} fragments carried, fewer than the {N} disjoint deletes"
        );
        step.at("reads");
        for i in (0..N).step_by(100) {
            let dead = db
                .get(format!("d{i:08}a").as_bytes())
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            assert_eq!(dead, None, "{ctx}: d{i:08}a is under a range delete");
            let live = db
                .get(format!("d{i:08}c").as_bytes())
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            assert_eq!(live.as_deref(), Some(&b"live"[..]), "{ctx}: d{i:08}c");
        }
    });
}
