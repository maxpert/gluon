//! Slice 049d, re-review (`the design notes`
//! §10, "Re-review rulings", on `9c84d42`): the test gaps and the
//! regression tests for M-A, M-B and L-D.
//!
//! - **Gap 1, `wait_for_memtables(admit)`** (decision 2, review 1's L1):
//!   `admit_waits_for_room_*`, `Threads`, every flush held at a gate in the
//!   test's file system. A range batch whose entry charge fits the
//!   memtables share's headroom but whose charge with its list growth does
//!   not must wait for a flush (it blocks while the gate is closed), then
//!   completes once the gate opens, and the share never passes its limit.
//!   Two ways to reach the wait: `_after_its_seal` (the batch seals the
//!   memtable whose list it would grow, and lands on the new memtable's
//!   empty list) and `_without_a_seal` (the current memtable is empty, so
//!   the seal is a no-op).
//! - **Gap 2, the borrow:** `carry_borrow_seen_during_inline_carries`:
//!   default options, `Inline`, 50,000 disjoint range deletes in random
//!   order (every L0 table spans the key space, so each inline compaction
//!   carries every fragment so far); the store is sampled at every table
//!   file create, append and sync, during the inline flushes and
//!   compactions themselves. The metadata share rises above its level
//!   before the write by more than a flush output can add (the carry's
//!   borrow), and the background share and the total stay within their
//!   limits.
//! - **M-B (gap 3):** `carry_leaves_flush_and_compaction_terms_free`:
//!   `Manual`; a compaction held at its first output's create (its carry
//!   admitted, no builder yet) while a flush runs beside it on another
//!   thread. At the hold the background share holds only the carry's part,
//!   which must leave both terms free (`limit - flush - compaction`, 0 at
//!   the defaults); sampled during the flush, the background share and the
//!   total stay within their limits.
//! - **L-D (gap 4):** `carry_admission_is_an_upper_bound_110k`: 110,000
//!   disjoint fragments over many L0 tables, one compaction held at its
//!   first output's create. The carry's charge then (background plus the
//!   metadata share's rise) is at least the merged list's `memory_bytes()`
//!   (the same list, built by the test), and the background share holds no
//!   more than the share less the compaction's term (no unchecked growth
//!   past what was admitted).
//! - **M-A (guard):** `m_a_150k_disjoint_deletes_not_refused_*`: default
//!   options, no snapshot, 150,000 disjoint range deletes in random order,
//!   `Inline` and `Threads`: no write and no carry is refused (between
//!   today's threshold, about 100k-120k, and the doubled one, about 200k).
//! - **M-A message:** `l0_refusal_without_snapshot_names_its_cause`: a
//!   refused L0 pick at the stop trigger with no snapshot held; the write's
//!   `OverBudget` text does not blame a snapshot.
//!
//! **Slice 049e (§5.10 and §13, ruling 2 amended: option B keeps 049d's
//! whole-list carry and its refusal)** changed, keeping each intent: gap 2,
//! M-B and L-D hold a snapshot below every delete (with none, the
//! compaction into the bottom drops every floor and the carry these tests
//! measure is gone); the M-A message also must not name 049e (§13.1). The
//! M-A guard is unchanged: GC can only shorten its lists.
//!
//! Every body runs under a watchdog. Deterministic: fixed seeds for the
//! orders (printed), gates instead of sleeps. One bounded wait remains in
//! gap 1 ([`HOLD`]): it proves the batch blocks; a correct store passes
//! whatever its length.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_review2`.

mod g1_util;
mod g2_util;
mod g3a_util;
mod g3b_util;
mod rdel_e2e_util;
mod rdel_fmt_util;
mod rdel_util;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};
use std::time::{Duration, Instant};

use gluon_storage::budget::{MemoryUsage, reserve_terms};
use gluon_storage::db::Background;
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::range_del::{FragList, FragListBuilder};
use gluon_storage::{Db, Error, Options};

use rdel_e2e_util::check::{self, At};
use rdel_e2e_util::model::{Model, Op};
use rdel_e2e_util::{batch, dir, open_ok};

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

// ---------------------------------------------------------------------------
// A wrapper file system: gates on table creates, and memory samples

/// The gates on table file creates (a flush's or a compaction's output).
#[derive(Default)]
struct Gate {
    /// While set, every table create waits.
    closed: bool,
    /// The next `hold_next` table creates are held: each waits while
    /// `held_closed` is set.
    hold_next: u32,
    held_closed: bool,
    /// Creates waiting now (at either gate), and held now.
    waiting: u32,
    held: u32,
    /// The test's job thread ended.
    done: bool,
}

impl Gate {
    fn held_any(&self) -> bool {
        self.held >= 1
    }
}

/// What the samples saw while armed.
#[derive(Default, Clone)]
struct Stats {
    samples: u64,
    bg_peak: u64,
    bg_peak_at: String,
    total_peak: u64,
    total_peak_at: String,
    mem_peak: u64,
    mem_peak_at: String,
    /// The most the metadata share held above `Probe::meta_base`, the
    /// background share at that sample, and where.
    meta_rise: u64,
    meta_rise_bg: u64,
    meta_rise_at: String,
    /// The store at the first held create.
    at_hold: Option<MemoryUsage>,
}

/// What [`ProbeFs`] shares with its test.
#[derive(Default)]
struct Probe {
    gate: Mutex<Gate>,
    cv: Condvar,
    /// The store sampled while `armed`.
    db: Mutex<Option<Weak<Db>>>,
    armed: AtomicBool,
    /// The metadata share's live bytes the test last recorded (before its
    /// current call).
    meta_base: AtomicU64,
    stats: Mutex<Stats>,
    /// WAL segment creates (`.log`): a memtable seal rolls the WAL.
    log_creates: AtomicU64,
}

fn total(u: &MemoryUsage) -> u64 {
    u.memtables.live + u.block_cache.live + u.background.live + u.metadata.live
}

impl Probe {
    fn gate(&self) -> MutexGuard<'_, Gate> {
        self.gate.lock().unwrap()
    }
    fn close(&self) {
        self.gate().closed = true;
    }
    /// Holds the next table create until [`Probe::open`].
    fn hold_next(&self) {
        let mut g = self.gate();
        g.hold_next = 1;
        g.held_closed = true;
    }
    fn open(&self) {
        let mut g = self.gate();
        g.closed = false;
        g.held_closed = false;
        g.hold_next = 0;
        self.cv.notify_all();
    }
    /// Waits (a condition wait) until `f` holds of the gate.
    fn wait_until(&self, f: impl Fn(&Gate) -> bool) {
        let mut g = self.gate();
        while !f(&g) {
            g = self.cv.wait(g).unwrap();
        }
    }
    /// The test's job thread ended (wakes [`Probe::wait_until`]).
    fn done(&self) {
        self.gate().done = true;
        self.cv.notify_all();
    }
    fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }
    fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }
    fn base(&self, db: &Db) {
        self.meta_base
            .store(db.memory_usage().metadata.live, Ordering::Release);
    }
    fn stats(&self) -> Stats {
        self.stats.lock().unwrap().clone()
    }
    fn usage(&self) -> Option<MemoryUsage> {
        if !self.armed.load(Ordering::Acquire) {
            return None;
        }
        let db = self.db.lock().unwrap().as_ref().and_then(Weak::upgrade)?;
        let u = db.memory_usage();
        drop(db);
        Some(u)
    }
    fn sample(&self, at: &str) -> Option<MemoryUsage> {
        let u = self.usage()?;
        let mut s = self.stats.lock().unwrap();
        s.samples += 1;
        if u.background.live > s.bg_peak {
            s.bg_peak = u.background.live;
            s.bg_peak_at = at.to_owned();
        }
        let t = total(&u);
        if t > s.total_peak {
            s.total_peak = t;
            s.total_peak_at = at.to_owned();
        }
        if u.memtables.live > s.mem_peak {
            s.mem_peak = u.memtables.live;
            s.mem_peak_at = at.to_owned();
        }
        let rise = u
            .metadata
            .live
            .saturating_sub(self.meta_base.load(Ordering::Acquire));
        if rise > s.meta_rise {
            s.meta_rise = rise;
            s.meta_rise_bg = u.background.live;
            s.meta_rise_at = at.to_owned();
        }
        Some(u)
    }
    /// A table create: held, or waiting while the gate is closed.
    fn pass(&self, u: Option<MemoryUsage>) {
        let mut g = self.gate();
        let held = g.hold_next > 0;
        if held {
            g.hold_next -= 1;
            let mut s = self.stats.lock().unwrap();
            if s.at_hold.is_none() {
                s.at_hold = u;
            }
        }
        let blocks = |g: &Gate| g.closed || (held && g.held_closed);
        if !blocks(&g) {
            return;
        }
        g.waiting += 1;
        g.held += u32::from(held);
        self.cv.notify_all();
        while blocks(&g) {
            g = self.cv.wait(g).unwrap();
        }
        g.waiting -= 1;
        g.held -= u32::from(held);
        self.cv.notify_all();
    }
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

/// Opens the gates when dropped: declared after the store, so a failing
/// body never drops (joins) a store whose worker waits at a gate.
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

fn has_ext(p: &Path, ext: &str) -> bool {
    p.extension().is_some_and(|e| e == ext)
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
        if has_ext(path, "log") {
            self.probe.log_creates.fetch_add(1, Ordering::AcqRel);
        }
        if !has_ext(path, "gtb") {
            return self.inner.create(path);
        }
        let name = path.display().to_string();
        let u = self.probe.sample(&format!("create of {name}"));
        self.probe.pass(u);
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
// Helpers

fn is_over_budget<T: std::fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::OverBudget(_)))
}

/// The 10-byte key `d{i:08}{c}`.
fn dkey(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("d{i:08}").into_bytes();
    k.push(c);
    k
}

/// `0..n` in an order drawn from `seed`.
fn shuffled(n: u64, seed: u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..n).collect();
    let mut rng = SimRng::new(seed);
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
    v
}

/// The disjoint delete `[d{i}a, d{i}b)`.
fn ddel(db: &Db, i: u64) -> gluon_storage::Result<u64> {
    db.delete_range(&dkey(i, b'a'), Some(&dkey(i, b'b')))
}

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
    let live = total(&u);
    assert!(
        live <= u.budget,
        "{at}: {live} B live, over the {} B budget",
        u.budget
    );
}

/// Spot reads of the disjoint-delete stores: `d{i}a` (under its delete)
/// is gone, `d{i}c` (beside it) holds `live`, for every 100th `i`.
fn spot_reads(db: &Db, n: u64, ctx: &str) {
    for i in (0..n).step_by(100) {
        let dead = db
            .get(&dkey(i, b'a'))
            .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
        assert_eq!(dead, None, "{ctx}: d{i:08}a is under a range delete");
        let live = db
            .get(&dkey(i, b'c'))
            .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
        assert_eq!(live.as_deref(), Some(&b"live"[..]), "{ctx}: d{i:08}c");
    }
}

/// A key under every 100th delete (covered) and one beside it (live).
fn spot_puts(db: &Db, n: u64, ctx: &str) {
    for i in (0..n).step_by(100) {
        db.put(&dkey(i, b'a'), b"dead")
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        db.put(&dkey(i, b'c'), b"live")
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
    }
}

/// The merged list of `n` disjoint single-sequence fragments `[d{i}a,
/// d{i}b)`, built as `merge` builds it (its builder sized by the totals,
/// then its fence): what the carry holds of them.
fn merged_list(n: u64) -> FragList {
    let mut b = FragListBuilder::with_capacity(n as usize, n as usize, 20 * n as usize);
    for i in 0..n {
        b.push(&dkey(i, b'a'), Some(&dkey(i, b'b')), &[i + 1])
            .unwrap_or_else(|e| panic!("fixture: push {i}: {e:?}"));
    }
    b.finish()
}

// ---------------------------------------------------------------------------
// Gap 1: `wait_for_memtables(admit)` blocks a range batch the share cannot
// take with its list growth

/// How long a batch must stay blocked behind the closed gate to count as
/// waiting. A store that applies the batch without waiting does so within
/// microseconds; a store that waits passes whatever this is.
const HOLD: Duration = Duration::from_millis(500);

/// 1 MiB memtables, `max_imms` 2 (a 3 MiB share), a 128 KiB list cap; no
/// compaction.
fn g1_opts(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.background = mode;
    o.reserve_bytes = Some(0);
    o.memtable_bytes = MIB as usize;
    o.max_imms = 2;
    o.memtable_range_del_bytes = 128 * KIB;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

/// 1,000-byte bounds: `[{p}{i:05}aaa..., {p}{i:05}aaa...b)`.
fn wide(p: u8, i: u64) -> Op {
    let mut s = vec![p];
    s.extend_from_slice(format!("{i:05}").as_bytes());
    s.resize(1000, b'a');
    let mut e = s.clone();
    e[999] = b'b';
    Op::Range(s, Some(e))
}

/// The batch under test: 20 wide disjoint range ops.
fn g1_batch() -> Vec<Op> {
    (0..20).map(|i| wide(b'w', i)).collect()
}

/// The ops already in the memtable the batch would grow (variant
/// "after its seal"): 10 wide disjoint range ops, each its own write.
fn g1_first() -> Vec<Op> {
    (0..10).map(|i| wide(b'v', i)).collect()
}

/// What `ops` (one batch) adds to a fresh `Manual` store's memtables
/// share after `before` (each its own write).
fn added(before: &[Op], ops: &[Op]) -> u64 {
    let fs = SimFs::new();
    let db = open_ok(&fs, &g1_opts(Background::Manual), "gap 1 twin");
    for op in before {
        db.write(&batch(std::slice::from_ref(op)), false)
            .unwrap_or_else(|e| panic!("gap 1 twin: {e}"));
    }
    let was = db.memory_usage().memtables.live;
    db.write(&batch(ops), false)
        .unwrap_or_else(|e| panic!("gap 1 twin: {e}"));
    db.memory_usage().memtables.live - was
}

/// The batch's entry charge (its bounds as keys and values, the charge of
/// the same sizes as puts), its whole charge on an empty list (`fresh`),
/// and on the list of [`g1_first`] (`grown`).
fn g1_charges() -> (u64, u64, u64) {
    let b = g1_batch();
    let puts: Vec<Op> = b
        .iter()
        .map(|op| match op {
            Op::Range(s, Some(e)) => Op::Put(s.clone(), e.clone()),
            _ => unreachable!(),
        })
        .collect();
    let entry = added(&[], &puts);
    let fresh = added(&[], &b);
    let grown = added(&g1_first(), &b);
    (entry, fresh, grown)
}

/// Gap 1's two ways to the wait.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Way {
    /// The batch's growth on the current memtable's list does not fit: it
    /// seals that memtable and lands on the new one's empty list, whose
    /// growth does not fit either.
    AfterItsSeal,
    /// The current memtable is empty (a `flush` sealed it): the seal is a
    /// no-op, and the batch lands on its empty list.
    WithoutASeal,
}

/// Gap 1 (re-review test gap 1): `Threads`, flushes held at the gate. The
/// batch of [`g1_batch`] meets a memtables share whose headroom is
/// between its entry charge and its charge with the list growth on the
/// list it lands on. It must wait for a flush: it is still blocked after
/// [`HOLD`] with the gate closed (applied, the share would pass its
/// limit). Once the gate opens it completes, and the share never passed
/// its limit.
fn admit_case(way: Way) {
    let name = format!("gap 1: wait_for_memtables(admit), {way:?} (Threads)");
    watch(&name.clone(), Duration::from_secs(30), move |step| {
        let ctx = name.as_str();
        step.at("twin stores");
        let (entry, fresh, grown) = g1_charges();
        let growth = fresh - entry;
        assert!(
            growth > 8 * KIB,
            "{ctx}: fixture: the batch's list growth on an empty list is {growth} B (entry \
             charge {entry} B)"
        );
        let o = g1_opts(Background::Threads);
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        probe.close();
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        let limit = db.memory_usage().memtables.limit;
        assert_eq!(limit, 3 * MIB, "{ctx}: fixture: the memtables share");
        let mut m = Model::default();
        // The headroom the batch meets: halfway between its entry charge
        // and its charge on the empty list it lands on.
        let target = entry + growth / 2;
        let mut flusher = None;
        match way {
            Way::AfterItsSeal => {
                step.at("the sealed memtable");
                let a = Op::Put(b"a".to_vec(), vec![b'x'; (limit - MIB / 2) as usize]);
                let s = db
                    .write(&batch(std::slice::from_ref(&a)), false)
                    .unwrap_or_else(|e| panic!("{ctx}: put a: {e}"));
                m.apply(&a, s);
                step.at("the list the batch would grow");
                for op in g1_first() {
                    let s = db
                        .write(&batch(std::slice::from_ref(&op)), false)
                        .unwrap_or_else(|e| panic!("{ctx}: {op:?}: {e}"));
                    m.apply(&op, s);
                }
                assert_eq!(db.shape().imms, 1, "{ctx}: fixture: `a`'s memtable sealed");
                step.at("padding");
                let before = db.memory_usage().memtables.live;
                let p0 = Op::Put(b"p0".to_vec(), vec![b'p'; 100]);
                let s = db.write(&batch(std::slice::from_ref(&p0)), false).unwrap();
                m.apply(&p0, s);
                let over = db.memory_usage().memtables.live - before - 100;
                let live = db.memory_usage().memtables.live;
                let pad = (limit - target - live)
                    .checked_sub(over)
                    .unwrap_or_else(|| panic!("{ctx}: fixture: no room to pad: live {live} B"));
                let p1 = Op::Put(b"p1".to_vec(), vec![b'p'; pad as usize]);
                let s = db.write(&batch(std::slice::from_ref(&p1)), false).unwrap();
                m.apply(&p1, s);
                assert_eq!(db.shape().imms, 1, "{ctx}: fixture: no seal while padding");
            }
            Way::WithoutASeal => {
                step.at("the sealed memtable");
                // `a`'s charge is its value plus a fixed overhead (a twin).
                let one = added(&[], &[Op::Put(b"a".to_vec(), vec![b'x'; 100])]) - 100;
                let a_len = limit - target - one;
                let a = Op::Put(b"a".to_vec(), vec![b'x'; a_len as usize]);
                let s = db
                    .write(&batch(std::slice::from_ref(&a)), false)
                    .unwrap_or_else(|e| panic!("{ctx}: put a: {e}"));
                m.apply(&a, s);
                step.at("a flush seals it; its table create waits at the gate");
                let d = Arc::clone(&db);
                flusher = Some(std::thread::spawn(move || d.flush()));
                probe.wait_until(|g| g.waiting >= 1);
                assert_eq!(db.shape().imms, 1, "{ctx}: fixture: `a`'s memtable sealed");
            }
        }
        let u = db.memory_usage().memtables;
        let room = limit - u.live;
        eprintln!(
            "{ctx}: share {} of {limit} B, headroom {room} B; the batch's entry charge \
             {entry} B, with its growth on an empty list {fresh} B, on the first list {grown} B",
            u.live
        );
        assert!(
            room >= entry + 1024 && room + 1024 <= fresh,
            "{ctx}: fixture: headroom {room} B, not between the batch's entry charge ({entry} \
             B) and its charge with the growth on an empty list ({fresh} B)"
        );
        if way == Way::AfterItsSeal {
            assert!(
                grown > room,
                "{ctx}: fixture: the batch's charge on the current list ({grown} B) fits the \
                 headroom ({room} B): it would not seal"
            );
        }
        step.at("the batch, behind the closed gate");
        let logs = probe.log_creates.load(Ordering::Acquire);
        let ops = g1_batch();
        let (tx, rx) = channel();
        let d = Arc::clone(&db);
        let b = batch(&ops);
        let writer = std::thread::spawn(move || {
            let _ = tx.send(d.write(&b, false));
        });
        match rx.recv_timeout(HOLD) {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(r) => {
                let u = db.memory_usage().memtables;
                panic!(
                    "{ctx}: the batch completed ({r:?}) while every flush was held at the gate: \
                     it did not wait for room; the memtables share holds {} B of its {} B \
                     limit (headroom {room} B, entry charge {entry} B, with the list growth \
                     {fresh} B): wait_for_memtables must admit the batch's whole charge",
                    u.live, u.limit
                );
            }
            Err(RecvTimeoutError::Disconnected) => panic!("{ctx}: the writer vanished"),
        }
        let sealed = probe.log_creates.load(Ordering::Acquire) - logs;
        let u = db.memory_usage().memtables;
        assert!(
            u.live <= u.limit,
            "{ctx}: the share holds {} B while the batch waits, over its {} B limit",
            u.live,
            u.limit
        );
        match way {
            Way::AfterItsSeal => assert_eq!(sealed, 1, "{ctx}: the batch sealed (one WAL roll)"),
            Way::WithoutASeal => assert_eq!(sealed, 0, "{ctx}: the batch sealed nothing"),
        }
        step.at("the gate opens: the batch completes");
        probe.arm();
        probe.open();
        let r = rx
            .recv()
            .unwrap_or_else(|_| panic!("{ctx}: the writer vanished"));
        writer.join().unwrap();
        let last = r.unwrap_or_else(|e| panic!("{ctx}: the batch: {e}"));
        m.apply_batch(&ops, last);
        if let Some(f) = flusher {
            f.join()
                .unwrap()
                .unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        }
        probe.disarm();
        let s = probe.stats();
        let u = db.memory_usage().memtables;
        eprintln!(
            "{ctx}: after: share {} of {} B; peak {} B over {} samples (at {})",
            u.live, u.limit, s.mem_peak, s.samples, s.mem_peak_at
        );
        assert!(
            u.live <= u.limit && s.mem_peak <= u.limit,
            "{ctx}: the memtables share passed its {} B limit: {} B after, peak {} B (at {})",
            u.limit,
            u.live,
            s.mem_peak,
            s.mem_peak_at
        );
        step.at("checks");
        check::full(&db, &m, At::latest(&db), &format!("{ctx}: latest"));
    });
}

#[test]
fn admit_waits_for_room_after_its_seal() {
    admit_case(Way::AfterItsSeal);
}

#[test]
fn admit_waits_for_room_without_a_seal() {
    admit_case(Way::WithoutASeal);
}

// ---------------------------------------------------------------------------
// Gap 2: the carry's borrow, seen during the inline carries

/// Gap 2 (re-review test gap 2, ruling on review 1's fix round, decision
/// 1): default options (`Inline`), a snapshot taken after the puts and
/// held below every delete (slice 049e, §5.10: with none, GC drops every
/// floor at the bottom and the carry never needs to borrow), 50,000
/// disjoint range deletes in random order (seed 49_042), each its own
/// write. Every table
/// file create, append and sync is sampled, so the inline flushes and
/// compactions are seen as they run; before each write the test records
/// the metadata share. The carry's borrow is a metadata charge: during
/// some inline compaction the metadata share rises above its level before
/// the write by more than a flush output adds (its list is at most the
/// memtable cap, 256 KiB at the defaults). No sample sees the background
/// share over its limit or the total over the budget; nothing is refused.
#[test]
fn carry_borrow_seen_during_inline_carries() {
    let name = "gap 2: the borrow during inline carries, 50,000 random deletes, defaults";
    watch(name, Duration::from_secs(120), move |step| {
        let ctx = name;
        const N: u64 = 50_000;
        const SEED: u64 = 49_042;
        let o = Options::legacy_runs();
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        step.at("puts");
        spot_puts(&db, N, ctx);
        // Slice 049e (§5.10): held to the end of the case.
        let _snap = db.snapshot();
        step.at("range deletes (sampled)");
        probe.arm();
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            probe.base(&db);
            ddel(&db, i).unwrap_or_else(|e| {
                panic!(
                    "{ctx} (seed {SEED}): delete {j} (d{i:08}): {e}; {:?}",
                    db.memory_usage()
                )
            });
        }
        let inline = probe.stats();
        step.at("flush and compact_all (sampled)");
        probe.base(&db);
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        probe.base(&db);
        let r = db.compact_all();
        probe.disarm();
        let s = probe.stats();
        let u = db.memory_usage();
        // What a write's flush output adds to the metadata share at most,
        // besides the borrow: its list (the memtable cap) with a margin.
        let flush_meta = 4 * 256 * KIB;
        eprintln!(
            "{ctx} (seed {SEED}): during the writes: metadata rose {} B above its level before \
             the write (background {} B then, at {}); {} samples; background peak {} B (at {}), \
             total peak {} B (at {}); after compact_all ({r:?}): {u:?}",
            inline.meta_rise,
            inline.meta_rise_bg,
            inline.meta_rise_at,
            s.samples,
            s.bg_peak,
            s.bg_peak_at,
            s.total_peak,
            s.total_peak_at
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        assert_eq!(u.carry_refusals, 0, "{ctx}: no carry was refused");
        assert!(
            inline.meta_rise > flush_meta,
            "{ctx} (seed {SEED}): no borrow seen during the inline carries: the metadata share \
             rose at most {} B above its level before a write ({} B a flush output may add)",
            inline.meta_rise,
            flush_meta
        );
        assert!(
            s.bg_peak <= u.background.limit,
            "{ctx}: the background share held {} B (at {}), over its {} B limit",
            s.bg_peak,
            s.bg_peak_at,
            u.background.limit
        );
        assert!(
            s.total_peak <= u.budget,
            "{ctx}: {} B live (at {}), over the {} B budget",
            s.total_peak,
            s.total_peak_at,
            u.budget
        );
        within_budget(&db, &format!("{ctx}: after compact_all"));
        step.at("reads");
        spot_reads(&db, N, ctx);
    });
}

// ---------------------------------------------------------------------------
// M-B (gap 3) and L-D (gap 4): a compaction held at its first output's
// create, its carry admitted

/// `Manual`, default sizes otherwise; no triggered compaction (L0 holds up
/// to 64 tables), so `compact()` is the only compaction.
fn held_opts() -> Options {
    let mut o = Options::legacy_runs();
    o.background = Background::Manual;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

/// `n` disjoint deletes in random order (`seed`) with the spot puts, a
/// flush every `every` deletes (each memtable's list stays under its
/// 256 KiB cap): L0 tables that each span the key space.
fn l0_of_deletes(db: &Db, n: u64, seed: u64, every: u64, ctx: &str) {
    spot_puts(db, n, ctx);
    for (j, &i) in shuffled(n, seed).iter().enumerate() {
        ddel(db, i).unwrap_or_else(|e| panic!("{ctx} (seed {seed}): delete {j}: {e}"));
        if j as u64 % every == every - 1 {
            db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        }
    }
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    assert_eq!(db.shape().imms, 0, "{ctx}: fixture: no sealed memtable");
}

/// Gap 3, M-B: `Manual`. L0 holds 30,000 disjoint deletes (random order,
/// seed 49_043) in 10 tables, and a sealed memtable waits for its flush
/// (its list at the cap, and 2,000 puts). `compact()` runs on one thread
/// and is held at its first output's create: its carry is admitted, no
/// builder exists yet, and nothing else runs, so the background share
/// holds the carry's part alone. That part must leave the flush term and
/// the compaction term free (`limit - flush - compaction`, 0 at the
/// defaults; whatever the carry needs beyond it is borrowed). Then the
/// flush runs beside it on another thread (`run_background_once`); sampled
/// at its table's create, appends and sync, and at the compaction's, the
/// background share stays within its limit and the total within the
/// budget.
///
/// On `9c84d42` the carry's part is the flush term (1.52 MiB at the
/// defaults). Whether the share also passes its limit then depends on the
/// builders' actual use, which at these sizes stays far below their terms
/// (each term counts 1.5 MiB of write buffer and fixed buffers no builder
/// charges), so that part is a guard.
#[test]
fn carry_leaves_flush_and_compaction_terms_free() {
    let name = "gap 3 (M-B): a carry beside a concurrent flush (Manual)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 30_000;
        const SEED: u64 = 49_043;
        let o = held_opts();
        let (flush_term, comp_term) = reserve_terms(&o);
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        // Slice 049e (§5.10): a snapshot below every delete keeps the carry
        // (with none, the bottom drops every floor and nothing is carried).
        let _snap = db.snapshot();
        step.at("L0 tables of deletes");
        l0_of_deletes(&db, N, SEED, 3_000, ctx);
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 >= 10, "{ctx}: fixture: {l0} L0 tables");
        step.at("a sealed memtable waiting for its flush");
        for i in 0..2_000u64 {
            db.put(format!("q{i:06}").as_bytes(), &[b'q'; 100])
                .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        }
        let mut j = 0u64;
        while db.shape().imms == 0 {
            assert!(j < 20_000, "{ctx}: fixture: no seal after {j} deletes");
            db.delete_range(&dkey(j, b'x'), Some(&dkey(j, b'y')))
                .unwrap_or_else(|e| panic!("{ctx}: delete: {e}"));
            j += 1;
        }
        let before = db.memory_usage();
        assert_eq!(
            before.background.live, 0,
            "{ctx}: fixture: no background charge"
        );
        step.at("compact(), held at its first output's create");
        probe.hold_next();
        probe.base(&db);
        probe.arm();
        let (tx, rx) = channel();
        let d = Arc::clone(&db);
        let p = Arc::clone(&probe);
        let compactor = std::thread::spawn(move || {
            let r = d.compact();
            let _ = tx.send(r);
            p.done();
        });
        probe.wait_until(|g| g.held >= 1 || g.done);
        if !probe.gate().held_any() {
            let r = rx.recv().unwrap();
            panic!("{ctx} (seed {SEED}): compact() ended before any output: {r:?}");
        }
        let at_hold = probe
            .stats()
            .at_hold
            .unwrap_or_else(|| panic!("{ctx}: no sample at the hold"));
        step.at("the flush beside the held compaction");
        let d = Arc::clone(&db);
        let flushed = std::thread::spawn(move || d.run_background_once())
            .join()
            .unwrap();
        step.at("the compaction goes on");
        probe.open();
        let r = rx
            .recv()
            .unwrap_or_else(|_| panic!("{ctx}: the compactor vanished"));
        compactor.join().unwrap();
        probe.disarm();
        let s = probe.stats();
        let limit = at_hold.background.limit;
        let free = limit.saturating_sub(flush_term + comp_term);
        let rise = at_hold.metadata.live.saturating_sub(before.metadata.live);
        eprintln!(
            "{ctx} (seed {SEED}): background share {limit} B (flush term {flush_term} B, \
             compaction term {comp_term} B, {free} B beyond them); at the hold: background {} \
             B, metadata {} B above its level before; the flush beside it: {flushed:?}; peak \
             background {} B (at {}), total {} B of {} B (at {}); compact: {r:?}",
            at_hold.background.live,
            rise,
            s.bg_peak,
            s.bg_peak_at,
            s.total_peak,
            at_hold.budget,
            s.total_peak_at
        );
        assert_eq!(
            flushed.as_ref().ok(),
            Some(&true),
            "{ctx}: the flush beside the compaction: {flushed:?}"
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        assert!(
            at_hold.background.live + rise > 0,
            "{ctx}: fixture: no carry charged at the hold"
        );
        assert!(
            at_hold.background.live <= free,
            "{ctx}: M-B: the carry holds {} B of the background share, more than the {free} B \
             its limit ({limit} B) leaves beside the flush term ({flush_term} B) and the \
             compaction term ({comp_term} B): a flush beside it may not have its term",
            at_hold.background.live
        );
        assert!(
            s.bg_peak <= limit,
            "{ctx}: the background share held {} B (at {}), over its {limit} B limit",
            s.bg_peak,
            s.bg_peak_at
        );
        assert!(
            s.total_peak <= at_hold.budget,
            "{ctx}: {} B live (at {}), over the {} B budget",
            s.total_peak,
            s.total_peak_at,
            at_hold.budget
        );
        step.at("reads");
        spot_reads(&db, N, ctx);
    });
}

/// Gap 4, L-D: `Manual`, default sizes. L0 holds 110,000 disjoint deletes
/// (random order, seed 49_044), in tables of 3,000. `compact()` is held at
/// its first output's create: the carry's merged list is live and
/// charged, no builder exists, nothing else runs. Its charge then (the
/// background share plus the metadata share's rise since before
/// `compact()`) is at least the merged list's `memory_bytes()` (the test
/// builds the same list); and the background share holds at most its
/// limit less the compaction's term: no growth past what was admitted
/// went to the share unchecked. After the job every fragment is carried
/// and the charge is gone.
///
/// On `9c84d42` the merge's admission (`with_fence` of its columns) is
/// below the list's `memory_bytes()` from about 105,000 such fragments
/// (the fence grows a step there: at 110,000, 7,986,141 B admitted for
/// 8,278,912 B; at 160,000, the reviewer's 11,616,138 B for 12,041,952
/// B), and the difference is added to the background share by `set`, past
/// the share less the builder's reserve. 110,000 is below the size whose
/// carry `9c84d42` refuses (with `l0_stop_trigger` 64 the background
/// share is 15.2 MB, and so is the borrow cap).
#[test]
fn carry_admission_is_an_upper_bound_110k() {
    let name = "gap 4 (L-D): carry admission, 110,000 fragments (Manual)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 110_000;
        const SEED: u64 = 49_044;
        let o = held_opts();
        let (_, comp_term) = reserve_terms(&o);
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        let _opener = Opener(Arc::clone(&probe));
        // Slice 049e (§5.10): a snapshot below every delete keeps the carry
        // whole (with none, the bottom drops every floor).
        let _snap = db.snapshot();
        step.at("the merged list, built by the test");
        let list = merged_list(N);
        let mem = list.memory_bytes();
        let cols = FragList::column_bytes(N, N, 20 * N);
        drop(list);
        step.at("L0 tables of deletes");
        l0_of_deletes(&db, N, SEED, 3_000, ctx);
        let before = db.memory_usage();
        step.at("compact(), held at its first output's create");
        probe.hold_next();
        probe.base(&db);
        probe.arm();
        let (tx, rx) = channel();
        let d = Arc::clone(&db);
        let p = Arc::clone(&probe);
        let compactor = std::thread::spawn(move || {
            let r = d.compact();
            let _ = tx.send(r);
            p.done();
        });
        // A refused carry creates no output: it never reaches the hold.
        probe.wait_until(|g| g.held >= 1 || g.done);
        if !probe.gate().held_any() {
            let r = rx.recv().unwrap();
            panic!(
                "{ctx} (seed {SEED}): compact() ended before any output: {r:?} (the list's \
                 memory_bytes {mem} B, columns {cols} B; {:?})",
                db.memory_usage()
            );
        }
        let at_hold = probe.stats().at_hold.unwrap();
        let limit = at_hold.background.limit;
        let rise = at_hold.metadata.live.saturating_sub(before.metadata.live);
        let charged = at_hold.background.live + rise;
        step.at("the compaction goes on");
        probe.open();
        let r = rx
            .recv()
            .unwrap_or_else(|_| panic!("{ctx}: the compactor vanished"));
        compactor.join().unwrap();
        probe.disarm();
        let s = probe.stats();
        let after = db.memory_usage();
        let carried: u64 = db
            .range_del_stats()
            .tables
            .iter()
            .map(|t| u64::from(t.rd_fragments))
            .sum();
        eprintln!(
            "{ctx} (seed {SEED}): merged list memory_bytes {mem} B (columns {cols} B, with \
             cols/8 {} B); at the hold: background {} B of {limit} B (compaction term \
             {comp_term} B), metadata rise {rise} B, charged {charged} B; peak background {} \
             B (at {}); compact: {r:?}; after: background {} B, {carried} fragments carried",
            cols + cols / 8,
            at_hold.background.live,
            s.bg_peak,
            s.bg_peak_at,
            after.background.live
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        assert!(
            charged >= mem,
            "{ctx}: L-D: the carry is charged {charged} B (background {} B, metadata rise \
             {rise} B) while its merged list holds {mem} B",
            at_hold.background.live
        );
        assert!(
            at_hold.background.live + comp_term <= limit,
            "{ctx}: L-D: the carry holds {} B of the background share, past its {limit} B \
             limit less the compaction's term ({comp_term} B): growth past the admission was \
             charged unchecked (the list's memory_bytes {mem} B, its columns with cols/8 {} B)",
            at_hold.background.live,
            cols + cols / 8
        );
        assert!(
            s.bg_peak <= limit,
            "{ctx}: the background share held {} B (at {}), over its {limit} B limit",
            s.bg_peak,
            s.bg_peak_at
        );
        assert_eq!(
            after.background.live, 0,
            "{ctx}: the carry's charge is released"
        );
        assert!(
            carried >= N,
            "{ctx}: {carried} fragments carried, fewer than the {N} disjoint deletes"
        );
        step.at("reads");
        spot_reads(&db, N, ctx);
    });
}

// ---------------------------------------------------------------------------
// M-A: the threshold guard and the refusal's message

/// M-A guard: default options, no snapshot, 150,000 disjoint range deletes
/// in random order (seed 49_045), each its own write, then `flush`. No
/// write is refused and no carry is refused (the ruling's new
/// `piece_bound` roughly doubles today's threshold of about 100k-120k),
/// and every 100th delete's key reads as deleted, the key beside it as
/// live. (`Inline` never refuses a write, as it does not wait on L0: there
/// the refused carries show as `carry_refusals` and an L0 past its stop
/// trigger.)
fn m_a_case(mode: Background) {
    let name = format!("M-A guard: 150,000 random disjoint deletes, defaults ({mode:?})");
    watch(&name.clone(), Duration::from_secs(120), move |step| {
        let ctx = name.as_str();
        const N: u64 = 150_000;
        const SEED: u64 = 49_045;
        let mut o = Options::legacy_runs();
        o.background = mode;
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        step.at("puts");
        spot_puts(&db, N, ctx);
        step.at("range deletes");
        let t0 = Instant::now();
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            step.at(format!("range delete {j}"));
            ddel(&db, i).unwrap_or_else(|e| {
                panic!(
                    "{ctx} (seed {SEED}): delete {j} of {N} (d{i:08}) refused: {e}; {:?}; {:?}",
                    db.memory_usage(),
                    db.shape()
                )
            });
        }
        step.at("flush");
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let refusals = db.memory_usage().carry_refusals;
        eprintln!(
            "{ctx} (seed {SEED}): {N} deletes in {:?}; carry refusals {refusals}; {:?}",
            t0.elapsed(),
            db.shape()
        );
        assert_eq!(
            refusals,
            0,
            "{ctx} (seed {SEED}): M-A: {refusals} carries refused below the doubled threshold; \
             {:?}",
            db.shape()
        );
        step.at("reads");
        spot_reads(&db, N, ctx);
    });
}

#[test]
fn m_a_150k_disjoint_deletes_not_refused_inline() {
    m_a_case(Background::Inline);
}

#[test]
fn m_a_150k_disjoint_deletes_not_refused_threads() {
    m_a_case(Background::Threads);
}

/// M-A change 2: `Manual`, no snapshot. A carry that can neither borrow
/// nor fall back, so its L0 pick is refused under any of the carry rules
/// (slice file §10, M-B conflict: (b) borrow first, evicting unpinned
/// table-cache residents, else the background share less the compaction
/// term; (c); (d) the borrow capped at one background share less the flush
/// term's range-delete part; and the rules before it):
///
/// - the metadata share is capped at 1 B (`metadata_limit`), so nothing can
///   be borrowed, even with every table evicted;
/// - the carried list (`N` disjoint deletes with 1,000-byte bounds, built
///   by the test) is larger than the background share less the compaction
///   term plus the whole metadata share.
///
/// One round: the deletes in random order (seed 49_046), each its own
/// write; the memtable seals each time its list reaches the 256 KiB cap
/// (`max_imms` leaves room for every seal), and one `flush` writes them
/// all to L0, past the stop trigger (4), then runs the triggered L0 pick
/// once, over every fragment. That first pick is refused. The next write
/// returns `OverBudget`, whose text must not say the fragments are held by
/// a snapshot: none is held.
#[test]
fn l0_refusal_without_snapshot_names_its_cause() {
    let name = "M-A message: L0 refusal with no snapshot held (Manual)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        const N: u64 = 1_200;
        const BOUND: usize = 1_000;
        const SEED: u64 = 49_046;
        let bounds = |i: u64| {
            let mut s = format!("k{i:05}").into_bytes();
            s.resize(BOUND, b'a');
            let mut e = s.clone();
            e[BOUND - 1] = b'b';
            (s, e)
        };
        let mut o = rdel_e2e_util::small(Background::Manual);
        o.memtable_bytes = 2 << 20;
        o.memtable_range_del_bytes = 256 << 10;
        o.wal_segment_bytes = 8 << 20;
        o.max_imms = 32;
        o.l0_compaction_trigger = 2;
        o.l0_stop_trigger = 4;
        // Everything stays in L1, so each L0 pick carries every fragment.
        o.level_base_bytes = 1 << 40;
        // Nothing to borrow, even with every table evicted.
        o.metadata_limit = Some(1);
        let (_, comp_term) = reserve_terms(&o);
        step.at("the carried list, built by the test");
        let list_bytes = {
            let mut b =
                FragListBuilder::with_capacity(N as usize, N as usize, 2 * BOUND * N as usize);
            for i in 0..N {
                let (s, e) = bounds(i);
                b.push(&s, Some(&e), &[i + 1])
                    .unwrap_or_else(|err| panic!("{ctx}: fixture: push {i}: {err:?}"));
            }
            b.finish().memory_bytes()
        };
        let fs = SimFs::new();
        let db = open_ok(&fs, &o, ctx);
        step.at("one round of range deletes");
        for (j, &i) in shuffled(N, SEED).iter().enumerate() {
            let (s, e) = bounds(i);
            db.delete_range(&s, Some(&e))
                .unwrap_or_else(|err| panic!("{ctx} (seed {SEED}): delete {j} of {N}: {err}"));
        }
        let u = db.memory_usage();
        let sealed = db.shape().imms;
        let fallback = u.background.limit.saturating_sub(comp_term);
        eprintln!(
            "{ctx} (seed {SEED}): carried list {list_bytes} B ({N} fragments); background \
             share {} B, compaction term {comp_term} B, fallback {fallback} B; metadata share \
             {} B, {} B live; {sealed} sealed memtables",
            u.background.limit, u.metadata.limit, u.metadata.live
        );
        assert!(
            u.metadata.limit < list_bytes,
            "{ctx}: fixture: the whole metadata share ({} B, {} B live) could lend the carried \
             list's {list_bytes} B once its residents were evicted: the test would not pin \
             the refusal",
            u.metadata.limit,
            u.metadata.live
        );
        assert!(
            list_bytes > fallback.saturating_add(u.metadata.limit),
            "{ctx}: fixture: the carried list ({list_bytes} B) fits the background share \
             ({} B) less the compaction term ({comp_term} B) with the whole metadata share \
             ({} B): the test would not pin the refusal",
            u.background.limit,
            u.metadata.limit
        );
        step.at("the flush and its L0 pick");
        db.flush()
            .unwrap_or_else(|e| panic!("{ctx} (seed {SEED}): flush: {e}"));
        let shape = db.shape();
        let l0 = shape.tables.first().copied().unwrap_or(0);
        let l1 = shape.tables.get(1).copied().unwrap_or(0);
        let refusals = db.memory_usage().carry_refusals;
        assert!(
            l0 >= 4 && l1 == 0 && refusals > 0,
            "{ctx} (seed {SEED}): the first L0 pick (one flush, L0 holds {l0} tables, L1 \
             {l1}) is refused: {refusals} carries refused; {:?}",
            db.memory_usage()
        );
        step.at("the write behind the refused pick");
        let r = db.put(b"after", b"v");
        eprintln!("{ctx} (seed {SEED}): L0 {l0}, refusals {refusals}: {r:?}");
        assert!(
            is_over_budget(&r),
            "{ctx}: a write behind the refused L0 pick returns OverBudget (decision 3): {r:?}"
        );
        let Err(Error::OverBudget(msg)) = r else {
            unreachable!()
        };
        assert!(
            !msg.contains("while a snapshot holds them"),
            "{ctx}: M-A: no snapshot is held, yet the refusal says the fragments are held by \
             one: {msg:?}"
        );
        // Slice 049e (§13.1): the refusal stays under option B, and its
        // text no longer names 049e.
        assert!(
            !msg.contains("049e"),
            "{ctx}: the refusal's text still names 049e: {msg:?}"
        );
    });
}
