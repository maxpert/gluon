//! Regression tests for a refused compaction of range deletes: the refusal
//! ends when its cause does, the borrow cap and the flush's charge hold, and
//! the message names the cause. (Unit tests in `table_cache.rs` and
//! `compaction.rs` cover the parts.)
//!
//! - **A refusal for lack of room ends when the room is back:**
//!   `m1_transient_refusal_*`. L1 holds 3,000,000 small keys whose tables'
//!   Full metadata is about three times a 10 MiB metadata share; an iterator
//!   positioned in every L1 table holds its resident, so the carry's borrow
//!   can evict none. Disjoint range deletes, a flush every 5,500, until L0
//!   reaches its stop trigger (8) and the L0 pick is refused for lack of
//!   room: a write then returns `OverBudget`, whose text must not say the
//!   store holds more fragments than one compaction can carry (the shortage
//!   is the readers' residents, not the fragments). The readers drop. Then a
//!   write must succeed with no `compact()` or `compact_all()` call:
//!   - `_manual`: the write runs on its own thread (it stalls or is
//!     retried, as the interleaving falls) while the test runs
//!     `run_background_once` (the `Manual` worker's step) until it finds
//!     nothing to do;
//!   - `_threads`: the write alone, on the watched thread; only the stalled
//!     writer can ask the worker to retry the pick.
//!
//!   A refusal kept only by `(version, oldest)` would last: the readers' drop
//!   changes neither, so the write would return the same `OverBudget`.
//! - **The borrow cap leaves the flush its range tombstone part**
//!   (`compaction.rs`, `limit.saturating_sub(rd)`):
//!   `gap1_carry_borrow_capped_with_explicit_list_cap`, `Manual`, an explicit
//!   `memtable_range_del_bytes` of 1 MiB (above the largest derived cap, 256
//!   KiB, so the flush term's range tombstone part `rd` is above 0). L0 holds
//!   `N` disjoint deletes whose carried list alone is larger than the borrow
//!   cap (one background share less `rd`) but which fits the cap plus the
//!   fallback. Sampled at `compact()`'s first output create (carry admitted,
//!   no builder yet, nothing else running): the metadata share rose by at
//!   most the cap, and the background share holds at least the carried list
//!   less the cap (what the borrow could not take) and no more than the
//!   fallback. With the cap at a whole background share the borrow takes the
//!   whole carry, and the background share holds none of it.
//! - **The flush charges its range tombstone work up front** (`db.rs`
//!   `flush_range_dels`, `charge.set(flush_list_bound(..))`):
//!   `gap2_flush_charges_range_delete_work_up_front`. No I/O happens between
//!   that charge and the list's settled charge, so no file system sample can
//!   see it; the open's `RecoveryReport::background_peak` (the most the
//!   background share held at once) does. A sealed memtable whose list
//!   reached a 1 MiB cap is left in the WAL; the reopen's replay flushes it
//!   at its segment end through the same `write_l0`. The peak must be at
//!   least what the flat copy and the pruned list take together, `2 ×
//!   memory_bytes` of the same list built by the test plus prune's 8-byte
//!   column per fragment (a lower bound on `flush_list_bound` of its totals).
//! - **The refusal message, each branch its own text** (`db.rs`
//!   `l0_refused`): `gap3_l0_refusal_message_*`, the refusal fixture of
//!   `rdel_e2e_review2` (a carry that can neither borrow nor fall back). With
//!   no snapshot held the text says `no snapshot held` and does not ask to
//!   release snapshots; with one held it says `release old snapshots` and not
//!   `no snapshot held`.
//!
//! The first two hold a snapshot below every delete. Without one, the
//! compaction into the bottom level drops the tombstones, so the carry stays
//! small: the refusal would not arise, and the compaction of the borrow-cap
//! test would write no output. With the snapshot held, the refusal must also
//! name the shortage as transient: a text that merely does not blame too many
//! fragments would not tell the branches apart.
//!
//! Every body runs under a watchdog (a spawned thread and a channel's
//! `recv_timeout`, no sleeps). Deterministic: fixed seeds for the delete
//! orders, printed.
//!
//! Run: `cargo test -p gluon-storage --release --test rdel_e2e_review3`.

mod rdel_e2e_util;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use gluon_storage::budget::{MemoryUsage, range_del_flush_bytes, reserve_terms};
use gluon_storage::db::{Background, IterOptions};
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::range_del::{FragList, FragListBuilder};
use gluon_storage::{Db, Error, Options, WriteBatch};

use rdel_e2e_util::{dir, open_ok};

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
/// the step it was at; a panic in it fails the test with its message. A
/// hung body's thread keeps its store, so no store is dropped (joined)
/// while a worker or a writer waits.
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
// Helpers

/// The 10-byte key `d{i:08}{c}`.
fn dkey(i: u64, c: u8) -> Vec<u8> {
    let mut k = format!("d{i:08}").into_bytes();
    k.push(c);
    k
}

/// The 11-byte key `b{i:010}`.
fn bkey(i: u64) -> Vec<u8> {
    format!("b{i:010}").into_bytes()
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

/// The flat list of the disjoint single-sequence fragments `[d{i}a,
/// d{i}b)` for `i` in `ids` (sorted here), its builder sized exactly by
/// the totals, then its fence: what a list of these fragments takes.
fn disjoint_list(ids: impl IntoIterator<Item = u64>) -> FragList {
    let mut ids: Vec<u64> = ids.into_iter().collect();
    ids.sort_unstable();
    let n = ids.len();
    let mut b = FragListBuilder::with_capacity(n, n, 20 * n);
    for (j, &i) in ids.iter().enumerate() {
        b.push(&dkey(i, b'a'), Some(&dkey(i, b'b')), &[j as u64 + 1])
            .unwrap_or_else(|e| panic!("fixture: push {i}: {e:?}"));
    }
    b.finish()
}

fn is_over_budget<T: std::fmt::Debug>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::OverBudget(_)))
}

/// The refusal text for a store whose fragments themselves are too many. A
/// shortage the readers' residents cause is not that.
const TOO_MANY_FRAGMENTS: &str = "more range tombstone fragments than one compaction can carry";

// ---------------------------------------------------------------------------
// A wrapper file system: the store sampled at the first table create

/// What [`ProbeFs`] shares with its test.
#[derive(Default)]
struct Probe {
    /// The store sampled while `armed`.
    db: Mutex<Option<Weak<Db>>>,
    armed: AtomicBool,
    /// The store at the first table create while armed, and the file.
    first_create: Mutex<Option<(MemoryUsage, String)>>,
}

impl std::fmt::Debug for Probe {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Probe")
    }
}

impl Probe {
    fn arm(&self) {
        self.armed.store(true, Ordering::Release);
    }
    fn disarm(&self) {
        self.armed.store(false, Ordering::Release);
    }
    fn on_table_create(&self, name: &str) {
        if !self.armed.load(Ordering::Acquire) {
            return;
        }
        let mut first = self.first_create.lock().unwrap();
        if first.is_some() {
            return;
        }
        let Some(db) = self.db.lock().unwrap().as_ref().and_then(Weak::upgrade) else {
            return;
        };
        *first = Some((db.memory_usage(), name.to_owned()));
    }
}

#[derive(Debug, Clone)]
struct ProbeFs {
    inner: SimFs,
    probe: Arc<Probe>,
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
        if path.extension().is_some_and(|e| e == "gtb") {
            self.probe.on_table_create(&path.display().to_string());
        }
        self.inner.create(path)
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
// A refusal for lack of room the readers held ends when they drop

/// The options of the transient-refusal case: 8 MiB memtables, 256 KiB
/// tables, L0's trigger and stop at 8, everything below in L1, a 10 MiB
/// metadata share, no reserve file.
fn m1_opts(mode: Background) -> Options {
    let mut o = Options::plain();
    o.background = mode;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 40;
    // Room for `M1_FLUSH` deletes in one memtable.
    o.memtable_range_del_bytes = 512 << 10;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(10 * MIB);
    o.reserve_bytes = Some(0);
    o
}

/// Keys in L1.
const M1_L1: u64 = 3_000_000;
/// Deletes of one L0 table. A delete takes 69.3 B of the carried list, so 8 tables take
/// 3,049,432 B: more than the fallback (2,911,024 B), what the background share has besides the
/// compaction's own term.
const M1_FLUSH: u64 = 5_500;

/// The transient-refusal case (see the module docs). `Manual` runs the
/// retried pick with `run_background_once` (the worker's step, not a
/// `compact()`); `Threads` leaves it to the stalled writer's notification.
fn m1_case(mode: Background) {
    let name = format!("a transient refusal ends when the readers drop ({mode:?})");
    let ctx_name = name.clone();
    watch(&name, Duration::from_secs(90), move |step| {
        let ctx = ctx_name.as_str();
        let o = m1_opts(mode);
        let fs = SimFs::new();
        let db = Arc::new(open_ok(&fs, &o, ctx));
        step.at("L1 of 3,000,000 keys");
        for c in 0..M1_L1 / 1_000 {
            let mut b = WriteBatch::new();
            for i in c * 1_000..(c + 1) * 1_000 {
                b.put(&bkey(i), b"v");
            }
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write {c}: {e}"));
            if c % 50 == 49 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
            if c % 1_000 == 999 {
                db.compact_all()
                    .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
            }
        }
        db.compact_all()
            .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
        step.at("gets that load and promote the L1 tables");
        for _ in 0..2 {
            for i in (0..M1_L1).step_by(53) {
                db.get(&bkey(i))
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
            }
        }
        let shape = db.shape().tables;
        assert!(
            shape.first().copied().unwrap_or(0) == 0 && shape.get(1).copied().unwrap_or(0) > 0,
            "{ctx}: fixture: L1 only, {shape:?}"
        );
        step.at("readers positioned in every L1 table");
        let mut its = Vec::new();
        for i in (0..M1_L1).step_by(2_000) {
            let mut it = db
                .iter(IterOptions::default())
                .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
            it.seek(&bkey(i))
                .unwrap_or_else(|e| panic!("{ctx}: seek: {e}"));
            its.push(it);
        }
        let held = db.memory_usage();
        eprintln!(
            "{ctx}: L1 {shape:?}; {} readers; {held:?}; {:?}",
            its.len(),
            db.table_cache_stats()
        );
        // A snapshot below every delete keeps every fragment in the carry
        // (with none, the bottom drops the tombstones and no refusal arises).
        // Held to the end of the case.
        let snap = db.snapshot();
        step.at("disjoint range deletes until a write is refused");
        let mut refused = None;
        for j in 0..60_000u64 {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            if let Err(e) = ddel(&db, i) {
                refused = Some((j, "delete_range", e));
                break;
            }
            if j % M1_FLUSH == M1_FLUSH - 1
                && let Err(e) = db.flush()
            {
                refused = Some((j, "flush", e));
                break;
            }
        }
        let at_refusal = db.memory_usage();
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        eprintln!("{ctx}: while held: {refused:?}; L0 {l0}; {at_refusal:?}");
        let Some((j, what, Error::OverBudget(msg))) = refused else {
            panic!("{ctx}: fixture: no refusal while the readers are held: {refused:?}");
        };
        assert!(
            at_refusal.carry_refusals >= 1 && l0 >= 8,
            "{ctx}: fixture: the refusal at delete {j} ({what}) is the L0 pick's: {} carries \
             refused, L0 {l0}",
            at_refusal.carry_refusals
        );
        step.at("the readers drop");
        drop(its);
        let gone = db.memory_usage();
        eprintln!(
            "{ctx}: readers gone: {gone:?}; {:?}",
            db.table_cache_stats()
        );
        assert!(
            gone.metadata.live < gone.metadata.limit,
            "{ctx}: fixture: the metadata share has room once the readers are gone: {gone:?}"
        );

        step.at("a write after the readers left, with no compact() call");
        let w = match mode {
            Background::Manual => {
                // The write on its own thread: it may stall at L0's stop
                // trigger until the pick's retry frees L0, or find L0
                // freed already. `run_background_once` is the `Manual`
                // worker's step.
                let (tx, rx) = channel();
                let d = Arc::clone(&db);
                let writer = std::thread::spawn(move || {
                    let _ = tx.send(d.put(b"after", b"v"));
                });
                let mut steps = Vec::new();
                for _ in 0..64 {
                    match db.run_background_once() {
                        Ok(true) => steps.push(true),
                        Ok(false) => break,
                        Err(e) => panic!("{ctx}: run_background_once: {e}"),
                    }
                }
                eprintln!("{ctx}: {} background steps ran", steps.len());
                step.at("the write after the background steps");
                let w = rx
                    .recv_timeout(Duration::from_secs(30))
                    .unwrap_or_else(|e| {
                        panic!(
                            "{ctx}: the write after the readers left is still waiting after \
                         {} background steps ({e:?}): the refused pick was not retried; \
                         shape {:?}",
                            steps.len(),
                            db.shape().tables
                        )
                    });
                writer.join().unwrap();
                w
            }
            _ => db.put(b"after", b"v"),
        };
        let done = db.memory_usage();
        eprintln!(
            "{ctx}: after the readers: put {w:?}; shape {:?}; {done:?}",
            db.shape().tables
        );
        assert!(
            w.is_ok(),
            "{ctx}: a write after the readers left is still refused (the refusal for lack \
             of room the readers held stays latched on the version and `oldest`): {w:?}"
        );
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 < 8, "{ctx}: L0 still at its stop trigger: {l0} tables");
        // Checked after the latch, so a store that still latches fails on
        // the write first.
        assert!(
            !msg.contains(TOO_MANY_FRAGMENTS),
            "{ctx}: the pick (delete {j}, {what}) was refused for lack of room the \
             readers' residents held (they could not be evicted while held, and the write \
             after they dropped succeeded), not because the store holds too many fragments; \
             the refusal must name the shortage as transient: {msg:?}"
        );
        // With the snapshot held, the other branch's text ("release old
        // snapshots") would pass the check above too.
        assert!(
            msg.contains("transient"),
            "{ctx}: the refusal (delete {j}, {what}) must name the shortage as transient: \
             {msg:?}"
        );
        assert_eq!(
            db.get(b"after")
                .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
                .as_deref(),
            Some(&b"v"[..]),
            "{ctx}: the write after the readers"
        );
        // Spot reads: a key under no delete, and the L1 keys.
        for i in (0..M1_L1).step_by(99_991) {
            assert_eq!(
                db.get(&bkey(i))
                    .unwrap_or_else(|e| panic!("{ctx}: get: {e}"))
                    .as_deref(),
                Some(&b"v"[..]),
                "{ctx}: b{i:010}"
            );
        }
        drop(snap);
    });
}

#[test]
fn m1_transient_refusal_ends_when_readers_drop_manual() {
    m1_case(Background::Manual);
}

#[test]
fn m1_transient_refusal_ends_when_readers_drop_threads() {
    m1_case(Background::Threads);
}

// ---------------------------------------------------------------------------
// The borrow cap leaves the flush term's range tombstone part

/// `Manual`; L0 holds up to 14 tables, so `compact()` is the only
/// compaction; 256 KiB tables (a smaller compaction term, so a smaller
/// borrow cap); an explicit 1 MiB list cap; 64 KiB sections; no reserve
/// file.
fn gap1_opts() -> Options {
    let mut o = Options::plain();
    o.background = Background::Manual;
    o.l0_compaction_trigger = 14;
    o.l0_stop_trigger = 14;
    o.max_imms = 1;
    o.table_bytes = 256 << 10;
    o.memtable_range_del_bytes = 1 << 20;
    // A smaller piece room (`piece_bound`), so the carry fits the cap plus
    // the fallback.
    o.table_range_del_bytes = 64 << 10;
    o.reserve_bytes = Some(0);
    o
}

/// Disjoint deletes in L0.
///
/// A delete takes 75.3 B of the carried list (15,955,488 B for 212,000), so these take 11.1 MB: more
/// than the borrow cap (10,917,472 B), and less than that and the fallback (2,911,024 B).
const GAP1_N: u64 = 148_000;
const GAP1_SEED: u64 = 49_051;

/// The borrow cap (see the module docs).
#[test]
fn gap1_carry_borrow_capped_with_explicit_list_cap() {
    let name = "a carry's borrow cap with memtable_range_del_bytes 1 MiB (Manual)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        let o = gap1_opts();
        let (flush_term, comp_term) = reserve_terms(&o);
        let rd =
            range_del_flush_bytes(o.memtable_range_del_bytes) - range_del_flush_bytes(256 * KIB);
        assert!(rd > 0, "fixture: the list cap is above the derived maximum");
        let fs = SimFs::new();
        let probe = Arc::new(Probe::default());
        let db = open_probed(&fs, &probe, &o, ctx);
        // A snapshot below every delete keeps the carry (with none, the
        // bottom drops the tombstones and `compact()` writes no output). Held
        // to the end of the case.
        let _snap = db.snapshot();
        step.at("L0 tables of disjoint deletes");
        for (j, &i) in shuffled(GAP1_N, GAP1_SEED).iter().enumerate() {
            ddel(&db, i).unwrap_or_else(|e| panic!("{ctx} (seed {GAP1_SEED}): delete {j}: {e}"));
            if j % 12_000 == 11_999 {
                db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
        let shape = db.shape();
        let l0 = shape.tables.first().copied().unwrap_or(0);
        assert!(
            shape.imms == 0 && (2..64).contains(&l0),
            "{ctx}: fixture: {shape:?}"
        );
        let before = db.memory_usage();
        assert_eq!(before.background.live, 0, "{ctx}: fixture: {before:?}");
        let limit = before.background.limit;
        assert_eq!(
            limit,
            flush_term + comp_term,
            "{ctx}: fixture: the background share is the two terms"
        );
        let cap = limit - rd;
        let fallback = limit - comp_term - rd;
        let list = disjoint_list(0..GAP1_N).memory_bytes();
        eprintln!(
            "{ctx} (seed {GAP1_SEED}): L0 {l0}; background share {limit} B (flush term \
             {flush_term} B with its range tombstone part {rd} B, compaction term {comp_term} \
             B): borrow cap {cap} B, fallback {fallback} B; the carried list {list} B; \
             metadata {} B of {} B",
            before.metadata.live, before.metadata.limit
        );
        assert!(
            list > cap,
            "{ctx}: fixture: the carried list ({list} B) fits the borrow cap ({cap} B): the \
             test would not pin it"
        );
        assert!(
            before.metadata.limit - before.metadata.live > limit,
            "{ctx}: fixture: the metadata share's unused bytes would cap the borrow first: \
             {before:?}"
        );

        step.at("compact(), sampled at its first output's create");
        probe.arm();
        let r = db.compact();
        probe.disarm();
        let first = probe.first_create.lock().unwrap().clone();
        let after = db.memory_usage();
        eprintln!(
            "{ctx}: compact {r:?}; at the first create {first:?}; after {after:?}, shape {:?}",
            db.shape().tables
        );
        r.unwrap_or_else(|e| panic!("{ctx}: compact: {e}"));
        assert_eq!(after.carry_refusals, 0, "{ctx}: no carry refused");
        let (at, file) = first.unwrap_or_else(|| panic!("{ctx}: compact() created no table"));
        let bg = at.background.live;
        let rise = at.metadata.live.saturating_sub(before.metadata.live);
        eprintln!("{ctx}: at {file}: background {bg} B, metadata {rise} B above its level before");
        assert!(
            bg >= list - cap,
            "{ctx}: the carry's borrow takes at most one background share less the \
             flush term's range tombstone part ({limit} B - {rd} B = {cap} B), so at least \
             {} B of the {list} B carried list come from the background share; it holds \
             {bg} B (metadata {rise} B above its level): the borrow took past its cap",
            list - cap
        );
        assert!(
            rise <= cap,
            "{ctx}: the metadata share rose {rise} B during the carry, past the \
             borrow cap ({limit} B - {rd} B = {cap} B)"
        );
        assert!(
            bg <= fallback,
            "{ctx}: the carry holds {bg} B of the background share, more than the fallback \
             ({limit} B less the compaction term {comp_term} B and the range tombstone part \
             {rd} B = {fallback} B)"
        );
        // Spot reads: under a delete, and beside one.
        for i in (0..GAP1_N).step_by(997) {
            let ctx = format!("{ctx}: d{i:08}");
            assert_eq!(db.get(&dkey(i, b'a')).unwrap(), None, "{ctx}a");
        }
    });
}

// ---------------------------------------------------------------------------
// The flush charges its range tombstone work before it builds it

/// The flush's charge (see the module docs).
#[test]
fn gap2_flush_charges_range_delete_work_up_front() {
    let name = "a flush's range tombstone work charged up front (replay flush)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        let mut o = Options::plain();
        o.background = Background::Manual;
        o.memtable_range_del_bytes = 1 << 20;
        o.reserve_bytes = Some(0);
        let fs = SimFs::new();
        step.at("deletes until the list reaches its cap and the memtable seals");
        let sealed = {
            let db = open_ok(&fs, &o, ctx);
            let mut j = 0u64;
            while db.shape().imms == 0 {
                assert!(j < 200_000, "{ctx}: fixture: no seal after {j} deletes");
                ddel(&db, j).unwrap_or_else(|e| panic!("{ctx}: delete {j}: {e}"));
                j += 1;
            }
            // Delete `j - 1` sealed the memtable holding `0..j-1` and
            // landed in the new one.
            let shape = db.shape();
            assert_eq!(
                shape.tables.iter().sum::<usize>(),
                0,
                "{ctx}: fixture: no table yet: {shape:?}"
            );
            j - 1
        };
        step.at("the reopen's replay flushes the sealed memtable");
        let db = open_ok(&fs, &o, ctx);
        let report = db.recovery_report();
        let shape = db.shape();
        let flat = disjoint_list(0..sealed);
        let at_least = 2 * flat.memory_bytes() + 8 * sealed;
        eprintln!(
            "{ctx}: {sealed} fragments sealed; flat list {} B; at least {at_least} B charged \
             up front; the open's background peak {} B; shape {shape:?}",
            flat.memory_bytes(),
            report.background_peak
        );
        assert!(
            shape.tables.first().copied().unwrap_or(0) >= 1,
            "{ctx}: fixture: the replay flushed the sealed memtable: {shape:?}"
        );
        assert!(
            report.background_peak >= at_least,
            "{ctx}: the flush's range tombstone work (the flat copy of {sealed} fragments, \
             {} B as the test builds it, while prune builds its output and column) is charged \
             before it is built: at least {at_least} B, yet the background share peaked at {} \
             B during the open",
            flat.memory_bytes(),
            report.background_peak
        );
        for i in (0..sealed).step_by(997) {
            assert_eq!(db.get(&dkey(i, b'a')).unwrap(), None, "{ctx}: d{i:08}a");
        }
    });
}

// ---------------------------------------------------------------------------
// The refusal message, each branch its own text

/// The refusal fixture of `rdel_e2e_review2`
/// (`l0_refusal_without_snapshot_names_its_cause`): a carry that can neither
/// borrow (a 1-byte metadata share) nor fall back (1,200 fragments with
/// 1,000-byte bounds), so the first L0 pick at the stop trigger is refused
/// under any carry rule; with `snapshot`, one snapshot is held from before
/// the first delete to after the refused write. Returns the refused write's
/// text.
fn refusal_text(snapshot: bool, ctx: &str) -> String {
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
    o.level_base_bytes = 1 << 40;
    o.metadata_limit = Some(1);
    let fs = SimFs::new();
    let db = open_ok(&fs, &o, ctx);
    let snap = snapshot.then(|| db.snapshot());
    for (j, &i) in shuffled(N, SEED).iter().enumerate() {
        let (s, e) = bounds(i);
        db.delete_range(&s, Some(&e))
            .unwrap_or_else(|err| panic!("{ctx} (seed {SEED}): delete {j} of {N}: {err}"));
    }
    db.flush()
        .unwrap_or_else(|e| panic!("{ctx} (seed {SEED}): flush: {e}"));
    let shape = db.shape();
    let l0 = shape.tables.first().copied().unwrap_or(0);
    let refusals = db.memory_usage().carry_refusals;
    assert!(
        l0 >= 4 && refusals > 0,
        "{ctx} (seed {SEED}): fixture: the first L0 pick is refused: L0 {l0}, {refusals} \
         carries refused"
    );
    let r = db.put(b"after", b"v");
    eprintln!("{ctx} (seed {SEED}): L0 {l0}, refusals {refusals}: {r:?}");
    assert!(
        is_over_budget(&r),
        "{ctx}: a write behind the refused L0 pick returns OverBudget: {r:?}"
    );
    drop(snap);
    let Err(Error::OverBudget(msg)) = r else {
        unreachable!()
    };
    msg
}

/// No snapshot held: the text says so, and does not ask to release one.
#[test]
fn gap3_l0_refusal_message_without_snapshot() {
    let name = "the L0 refusal's text with no snapshot held";
    watch(name, Duration::from_secs(60), move |_| {
        let msg = refusal_text(false, name);
        assert!(
            msg.contains("no snapshot held"),
            "{name}: no snapshot is held, and the text must say so: {msg:?}"
        );
        assert!(
            !msg.contains("release old snapshots"),
            "{name}: no snapshot is held, yet the text asks to release them: {msg:?}"
        );
        // The text is for a user: it must not hold this internal label.
        assert!(
            !msg.contains("049e"),
            "{name}: the refusal's text holds an internal label: {msg:?}"
        );
    });
}

/// A snapshot held: the text names it and asks to release old snapshots.
#[test]
fn gap3_l0_refusal_message_with_snapshot() {
    let name = "the L0 refusal's text with a snapshot held";
    watch(name, Duration::from_secs(60), move |_| {
        let msg = refusal_text(true, name);
        assert!(
            msg.contains("release old snapshots"),
            "{name}: a snapshot is held, and the text must ask to release old snapshots: \
             {msg:?}"
        );
        assert!(
            !msg.contains("no snapshot held"),
            "{name}: a snapshot is held, yet the text says none is: {msg:?}"
        );
        assert!(
            !msg.contains("049e"),
            "{name}: the refusal's text holds an internal label: {msg:?}"
        );
    });
}
