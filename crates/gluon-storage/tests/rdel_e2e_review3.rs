//! Slice 049d, narrow re-review (`the design notes`
//! §10, "Narrow re-review rulings", on `e1dba8f`): M1's regression test
//! and the end-to-end test gaps (gaps 4 and 5 are lib unit tests in
//! `table_cache.rs` and `compaction.rs`).
//!
//! - **M1, a transient refusal stays latched** (red on `e1dba8f`):
//!   `m1_transient_refusal_*`, the reviewer's case (`rv-uG3QNA/zz_latch.rs`).
//!   L1 holds 3,000,000 small keys whose tables' Full metadata is about
//!   three times a 10 MiB metadata share; an iterator positioned in every
//!   L1 table holds its resident, so the carry's borrow can evict none.
//!   Disjoint range deletes, a flush every 3,000, until L0 reaches its stop
//!   trigger (8) and the L0 pick is refused for lack of room: a write then
//!   returns `OverBudget`, whose text must not say the store holds more
//!   fragments than one compaction can carry (the shortage is the readers'
//!   residents, not the fragments). The readers drop. Then a write must
//!   succeed with no `compact()` or `compact_all()` call:
//!   - `_manual`: the write runs on its own thread (it stalls or is
//!     retried, as the interleaving falls) while the test runs
//!     `run_background_once` (the `Manual` worker's step) until it finds
//!     nothing to do;
//!   - `_threads`: the write alone, on the watched thread; only the stalled
//!     writer can ask the worker to retry the pick.
//!
//!   On `e1dba8f` the refusal is latched on `(version, oldest)`, neither of
//!   which the readers' drop changes, so the write returns the same
//!   `OverBudget` (and its text blames the fragments).
//! - **Gap 1, the borrow cap's range tombstone part** (M-B conflict ruling
//!   (d), `compaction.rs` `limit.saturating_sub(rd)`):
//!   `gap1_carry_borrow_capped_with_explicit_list_cap`, `Manual`, an
//!   explicit `memtable_range_del_bytes` of 1 MiB (above the largest
//!   derived cap, 256 KiB, so the flush term's range tombstone part `rd`
//!   is above 0). L0 holds `N` disjoint deletes whose carried list alone
//!   is larger than the borrow cap (one background share less `rd`) but
//!   which fits the cap plus the fallback. Sampled at `compact()`'s first
//!   output create (carry admitted, no builder yet, nothing else running):
//!   the metadata share rose by at most the cap, and the background share
//!   holds at least the carried list less the cap (what the borrow could
//!   not take) and no more than the fallback. With the cap at a whole
//!   background share the borrow takes the whole carry, and the background
//!   share holds none of it.
//! - **Gap 2, the flush charges its range tombstone work up front**
//!   (`db.rs` `flush_range_dels`, `charge.set(flush_list_bound(..))`):
//!   `gap2_flush_charges_range_delete_work_up_front`. No I/O happens
//!   between that charge and the list's settled charge, so no file system
//!   sample can see it; the open's `RecoveryReport::background_peak` (the
//!   most the background share held at once) does. A sealed memtable whose
//!   list reached a 1 MiB cap is left in the WAL; the reopen's replay
//!   flushes it at its segment end through the same `write_l0`. The peak
//!   must be at least what the flat copy and the pruned list take
//!   together, `2 × memory_bytes` of the same list built by the test plus
//!   prune's 8-byte column per fragment (a lower bound on
//!   `flush_list_bound` of its totals).
//! - **Gap 3, the refusal message, each branch its own text**
//!   (`db.rs` `l0_refused`): `gap3_l0_refusal_message_*`, review 2's
//!   refusal fixture (a carry that can neither borrow nor fall back). With
//!   no snapshot held the text says `no snapshot held` and does not ask to
//!   release snapshots; with one held it says `release old snapshots` and
//!   not `no snapshot held`.
//!
//! **Slice 049e (§5.10, ruling 2)** rewrote, keeping each intent: M1
//! holds a snapshot below the deletes and asserts that no refusal arises
//! while the readers hold their residents (a streaming merge holds one
//! piece, ruling 1); gap 1 carries one fragment of many sequences under a
//! snapshot (a fragment is never split, so its list is held whole and the
//! borrow cap still binds); gap 3's fixture is one fragment whose list
//! passes the room: with no snapshot no refusal arises (GC), with one the
//! text asks to release old snapshots and no longer names 049e.
//!
//! Every body runs under a watchdog (a spawned thread and a channel's
//! `recv_timeout`, no sleeps). Deterministic: fixed seeds for the delete
//! orders, printed.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_e2e_review3`.

mod rdel_e2e_util;

use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{RecvTimeoutError, channel};
use std::sync::{Arc, Mutex, Weak};
use std::time::{Duration, Instant};

use gluon_storage::budget::{MemoryUsage, range_del_flush_bytes, reserve_terms};
use gluon_storage::db::{Background, IterOptions};
use gluon_storage::fs::{FileLock, Fs, IoClock, ReadableFile, SimFs, WritableFile};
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
// M1: a refusal for lack of room the readers held ends when they drop

/// The reviewer's options: 8 MiB memtables, 256 KiB tables, L0's trigger
/// and stop at 8, everything below in L1, a 10 MiB metadata share, no
/// reserve file.
fn m1_opts(mode: Background) -> Options {
    let mut o = Options::default();
    o.background = mode;
    o.memtable_bytes = 8 << 20;
    o.max_imms = 4;
    o.table_bytes = 256 << 10;
    o.l0_compaction_trigger = 8;
    o.l0_stop_trigger = 8;
    o.level_base_bytes = 1 << 40;
    o.memtable_range_del_bytes = 256 << 10;
    o.table_range_del_bytes = 16 << 10;
    o.metadata_limit = Some(10 * MIB);
    o.reserve_bytes = Some(0);
    o
}

/// Keys in L1.
const M1_L1: u64 = 3_000_000;

/// M1, the reviewer's latch case (see the module docs). `Manual` runs the
/// retried pick with `run_background_once` (the worker's step, not a
/// `compact()`); `Threads` leaves it to the stalled writer's notification.
fn m1_case(mode: Background) {
    let name = format!("M1 (049e): no refusal while the readers hold residents ({mode:?})");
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
        // Slice 049e (§5.10, ruling 1): a snapshot below every delete keeps
        // the carry at its full size (with none, GC drops it at the bottom);
        // under a streaming merge the carry holds one piece at a time, so no
        // refusal arises while the readers hold their residents.
        let snap = db.snapshot();
        step.at("disjoint range deletes with the readers held (no refusal arises)");
        for j in 0..60_000u64 {
            let i = if j % 2 == 0 { j / 2 } else { 1_000_000 - j / 2 };
            ddel(&db, i).unwrap_or_else(|e| {
                panic!(
                    "{ctx}: delete {j} refused while the readers are held (049e: no refusal \
                     arises): {e}; {:?}; L0 {:?}",
                    db.memory_usage(),
                    db.shape().tables
                )
            });
            if j % 3_000 == 2_999 {
                db.flush().unwrap_or_else(|e| {
                    panic!("{ctx}: flush after delete {j} refused while the readers are held: {e}")
                });
                let u = db.memory_usage();
                assert_eq!(
                    u.carry_refusals, 0,
                    "{ctx}: after delete {j}: a carry was refused while the readers are held \
                     (049e: a streaming merge holds one piece); {u:?}"
                );
            }
        }
        let held = db.memory_usage();
        eprintln!("{ctx}: after the deletes, the readers held: {held:?}");
        step.at("the readers drop");
        drop(its);
        step.at("a write after the readers left, with no compact() call");
        let w =
            match mode {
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
                    let w = rx.recv_timeout(Duration::from_secs(30)).unwrap_or_else(|e| {
                    panic!(
                        "{ctx}: M1: the write after the readers left is still waiting after \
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
            "{ctx}: M1: a write after the readers left: {w:?}"
        );
        let l0 = db.shape().tables.first().copied().unwrap_or(0);
        assert!(l0 < 8, "{ctx}: L0 still at its stop trigger: {l0} tables");
        assert_eq!(
            db.memory_usage().carry_refusals,
            0,
            "{ctx}: no carry refused at all (049e)"
        );
        drop(snap);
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
// Gap 1: the borrow cap leaves the flush term's range tombstone part

/// `Manual`; L0 holds up to 64 tables, so `compact()` is the only
/// compaction; 256 KiB tables (a smaller compaction term, so a smaller
/// borrow cap); an explicit 1 MiB list cap; 64 KiB sections; no reserve
/// file.
fn gap1_opts() -> Options {
    let mut o = Options::default();
    o.background = Background::Manual;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.table_bytes = 256 << 10;
    o.memtable_range_del_bytes = 1 << 20;
    // A smaller piece room (`piece_bound`), so the carry fits the cap plus
    // the fallback.
    o.table_range_del_bytes = 64 << 10;
    o.reserve_bytes = Some(0);
    o
}

/// Gap 1 (see the module docs).
#[test]
fn gap1_carry_borrow_capped_with_explicit_list_cap() {
    let name = "gap 1: a carry's borrow cap with memtable_range_del_bytes 1 MiB (Manual)";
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
        // Slice 049e (§5.10): one fragment `[g, h)` of `q` sequences under a
        // snapshot. A fragment is never split, so a streaming merge holds
        // its list whole, as 049d's carry held the merged list; with no
        // snapshot GC would drop it at the bottom.
        db.put(b"g5", b"dead")
            .unwrap_or_else(|e| panic!("{ctx}: put: {e}"));
        let snap = db.snapshot();
        let limit0 = db.memory_usage().background.limit;
        let cap0 = limit0 - rd;
        let fallback0 = limit0 - comp_term - rd;
        // Between the cap and the cap plus the fallback: 8 bytes a sequence.
        let q = (cap0 + fallback0 / 2) / 8;
        step.at("L0 tables of one fragment's sequences");
        let mut b = WriteBatch::new();
        for _ in 0..1_000 {
            b.delete_range(b"g", Some(b"h"));
        }
        let mut done = 0u64;
        while done < q {
            db.write(&b, false)
                .unwrap_or_else(|e| panic!("{ctx}: write after {done} sequences: {e}"));
            done += 1_000;
            // 100,000 sequences (800 KB) a memtable, below its 1 MiB cap.
            if done.is_multiple_of(100_000) {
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
        let list = {
            let mut lb = FragListBuilder::with_capacity(1, done as usize, 2);
            let seqs: Vec<u64> = (0..done).rev().map(|i| i + 2).collect();
            lb.push(b"g", Some(b"h"), &seqs)
                .unwrap_or_else(|e| panic!("{ctx}: fixture: push: {e:?}"));
            lb.finish().memory_bytes()
        };
        eprintln!(
            "{ctx}: one fragment of {done} sequences; L0 {l0}; background share {limit} B (flush term \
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
            "{ctx}: M-B (d): the carry's borrow takes at most one background share less the \
             flush term's range tombstone part ({limit} B - {rd} B = {cap} B), so at least \
             {} B of the {list} B carried list come from the background share; it holds \
             {bg} B (metadata {rise} B above its level): the borrow took past its cap",
            list - cap
        );
        assert!(
            rise <= cap,
            "{ctx}: M-B (d): the metadata share rose {rise} B during the carry, past the \
             borrow cap ({limit} B - {rd} B = {cap} B)"
        );
        assert!(
            bg <= fallback,
            "{ctx}: the carry holds {bg} B of the background share, more than the fallback \
             ({limit} B less the compaction term {comp_term} B and the range tombstone part \
             {rd} B = {fallback} B)"
        );
        assert!(
            list <= cap + fallback,
            "{ctx}: fixture: the fragment's list ({list} B) passes the cap plus the fallback"
        );
        assert_eq!(
            db.get(b"g5").unwrap(),
            None,
            "{ctx}: g5 is under the fragment"
        );
        assert_eq!(
            db.get_at(&snap, b"g5").unwrap().as_deref(),
            Some(&b"dead"[..]),
            "{ctx}: g5 at the snapshot"
        );
    });
}

// ---------------------------------------------------------------------------
// Gap 2: the flush charges its range tombstone work before it builds it

/// Gap 2 (see the module docs).
#[test]
fn gap2_flush_charges_range_delete_work_up_front() {
    let name = "gap 2: a flush's range tombstone work charged up front (replay flush)";
    watch(name, Duration::from_secs(60), move |step| {
        let ctx = name;
        let mut o = Options::default();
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
// Gap 3: the refusal message, each branch its own text

/// Slice 049e (§5.10): review 2's refusal fixture (a 1-byte metadata
/// share, nothing to borrow), with one fragment `[a, z)` whose list grows
/// past the room instead of 1,200 disjoint fragments (a streaming merge
/// carries those a piece at a time, ruling 1). Identical deletes in
/// batches of 1,000 ops, a flush every 25,000 (each flush's triggered L0
/// pick merges into L1), until a write is refused. With `snapshot`, one
/// snapshot is held from before the first delete to after the refused
/// write. Returns the refused write's text, or `None` if none was refused
/// after `MAX` sequences.
fn refusal_text(snapshot: bool, ctx: &str) -> Option<String> {
    const MAX: u64 = 600_000;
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
    let mut b = WriteBatch::new();
    for _ in 0..1_000 {
        b.delete_range(b"a", Some(b"z"));
    }
    let mut done = 0;
    let mut refused = None;
    while done < MAX {
        match db.write(&b, false) {
            Ok(_) => done += 1_000,
            Err(e) => {
                refused = Some(e);
                break;
            }
        }
        if done % 25_000 == 0 {
            let r = db.flush();
            assert!(
                r.is_ok() || is_over_budget(&r),
                "{ctx}: flush after {done} sequences: {r:?}"
            );
        }
    }
    let l0 = db.shape().tables.first().copied().unwrap_or(0);
    let refusals = db.memory_usage().carry_refusals;
    eprintln!("{ctx}: {done} sequences, L0 {l0}, refusals {refusals}: {refused:?}");
    drop(snap);
    let e = refused?;
    assert!(
        refusals > 0,
        "{ctx}: a write was refused with no carry refused: {e}"
    );
    let Error::OverBudget(msg) = e else {
        panic!("{ctx}: a write behind the refused L0 pick returns OverBudget (decision 3): {e}")
    };
    Some(msg)
}

/// Slice 049e (§5.10): with no snapshot held, no refusal arises: every
/// sequence of the fragment is at or below `oldest`, and with nothing
/// beneath (L1 is the bottom) its floor is dropped (§2.2, §2.3).
#[test]
fn gap3_l0_refusal_message_without_snapshot() {
    let name = "gap 3 (049e): no L0 refusal with no snapshot held";
    watch(name, Duration::from_secs(60), move |_| {
        let msg = refusal_text(false, name);
        assert!(
            msg.is_none(),
            "{name}: no snapshot is held, so GC keeps the fragment's list short and no write \
             is refused: {msg:?}"
        );
    });
}

/// A snapshot held: the refused write's text names it and asks to release
/// old snapshots, does not say none is held, and no longer names 049e.
#[test]
fn gap3_l0_refusal_message_with_snapshot() {
    let name = "gap 3: the L0 refusal's text with a snapshot held";
    watch(name, Duration::from_secs(60), move |_| {
        let msg = refusal_text(true, name)
            .unwrap_or_else(|| panic!("{name}: fixture: no write was refused"));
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
            "{name}: the refusal's text no longer names 049e: {msg:?}"
        );
    });
}
