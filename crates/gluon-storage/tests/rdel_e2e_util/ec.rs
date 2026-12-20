//! The entry cache under range deletes (slice 049d §4.3, design 05 §4.2):
//! the named tests that `entry_cache_race.rs`, `entry_cache_model.rs` and
//! `entry_cache_canary_engine.rs` run as new functions, and that
//! `rdel_e2e_canary.rs` runs with `EpochAfterPublish` and
//! `ProbeIgnoresEpoch` planted.
//!
//! A planted bug (`page::canary`) applies to the thread that planted it.
//! These tests run the store on the calling thread (`Background::Inline`)
//! and hand the caller's planted bug to every thread they spawn, so a bug
//! planted by the canary harness reaches the writer and the readers alike.
//!
//! Threads are parked at the entry cache's hook points by [`Gate`]: a
//! condition wait on a channel, never a sleep (a 60 s hang guard only).

#![allow(dead_code)]

use std::collections::HashMap;
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::entry_cache::{Hook, Point, State};
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::key::Seq;
use gluon_storage::{Db, Options};

use super::check::{self, At};
use super::model::{Model, Op, show};
use super::{open_ok, ops, small, visible, write};

/// The hang guard of every wait here.
pub const LONG: Duration = Duration::from_secs(60);

/// The calling thread's planted bug, for the threads it spawns.
#[cfg(gluon_canary)]
pub type Planted = Option<gluon_storage::page::canary::Canary>;
#[cfg(not(gluon_canary))]
pub type Planted = ();

#[cfg(gluon_canary)]
pub fn planted() -> Planted {
    gluon_storage::page::canary::planted()
}
#[cfg(not(gluon_canary))]
pub fn planted() -> Planted {}

#[cfg(gluon_canary)]
pub fn plant(p: Planted) {
    gluon_storage::page::canary::plant(p);
}
#[cfg(not(gluon_canary))]
pub fn plant(_: Planted) {}

/// Spawns `f` on a thread named `name` carrying the caller's planted bug.
pub fn spawn<T: Send + 'static>(
    name: &str,
    f: impl FnOnce() -> T + Send + 'static,
) -> JoinHandle<T> {
    // `()` without the cfg: nothing to carry.
    #[allow(clippy::let_unit_value)]
    let p = planted();
    thread::Builder::new()
        .name(name.to_owned())
        .spawn(move || {
            plant(p);
            f()
        })
        .unwrap()
}

/// Options with the entry cache on (4 MiB of an 8 MiB block cache) or
/// off, `Inline`.
pub fn ec_opts(on: bool) -> Options {
    let mut o = small(Background::Inline);
    o.block_cache_bytes = 8 << 20;
    o.entry_cache_share = if on { 50 } else { 0 };
    o.entry_cache_max_entry_bytes = 1024;
    o.memtable_bytes = 1 << 20;
    o.memory_budget = 1 << 40;
    o
}

/// What a tracked thread did: parked at a point, or finished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ev {
    At(Point),
    Done,
}

struct Lane {
    arrive: Mutex<Sender<Ev>>,
    go: Mutex<Receiver<()>>,
}

thread_local! {
    static STOP_AT_GET_SEQ: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Makes [`Gate`] park this thread at `Point::GetSeqLoaded` (slice 060,
/// reached by every cached `get`). Off by default, so the schedules
/// written before slice 060 see the points they were written for; opt in
/// as `entry_cache::canary::stop_at_pin` opts in to `CanaryPinned`.
pub fn stop_at_get_seq(on: bool) {
    STOP_AT_GET_SEQ.with(|c| c.set(on));
}

/// Whether this thread opted in with [`stop_at_get_seq`].
pub fn stops_at_get_seq() -> bool {
    STOP_AT_GET_SEQ.with(|c| c.get())
}

/// Parks tracked threads (by name) at every hook point they reach
/// (`Point::GetSeqLoaded` only on a thread that opted in with
/// [`stop_at_get_seq`]).
pub struct Gate {
    lanes: Mutex<HashMap<String, Arc<Lane>>>,
    events: Mutex<HashMap<String, Receiver<Ev>>>,
    gos: Mutex<HashMap<String, Sender<()>>>,
    open: std::sync::atomic::AtomicBool,
}

impl Gate {
    pub fn new() -> Arc<Gate> {
        Arc::new(Gate {
            lanes: Mutex::new(HashMap::new()),
            events: Mutex::new(HashMap::new()),
            gos: Mutex::new(HashMap::new()),
            open: std::sync::atomic::AtomicBool::new(false),
        })
    }

    pub fn track(&self, name: &str) {
        let (atx, arx) = channel();
        let (gtx, grx) = channel();
        self.lanes.lock().unwrap().insert(
            name.to_owned(),
            Arc::new(Lane {
                arrive: Mutex::new(atx),
                go: Mutex::new(grx),
            }),
        );
        self.events.lock().unwrap().insert(name.to_owned(), arx);
        self.gos.lock().unwrap().insert(name.to_owned(), gtx);
    }

    pub fn hook(self: &Arc<Self>) -> Hook {
        let g = Arc::clone(self);
        Arc::new(move |p: Point| {
            if g.open.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            if p == Point::GetSeqLoaded && !stops_at_get_seq() {
                return;
            }
            let Some(name) = thread::current().name().map(str::to_owned) else {
                return;
            };
            let lane = g.lanes.lock().unwrap().get(&name).cloned();
            if let Some(lane) = lane {
                let _ = lane.arrive.lock().unwrap().send(Ev::At(p));
                let _ = lane.go.lock().unwrap().recv_timeout(LONG);
            }
        })
    }

    /// The tracked thread says it finished.
    pub fn done(&self, name: &str) {
        let lane = self.lanes.lock().unwrap().get(name).cloned();
        if let Some(lane) = lane {
            let _ = lane.arrive.lock().unwrap().send(Ev::Done);
        }
    }

    /// The next event of `name` (a park or its end).
    pub fn next(&self, name: &str) -> Ev {
        let ev = self.events.lock().unwrap();
        match ev[name].recv_timeout(LONG) {
            Ok(e) => e,
            Err(RecvTimeoutError::Timeout) => panic!("thread {name}: no event in {LONG:?}"),
            Err(RecvTimeoutError::Disconnected) => Ev::Done,
        }
    }

    /// Lets `name` go on from its park.
    pub fn go(&self, name: &str) {
        let _ = self.gos.lock().unwrap()[name].send(());
    }

    /// Lets every parked thread go, and every later arrival pass.
    pub fn release(&self) {
        self.open.store(true, std::sync::atomic::Ordering::Release);
        for tx in self.gos.lock().unwrap().values() {
            let _ = tx.send(());
        }
    }

    /// Runs `name` to its end, through every park. `name` is parked at a
    /// point whose event the caller already took with [`Gate::next`], so
    /// it is let go first; then each later park is let go as it arrives.
    pub fn finish(&self, name: &str) {
        self.go(name);
        loop {
            match self.next(name) {
                Ev::Done => return,
                Ev::At(_) => self.go(name),
            }
        }
    }
}

/// Releases the gate on drop, so a failing test never leaves a thread
/// parked.
pub struct ReleaseOnDrop(pub Arc<Gate>);

impl Drop for ReleaseOnDrop {
    fn drop(&mut self) {
        self.0.release();
    }
}

const K: &[u8] = b"k050";
const V0: &[u8] = b"value-0";

fn store(in_table: bool) -> Arc<Db> {
    let db = Arc::new(open_ok(&SimFs::new(), &ec_opts(true), "open"));
    for i in 0..100u64 {
        db.put(format!("k{i:03}").as_bytes(), V0).unwrap();
    }
    if in_table {
        db.flush().unwrap();
    }
    db
}

/// The entry for `K` is not a stale one: if linked, it is not `LIVE` with
/// an `as_of` below the range delete `r` and the pre-delete value.
fn no_stale_entry(db: &Db, r: Seq, ctx: &str) {
    if let Some(e) = db.entry_cache_peek(K) {
        assert!(
            !(e.state == State::Live && e.as_of < r && e.value.as_deref() == Some(V0)),
            "{ctx}: the filler's entry went LIVE across the range delete at {r}: {e:?}"
        );
    }
}

/// §4.3 `filler_parked_across_range_delete` (design 05 §4.2): a reader
/// misses, resolves at `as_of`, and parks at `FillResolved`; a range
/// delete covering the key commits; the filler resumes and its entry goes
/// `DEAD`, never `LIVE`; every later probe at `S >= r` misses.
///
/// Two schedules, with `K` in the memtable and in a table:
/// 1. the range delete runs whole while the filler is parked;
/// 2. the writer is a tracked thread too, parked at each of its points;
///    at each point where its write is already visible (`visible >= r`),
///    the filler runs to its end and a new reader then reads `K`. With
///    nothing planted no such point comes before the epoch store; with
///    `EpochAfterPublish` the writer reaches `Point::CanaryPublished`
///    between its publish and its epoch store, and the new reader there
///    must still miss.
pub fn filler_parked_across_range_delete() {
    for in_table in [false, true] {
        // Schedule 1.
        let ctx = format!("schedule 1, K in a table: {in_table}");
        let db = store(in_table);
        let gate = Gate::new();
        gate.track("A");
        db.set_entry_cache_hook(Some(gate.hook()));
        let _g = ReleaseOnDrop(Arc::clone(&gate));
        let s0 = visible(&db);
        let before = db.entry_cache_stats().unwrap();
        let d = Arc::clone(&db);
        let g = Arc::clone(&gate);
        let a = spawn("A", move || {
            let r = d.get(K).unwrap();
            g.done("A");
            r
        });
        assert_eq!(
            gate.next("A"),
            Ev::At(Point::FillResolved),
            "{ctx}: A misses and resolves"
        );
        let r = db.delete_range(b"k040", Some(b"k060")).unwrap();
        assert_eq!(r, s0 + 1, "{ctx}");
        gate.finish("A");
        assert_eq!(
            a.join().unwrap().as_deref(),
            Some(V0),
            "{ctx}: A answers at its S = {s0}"
        );
        no_stale_entry(&db, r, &ctx);
        let after = db.entry_cache_stats().unwrap();
        assert!(
            after.killed_fills > before.killed_fills,
            "{ctx}: A's fill must die (killed_fills {} -> {})",
            before.killed_fills,
            after.killed_fills
        );
        for i in 0..3 {
            assert_eq!(db.get(K).unwrap(), None, "{ctx}: probe {i} at S >= {r}");
        }
        let s = db.snapshot();
        assert_eq!(db.get_at(&s, K).unwrap(), None, "{ctx}: get_at at S >= {r}");
        db.set_entry_cache_hook(None);

        // Schedule 2.
        let ctx = format!("schedule 2, K in a table: {in_table}");
        let db = store(in_table);
        let gate = Gate::new();
        gate.track("A");
        gate.track("W");
        db.set_entry_cache_hook(Some(gate.hook()));
        let _g = ReleaseOnDrop(Arc::clone(&gate));
        let s0 = visible(&db);
        let r = s0 + 1;
        let d = Arc::clone(&db);
        let g = Arc::clone(&gate);
        let a = spawn("A", move || {
            let v = d.get(K).unwrap();
            g.done("A");
            v
        });
        assert_eq!(
            gate.next("A"),
            Ev::At(Point::FillResolved),
            "{ctx}: A misses and resolves"
        );
        let d = Arc::clone(&db);
        let g = Arc::clone(&gate);
        let w = spawn("W", move || {
            let s = d.delete_range(b"k040", Some(b"k060")).unwrap();
            g.done("W");
            s
        });
        let mut a_done = false;
        let mut points = Vec::new();
        loop {
            match gate.next("W") {
                Ev::Done => break,
                Ev::At(p) => {
                    points.push(p);
                    if visible(&db) >= r && !a_done {
                        // The write is visible and the writer is not done:
                        // the filler runs to its end, then a new reader.
                        gate.finish("A");
                        a_done = true;
                        assert_eq!(
                            db.get(K).unwrap(),
                            None,
                            "{ctx}: a reader at S >= {r} while the writer is parked at {p:?} \
                             (its write visible) read a stale value"
                        );
                    }
                    gate.go("W");
                }
            }
        }
        assert_eq!(w.join().unwrap(), r, "{ctx}: the range delete's sequence");
        if !a_done {
            gate.finish("A");
        }
        assert_eq!(
            a.join().unwrap().as_deref(),
            Some(V0),
            "{ctx}: A answers at its S = {s0}"
        );
        no_stale_entry(&db, r, &format!("{ctx} (writer points {points:?})"));
        for i in 0..3 {
            assert_eq!(db.get(K).unwrap(), None, "{ctx}: probe {i} at S >= {r}");
        }
        db.set_entry_cache_hook(None);
    }
}

/// §4.3 probe (design 05 §4.2): an entry filled before a range delete is
/// refused at every `S >= r` — by `get` and by `get_at` at a snapshot at
/// or above `r` — whether the key is inside the range or not; at `S < r`
/// it may hit, and the answer is the value. The range op names no key, so
/// no stamp or kill reaches the entry: only the epoch refuses it.
pub fn probe_refuses_entries_filled_before() {
    for in_table in [false, true] {
        let ctx = format!("K in a table: {in_table}");
        let db = store(in_table);
        let outside = b"k099".as_slice();
        for k in [K, outside] {
            for _ in 0..2 {
                assert_eq!(
                    db.get(k).unwrap().as_deref(),
                    Some(V0),
                    "{ctx}: fill {}",
                    show(k)
                );
            }
            let e = db
                .entry_cache_peek(k)
                .unwrap_or_else(|| panic!("{ctx}: fixture: {} is cached", show(k)));
            assert_eq!(e.state, State::Live, "{ctx}: fixture: {} is LIVE", show(k));
        }
        let before = db.snapshot();
        let r = db.delete_range(b"k040", Some(b"k060")).unwrap();
        let e = db
            .entry_cache_peek(K)
            .expect("no write named K, so its entry is still linked");
        assert!(
            e.as_of < r,
            "{ctx}: fixture: the entry was filled before {r}"
        );
        for i in 0..3 {
            assert_eq!(db.get(K).unwrap(), None, "{ctx}: get {i} at S >= {r}");
        }
        let at = db.snapshot();
        assert_eq!(
            db.get_at(&at, K).unwrap(),
            None,
            "{ctx}: get_at at S = {}",
            at.seq()
        );
        assert_eq!(
            db.get_at(&before, K).unwrap().as_deref(),
            Some(V0),
            "{ctx}: get_at at S = {} < {r}",
            before.seq()
        );
        assert_eq!(
            db.get(outside).unwrap().as_deref(),
            Some(V0),
            "{ctx}: a key outside the range"
        );
    }
}

/// §4.3 `vseq` (design 05 §4.2's table), through the entry a fill leaves
/// (`Db::entry_cache_peek`), each row on its own key, filled at the
/// latest sequence. An absent answer fills on its second miss (slice
/// 051's ghost); slice 025 (review L1) records `vseq = as_of` for an
/// absent fill, which the design allows ("stricter"), so an absent row
/// accepts `vseq` from the deciding sequence up to `as_of`. Each row also
/// checks the behaviour `vseq` controls: a snapshot below `as_of` whose
/// answer differs must not be served by the entry.
pub fn vseq_rows() {
    let db = open_ok(&SimFs::new(), &ec_opts(true), "open");
    let fill = |k: &[u8]| {
        for _ in 0..3 {
            db.get(k).unwrap();
        }
        db.entry_cache_peek(k)
            .unwrap_or_else(|| panic!("fixture: no entry for {} after three gets", show(k)))
    };
    // Row 1: a point version p, no covering sequence above it.
    let p1 = db.put(b"r1", b"v1").unwrap();
    let e = fill(b"r1");
    assert_eq!(
        (e.value.as_deref(), e.vseq),
        (Some(&b"v1"[..]), p1),
        "row 1: {e:?}"
    );
    // Row 1 with an older cover: a range delete, then a put.
    db.delete_range(b"r5", Some(b"r6")).unwrap();
    let p5 = db.put(b"r5", b"v5").unwrap();
    let e = fill(b"r5");
    assert_eq!(
        (e.value.as_deref(), e.vseq),
        (Some(&b"v5"[..]), p5),
        "row 1 (older cover): {e:?}"
    );
    // Row 2: a point version p, a covering sequence c > p.
    let p2 = db.put(b"r2", b"v2").unwrap();
    let at_p2 = db.snapshot();
    let c2 = db.delete_range(b"r2", Some(b"r3")).unwrap();
    assert!(c2 > p2);
    let e = fill(b"r2");
    assert_eq!(e.value, None, "row 2: absent: {e:?}");
    assert!(
        e.vseq >= c2 && e.vseq <= e.as_of,
        "row 2: vseq {} must be the cover {c2} (or as_of {}), never the point {p2}",
        e.vseq,
        e.as_of
    );
    assert_eq!(
        db.get_at(&at_p2, b"r2").unwrap().as_deref(),
        Some(&b"v2"[..]),
        "row 2: a snapshot at {} (>= p {p2}, < c {c2}) reads the value, not the entry",
        at_p2.seq()
    );
    // Row 3: no point version, a covering sequence c.
    let c3 = db.delete_range(b"r3", Some(b"r4")).unwrap();
    let e = fill(b"r3");
    assert_eq!(e.value, None, "row 3: absent: {e:?}");
    assert!(
        e.vseq >= c3 && e.vseq <= e.as_of,
        "row 3: vseq {} must be the cover {c3} (or as_of {})",
        e.vseq,
        e.as_of
    );
    // Row 4: neither.
    let e = fill(b"r4");
    assert_eq!(e.value, None, "row 4: absent: {e:?}");
    assert!(
        e.vseq == 0 || e.vseq == e.as_of,
        "row 4: vseq {} must be 0 (or as_of {})",
        e.vseq,
        e.as_of
    );
}

/// One run of the model mix with range deletes (§4.3, "the model file"):
/// puts, deletes, range deletes and batches; `get`s at the latest
/// sequence, `get_at`s at snapshots, `multi_get`s, scans; flushes and
/// compactions; and delayed fills (a reader parked at `FillResolved`
/// while 1 to 20 more ops run, range deletes among them). Every answer
/// equals the model at its sequence, so the answers with the cache on and
/// off are equal. Returns the answers' digest.
pub fn model_mix(seed: u64, cache_on: bool, ops_n: u64) -> u64 {
    let ctx0 = format!("seed {seed}, cache on {cache_on}");
    let mut rng = SimRng::new(seed ^ 0x049d_ec00);
    let mut o = ec_opts(cache_on);
    // Small memtables: flushes and compactions move the keys to tables.
    o.memtable_bytes = 32 << 10;
    let db = Arc::new(open_ok(&SimFs::new(), &o, &ctx0));
    let u: Vec<Vec<u8>> = (0..60u64)
        .map(|i| format!("m{i:03}").into_bytes())
        .collect();
    let mut m = Model::default();
    let mut snaps: Vec<gluon_storage::Snapshot> = Vec::new();
    let gate = Gate::new();
    db.set_entry_cache_hook(Some(gate.hook()));
    let _g = ReleaseOnDrop(Arc::clone(&gate));
    let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |a: &Option<Vec<u8>>| {
        for b in a.as_deref().unwrap_or(b"<none>") {
            digest = (digest ^ u64::from(*b)).wrapping_mul(0x100_0000_01b3);
        }
    };
    let mut delayed = 0u64;
    let mut i = 0u64;
    while i < ops_n {
        let ctx = format!("{ctx0} op {i}");
        match rng.below(100) {
            0..=29 => {
                let b = ops::batch(&mut rng, &u, &m, 25, 3, i);
                write(&db, &mut m, &b, false, &ctx);
            }
            30..=59 => {
                let k = ops::pick(&mut rng, &u);
                let got = db.get(&k).unwrap();
                let want = m.get(&k, visible(&db));
                assert_eq!(got, want, "{ctx}: stale read: get({})", show(&k));
                mix(&got);
            }
            60..=67 => {
                if snaps.len() >= 3 {
                    snaps.remove(0);
                }
                snaps.push(db.snapshot());
            }
            68..=75 if !snaps.is_empty() => {
                let s = &snaps[rng.below(snaps.len() as u64) as usize];
                let k = ops::pick(&mut rng, &u);
                let got = db.get_at(s, &k).unwrap();
                assert_eq!(
                    got,
                    m.get(&k, s.seq()),
                    "{ctx}: stale read: get_at({}) at {}",
                    show(&k),
                    s.seq()
                );
                mix(&got);
            }
            76..=79 => {
                let keys: Vec<Vec<u8>> = (0..8).map(|_| ops::pick(&mut rng, &u)).collect();
                check::multi_get(&db, &m, &keys, &ctx);
            }
            80..=82 => check::scan(&db, &m, At::latest(&db), b"m0", None, 20, &ctx),
            83..=85 => db.flush().unwrap(),
            86..=87 => db.compact().unwrap(),
            _ => {
                // A delayed fill.
                let k = ops::pick(&mut rng, &u);
                let s = visible(&db);
                let name = format!("D{delayed}");
                delayed += 1;
                gate.track(&name);
                let d = Arc::clone(&db);
                let g = Arc::clone(&gate);
                let n2 = name.clone();
                let k2 = k.clone();
                let h = spawn(&name, move || {
                    let v = d.get(&k2).unwrap();
                    g.done(&n2);
                    v
                });
                let parked = gate.next(&name);
                let extra = 1 + rng.below(20);
                for j in 0..extra {
                    let op = if rng.chance(1, 4) {
                        ops::range(&mut rng, &u, &m)
                    } else if rng.chance(1, 3) {
                        // Over the parked key.
                        Op::Range(k.clone(), ops::succ(&k))
                    } else {
                        Op::Put(k.clone(), ops::value(&mut rng, i * 100 + j))
                    };
                    write(&db, &mut m, &[op], false, &format!("{ctx}: delayed op {j}"));
                }
                if parked != Ev::Done {
                    gate.finish(&name);
                }
                let got = h.join().unwrap();
                assert_eq!(
                    got,
                    m.get(&k, s),
                    "{ctx}: the delayed reader's answer at its S = {s}"
                );
                mix(&got);
                let now = db.get(&k).unwrap();
                assert_eq!(
                    now,
                    m.get(&k, visible(&db)),
                    "{ctx}: stale read after a delayed fill of {}",
                    show(&k)
                );
                i += extra;
            }
        }
        i += 1;
    }
    for s in &snaps {
        check::full(&db, &m, At::snap(s), &ctx0);
    }
    check::full(&db, &m, At::latest(&db), &ctx0);
    gate.release();
    digest
}
