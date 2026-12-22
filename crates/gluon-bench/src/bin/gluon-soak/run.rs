//! `gluon-soak run`: writers, readers, a scanner and an operator on one
//! store with the shipped options, every read checked by the rule in
//! [`crate::model`], and a monitor that samples the store and the process.
//!
//! A wrong answer, an error or a dirty verify ends the process at once,
//! with the store as it is. What can only be judged over time is compared at
//! the end ([`trends`]).
//!
//! # What the end compares, and how
//!
//! The second window of the run (`--window`, an hour) with the last one:
//!
//! - **Memory:** the median resident size of the window's samples.
//! - **Descriptors and threads:** the smallest count of the window's samples,
//!   since checkpoints, iterators and verifies hold some for a while: a leak
//!   raises the smallest count, passing use does not. Descriptors are counted
//!   without those of the tables the store has loaded, whose number follows
//!   the data.
//! - **Disk:** the median of bytes on disk per byte of live keys and values.
//!   (The two are not subtracted: with compression the store can be smaller
//!   than its data.)
//! - **Write amplification:** bytes written per user byte within the window.
//! - **p99 latency** of each kind of operation within the window.
//!
//! The rest needs no comparison: memory shares against their limits in every
//! sample ([`shares`]), the longest write, and what is left once everything is released.

use std::fmt::Display;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, RwLock};
use std::time::{Duration, Instant};
use std::{io, thread};

use gluon_bench::LatencyHistogram;
use gluon_bench::process;
use gluon_storage::fs::{Fs, StdFs};
use gluon_storage::{Db, Error, IterOptions, Options, Snapshot};
use serde_json::json;

use crate::hook_fs::{Hook, HookFs, Step};
use crate::model::{
    Model, Rng, ScanError, Tracker, View, Violation, WRITERS, alive, check_all, check_iter,
    version_of,
};
use crate::{End, Opts};

/// Timed operations.
const OPS: [&str; 6] = ["write", "get", "multi_get", "get_at", "seek", "scan"];
const WRITE: usize = 0;
const GET: usize = 1;
const MULTI_GET: usize = 2;
const GET_AT: usize = 3;
const SEEK: usize = 4;
const SCAN: usize = 5;
type Hists = [LatencyHistogram; OPS.len()];

/// Worker threads: the writers, two readers, the scanner, the operator.
const READERS: usize = 2;
const WORKERS: usize = WRITERS + READERS + 2;
const SCANNER: usize = WRITERS + READERS;
const OPERATOR: usize = SCANNER + 1;
/// Snapshots held at once.
const HELD: usize = 3;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The limits, from the command line.
#[derive(Debug, Clone)]
struct Limits {
    write_rate: u64,
    max_disk: u64,
    min_free: u64,
    duration: Duration,
    read_rate: f64,
    operator_every: Duration,
    max_hold: Duration,
    sample: Duration,
    report: Duration,
    window: Duration,
    max_growth: f64,
    max_memory_growth: f64,
    max_slowdown: f64,
    p99_floor: Duration,
    max_wait: Duration,
    hang: Duration,
}

impl Limits {
    fn read(o: &Opts) -> Result<Limits, String> {
        Ok(Limits {
            write_rate: o.size("write-rate", "8M")?.max(1),
            max_disk: o.size("max-disk", "6900M")?,
            min_free: o.size("min-free", "512M")?,
            duration: o.time("duration", "4h")?,
            read_rate: o.number("read-rate", "2000")?.max(1.0),
            operator_every: o.time("operator-every", "45s")?,
            max_hold: o.time("max-hold", "2m")?,
            sample: o.time("sample", "1s")?.max(Duration::from_millis(10)),
            report: o.time("report", "60s")?,
            window: o.time("window", "1h")?,
            max_growth: o.number("max-growth", "5")?,
            max_memory_growth: o.number("max-memory-growth", o.text("max-growth", "5"))?,
            max_slowdown: o.number("max-slowdown", "25")?,
            p99_floor: o.time("p99-floor", "0s")?,
            max_wait: o.time("max-wait", "10s")?,
            hang: o.time("hang", "2m")?,
        })
    }
}

/// Counters of the store since the run began: those of closed opens, which
/// start at 0 again, plus the current one's.
#[derive(Debug, Clone, Copy, Default)]
struct Totals {
    user_bytes: u64,
    written: u64,
    flushes: u64,
    compactions: u64,
    stalls: u64,
    stall_ns: u64,
}

impl Totals {
    fn of(db: &Db) -> Totals {
        let s = db.stats();
        let c = s.background.compactions_total();
        let stalls = s.stalls.total();
        Totals {
            user_bytes: s.ops.user_bytes_written,
            written: s.background.log_bytes + s.background.flushes.bytes_written + c.bytes_written,
            flushes: s.background.flushes.count,
            compactions: c.count,
            stalls: stalls.count,
            stall_ns: stalls.time_ns,
        }
    }
    fn plus(self, o: Totals) -> Totals {
        Totals {
            user_bytes: self.user_bytes + o.user_bytes,
            written: self.written + o.written,
            flushes: self.flushes + o.flushes,
            compactions: self.compactions + o.compactions,
            stalls: self.stalls + o.stalls,
            stall_ns: self.stall_ns + o.stall_ns,
        }
    }
}

/// One sample of the monitor.
#[derive(Debug, Clone, Copy, Default)]
struct Sample {
    at: f64,
    rss: u64,
    /// Without those of loaded tables.
    fds: u64,
    threads: u64,
    disk: u64,
    live: u64,
    totals: Totals,
}

struct Shared {
    model: Model,
    tracker: Tracker,
    limits: Limits,
    store: PathBuf,
    checkpoint: PathBuf,
    seed: u64,
    /// `None` only while the operator reopens it.
    db: RwLock<Option<Db>>,
    /// Counts the opens: a snapshot is of one of them.
    epoch: AtomicU64,
    /// The operator asks the others to let go of the store.
    pause: AtomicBool,
    stop: AtomicBool,
    /// Why the run stopped early, for lack of space.
    no_room: Mutex<Option<String>>,
    began: Instant,
    /// When the load ended, as nanoseconds since `began`; 0 before.
    loaded_ns: AtomicU64,
    live: AtomicU64,
    closed: Mutex<Totals>,
    hists: [Mutex<Hists>; WORKERS],
    /// Since when each worker is in an operation, in nanoseconds since
    /// `began`; 0 between two.
    busy: [AtomicU64; WORKERS],
    ops: AtomicU64,
    checked: AtomicU64,
    over_budget: AtomicU64,
    behind_ms: [AtomicU64; WRITERS],
    disk: AtomicU64,
    held: AtomicUsize,
    /// Long readers of the store under way, and how many there have been:
    /// see [`shares`].
    long: AtomicU64,
    longs: AtomicU64,
    checkpoints: AtomicU64,
    verifies: AtomicU64,
    reopens: AtomicU64,
    plant: String,
    planted: AtomicBool,
}

impl Shared {
    fn now(&self) -> u64 {
        self.began.elapsed().as_nanos() as u64
    }
    /// Seconds since the load ended.
    fn elapsed(&self) -> f64 {
        let l = self.loaded_ns.load(Ordering::SeqCst);
        if l == 0 {
            0.0
        } else {
            (self.now() - l) as f64 / 1e9
        }
    }

    /// Ends the process, the store as it is. Only the first caller reports.
    fn die(&self, check: &str, detail: impl Display) -> ! {
        static FIRST: AtomicBool = AtomicBool::new(true);
        if !FIRST.swap(false, Ordering::SeqCst) {
            loop {
                thread::park();
            }
        }
        // No second look at the store here: it may hang.
        println!(
            "FAILED {check}: {detail}\nfailed {:.1} s after the load, seed {}, store kept in {}",
            self.elapsed(),
            self.seed,
            self.store.display()
        );
        std::process::exit(1)
    }

    fn store_error(&self, db: Option<&Db>, during: &str, e: &Error) -> ! {
        let cause = db.and_then(Db::background_error);
        let check = match (e, &cause) {
            (_, Some(_)) => "background error",
            (Error::Corruption(_), _) => "corruption",
            _ => "store error",
        };
        match cause {
            Some(c) => self.die(check, format!("{c} ({during} returned: {e})")),
            None => self.die(check, format!("{during}: {e}")),
        }
    }
    fn violation(&self, during: &str, v: &Violation) -> ! {
        self.die(v.check, format!("{} ({during})", v.detail))
    }
    fn scan_error(&self, db: &Db, during: &str, e: ScanError) -> ! {
        match e {
            ScanError::Store(e) => self.store_error(Some(db), during, &e),
            ScanError::Check(v) => self.violation(during, &v),
        }
    }

    /// Runs `f` on the open store, after any reopen under way. `None` once
    /// the run is over.
    fn with_db<T>(&self, f: impl FnOnce(&Db) -> T) -> Option<T> {
        while self.pause.load(Ordering::SeqCst) {
            thread::sleep(Duration::from_micros(200));
        }
        let g = self.db.read().unwrap_or_else(PoisonError::into_inner);
        if self.stop.load(Ordering::SeqCst) {
            return None;
        }
        g.as_ref().map(f)
    }

    fn timed<T>(&self, worker: usize, op: usize, f: impl FnOnce() -> T) -> T {
        let t0 = self.now().max(1);
        self.busy[worker].store(t0, Ordering::SeqCst);
        if self.plants("slow-reads") && op == GET && self.late() && t0.is_multiple_of(10) {
            thread::sleep(Duration::from_millis(3));
        }
        let r = f();
        let t = self.now() - t0;
        self.busy[worker].store(0, Ordering::SeqCst);
        if self.loaded_ns.load(Ordering::Relaxed) > 0 {
            lock(&self.hists[worker])[op].record(t);
            self.ops.fetch_add(1, Ordering::Relaxed);
        }
        r
    }

    /// Runs `f`, which holds an iterator or a verify of the store.
    fn long<T>(&self, f: impl FnOnce() -> T) -> T {
        self.longs.fetch_add(1, Ordering::SeqCst);
        self.long.fetch_add(1, Ordering::SeqCst);
        let r = f();
        self.long.fetch_sub(1, Ordering::SeqCst);
        r
    }

    fn over(&self) -> bool {
        self.stop.load(Ordering::SeqCst)
    }
    /// Sleeps, but not past the end of the run.
    fn nap(&self, t: Duration) {
        let end = Instant::now() + t;
        while !self.over() {
            let left = end.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return;
            }
            thread::sleep(left.min(Duration::from_millis(20)));
        }
    }

    // Planted faults (the tool's tests).
    fn plants(&self, name: &str) -> bool {
        self.plant == name
    }
    /// True once, after the load.
    fn plant_once(&self, name: &str) -> bool {
        self.plants(name) && self.elapsed() > 0.2 && !self.planted.swap(true, Ordering::SeqCst)
    }
    /// True for one in 20, after the load. Repeated, as the next write of the
    /// same key heals the fault.
    fn plant_some(&self, name: &str, n: u32) -> bool {
        self.plants(name) && self.elapsed() > 0.2 && n.is_multiple_of(20)
    }
    /// In the last window.
    fn late(&self) -> bool {
        self.elapsed() > (self.limits.duration.saturating_sub(self.limits.window)).as_secs_f64()
    }
}

/// The planted failure of a flush.
struct FailTables(AtomicBool);
impl Hook for FailTables {
    fn at(&self, s: Step) -> io::Result<()> {
        if self.0.load(Ordering::SeqCst) && (s.op, s.on, s.after) == ("create", "table", false) {
            return Err(io::Error::other("planted"));
        }
        Ok(())
    }
}

pub fn run(o: &Opts) -> Result<End, String> {
    let limits = Limits::read(o)?;
    let model = Model::new(o.seed, o.size("live", "1536M")?);
    let store = o.dir.join("store");
    let hook = Arc::new(FailTables(AtomicBool::new(false)));
    let fs: Arc<dyn Fs> = if o.plant == "failed-flush" {
        Arc::new(HookFs::new(Arc::clone(&hook) as Arc<dyn Hook>))
    } else {
        Arc::new(StdFs)
    };
    // What the process holds without a store: what it must hold again at the
    // end.
    let empty = (process::open_fds(), process::thread_count());
    let db = Db::open(Arc::clone(&fs), &store, Options::default()).map_err(|e| e.to_string())?;
    println!(
        "{} keys, compression {:?}",
        model.keys(),
        db.compression_mode()
    );
    let s = Shared {
        tracker: Tracker::new(model.keys()),
        model,
        limits,
        store,
        checkpoint: o.dir.join("checkpoint"),
        seed: o.seed,
        db: RwLock::new(Some(db)),
        epoch: AtomicU64::new(0),
        pause: AtomicBool::new(false),
        stop: AtomicBool::new(false),
        no_room: Mutex::new(None),
        began: Instant::now(),
        loaded_ns: AtomicU64::new(0),
        live: AtomicU64::new(0),
        closed: Mutex::new(Totals::default()),
        hists: std::array::from_fn(|_| Mutex::new(Hists::default())),
        busy: Default::default(),
        ops: AtomicU64::new(0),
        checked: AtomicU64::new(0),
        over_budget: AtomicU64::new(0),
        behind_ms: Default::default(),
        disk: AtomicU64::new(0),
        held: AtomicUsize::new(0),
        long: AtomicU64::new(0),
        longs: AtomicU64::new(0),
        checkpoints: AtomicU64::new(0),
        verifies: AtomicU64::new(0),
        reopens: AtomicU64::new(0),
        plant: o.plant.clone(),
        planted: AtomicBool::new(false),
    };
    let s = &s;
    let mut failed = Vec::new();
    thread::scope(|t| {
        let monitor = t.spawn(|| monitor(s));
        let load: Vec<_> = (0..WRITERS)
            .map(|w| t.spawn(move || writer(s, w, 1..=s.model.load_ops())))
            .collect();
        for h in load {
            join(s, h);
        }
        s.loaded_ns.store(s.now(), Ordering::SeqCst);
        println!(
            "loaded {} live bytes in {:.1?}",
            s.live.load(Ordering::SeqCst),
            s.began.elapsed()
        );
        let mut work = Vec::new();
        for w in 0..WRITERS {
            work.push(t.spawn(move || writer(s, w, s.model.load_ops() + 1..=u32::MAX)));
        }
        for r in 0..READERS {
            work.push(t.spawn(move || reader(s, WRITERS + r)));
        }
        work.push(t.spawn(|| scanner(s)));
        let (hook, fs) = (&hook, &fs);
        work.push(t.spawn(move || operator(s, fs, hook)));
        for h in work {
            join(s, h);
        }
        failed = join(s, monitor);
    });
    if let Some(why) = lock(&s.no_room).take() {
        return Ok(End::NoSpace(why));
    }
    // The monitor is gone: a last step that hangs is found here.
    let (done, wait) = std::sync::mpsc::channel::<()>();
    let watch = s.limits.hang * 5;
    thread::scope(|t| {
        t.spawn(move || {
            if wait.recv_timeout(watch) == Err(std::sync::mpsc::RecvTimeoutError::Timeout) {
                s.die(
                    "hang",
                    format!("the last compaction and checks take over {watch:?}"),
                );
            }
        });
        release(s, &mut failed);
        drop(done);
    });
    closed(s, empty, &mut failed);
    Ok(if failed.is_empty() {
        End::Passed
    } else {
        End::Failed(failed)
    })
}

/// The result of a thread; a panic in it is a failure of the run.
fn join<T>(s: &Shared, h: thread::ScopedJoinHandle<'_, T>) -> T {
    h.join()
        .unwrap_or_else(|_| s.die("tool", "a thread of the tool panicked"))
}

// ---------------------------------------------------------------------------
// Workers

fn writer(s: &Shared, w: usize, ops: std::ops::RangeInclusive<u32>) {
    let loading = *ops.start() == 1;
    // The load is quicker, but not flat out either.
    let rate = s.limits.write_rate as f64 / WRITERS as f64 * if loading { 16.0 } else { 1.0 };
    // When the next write is due.
    let mut due = Instant::now();
    for n in ops {
        let op = s.model.op(w, n);
        let effects = s.model.effects(w, &op);
        let mut bytes = 0u64;
        let mut live = 0i64;
        for &(g, set) in &effects {
            let klen = s.model.key(g).len();
            let was = s.tracker.started(g);
            if alive(was) {
                live -= (klen + s.model.size(g, version_of(was))) as i64;
            }
            if set {
                let size = klen + s.model.size(g, n);
                live += size as i64;
                bytes += size as u64;
            }
        }
        let now = Instant::now();
        if due > now {
            s.nap(due - now);
        } else if !loading {
            // Behind its rate: how far, and at most two seconds to make up.
            let behind = now - due;
            s.behind_ms[w].fetch_max(behind.as_millis() as u64, Ordering::Relaxed);
            due = due.max(now.checked_sub(Duration::from_secs(2)).unwrap_or(now));
        }
        due += Duration::from_secs_f64(bytes.max(100) as f64 / rate);
        if s.pause.load(Ordering::SeqCst) {
            // The pause is not the store's delay.
            while s.pause.load(Ordering::SeqCst) {
                thread::sleep(Duration::from_micros(200));
            }
            due = Instant::now();
        }
        let done = s.with_db(|db| {
            // Planted: a write that is acknowledged but never made, a value
            // written that no write started, half a batch, a write that is
            // missing though later ones are there.
            let put = matches!(op, crate::model::Op::Put(_)) && s.model.size(effects[0].0, n) >= 24;
            let whole = matches!(op, crate::model::Op::Quad { del: false, .. });
            let skip = put && s.plant_some("dropped-write", n);
            let gap = put && s.plant_some("gap", n);
            let torn = whole && s.plant_some("torn-batch", n);
            let undone = matches!(op, crate::model::Op::Delete(_))
                && alive(s.tracker.started(effects[0].0))
                && s.model
                    .size(effects[0].0, version_of(s.tracker.started(effects[0].0)))
                    >= 24
                && s.plant_some("dropped-delete", n);
            let early = put && s.plant_some("unknown-write", n);
            for (at, &(g, set)) in effects.iter().enumerate() {
                if !(early || torn && at == 3) {
                    s.tracker.start(g, n, set);
                }
            }
            if !(skip || gap || undone) {
                let r = s.timed(w, WRITE, || {
                    if s.plant_once("slow-write") {
                        thread::sleep(s.limits.max_wait + Duration::from_millis(50));
                    }
                    if s.plant_once("hang") {
                        thread::sleep(Duration::from_secs(3600));
                    }
                    s.model.apply(db, w, n, &op, false, |at| !(torn && at == 3))
                });
                if let Err(e) = r {
                    s.store_error(Some(db), "a write", &e);
                }
            }
            if early {
                // The scans find it, though nothing says it exists.
                return;
            }
            for (at, &(g, _)) in effects.iter().enumerate() {
                if !(gap || torn && at == 3) {
                    s.tracker.raise(g, n);
                }
            }
        });
        if done.is_none() {
            return;
        }
        if live >= 0 {
            s.live.fetch_add(live as u64, Ordering::SeqCst);
        } else {
            s.live.fetch_sub(live.unsigned_abs(), Ordering::SeqCst);
        }
    }
}

fn any_key(m: &Model, r: &mut Rng) -> u32 {
    r.below32(WRITERS as u32) * m.per_writer + m.pick(r)
}

/// Paces a worker to `rate` operations a second, without making up for more
/// than a tenth of a second.
struct Pace {
    due: Instant,
    each: Duration,
}

impl Pace {
    fn new(rate: f64) -> Pace {
        Pace {
            due: Instant::now(),
            each: Duration::from_secs_f64(1.0 / rate),
        }
    }
    fn wait(&mut self, s: &Shared) {
        let now = Instant::now();
        self.due =
            (self.due + self.each).max(now.checked_sub(Duration::from_millis(100)).unwrap_or(now));
        // Short sleeps cost more than they are worth.
        if self.due > now + Duration::from_millis(2) {
            s.nap(self.due - now);
        }
    }
}

fn reader(s: &Shared, me: usize) {
    let m = &s.model;
    let mut rng = Rng::derive(s.seed, 100 + me as u64);
    let mut view = View::with_room(m);
    let mut pace = Pace::new(s.limits.read_rate);
    while !s.over() {
        pace.wait(s);
        let g = any_key(m, &mut rng);
        let kind = rng.below(100);
        let ok = s.with_db(|db| {
            let fail = |e: &Error| -> ! { s.store_error(Some(db), "a read", e) };
            match kind {
                0..70 => {
                    let lo = s.tracker.floor(g);
                    let mut v = match s.timed(me, GET, || db.get(&m.key(g))) {
                        Ok(v) => v,
                        Err(e) => fail(&e),
                    };
                    if let Some(b) = v.as_mut().filter(|b| b.len() > 100)
                        && s.plant_once("wrong-byte")
                    {
                        b[77] ^= 1;
                    }
                    if let Err(v) = s.tracker.check_read(m, g, lo, v.as_deref()) {
                        s.violation("get", &v);
                    }
                }
                70..75 => {
                    // A key next to a real one that nobody ever wrote.
                    let mut k = m.key(g);
                    k.push(b'!');
                    match s.timed(me, GET, || db.get(&k)) {
                        Ok(None) => {}
                        Ok(Some(_)) => s.die("unknown key", String::from_utf8_lossy(&k)),
                        Err(e) => fail(&e),
                    }
                }
                75..90 => {
                    // One view of a group of four, and three keys more.
                    let q = g / 16 * 16..g / 16 * 16 + 4;
                    let more = [any_key(m, &mut rng), any_key(m, &mut rng), g];
                    let floors = more.map(|g| s.tracker.floor(g));
                    let keys: Vec<Vec<u8>> = q.clone().chain(more).map(|g| m.key(g)).collect();
                    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
                    let r = view.take(&s.tracker, q.clone(), false, || {
                        s.timed(me, MULTI_GET, || db.multi_get(&refs))
                    });
                    let values = match r {
                        Ok(v) if v.len() == refs.len() => v,
                        Ok(v) => s.die("order", format!("{} answers from multi_get", v.len())),
                        Err(e) => fail(&e),
                    };
                    if let Err(v) = group(s, &mut view, q, &keys, &values) {
                        s.violation("multi_get", &v);
                    }
                    for (i, &g) in more.iter().enumerate() {
                        let v = values[4 + i].as_deref();
                        if let Err(v) = s.tracker.check_read(m, g, floors[i], v) {
                            s.violation("multi_get", &v);
                        }
                    }
                }
                _ => {
                    let q = g / 16 * 16..g / 16 * 16 + 4;
                    let snap = view.take(&s.tracker, q.clone(), true, || db.snapshot());
                    // Twice: a snapshot does not change its answers.
                    for _ in 0..2 {
                        let keys: Vec<Vec<u8>> = q.clone().map(|g| m.key(g)).collect();
                        let values: Vec<_> = keys
                            .iter()
                            .map(|k| match s.timed(me, GET_AT, || db.get_at(&snap, k)) {
                                Ok(v) => v,
                                Err(e) => fail(&e),
                            })
                            .collect();
                        if let Err(v) = group(s, &mut view, q.clone(), &keys, &values) {
                            s.violation("get_at", &v);
                        }
                    }
                }
            }
            s.checked.fetch_add(1, Ordering::Relaxed);
        });
        if ok.is_none() {
            return;
        }
    }
}

/// Four point reads of one view, checked as a scan of the four keys is.
fn group(
    s: &Shared,
    view: &mut View,
    q: std::ops::Range<u32>,
    keys: &[Vec<u8>],
    values: &[Option<Vec<u8>>],
) -> Result<u64, Violation> {
    view.check(&s.model, Some(&s.tracker), q, true, |item| {
        for (k, v) in keys.iter().zip(values).take(4) {
            if let Some(v) = v {
                item(k, v)?;
            }
        }
        Ok(())
    })
}

/// A snapshot held for a while, and what it has shown.
struct Held {
    snap: Option<Snapshot>,
    epoch: u64,
    until: Instant,
    view: View,
    /// The first part read, read again before the snapshot goes.
    first: Option<std::ops::Range<u32>>,
}

/// A part of the keys: whole groups of four, 64 to 8,192 keys.
fn some_part(m: &Model, r: &mut Rng) -> std::ops::Range<u32> {
    let len = (r.log_uniform(64.0, 8192.0) as u32 / 4 * 4).min(m.keys());
    let start = r.below32((m.keys() - len) / 4 + 1) * 4;
    start..start + len
}

fn scanner(s: &Shared) {
    let m = &s.model;
    let mut rng = Rng::derive(s.seed, 200);
    let mut held: Vec<Held> = (0..HELD)
        .map(|_| Held {
            snap: None,
            epoch: 0,
            until: Instant::now(),
            view: View::with_room(m),
            first: None,
        })
        .collect();
    let mut own = View::with_room(m);
    let mut pace = Pace::new(20.0);
    while !s.over() {
        pace.wait(s);
        if s.pause.load(Ordering::SeqCst) {
            for h in &mut held {
                h.snap = None;
            }
        }
        let slot = rng.below(HELD as u64 + 2) as usize;
        let forward = rng.permille(500);
        let part = some_part(m, &mut rng);
        let turn = rng.permille(500).then(|| rng.below(64));
        let hold = Duration::from_secs_f64(
            rng.log_uniform(0.005, s.limits.max_hold.as_secs_f64().max(0.006)),
        );
        let ok = s.with_db(|db| {
            let epoch = s.epoch.load(Ordering::SeqCst);
            for h in held.iter_mut().filter(|h| h.epoch != epoch) {
                h.snap = None;
            }
            let Some(h) = held.get_mut(slot) else {
                return s.long(|| own_view(s, db, &mut own, part, forward, turn, &mut rng));
            };
            let Some(snap) = &h.snap else {
                h.snap = Some(h.view.take(&s.tracker, 0..m.keys(), true, || db.snapshot()));
                h.epoch = epoch;
                h.until = Instant::now() + hold;
                h.first = None;
                return;
            };
            let last = Instant::now() >= h.until;
            let part = match &h.first {
                Some(f) if last => f.clone(),
                Some(_) => part,
                None => h.first.insert(part).clone(),
            };
            if s.plant_once("moved-snapshot") {
                // Planted: from here on it reads at a later moment.
                s.nap(Duration::from_millis(500));
                h.snap = Some(db.snapshot());
                h.first = Some(0..m.keys());
                return;
            }
            s.long(|| scan(s, db, &mut h.view, Some(snap), part, forward, turn));
            if last {
                h.snap = None;
            }
        });
        s.held.store(
            held.iter().filter(|h| h.snap.is_some()).count(),
            Ordering::Relaxed,
        );
        if ok.is_none() {
            break;
        }
    }
    if s.plants("leaked-snapshot") {
        s.with_leak(|db| std::mem::forget(db.snapshot()));
    }
}

impl Shared {
    /// Planted leaks, on the store that is open at the end.
    fn with_leak(&self, f: impl FnOnce(&Db)) {
        let g = self.db.read().unwrap_or_else(PoisonError::into_inner);
        if let Some(db) = g.as_ref() {
            f(db);
        }
    }
}

/// A scan at a snapshot, one iterator for the part.
fn scan(
    s: &Shared,
    db: &Db,
    view: &mut View,
    snap: Option<&Snapshot>,
    part: std::ops::Range<u32>,
    forward: bool,
    turn: Option<u64>,
) {
    let m = &s.model;
    let (lower, upper) = (
        m.key(part.start),
        (part.end < m.keys()).then(|| m.key(part.end)),
    );
    let mut o = IterOptions::default().lower_bound(&lower);
    if let Some(u) = &upper {
        o = o.upper_bound(u);
    }
    if let Some(snap) = snap {
        o = o.snapshot(snap);
    }
    // The first positioning on its own: a seek.
    let mut it = match s.timed(SCANNER, SEEK, || {
        let mut it = db.iter(o)?;
        it.seek(&lower)?;
        Ok(it)
    }) {
        Ok(it) => it,
        Err(e) => return refused(s, db, &e),
    };
    let r = s.timed(SCANNER, SCAN, || {
        check_iter(
            m,
            Some(&s.tracker),
            view,
            &mut it,
            part,
            forward,
            turn,
            || {},
        )
    });
    match r {
        Ok(n) => {
            s.checked.fetch_add(n, Ordering::Relaxed);
        }
        Err(e) => s.scan_error(db, if forward { "scan" } else { "reverse scan" }, e),
    }
}

/// `Db::iter` may refuse for lack of memory, as documented; nothing else.
fn refused(s: &Shared, db: &Db, e: &Error) {
    if matches!(e, Error::OverBudget(_)) {
        s.over_budget.fetch_add(1, Ordering::Relaxed);
    } else {
        s.store_error(Some(db), "opening an iterator", e);
    }
}

/// An iterator with no snapshot: its view is of the moment it was made. Now
/// and then a slow one, which holds the tables it reads.
fn own_view(
    s: &Shared,
    db: &Db,
    view: &mut View,
    part: std::ops::Range<u32>,
    forward: bool,
    turn: Option<u64>,
    rng: &mut Rng,
) {
    let m = &s.model;
    let (lower, upper) = (
        m.key(part.start),
        (part.end < m.keys()).then(|| m.key(part.end)),
    );
    let mut o = IterOptions::default().lower_bound(&lower);
    if let Some(u) = &upper {
        o = o.upper_bound(u);
    }
    let it = view.take(&s.tracker, part.clone(), false, || db.iter(o));
    let mut it = match it {
        Ok(it) => it,
        Err(e) => return refused(s, db, &e),
    };
    let slow = rng.permille(50);
    let until = Instant::now() + Duration::from_secs_f64(rng.log_uniform(0.05, 3.0));
    let r = check_iter(
        m,
        Some(&s.tracker),
        view,
        &mut it,
        part,
        forward,
        turn,
        || {
            if slow && Instant::now() < until && !s.pause.load(Ordering::SeqCst) {
                s.nap(Duration::from_millis(5));
            }
        },
    );
    match r {
        Ok(n) => {
            s.checked.fetch_add(n, Ordering::Relaxed);
        }
        Err(e) => s.scan_error(db, "iterator", e),
    }
}

// ---------------------------------------------------------------------------
// The operator

fn operator(s: &Shared, fs: &Arc<dyn Fs>, hook: &FailTables) {
    let mut rng = Rng::derive(s.seed, 300);
    let mut view = View::with_room(&s.model);
    let mut left: Vec<u32> = Vec::new();
    while !s.over() {
        match s.plant.as_str() {
            // Planted, each checked at the operator's next step.
            "table-bit" | "table-bit-read" | "lost-file" | "checkpoint" => {}
            "rewriting" => {
                // Planted, in the last window: the same data merged again
                // and again.
                s.nap(Duration::from_millis(100));
                if s.late() {
                    s.with_db(|db| {
                        if let Err(e) = db.compact_all() {
                            s.store_error(Some(db), "compaction", &e);
                        }
                    });
                }
                continue;
            }
            "failed-flush" => {
                s.nap(Duration::from_millis(300));
                hook.0.store(true, Ordering::SeqCst);
                s.with_db(|db| {
                    // The writers or the monitor see it first, or this.
                    if let Err(e) = db.flush() {
                        s.store_error(Some(db), "flush", &e);
                    }
                });
            }
            _ => {
                let mean = s.limits.operator_every.as_secs_f64();
                s.nap(Duration::from_secs_f64(
                    rng.log_uniform(mean / 3.0, mean * 2.0),
                ));
            }
        }
        if s.over() {
            break;
        }
        // Each of the three once per round, in a random order.
        if left.is_empty() {
            left = vec![0, 1, 2];
        }
        let what = match s.plant.as_str() {
            "checkpoint" => 0,
            "table-bit" => 1,
            "table-bit-read" | "lost-file" => 2,
            _ => left.swap_remove(rng.below(left.len() as u64) as usize),
        };
        s.busy[OPERATOR].store(s.now().max(1), Ordering::SeqCst);
        match what {
            0 => checkpoint(s, fs, &mut view, &mut rng),
            1 if s.plants("table-bit") => {
                // Planted, with nobody else reading: verify has to find it.
                s.pause.store(true, Ordering::SeqCst);
                let g = s.db.write().unwrap_or_else(PoisonError::into_inner);
                if let Some(db) = g.as_ref() {
                    let r = db.flush().map_err(io::Error::other);
                    if let Err(e) = r.and_then(|()| crate::flip_table_bit(&s.store)) {
                        s.die("tool", e);
                    }
                    verify(s, db, "the store");
                }
                drop(g);
                s.pause.store(false, Ordering::SeqCst);
            }
            1 => {
                s.with_db(|db| {
                    verify(s, db, "the store");
                    s.verifies.fetch_add(1, Ordering::SeqCst);
                });
            }
            _ => reopen(s, fs, &mut view, &mut rng),
        }
        s.busy[OPERATOR].store(0, Ordering::SeqCst);
    }
    if s.plants("leaked-table") {
        // Planted: a pin of the tables that never goes.
        s.with_leak(|db| {
            let _ = db.flush();
            std::mem::forget(db.pin_version());
        });
    }
}

/// `Db::verify` finds nothing, and no file was ever set aside: nothing here
/// gives the store a reason to.
fn verify(s: &Shared, db: &Db, what: &str) {
    match s.long(|| db.verify()) {
        Err(e) => s.store_error(Some(db), "verify", &e),
        Ok(r) if !r.is_clean() => s.die(
            "dirty verify",
            format!(
                "{} problems in {what}, first {:?}",
                r.problems_total,
                r.problems.first()
            ),
        ),
        Ok(r) if !r.bad.is_empty() => s.die("dirty verify", format!("bad tables {:?}", r.bad)),
        Ok(r) if !r.lost.is_empty() => s.die("lost files", format!("{:?} in {what}", r.lost)),
        Ok(_) => {}
    }
}

fn checkpoint(s: &Shared, fs: &Arc<dyn Fs>, view: &mut View, rng: &mut Rng) {
    // It keeps what the store drops: only with room for a second store.
    let disk = s.disk.load(Ordering::Relaxed);
    if disk > s.limits.max_disk * 7 / 10 {
        println!("checkpoint skipped at {disk} bytes on disk");
        return;
    }
    let m = &s.model;
    let made = s.with_db(|db| {
        // The copy holds every write acknowledged before the call and is of
        // one moment before its return: a view like any other.
        let r = view.take(&s.tracker, 0..m.keys(), false, || {
            db.checkpoint(&s.checkpoint)
        });
        if let Err(e) = r {
            s.store_error(Some(db), "checkpoint", &e);
        }
    });
    if made.is_none() {
        return;
    }
    if s.plants("checkpoint") {
        // Planted: a copy that lacks one key.
        let db = Db::open(Arc::clone(fs), &s.checkpoint, Options::default());
        let r = db.and_then(|db| {
            let g = (0..m.keys()).find(|&g| {
                !m.whole(g)
                    && db
                        .get(&m.key(g))
                        .is_ok_and(|v| v.is_some_and(|v| v.len() > 24))
            });
            db.delete(&m.key(g.unwrap_or(0)))?;
            db.close()
        });
        if let Err(e) = r {
            s.die("tool", e);
        }
    }
    let mut o = Options::default();
    o.read_only = rng.permille(500);
    let copy = match Db::open(Arc::clone(fs), &s.checkpoint, o) {
        Ok(db) => db,
        Err(e) => s.die("checkpoint differs", format!("it does not open: {e}")),
    };
    match check_all(m, view, &copy, rng.permille(500)) {
        Ok(n) => {
            s.checked.fetch_add(n, Ordering::Relaxed);
        }
        Err(ScanError::Check(v)) => s.die("checkpoint differs", v),
        Err(ScanError::Store(e)) => s.store_error(Some(&copy), "reading the checkpoint", &e),
    }
    verify(s, &copy, "the checkpoint");
    if let Err(e) = copy.close() {
        s.die("store error", format!("closing the checkpoint: {e}"));
    }
    s.checkpoints.fetch_add(1, Ordering::SeqCst);
    // Kept a while beside the store, which goes on changing.
    s.nap(Duration::from_secs_f64(rng.log_uniform(0.1, 10.0)));
    if let Err(e) = std::fs::remove_dir_all(&s.checkpoint) {
        s.die("tool", format!("removing the checkpoint: {e}"));
    }
}

/// Closes the store (or drops it, which syncs nothing but loses nothing
/// either) and opens it again with nobody else using it; then every key is
/// exactly what its writer last made of it.
fn reopen(s: &Shared, fs: &Arc<dyn Fs>, view: &mut View, rng: &mut Rng) {
    s.pause.store(true, Ordering::SeqCst);
    let mut g = s.db.write().unwrap_or_else(PoisonError::into_inner);
    let Some(db) = g.take() else {
        s.die("tool", "no store to reopen");
    };
    if let Some(e) = db.background_error() {
        s.die("background error", e);
    }
    let t = Totals::of(&db);
    {
        let mut c = lock(&s.closed);
        *c = c.plus(t);
    }
    if s.plants("table-bit-read")
        && let Err(e) = db.flush()
    {
        s.die("tool", e);
    }
    if s.plants("lost-file") {
        // Planted: a file the next open cannot explain.
        let r = db.flush().map_err(io::Error::other).and_then(|()| {
            let any = std::fs::read_dir(&s.store)?
                .flatten()
                .map(|e| e.path())
                .find(|p| p.extension().is_some_and(|x| x == "gtb"))
                .ok_or(io::ErrorKind::NotFound)?;
            std::fs::copy(any, s.store.join("00000000000ffff0.gtb"))
        });
        if let Err(e) = r {
            s.die("tool", e);
        }
    }
    if rng.permille(500) {
        if let Err(e) = db.close() {
            s.die("store error", format!("close: {e}"));
        }
    } else {
        drop(db);
    }
    if s.plants("table-bit-read")
        && let Err(e) = crate::flip_table_bit(&s.store)
    {
        s.die("tool", e);
    }
    let db = match Db::open(Arc::clone(fs), &s.store, Options::default()) {
        Ok(db) => db,
        Err(e) => s.store_error(None, "open", &e),
    };
    let r = db.recovery_report();
    if !r.lost_files.is_empty() || !r.damaged_wal.is_empty() {
        s.die(
            "lost files",
            format!("the open set aside {:?} {:?}", r.lost_files, r.damaged_wal),
        );
    }
    exact(s, view, &db, rng.permille(500), "after a reopen");
    *g = Some(db);
    s.epoch.fetch_add(1, Ordering::SeqCst);
    s.reopens.fetch_add(1, Ordering::SeqCst);
    drop(g);
    s.pause.store(false, Ordering::SeqCst);
}

/// With no write under way the two bounds of every key are one.
fn exact(s: &Shared, view: &mut View, db: &Db, forward: bool, when: &str) {
    let m = &s.model;
    view.take(&s.tracker, 0..m.keys(), false, || ());
    match check_all(m, view, db, forward) {
        Ok(n) => {
            s.checked.fetch_add(n, Ordering::Relaxed);
        }
        Err(e) => s.scan_error(db, when, e),
    }
}

// ---------------------------------------------------------------------------
// The monitor

/// Samples until the end of the run, which it calls. Returns what failed
/// over time.
fn monitor(s: &Shared) -> Vec<String> {
    let l = &s.limits;
    let mut failed: Vec<String> = Vec::new();
    // Room for every sample, touched, so that the samples do not look like
    // a leak.
    let room = (l.duration.as_secs_f64() / l.sample.as_secs_f64()) as usize + 64;
    let mut samples = vec![
        Sample {
            at: 1.0,
            ..Sample::default()
        };
        room
    ];
    samples.clear();
    let w = l.window.as_secs_f64();
    let end = l.duration.as_secs_f64();
    let (mut minute, mut all) = (Hists::default(), Hists::default());
    let (mut second, mut last) = (Hists::default(), Hists::default());
    let mut leaks: Vec<Vec<u8>> = Vec::new();
    let mut files: Vec<std::fs::File> = Vec::new();
    let mut reported = 0.0;
    let mut before = (
        Totals::default(),
        0u64,
        process::cpu_time_ns(),
        Instant::now(),
    );
    let mut over_share: Option<String> = None;
    loop {
        thread::sleep(l.sample);
        for (i, b) in s.busy.iter().enumerate() {
            let since = b.load(Ordering::SeqCst);
            let busy = Duration::from_nanos(s.now().saturating_sub(since));
            if since > 0 && busy > l.hang {
                s.die(
                    "hang",
                    format!("worker {i} is in one operation for {busy:.1?}"),
                );
            }
        }
        let dir = s.store.parent().unwrap_or(Path::new("."));
        if let Some(why) = crate::no_room(dir, l.max_disk, l.min_free) {
            *lock(&s.no_room) = Some(why);
            s.stop.store(true, Ordering::SeqCst);
            return failed;
        }
        let disk = crate::disk_bytes(dir);
        s.disk.store(disk, Ordering::Relaxed);
        if s.elapsed() == 0.0 {
            continue;
        }
        match s.plant.as_str() {
            "leaked-memory" => leaks.push(vec![1; 8 << 20]),
            "leaked-descriptor" => files.extend(std::fs::File::open("/dev/null")),
            "leaked-thread" => drop(thread::spawn(|| thread::sleep(Duration::from_secs(3600)))),
            "leaked-disk" => {
                let name = s.store.join(format!("junk-{}", samples.len()));
                let _ = std::fs::write(name, vec![7u8; 8 << 20]);
            }
            _ => {}
        }
        // Skipped while the store is closed.
        let sample = {
            let Ok(g) = s.db.try_read() else { continue };
            let Some(db) = g.as_ref() else { continue };
            if let Some(e) = db.background_error() {
                s.die("background error", e);
            }
            if let Some(b) = db.bad_tables().first() {
                s.die(
                    "corruption",
                    format!("table {:016x}: {}", b.number, b.error),
                );
            }
            if let Some(why) = shares(s, db) {
                over_share.get_or_insert(why);
            }
            let loaded = || -> u64 {
                db.stats()
                    .levels
                    .iter()
                    .map(|l| l.tables - l.tables_not_loaded)
                    .sum()
            };
            // Counted again if a table came or went meanwhile.
            let mut fds = 0;
            for _ in 0..20 {
                let a = loaded();
                fds = process::open_fds().unwrap_or(0).saturating_sub(a);
                if loaded() == a {
                    break;
                }
            }
            Sample {
                at: s.elapsed(),
                rss: process::resident_bytes().unwrap_or(0),
                fds,
                threads: process::thread_count().unwrap_or(0),
                disk,
                live: s.live.load(Ordering::SeqCst),
                totals: lock(&s.closed).plus(Totals::of(db)),
            }
        };
        if samples.is_empty() {
            // The first line of JSON begins where the load ended.
            before = (sample.totals, 0, process::cpu_time_ns(), Instant::now());
        }
        if samples.len() < room {
            samples.push(sample);
        }
        let mut now = Hists::default();
        for h in &s.hists {
            for (into, from) in now.iter_mut().zip(lock(h).iter_mut()) {
                into.merge(&std::mem::take(from));
            }
        }
        for (i, h) in now.iter().enumerate() {
            minute[i].merge(h);
            all[i].merge(h);
            if (w..2.0 * w).contains(&sample.at) {
                second[i].merge(h);
            }
            if sample.at >= end - w {
                last[i].merge(h);
            }
        }
        let over = sample.at >= end;
        if sample.at - reported >= l.report.as_secs_f64() || over {
            reported = sample.at;
            report(s, &sample, &minute, &mut before);
            minute = Hists::default();
        }
        if over {
            break;
        }
    }
    s.stop.store(true, Ordering::SeqCst);
    failed.extend(over_share);
    let wait = Duration::from_nanos(all[WRITE].value_at_quantile(1.0));
    if wait > l.max_wait {
        failed.push(format!(
            "long write: one took {wait:.1?}, --max-wait is {:?}",
            l.max_wait
        ));
    }
    if end >= 3.0 * w {
        failed.extend(trends(&samples, &second, &last, l));
    } else {
        println!("no comparison over time: the run is shorter than three windows of {w} s");
    }
    println!("{}", json!({"whole_run": latencies(&all)}));
    failed
}

/// A share of the memory budget that holds more than its limit.
///
/// One excess is legal: a memtable that an iterator (or a verify) still
/// reads after its flush is charged to the metadata share, whatever that
/// has left (`budget.rs`, "Reader-held bytes"). `Db::iter` refuses once
/// these bytes reach the memtables' share, which keeps them below twice that
/// share (slice 048a, P4). So metadata has that much more while such a reader
/// lives, and its own limit when there was none for a tenth of a second (a
/// point read holds a memtable too, for microseconds).
fn shares(s: &Shared, db: &Db) -> Option<String> {
    let longs = s.longs.load(Ordering::SeqCst);
    let mut u = db.memory_usage();
    let mut held = 0;
    if u.metadata.live > u.metadata.limit {
        held = 2 * u.memtables.limit;
        if s.long.load(Ordering::SeqCst) == 0 {
            thread::sleep(Duration::from_millis(100));
            u = db.memory_usage();
            if s.longs.load(Ordering::SeqCst) == longs {
                held = 0;
            }
        }
    }
    let extra = |name: &str| {
        if s.plants(name) { u.memtables.limit } else { 0 }
    };
    [
        (
            "memtables",
            u.memtables.live + extra("over-share"),
            u.memtables.limit,
        ),
        ("block cache", u.block_cache.live, u.block_cache.limit),
        ("background", u.background.live, u.background.limit),
        ("decoder pool", u.decoder_pool.live, u.decoder_pool.limit),
        (
            "metadata",
            u.metadata.live + 3 * extra("over-metadata"),
            u.metadata.limit + held,
        ),
    ]
    .into_iter()
    .find(|(_, live, limit)| live > limit)
    .map(|(name, live, limit)| {
        format!(
            "memory share: {name} held {live} bytes of {limit}, {:.1} s after the load",
            s.elapsed()
        )
    })
}

fn latencies(h: &Hists) -> serde_json::Value {
    let us = |ns: u64| ns as f64 / 1000.0;
    OPS.iter()
        .zip(h)
        .map(|(name, h)| {
            let v = json!({
                "n": h.len(),
                "p50_us": us(h.value_at_quantile(0.5)),
                "p99_us": us(h.value_at_quantile(0.99)),
                "max_us": us(h.value_at_quantile(1.0)),
            });
            ((*name).to_owned(), v)
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

/// One line of JSON on the store and the process; rates are since the line
/// before.
fn report(s: &Shared, x: &Sample, h: &Hists, before: &mut (Totals, u64, u64, Instant)) {
    let t = x.totals;
    let ops = s.ops.load(Ordering::SeqCst);
    let cpu = process::cpu_time_ns();
    let secs = before.3.elapsed().as_secs_f64();
    let b = before.0;
    let user = t.user_bytes - b.user_bytes;
    let mut line = json!({
        "t": x.at.round(),
        "ops_per_s": ((ops - before.1) as f64 / secs).round(),
        "user_mb_per_s": user as f64 / 1e6 / secs,
        "write_amp": (t.written - b.written) as f64 / user.max(1) as f64,
        "cpu_percent": ((cpu - before.2) as f64 / 1e7 / secs).round(),
        "rss": x.rss, "fds": x.fds, "threads": x.threads,
        "disk": x.disk, "live": x.live,
        "flushes": t.flushes, "compactions": t.compactions,
        "stalls": t.stalls, "stall_ms": t.stall_ns / 1_000_000,
        "writer_behind_ms": s.behind_ms.each_ref().map(|b| b.swap(0, Ordering::Relaxed)),
        "keys_checked": s.checked.load(Ordering::SeqCst),
        "snapshots_held": s.held.load(Ordering::SeqCst),
        "iterators_refused": s.over_budget.load(Ordering::SeqCst),
        "checkpoints": s.checkpoints.load(Ordering::SeqCst),
        "verifies": s.verifies.load(Ordering::SeqCst),
        "reopens": s.reopens.load(Ordering::SeqCst),
        "latency": latencies(h),
    });
    if let Ok(g) = s.db.try_read()
        && let Some(db) = g.as_ref()
    {
        let (u, st) = (db.memory_usage(), db.stats());
        line["memory"] = json!({
            "memtables": u.memtables.live, "block_cache": u.block_cache.live,
            "background": u.background.live, "metadata": u.metadata.live,
        });
        line["tables"] = st
            .levels
            .iter()
            .map(|l| l.tables)
            .collect::<Vec<_>>()
            .into();
        line["backlog"] = st.compaction_backlog_bytes.into();
        line["obsolete"] = st.retention.obsolete_table_bytes.into();
        line["snapshot_behind"] = st.retention.oldest_snapshot_behind.into();
    }
    println!("{line}");
    *before = (t, ops, cpu, Instant::now());
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v.get(v.len() / 2).copied().unwrap_or(0.0)
}

/// The second window against the last one (see the module docs). `a` and `b`
/// hold their latencies.
fn trends(samples: &[Sample], a: &Hists, b: &Hists, l: &Limits) -> Vec<String> {
    let (w, end) = (l.window.as_secs_f64(), l.duration.as_secs_f64());
    let part = |from: f64, to: f64| -> Vec<Sample> {
        samples
            .iter()
            .filter(|x| x.at >= from && x.at < to)
            .copied()
            .collect()
    };
    let (first, last) = (part(w, 2.0 * w), part(end - w, f64::MAX));
    if first.len() < 5 || last.len() < 5 {
        return vec![format!(
            "tool: only {} and {} samples to compare",
            first.len(),
            last.len()
        )];
    }
    let mid = |v: &[Sample], f: fn(&Sample) -> f64| median(v.iter().map(f).collect());
    let least = |v: &[Sample], f: fn(&Sample) -> f64| v.iter().map(f).fold(f64::MAX, f64::min);
    let amp = |v: &[Sample]| {
        let (x, y) = (v[0].totals, v[v.len() - 1].totals);
        (y.written - x.written) as f64 / (y.user_bytes - x.user_bytes).max(1) as f64
    };
    let rss = |x: &Sample| x.rss as f64;
    let disk = |x: &Sample| x.disk as f64 / x.live.max(1) as f64;
    let mut rows = vec![
        (
            "memory growth",
            mid(&first, rss),
            mid(&last, rss),
            l.max_memory_growth,
            0.0,
        ),
        (
            "descriptor growth",
            least(&first, |x| x.fds as f64),
            least(&last, |x| x.fds as f64),
            l.max_growth,
            0.0,
        ),
        (
            "thread growth",
            least(&first, |x| x.threads as f64),
            least(&last, |x| x.threads as f64),
            l.max_growth,
            0.0,
        ),
        (
            "disk growth",
            mid(&first, disk),
            mid(&last, disk),
            l.max_growth,
            0.0,
        ),
        (
            "write amplification growth",
            amp(&first),
            amp(&last),
            l.max_slowdown,
            0.0,
        ),
    ];
    let floor = l.p99_floor.as_nanos() as f64;
    // Not the scans: their lengths differ by a factor of 100.
    for (i, name) in [
        "p99 of write",
        "p99 of get",
        "p99 of multi_get",
        "p99 of get_at",
        "p99 of seek",
    ]
    .into_iter()
    .enumerate()
    {
        // With fewer, the p99 is one or two operations.
        if a[i].len() >= 500 && b[i].len() >= 500 {
            let p = |h: &LatencyHistogram| h.value_at_quantile(0.99) as f64;
            rows.push((name, p(&a[i]), p(&b[i]), l.max_slowdown, floor));
        }
    }
    let mut failed = Vec::new();
    for (name, x, y, max, floor) in rows {
        let grew = (y / x.max(f64::MIN_POSITIVE) - 1.0) * 100.0;
        println!("compared {name}: {x:.3} then {y:.3}, {grew:+.1}%");
        if grew > max && y - x > floor {
            failed.push(format!(
                "{name}: {x:.3} in the second window, {y:.3} in the last, {grew:+.1}%, limit {max}%"
            ));
        }
    }
    failed
}

// ---------------------------------------------------------------------------
// The end

/// Whether `f` holds within five seconds.
fn within(f: &dyn Fn() -> bool) -> bool {
    let end = Instant::now() + Duration::from_secs(5);
    while !f() {
        if Instant::now() > end {
            return false;
        }
        thread::sleep(Duration::from_millis(10));
    }
    true
}

/// Everything released and compacted: nothing may be held back.
fn release(s: &Shared, failed: &mut Vec<String>) {
    let mut g = s.db.write().unwrap_or_else(PoisonError::into_inner);
    let Some(db) = g.take() else {
        s.die("tool", "no store at the end");
    };
    if let Err(e) = db.flush().and_then(|()| db.compact_all()) {
        s.store_error(Some(&db), "the last compaction", &e);
    }
    // The worker deletes what readers held back shortly after they let go.
    if !within(&|| {
        let r = db.stats().retention;
        r.snapshots == 0 && r.obsolete_table_bytes == 0
    }) {
        failed.push(format!("left behind: {:?}", db.stats().retention));
    }
    verify(s, &db, "the store at the end");
    // No compaction runs now, so a table no version names is a leak.
    if !within(&|| db.verify().is_ok_and(|r| r.orphans.is_empty())) {
        let o = db.verify().map(|r| r.orphans);
        failed.push(format!("left behind: files of no use {o:?}"));
    }
    exact(s, &mut View::with_room(&s.model), &db, true, "at the end");
    let disk = crate::disk_bytes(&s.store);
    println!(
        "at the end {disk} bytes on disk, {} live",
        s.live.load(Ordering::SeqCst)
    );
    if let Err(e) = db.close() {
        s.die("store error", format!("the last close: {e}"));
    }
}

/// After the last `close` the process has no more descriptors and threads
/// than before the first open (`empty`).
fn closed(s: &Shared, empty: (Option<u64>, Option<u64>), failed: &mut Vec<String>) {
    let _file = s
        .plants("held-descriptor")
        .then(|| std::fs::File::open("/dev/null"));
    let after = || (process::open_fds(), process::thread_count());
    if !within(&|| after().0 <= empty.0 && after().1 <= empty.1) {
        failed.push(format!(
            "left behind: (descriptors, threads) {:?} after close, {empty:?} before the first open",
            after()
        ));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> Limits {
        Limits {
            write_rate: 1,
            max_disk: 0,
            min_free: 0,
            duration: Duration::from_secs(400),
            read_rate: 1.0,
            operator_every: Duration::ZERO,
            max_hold: Duration::ZERO,
            sample: Duration::from_secs(1),
            report: Duration::ZERO,
            window: Duration::from_secs(100),
            max_growth: 5.0,
            max_memory_growth: 5.0,
            max_slowdown: 25.0,
            p99_floor: Duration::ZERO,
            max_wait: Duration::ZERO,
            hang: Duration::ZERO,
        }
    }

    /// 400 samples of a store that sways but does not grow, then `f`.
    fn compare(f: impl Fn(&mut Sample), slow: u64) -> Vec<String> {
        let samples: Vec<Sample> = (0..400u64)
            .map(|i| {
                let sway = i * 7 % 13;
                let mut x = Sample {
                    at: i as f64,
                    rss: 400_000_000 + sway * 9_000_000,
                    fds: 12 + sway % 3,
                    threads: 14 + sway % 5,
                    disk: 1_800_000_000 + sway * 60_000_000,
                    live: 1_500_000_000 + sway * 1_000_000,
                    totals: Totals {
                        user_bytes: i * 8_000_000,
                        written: i * 50_000_000 + sway * 30_000_000,
                        ..Totals::default()
                    },
                };
                f(&mut x);
                x
            })
            .collect();
        let hist = |ns: u64| {
            let mut h = Hists::default();
            for i in 0..1000 {
                h[GET].record(1000 + i * ns);
            }
            h
        };
        let failed = trends(&samples, &hist(10), &hist(slow), &limits());
        failed
            .iter()
            .map(|f| f.split(':').next().unwrap_or("").to_owned())
            .collect()
    }

    #[test]
    fn a_swaying_store_passes_and_each_growth_fails_alone() {
        let late = |x: &Sample| x.at >= 250.0;
        assert_eq!(compare(|_| {}, 10), Vec::<String>::new());
        assert_eq!(compare(|_| {}, 12), Vec::<String>::new());
        assert_eq!(compare(|_| {}, 14), ["p99 of get"]);
        assert_eq!(
            compare(|x| x.rss += x.at as u64 * 150_000, 10),
            ["memory growth"]
        );
        assert_eq!(
            compare(|x| x.fds += u64::from(late(x)), 10),
            ["descriptor growth"]
        );
        assert_eq!(
            compare(|x| x.threads += u64::from(late(x)), 10),
            ["thread growth"]
        );
        assert_eq!(
            compare(|x| x.disk += x.at as u64 * 600_000, 10),
            ["disk growth"]
        );
        let amp = |x: &mut Sample| {
            if x.at > 300.0 {
                x.totals.written += (x.at as u64 - 300) * 20_000_000;
            }
        };
        assert_eq!(compare(amp, 10), ["write amplification growth"]);
    }
}
