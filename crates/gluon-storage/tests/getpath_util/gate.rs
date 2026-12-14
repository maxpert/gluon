//! Slice 047, item G (lean gate fast path): the gate tests' helpers and
//! the tests the gate's canaries name. Included with `#[path]` (it needs
//! only `gluon_storage`):
//!
//! ```ignore
//! #[path = "getpath_util/gate.rs"]
//! mod getpath_gate_util;
//! ```
//!
//! | Canary | Named tests |
//! |---|---|
//! | `GNeverSamples` | [`sampling_follows_the_mode`]; [`engine_leaves_startup_with_exact_counts`] |
//! | `GCountsSampledOnly` | [`counts_equal_the_file_system_1_thread`]; [`engine_leaves_startup_with_exact_counts`] |
//!
//! - [`ScriptFs`]: a file system with one table file whose reads advance
//!   an I/O clock of its own by a scripted service time (the first read
//!   500 ns, every later one 1,000 ns plus 100 ns per page past the
//!   first), so a single-threaded run is exactly reproducible and `lmin`
//!   is set by the first read only (ProbeMin then comes 64 rounds later).
//!   A read at [`HOLD_OFFSET`] waits inside it while held ([`Hold`]).
//! - [`ClassCountFs`]: counts the table reads that reach the file system
//!   under it, ops and bytes per I/O class (the thread's class at the
//!   read).
//!
//! Waiting for another thread uses [`wait_until`] (yields, never sleeps;
//! a hang guard fails the test after `GLUON_GETPATH_HANG_SECS`, default
//! 60).

#![allow(dead_code)]

use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Duration;

use gluon_storage::db::Background;
use gluon_storage::fs::control::Controller;
use gluon_storage::fs::gate::{
    ControlConfig, FG_SAMPLE, GatedFs, IoClass, IoKind, IoMode, IoRound, IoStats, Sample,
    current_class, with_class,
};
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimDevice, SimFs, SimRng, WritableFile,
};
use gluon_storage::{Db, Options};

pub const PAGE: u64 = 4096;

/// The scripted table file.
pub const TABLE: &str = "/t/000001.gtb";
/// Its pages.
pub const TABLE_PAGES: u64 = 80;
/// A read at this offset waits while [`Hold`] is armed.
pub const HOLD_OFFSET: u64 = 79 * PAGE;

pub fn table() -> PathBuf {
    PathBuf::from(TABLE)
}

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

/// `GLUON_GETPATH_SEED` replays one seed; otherwise
/// `0..GLUON_GETPATH_SEEDS` (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_GETPATH_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_GETPATH_SEEDS").unwrap_or(default)).collect()
}

pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with a non-string payload".to_string()
    }
}

fn hang() -> Duration {
    Duration::from_secs(env_u64("GLUON_GETPATH_HANG_SECS").unwrap_or(60))
}

/// Spins (yielding) until `cond` holds; fails after the hang guard.
pub fn wait_until(ctx: &str, mut cond: impl FnMut() -> bool) {
    let (tx, rx) = mpsc::channel::<()>();
    let guard = thread::spawn(move || rx.recv_timeout(hang()).is_ok());
    while !cond() {
        if guard.is_finished() {
            panic!("{ctx}: the condition did not hold within {:?}", hang());
        }
        thread::yield_now();
    }
    let _ = tx.send(());
    let _ = guard.join();
}

/// The bugs planted on this thread, for the threads it spawns.
#[derive(Debug, Clone, Copy, Default)]
pub struct Planted {
    #[cfg(gluon_canary)]
    page: Option<gluon_storage::page::canary::Canary>,
    #[cfg(gluon_canary)]
    control: Option<gluon_storage::fs::control::canary::Canary>,
}

impl Planted {
    pub fn here() -> Planted {
        Planted {
            #[cfg(gluon_canary)]
            page: gluon_storage::page::canary::planted(),
            #[cfg(gluon_canary)]
            control: gluon_storage::fs::control::canary::planted(),
        }
    }

    pub fn plant(self) {
        #[cfg(gluon_canary)]
        {
            gluon_storage::page::canary::plant(self.page);
            gluon_storage::fs::control::canary::plant(self.control);
        }
    }
}

/// Runs `f` on a fresh thread (a fresh sampling countdown) with this
/// thread's planted bugs; propagates its panic.
pub fn on_fresh_thread<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let planted = Planted::here();
    thread::scope(|s| {
        let h = s.spawn(move || {
            planted.plant();
            f()
        });
        match h.join() {
            Ok(r) => r,
            Err(p) => std::panic::resume_unwind(p),
        }
    })
}

// ---------------------------------------------------------------------------
// ScriptFs

/// The scripted clock.
#[derive(Debug, Default)]
pub struct ScriptClock {
    pub now: AtomicU64,
    pub reads: AtomicU64,
}

impl IoClock for ScriptClock {
    fn now_ns(&self) -> u64 {
        self.now.load(Ordering::SeqCst)
    }
}

/// A read held inside the file system.
#[derive(Debug, Default)]
pub struct Hold {
    armed: Mutex<bool>,
    cv: Condvar,
    pub inside: AtomicU64,
}

impl Hold {
    pub fn arm(&self) {
        *self.armed.lock().unwrap() = true;
    }
    pub fn release(&self) {
        *self.armed.lock().unwrap() = false;
        self.cv.notify_all();
    }
    fn enter(&self) {
        self.inside.fetch_add(1, Ordering::SeqCst);
        let mut a = self.armed.lock().unwrap();
        while *a {
            a = self.cv.wait(a).unwrap();
        }
        drop(a);
        self.inside.fetch_sub(1, Ordering::SeqCst);
    }
}

/// See the module docs.
#[derive(Debug, Clone)]
pub struct ScriptFs {
    pub inner: Arc<dyn Fs>,
    pub clock: Arc<ScriptClock>,
    pub hold: Arc<Hold>,
}

impl ScriptFs {
    /// `inner` with the scripted clock: every table read (`*.gtb`)
    /// advances it.
    pub fn over(inner: Arc<dyn Fs>) -> ScriptFs {
        ScriptFs {
            inner,
            clock: Arc::new(ScriptClock::default()),
            hold: Arc::new(Hold::default()),
        }
    }

    /// A `SimFs` (no device) with the scripted table file.
    pub fn new() -> ScriptFs {
        let sim = SimFs::new();
        sim.create_dir_all(Path::new("/t")).unwrap();
        let mut w = sim.create(&table()).unwrap();
        for i in 0..TABLE_PAGES {
            w.append(&vec![i as u8; PAGE as usize]).unwrap();
        }
        w.sync().unwrap();
        sim.sync_dir(Path::new("/t")).unwrap();
        ScriptFs {
            inner: Arc::new(sim),
            clock: Arc::new(ScriptClock::default()),
            hold: Arc::new(Hold::default()),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct ScriptRead {
    inner: Arc<dyn ReadableFile>,
    clock: Arc<ScriptClock>,
    hold: Arc<Hold>,
}

impl ScriptRead {
    fn serve(&self, offset: u64, len: usize) {
        if offset == HOLD_OFFSET {
            self.hold.enter();
        }
        let n = self.clock.reads.fetch_add(1, Ordering::SeqCst);
        let pages = (len as u64).div_ceil(PAGE).max(1);
        let lat = if n == 0 {
            500
        } else {
            1_000 + 100 * (pages - 1)
        };
        self.clock.now.fetch_add(lat, Ordering::SeqCst);
    }
}

impl ReadableFile for ScriptRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.serve(offset, buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.serve(offset, len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

macro_rules! forward_fs {
    () => {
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
    };
}

impl Fs for ScriptFs {
    forward_fs!();
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        if !path.extension().is_some_and(|e| e == "gtb") {
            return Ok(inner);
        }
        Ok(Arc::new(ScriptRead {
            inner,
            clock: Arc::clone(&self.clock),
            hold: Arc::clone(&self.hold),
        }))
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        Some(self.clock.clone())
    }
}

// ---------------------------------------------------------------------------
// ClassCountFs

/// Table reads counted per class: `[foreground, background]`.
#[derive(Debug, Default)]
pub struct ClassCounts {
    pub ops: [AtomicU64; 2],
    pub bytes: [AtomicU64; 2],
}

impl ClassCounts {
    /// `(ops, bytes)` of `class`.
    pub fn of(&self, class: IoClass) -> (u64, u64) {
        let i = idx(class);
        (
            self.ops[i].load(Ordering::SeqCst),
            self.bytes[i].load(Ordering::SeqCst),
        )
    }
}

fn idx(c: IoClass) -> usize {
    match c {
        IoClass::Foreground => 0,
        IoClass::Background => 1,
    }
}

/// See the module docs. Forwards every method, `io_clock` included.
#[derive(Debug, Clone)]
pub struct ClassCountFs {
    pub inner: Arc<dyn Fs>,
    pub counts: Arc<ClassCounts>,
}

impl ClassCountFs {
    pub fn over(inner: Arc<dyn Fs>) -> ClassCountFs {
        ClassCountFs {
            inner,
            counts: Arc::new(ClassCounts::default()),
        }
    }
    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct ClassCountRead {
    inner: Arc<dyn ReadableFile>,
    counts: Option<Arc<ClassCounts>>,
}

impl ClassCountRead {
    fn note(&self, len: usize) {
        if let Some(c) = &self.counts {
            let i = idx(current_class());
            c.ops[i].fetch_add(1, Ordering::SeqCst);
            c.bytes[i].fetch_add(len as u64, Ordering::SeqCst);
        }
    }
}

impl ReadableFile for ClassCountRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)?;
        self.note(buf.len());
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let b = self.inner.read_block(offset, len, spare)?;
        self.note(len);
        Ok(b)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for ClassCountFs {
    forward_fs!();
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(ClassCountRead {
            inner: self.inner.open(path)?,
            counts: table.then(|| Arc::clone(&self.counts)),
        }))
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// Reads through a gate

/// One read of `len` bytes at `offset` of the scripted table, in `class`.
pub fn read(f: &Arc<dyn ReadableFile>, class: IoClass, offset: u64, buf: &mut [u8]) {
    with_class(class, || f.read_exact_at(offset, buf))
        .unwrap_or_else(|e| panic!("a gated read at {offset}: {e}"));
}

/// The gate's mode, and the samples of `class` so far.
fn mode_and_samples(g: &GatedFs, class: IoClass) -> (IoMode, u64, IoStats) {
    let s = g.stats();
    let n = match class {
        IoClass::Foreground => s.fg.samples,
        IoClass::Background => s.bg.samples,
    };
    (s.mode, n, s)
}

/// An adaptive gate over a fresh [`ScriptFs`], and the table opened
/// through it.
pub fn script_gate() -> (ScriptFs, Arc<GatedFs>, Arc<dyn ReadableFile>) {
    let fs = ScriptFs::new();
    let g = Arc::new(GatedFs::new(fs.arc(), ControlConfig::default()));
    let f = g.open(&table()).unwrap();
    (fs, g, f)
}

/// One foreground read on `f`, checked against the sampling rule: with the
/// gate in `mode` before the read and `since` foreground reads since this
/// thread's last sample, the read is sampled iff the mode is not Steady,
/// or `since + 1 == FG_SAMPLE`, or `bg_in_flight`. Returns the new
/// `since`.
fn checked_fg_read(
    g: &GatedFs,
    f: &Arc<dyn ReadableFile>,
    buf: &mut [u8],
    since: u32,
    bg_in_flight: bool,
    ctx: &str,
) -> (u32, IoMode) {
    let (mode, before, _) = mode_and_samples(g, IoClass::Foreground);
    read(f, IoClass::Foreground, 0, buf);
    let (_, after, _) = mode_and_samples(g, IoClass::Foreground);
    let want = mode != IoMode::Steady || bg_in_flight || since + 1 == FG_SAMPLE;
    assert_eq!(
        after - before,
        u64::from(want),
        "{ctx}: a foreground read in {mode:?}, {since} reads since this thread's last sample, \
         a background op in flight: {bg_in_flight}: sampled {} (want {want})",
        after - before
    );
    (if want { 0 } else { since + 1 }, mode)
}

/// **G, acceptance 4 (sampling).** On a fresh thread, through an adaptive
/// gate over [`ScriptFs`], foreground reads only:
///
/// - Startup samples every read;
/// - Steady samples exactly the `FG_SAMPLE`-th read since the thread's
///   last sample (checked read by read for three Steady rounds, then by
///   blocks of `FG_SAMPLE` reads until ProbeMin);
/// - ProbeMin samples every read, and Steady after it 1 in 8 again;
/// - `ops` and `bytes` count every read all along.
pub fn sampling_follows_the_mode() {
    on_fresh_thread(|| {
        let (_fs, g, f) = script_gate();
        let mut buf = [0u8; 1];
        let mut since = 0u32;
        let mut reads = 0u64;
        // Startup.
        let mut startup = 0u64;
        while g.stats().mode == IoMode::Startup {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, "Startup");
            since = s;
            reads += 1;
            startup += 1;
            assert!(startup < 100_000, "the gate never leaves Startup");
        }
        assert!(startup >= 256, "Startup ended after {startup} reads");
        assert_eq!(g.stats().mode, IoMode::Steady, "after Startup");
        // Three Steady rounds' worth, read by read.
        for i in 0..3 * 4_096 * u64::from(FG_SAMPLE) {
            let (s, m) = checked_fg_read(&g, &f, &mut buf, since, false, &format!("Steady {i}"));
            assert_eq!(m, IoMode::Steady, "test bug: left Steady at read {i}");
            since = s;
            reads += 1;
        }
        // Up to ProbeMin, by blocks that end at a sampled read: the mode
        // can change only at a sample.
        while since != 0 {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, "aligning");
            since = s;
            reads += 1;
        }
        let mut blocks = 0u64;
        loop {
            let (mode, before, _) = mode_and_samples(&g, IoClass::Foreground);
            if mode != IoMode::Steady {
                break;
            }
            for _ in 0..FG_SAMPLE {
                read(&f, IoClass::Foreground, 0, &mut buf);
            }
            reads += u64::from(FG_SAMPLE);
            let (_, after, _) = mode_and_samples(&g, IoClass::Foreground);
            assert_eq!(
                after - before,
                1,
                "Steady block {blocks}: {} of {FG_SAMPLE} foreground reads sampled, want 1",
                after - before
            );
            blocks += 1;
            assert!(blocks < 1_000_000, "no ProbeMin after {reads} reads");
        }
        assert_eq!(g.stats().mode, IoMode::ProbeMin, "after Steady");
        let mut probe = 0u64;
        while g.stats().mode == IoMode::ProbeMin {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, "ProbeMin");
            since = s;
            reads += 1;
            probe += 1;
            assert!(probe < 100_000, "the gate never leaves ProbeMin");
        }
        assert!(probe >= 256, "ProbeMin ended after {probe} reads");
        for i in 0..4 * FG_SAMPLE {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, &format!("after {i}"));
            since = s;
            reads += 1;
        }
        let st = g.stats();
        assert_eq!(
            (st.fg.ops, st.fg.bytes),
            (reads, reads),
            "every read counted in ops and bytes"
        );
        assert_eq!(st.fg.in_flight, 0);
    });
}

/// **G, acceptance 4 (sampling with background in flight).** In Steady,
/// while a background read is held inside the file system, every
/// foreground read is sampled; once it completes, 1 in 8 again.
pub fn a_background_op_in_flight_samples_every_read() {
    on_fresh_thread(|| {
        let (fs, g, f) = script_gate();
        let mut buf = [0u8; 1];
        let mut since = 0u32;
        let mut n = 0u64;
        while g.stats().mode != IoMode::Steady {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, "to Steady");
            since = s;
            n += 1;
            assert!(n < 100_000, "the gate never reaches Steady");
        }
        for i in 0..64 {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, &format!("before {i}"));
            since = s;
        }
        fs.hold.arm();
        thread::scope(|sc| {
            let g2 = Arc::clone(&g);
            let bg = sc.spawn(move || {
                let f = g2.open(&table()).unwrap();
                let mut b = vec![0u8; PAGE as usize];
                read(&f, IoClass::Background, HOLD_OFFSET, &mut b);
            });
            wait_until("the background read inside", || {
                fs.hold.inside.load(Ordering::SeqCst) == 1
            });
            assert_eq!(
                g.stats().bg.in_flight,
                1,
                "test bug: no background op in flight"
            );
            for i in 0..64 {
                let (s, m) =
                    checked_fg_read(&g, &f, &mut buf, since, true, &format!("with bg {i}"));
                assert_eq!(m, IoMode::Steady, "test bug: left Steady");
                since = s;
            }
            fs.hold.release();
            bg.join().unwrap();
        });
        for i in 0..64 {
            let (s, _) = checked_fg_read(&g, &f, &mut buf, since, false, &format!("after {i}"));
            since = s;
        }
    });
}

/// The read sizes the count tests cycle through: 1 B, a page, 3 pages and
/// 1 B, 64 pages.
pub const SIZES: [usize; 4] = [1, 4_096, 3 * 4_096 + 1, 64 * 4_096];

/// `n` reads in `class` on `f`, cycling [`SIZES`] at offsets below
/// [`HOLD_OFFSET`]: returns `(ops, bytes)`.
fn reads_of(f: &Arc<dyn ReadableFile>, class: IoClass, n: u64, phase: usize) -> (u64, u64) {
    let mut buf = vec![0u8; 64 * 4_096];
    let mut bytes = 0;
    for i in 0..n {
        let len = SIZES[(i as usize + phase) % SIZES.len()];
        let off = (i % 8) * PAGE;
        read(f, class, off, &mut buf[..len]);
        bytes += len as u64;
    }
    (n, bytes)
}

/// The gate's per-class counts against the file system's, at quiescence.
fn assert_counts(g: &GatedFs, c: &ClassCounts, want: [(u64, u64); 2], ctx: &str) {
    let s = g.stats();
    for (class, cs, w) in [
        (IoClass::Foreground, s.fg, want[0]),
        (IoClass::Background, s.bg, want[1]),
    ] {
        assert_eq!(
            (cs.in_flight, cs.waiting),
            (0, 0),
            "{ctx}: {class:?} not quiescent"
        );
        assert_eq!(
            c.of(class),
            w,
            "{ctx}: test bug: the file system saw other {class:?} reads"
        );
        assert_eq!(
            (cs.ops, cs.bytes),
            w,
            "{ctx}: {class:?} ops and bytes: the gate's {:?}, the file system's {w:?} \
             (samples {})",
            (cs.ops, cs.bytes),
            cs.samples
        );
        assert!(
            cs.samples <= cs.ops,
            "{ctx}: {class:?}: more samples than ops"
        );
    }
}

/// **G, acceptance 4 (counts, 1 thread).** 3,000 foreground reads, 500
/// background, 3,000 foreground (sizes of [`SIZES`]) on one thread through
/// an adaptive gate over a [`ClassCountFs`]: the gate's per-class `ops`
/// and `bytes` equal the file system's, and the run reached Steady (where
/// most foreground reads are not sampled).
pub fn counts_equal_the_file_system_1_thread() {
    on_fresh_thread(|| {
        let script = ScriptFs::new();
        let cf = ClassCountFs::over(script.arc());
        let g = GatedFs::new(cf.arc(), ControlConfig::default());
        let f = g.open(&table()).unwrap();
        let a = reads_of(&f, IoClass::Foreground, 3_000, 0);
        let b = reads_of(&f, IoClass::Background, 500, 1);
        let c = reads_of(&f, IoClass::Foreground, 3_000, 2);
        assert_eq!(g.stats().mode, IoMode::Steady, "test bug: not in Steady");
        assert_counts(&g, &cf.counts, [(a.0 + c.0, a.1 + c.1), b], "1 thread");
        let s = g.stats();
        assert!(
            s.fg.samples < s.fg.ops,
            "1 thread: every foreground read sampled in Steady ({} of {})",
            s.fg.samples,
            s.fg.ops
        );
    });
}

/// **G, acceptance 4 (counts, 8 threads).** Six foreground threads and
/// two background threads, 3,000 reads each, at once: exact per-class
/// counts at quiescence.
pub fn counts_equal_the_file_system_8_threads() {
    let script = ScriptFs::new();
    let cf = ClassCountFs::over(script.arc());
    let g = Arc::new(GatedFs::new(cf.arc(), ControlConfig::default()));
    let planted = Planted::here();
    let totals: Vec<(IoClass, (u64, u64))> = thread::scope(|sc| {
        let hs: Vec<_> = (0..8usize)
            .map(|t| {
                let g = Arc::clone(&g);
                sc.spawn(move || {
                    planted.plant();
                    let class = if t < 6 {
                        IoClass::Foreground
                    } else {
                        IoClass::Background
                    };
                    let f = g.open(&table()).unwrap();
                    (class, reads_of(&f, class, 3_000, t))
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut want = [(0u64, 0u64); 2];
    for (class, (o, b)) in totals {
        let i = idx(class);
        want[i].0 += o;
        want[i].1 += b;
    }
    assert_counts(&g, &cf.counts, want, "8 threads");
}

// ---------------------------------------------------------------------------
// The engine

/// The device of the engine tests: one channel, 10 µs plus 0.3 µs per
/// page, no cap, no jitter unless asked.
pub fn device(jitter: u32, seed: u64) -> SimDevice {
    SimDevice {
        channels: 1,
        base_ns: 10_000,
        ns_per_page: 300,
        iops_cap: 0,
        jitter_pct: jitter,
        seed,
    }
}

fn engine_key(i: u64) -> Vec<u8> {
    format!("e{i:07}").into_bytes()
}

fn engine_value(i: u64) -> Vec<u8> {
    let mut v = format!("{i:07}:").into_bytes();
    v.resize(100, b'a' + (i % 26) as u8);
    v
}

/// **G canaries (engine).** A store of 6,000 keys on `SimFs` with a
/// device (the gate adaptive), `Manual` background, the cache off; 4,000
/// cold `get`s on this thread: every answer right, the gate left Startup
/// (it is in Steady), and its foreground `ops` and `bytes` equal the
/// table reads this thread made in the foreground.
pub fn engine_leaves_startup_with_exact_counts() {
    let sim = SimFs::new();
    sim.set_device(Some(device(0, 0)));
    let cf = ClassCountFs::over(Arc::new(sim));
    let mut o = Options::default();
    o.memtable_bytes = 16 << 20;
    o.background = Background::Manual;
    o.block_cache_bytes = 0;
    let db = Db::open(cf.arc(), Path::new("/db"), o).unwrap();
    let n = 6_000u64;
    for i in 0..n {
        db.put(&engine_key(i), &engine_value(i)).unwrap();
    }
    db.flush().unwrap();
    while db.run_background_once().unwrap() {}
    let mut rng = SimRng::new(0x0047_6A7E);
    for op in 0..4_000 {
        let i = rng.below(n);
        let got = db.get(&engine_key(i)).unwrap();
        assert!(got == Some(engine_value(i)), "get {op} of key {i}: wrong");
    }
    let s = db.io_stats();
    assert_eq!(
        s.mode,
        IoMode::Steady,
        "after 4,000 cold gets the gate is in {:?} ({} rounds)",
        s.mode,
        s.rounds
    );
    let (ops, bytes) = cf.counts.of(IoClass::Foreground);
    assert_eq!(
        (s.fg.ops, s.fg.bytes),
        (ops, bytes),
        "foreground ops and bytes: the gate's, the file system's (samples {})",
        s.fg.samples
    );
    db.close().unwrap();
}

/// One seeded run of the determinism test: puts, gets, flushes and
/// background steps drawn from `seed` on `SimFs` with a jittered device,
/// `Manual` background: the rounds and the stats.
pub fn engine_trace(seed: u64) -> (Vec<IoRound>, IoStats) {
    let sim = SimFs::new();
    sim.set_device(Some(device(10, seed)));
    let mut o = Options::default();
    o.memtable_bytes = 256 << 10;
    o.max_imms = 2;
    o.l0_compaction_trigger = 4;
    o.background = Background::Manual;
    o.block_cache_bytes = 16 * 4_200;
    let db = Db::open(Arc::new(sim), Path::new("/db"), o).unwrap();
    let mut rng = SimRng::new(seed);
    let mut written = 0u64;
    for op in 0..12_000u64 {
        match rng.below(10) {
            0..=2 => {
                db.put(&engine_key(written), &engine_value(written))
                    .unwrap();
                written += 1;
            }
            3 if op % 500 == 3 => {
                db.flush().unwrap();
            }
            _ if written > 0 => {
                let i = rng.below(written);
                let got = db.get(&engine_key(i)).unwrap();
                assert!(got == Some(engine_value(i)), "seed {seed}: get {i}");
            }
            _ => {}
        }
        if db.shape().imms >= 2 {
            while db.run_background_once().unwrap() {}
        }
    }
    let r = (db.io_trace(), db.io_stats());
    db.close().unwrap();
    r
}

// ---------------------------------------------------------------------------
// The controller's weights

/// One read's sample at `done_ns`: foreground, 1 page, `latency_ns`.
pub fn sample(done_ns: u64, latency_ns: u64) -> Sample {
    Sample {
        class: IoClass::Foreground,
        kind: IoKind::Read,
        pages: 1,
        latency_ns,
        done_ns,
        in_flight_issue: 1,
        in_flight_done: 1,
        waited: false,
        handoff_ns: 0,
    }
}

/// A reading of the controller after a run.
pub fn reading(c: &Controller) -> (Vec<IoRound>, IoStats) {
    (c.trace(), c.stats())
}
