//! Slice 046, acceptance 8.4 (gate concurrency) at the `GatedFs` level,
//! with real threads and no timing assertions, plus the clocks of §5.
//!
//! - **Forwarding:** `GatedFs` forwards every `Fs`, `ReadableFile` and
//!   `WritableFile` method to the file system it wraps, `lock_existing`,
//!   `sync_file`, `remove_dir`, `read_block` and `io_clock` included: a
//!   wrapper that drops one fails here.
//! - **Limits:** at `force_limits(1, 1)` at most one foreground and one
//!   background read are ever inside the inner file system at once;
//!   `adaptive_io = false` never waits (40 reads inside at once).
//! - **Priority and floor:** a background read is admitted while
//!   foreground waits if no background op is in flight (the floor); a
//!   released permit goes to a waiting foreground op before an earlier
//!   background waiter.
//! - **Shutdown:** `close` wakes waiters of both classes.
//! - **`Err` and panic:** a failed or panicking gated op releases its
//!   permit (the `LeakPermitOnErr` canary's target).
//! - **Stats and quiescence:** ops per class, bytes, the write hand-overs
//!   that are gated, ungated counts; nothing in flight or waiting after.
//! - **Clocks (§5):** `StdFs` (cached and uncached) has a monotonic clock;
//!   `SimFs` has one only with a device, advanced by each read's service
//!   time `a + b·p` single-threaded.
//!
//! Threads that must be blocked at a known point are held inside the inner
//! file system (`aio_util::BlockFs`); waits for another thread to reach the
//! gate poll the gate's stats (`aio_util::wait_until`, which yields and
//! never sleeps). A run that hangs fails after `GLUON_AIO_HANG_SECS`
//! (default 60).
//!
//! # Readings the spec left open (see the red-commit report)
//!
//! - Table writes take **background** permits whatever the thread's class
//!   (§4: "one background permit around `flush`, around `sync`, …").
//! - `ClassStats::waiting` (waiters now) is an addition to §6's list, for
//!   the quiescence check ("waiters are 0").
//! - The 1 MiB hand-over rule follows `StdFs`'s buffer: after an append
//!   that crosses it, the bytes since the hand-over restart at that
//!   append's length (0 for one of 1 MiB or more).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test aio_gate`.

mod aio_util;

use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use gluon_storage::fs::gate::{
    ControlConfig, GatedFs, IoClass, IoStats, current_class, with_class,
};
use gluon_storage::fs::{
    BlockBuf, FileLock, Fs, IoClock, ReadableFile, SimDevice, SimFs, SimRng, StdFs, WritableFile,
};

use aio_util::named::gated_err_releases_permit;
use aio_util::{
    BlockFs, CountingFs, PAGE, TempDir, sim_with, wait_until, within, write_table_file,
};

const TABLE: &str = "/t/000001.gtb";

fn table() -> PathBuf {
    PathBuf::from(TABLE)
}

/// A 16-page table file on a `SimFs` with the Mac device, under a
/// `BlockFs`, under a `GatedFs` (`cfg`).
fn blocked_gate(cfg: ControlConfig) -> (BlockFs, Arc<GatedFs>) {
    let sim = sim_with(SimDevice::mac());
    write_table_file(&sim, &table(), 16);
    let b = BlockFs::new(Arc::new(sim));
    let g = Arc::new(GatedFs::new(b.arc(), cfg));
    (b, g)
}

/// Reads page `page` of the table through `g` in `class` on a new thread;
/// `done` is set when it returns.
fn spawn_read(
    g: &Arc<GatedFs>,
    class: IoClass,
    page: u64,
    done: &Arc<AtomicBool>,
) -> thread::JoinHandle<()> {
    let (g, done) = (Arc::clone(g), Arc::clone(done));
    thread::spawn(move || {
        let f = g.open(&table()).unwrap();
        let mut buf = vec![0u8; PAGE as usize];
        with_class(class, || f.read_exact_at(page * PAGE, &mut buf)).unwrap();
        assert_eq!(buf[0], page as u8, "page {page} read other bytes");
        done.store(true, Ordering::SeqCst);
    })
}

fn quiet(s: &IoStats, ctx: &str) {
    assert_eq!(
        (s.fg.in_flight, s.bg.in_flight, s.fg.waiting, s.bg.waiting),
        (0, 0, 0, 0),
        "{ctx}: not quiescent: {s:?}"
    );
}

// ---------------------------------------------------------------------------
// Clocks (§5)

#[test]
fn std_fs_clocks_are_monotonic() {
    for (name, fs) in [
        ("StdFs", Arc::new(StdFs) as Arc<dyn Fs>),
        ("StdFs::uncached", StdFs::uncached()),
    ] {
        let c = fs
            .io_clock()
            .unwrap_or_else(|| panic!("{name} has no io_clock"));
        let mut last = c.now_ns();
        for _ in 0..10_000 {
            let t = c.now_ns();
            assert!(t >= last, "{name}: the clock went back from {last} to {t}");
            last = t;
        }
    }
}

/// Green before the slice: the default is `None`.
#[test]
fn sim_fs_has_no_clock_without_a_device() {
    assert!(SimFs::new().io_clock().is_none());
}

#[test]
fn sim_fs_clock_comes_and_goes_with_the_device() {
    let fs = SimFs::new();
    fs.set_device(Some(SimDevice::mac()));
    assert!(fs.io_clock().is_some(), "a device gives a clock");
    fs.set_device(None);
    assert!(
        fs.io_clock().is_none(),
        "removing the device removes the clock"
    );
}

/// Single-threaded, each read advances the virtual clock by exactly its
/// service time, `a + b·p` with `p = ceil(len / 4096)`.
#[test]
fn sim_clock_advances_by_each_reads_service_time() {
    let dev = SimDevice {
        channels: 1,
        base_ns: 5_000,
        ns_per_page: 300,
        iops_cap: 0,
        jitter_pct: 0,
        seed: 0,
    };
    let fs = sim_with(dev);
    write_table_file(&fs, &table(), 70);
    let f = fs.open(&table()).unwrap();
    let c = fs.io_clock().expect("a clock");
    let mut buf = vec![0u8; 70 * PAGE as usize];
    for (len, pages) in [
        (4096usize, 1u64),
        (1, 1),
        (3 * 4096 + 1, 4),
        (8 * 4096, 8),
        (64 * 4096, 64),
    ] {
        let t0 = c.now_ns();
        f.read_exact_at(0, &mut buf[..len]).unwrap();
        let d = c.now_ns() - t0;
        assert_eq!(d, 5_000 + 300 * pages, "read_exact_at of {len} B");
        let t0 = c.now_ns();
        let b = f.read_block(PAGE, len, None).unwrap();
        assert_eq!(b.len(), len);
        let d = c.now_ns() - t0;
        assert_eq!(d, 5_000 + 300 * pages, "read_block of {len} B");
    }
}

/// With jitter, each service is within ±j of `a + b·p`, and the same
/// device seed replays the same times.
#[test]
fn sim_clock_jitter_is_bounded_and_replays() {
    let dev = SimDevice {
        channels: 1,
        base_ns: 10_000,
        ns_per_page: 0,
        iops_cap: 0,
        jitter_pct: 10,
        seed: 99,
    };
    let run = || {
        let fs = sim_with(dev);
        write_table_file(&fs, &table(), 2);
        let f = fs.open(&table()).unwrap();
        let c = fs.io_clock().unwrap();
        let mut buf = vec![0u8; PAGE as usize];
        (0..200)
            .map(|_| {
                let t0 = c.now_ns();
                f.read_exact_at(0, &mut buf).unwrap();
                c.now_ns() - t0
            })
            .collect::<Vec<u64>>()
    };
    let (a, b) = (run(), run());
    assert_eq!(a, b, "the same device seed gave other times");
    for d in &a {
        assert!(
            (9_000..=11_000).contains(d),
            "a service of {d} ns, outside ±10%"
        );
    }
    assert!(a.iter().any(|&d| d != a[0]), "no jitter at all: {a:?}");
}

// ---------------------------------------------------------------------------
// with_class

#[test]
fn with_class_scopes_and_restores_the_class() {
    assert_eq!(current_class(), IoClass::Foreground, "the default");
    with_class(IoClass::Background, || {
        assert_eq!(current_class(), IoClass::Background);
        with_class(IoClass::Foreground, || {
            assert_eq!(current_class(), IoClass::Foreground);
        });
        assert_eq!(
            current_class(),
            IoClass::Background,
            "restored after a nested scope"
        );
        let other = thread::spawn(current_class).join().unwrap();
        assert_eq!(other, IoClass::Foreground, "the class is per thread");
    });
    assert_eq!(current_class(), IoClass::Foreground, "restored");
    let r = catch_unwind(|| with_class(IoClass::Background, || panic!("inside")));
    assert!(r.is_err());
    assert_eq!(
        current_class(),
        IoClass::Foreground,
        "restored after a panic"
    );
    assert_eq!(
        with_class(IoClass::Background, || 7),
        7,
        "returns the value"
    );
}

// ---------------------------------------------------------------------------
// Forwarding

#[derive(Debug)]
struct FixedClock(u64);

impl IoClock for FixedClock {
    fn now_ns(&self) -> u64 {
        self.0
    }
}

/// Records every call that reaches it.
#[derive(Debug, Clone, Default)]
struct RecordingFs {
    calls: Arc<Mutex<Vec<String>>>,
}

impl RecordingFs {
    fn rec(&self, s: &str, p: &Path) {
        self.calls
            .lock()
            .unwrap()
            .push(format!("{s} {}", p.display()));
    }
    fn take(&self) -> Vec<String> {
        std::mem::take(&mut *self.calls.lock().unwrap())
    }
}

#[derive(Debug)]
struct RecLock;
impl FileLock for RecLock {}

#[derive(Debug)]
struct RecWrite {
    fs: RecordingFs,
    path: PathBuf,
    len: u64,
}

impl WritableFile for RecWrite {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.fs.rec("append", &self.path);
        self.len += data.len() as u64;
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.fs.rec("flush", &self.path);
        Ok(())
    }
    fn sync(&mut self) -> io::Result<()> {
        self.fs.rec("sync", &self.path);
        Ok(())
    }
    fn len(&self) -> u64 {
        self.fs.rec("wlen", &self.path);
        self.len
    }
}

#[derive(Debug)]
struct RecRead {
    fs: RecordingFs,
    path: PathBuf,
}

impl ReadableFile for RecRead {
    fn read_exact_at(&self, _offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.fs.rec("read_exact_at", &self.path);
        buf.fill(0xAB);
        Ok(())
    }
    fn read_block(
        &self,
        _offset: u64,
        len: usize,
        _spare: Option<BlockBuf>,
    ) -> io::Result<BlockBuf> {
        self.fs.rec("read_block", &self.path);
        let mut b = gluon_sys::AlignedBuf::zeroed(len.max(1), 1)?;
        b[..len].fill(0xCD);
        BlockBuf::new(b, 0, len)
    }
    fn len(&self) -> u64 {
        self.fs.rec("rlen", &self.path);
        1 << 20
    }
}

impl Fs for RecordingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.rec("create_dir_all", path);
        Ok(())
    }
    fn create_dir(&self, path: &Path) -> io::Result<()> {
        self.rec("create_dir", path);
        Ok(())
    }
    fn remove_dir(&self, path: &Path) -> io::Result<()> {
        self.rec("remove_dir", path);
        Ok(())
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.rec("create", path);
        Ok(Box::new(RecWrite {
            fs: self.clone(),
            path: path.to_path_buf(),
            len: 0,
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.rec("open", path);
        Ok(Arc::new(RecRead {
            fs: self.clone(),
            path: path.to_path_buf(),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.rec("rename", &from.join(to));
        Ok(())
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.rec("remove", path);
        Ok(())
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.rec("list", dir);
        Ok(vec!["listed".into()])
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.rec("sync_dir", dir);
        Ok(())
    }
    fn exists(&self, path: &Path) -> bool {
        self.rec("exists", path);
        true
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.rec("sync_file", path);
        Ok(())
    }
    fn nonce(&self) -> u64 {
        self.rec("nonce", Path::new(""));
        0x0123_4567_89AB_CDEF
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.rec("lock", path);
        Ok(Box::new(RecLock))
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.rec("lock_existing", path);
        Ok(Box::new(RecLock))
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.rec("io_clock", Path::new(""));
        Some(Arc::new(FixedClock(4242)))
    }
}

/// Whether the recorded call `c` is of `name` (its first word).
fn called(c: &str, name: &str) -> bool {
    c.split(' ').next() == Some(name)
}

/// Each call through the gate reaches the inner file system as itself.
#[test]
fn gated_fs_forwards_every_method() {
    let rec = RecordingFs::default();
    let g = GatedFs::new(Arc::new(rec.clone()), ControlConfig::default());
    let _ = rec.take();
    let p = Path::new("/d/x");
    let q = Path::new("/d/y");
    let expect = |name: &str, f: &dyn Fn()| {
        f();
        let calls = rec.take();
        assert!(
            calls.iter().any(|c| called(c, name)),
            "{name} was not forwarded; the inner file system saw {calls:?}"
        );
    };
    expect("create_dir_all", &|| g.create_dir_all(p).unwrap());
    expect("create_dir", &|| g.create_dir(p).unwrap());
    expect("remove_dir", &|| g.remove_dir(p).unwrap());
    expect("rename", &|| g.rename(p, q).unwrap());
    expect("remove", &|| g.remove(p).unwrap());
    expect("list", &|| {
        assert_eq!(g.list(p).unwrap(), vec!["listed".to_string()])
    });
    expect("sync_dir", &|| g.sync_dir(p).unwrap());
    expect("exists", &|| assert!(g.exists(p)));
    expect("sync_file", &|| g.sync_file(p).unwrap());
    expect("nonce", &|| assert_eq!(g.nonce(), 0x0123_4567_89AB_CDEF));
    expect("lock_existing", &|| drop(g.lock_existing(p).unwrap()));
    expect("lock", &|| drop(g.lock(p).unwrap()));
    expect("io_clock", &|| {
        assert_eq!(g.io_clock().expect("the inner clock").now_ns(), 4242)
    });
    for path in [Path::new("/d/000009.gtb"), Path::new("/d/MANIFEST-000001")] {
        let ctx = path.display().to_string();
        let f = g.open(path).unwrap();
        assert!(rec.take().iter().any(|c| called(c, "open")), "{ctx}: open");
        let mut buf = [0u8; 100];
        f.read_exact_at(0, &mut buf).unwrap();
        assert!(buf.iter().all(|&b| b == 0xAB), "{ctx}: read bytes");
        let calls = rec.take();
        assert!(
            calls.iter().any(|c| called(c, "read_exact_at")),
            "{ctx}: read_exact_at: {calls:?}"
        );
        let b = f.read_block(0, 300, None).unwrap();
        assert!(b.iter().all(|&x| x == 0xCD), "{ctx}: read_block bytes");
        let calls = rec.take();
        assert!(
            calls.iter().any(|c| called(c, "read_block")),
            "{ctx}: read_block not forwarded: {calls:?}"
        );
        assert!(
            !calls.iter().any(|c| called(c, "read_exact_at")),
            "{ctx}: read_block went through the default (read_exact_at): {calls:?}"
        );
        assert_eq!(f.len(), 1 << 20, "{ctx}: len");
        let mut w = g.create(path).unwrap();
        assert!(
            rec.take().iter().any(|c| called(c, "create")),
            "{ctx}: create"
        );
        w.append(b"abc").unwrap();
        w.flush().unwrap();
        w.sync().unwrap();
        assert_eq!(w.len(), 3, "{ctx}: writer len");
        let calls = rec.take();
        for name in ["append", "flush", "sync"] {
            assert!(
                calls.iter().any(|c| called(c, name)),
                "{ctx}: {name} not forwarded: {calls:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Limits

/// At `T` = `B` = 1, 6 foreground and 2 background threads: never more
/// than one of each inside the inner file system.
#[test]
fn forced_limits_bound_what_is_in_flight() {
    let (b, g) = blocked_gate(ControlConfig::default());
    g.force_limits(Some((1, 1)));
    let hs: Vec<_> = (0..8)
        .map(|t| {
            let g = Arc::clone(&g);
            thread::spawn(move || {
                let class = if t < 6 {
                    IoClass::Foreground
                } else {
                    IoClass::Background
                };
                let n = if t < 6 { 200 } else { 100 };
                let f = g.open(&table()).unwrap();
                let mut rng = SimRng::new(t);
                let mut buf = vec![0u8; PAGE as usize];
                for _ in 0..n {
                    let p = rng.below(16);
                    with_class(class, || f.read_exact_at(p * PAGE, &mut buf)).unwrap();
                    assert_eq!(buf[0], p as u8);
                }
            })
        })
        .collect();
    within("8 readers at T = B = 1", move || {
        for h in hs {
            h.join().unwrap();
        }
    });
    let (fg, bg, total) = b.blocker.peaks();
    assert!(
        fg <= 1 && bg <= 1 && total <= 2,
        "inside the file system at once: {fg} foreground, {bg} background, {total} in all"
    );
    let s = g.stats();
    assert_eq!((s.fg.ops, s.bg.ops), (1200, 200), "{s:?}");
    assert_eq!(s.fg.bytes, 1200 * PAGE, "{s:?}");
    assert!(
        s.fg.in_flight_peak <= 1 && s.bg.in_flight_peak <= 1,
        "{s:?}"
    );
    quiet(&s, "after the run");
}

/// `adaptive_io = false` counts but never waits: 40 reads are inside the
/// inner file system at once.
#[test]
fn static_mode_never_waits() {
    let (b, g) = blocked_gate(ControlConfig {
        adaptive: false,
        gap_prior: 1,
    });
    b.blocker.arm(&[0]);
    let done = Arc::new(AtomicBool::new(false));
    let hs: Vec<_> = (0..40)
        .map(|_| spawn_read(&g, IoClass::Foreground, 0, &done))
        .collect();
    let blocker = Arc::clone(&b.blocker);
    wait_until("40 reads inside at once", move || blocker.held() == 40);
    b.blocker.release();
    within("40 reads", move || {
        for h in hs {
            h.join().unwrap();
        }
    });
    let s = g.stats();
    assert_eq!(s.fg.ops, 40, "{s:?}");
    assert_eq!(s.fg.waits, 0, "static mode waited: {s:?}");
    assert_eq!(s.fg.in_flight_peak, 40, "{s:?}");
    assert_eq!(s.mode, gluon_storage::fs::gate::IoMode::Static, "{s:?}");
    quiet(&s, "after");
}

/// The floor: with a foreground op holding the only foreground permit and
/// another waiting, a background read is still admitted, as no background
/// op is in flight.
#[test]
fn the_background_floor_admits_while_foreground_waits() {
    let (b, g) = blocked_gate(ControlConfig::default());
    g.force_limits(Some((1, 1)));
    b.blocker.arm(&[0]);
    let (a_done, e_done, c_done) = (
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
        Arc::new(AtomicBool::new(false)),
    );
    let a = spawn_read(&g, IoClass::Foreground, 0, &a_done);
    let blocker = Arc::clone(&b.blocker);
    wait_until("the holder inside", move || blocker.held() == 1);
    let e = spawn_read(&g, IoClass::Foreground, 1, &e_done);
    let g2 = Arc::clone(&g);
    wait_until("a foreground waiter", move || g2.stats().fg.waiting == 1);
    let c = spawn_read(&g, IoClass::Background, 2, &c_done);
    within(
        "the background read beside a foreground waiter",
        move || c.join().unwrap(),
    );
    assert!(c_done.load(Ordering::SeqCst));
    assert!(
        !e_done.load(Ordering::SeqCst),
        "the foreground waiter ran past T = 1"
    );
    b.blocker.release();
    within("the rest", move || {
        a.join().unwrap();
        e.join().unwrap();
    });
    quiet(&g.stats(), "after");
}

/// Strict priority: a background op waits (its class at its cap); then a
/// foreground op waits. The foreground permit's release admits the
/// foreground waiter, and the background waiter keeps waiting until a
/// background permit is released.
#[test]
fn foreground_waiters_go_before_earlier_background_waiters() {
    let (b, g) = blocked_gate(ControlConfig::default());
    g.force_limits(Some((1, 1)));
    b.blocker.arm(&[0, 8 * PAGE]);
    let flags: Vec<_> = (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();
    // A: foreground holder (page 0); C: background holder (page 8).
    let a = spawn_read(&g, IoClass::Foreground, 0, &flags[0]);
    let c = spawn_read(&g, IoClass::Background, 8, &flags[1]);
    let blocker = Arc::clone(&b.blocker);
    wait_until("both holders inside", move || blocker.held() == 2);
    // D: a background waiter, first.
    let d = spawn_read(&g, IoClass::Background, 1, &flags[2]);
    let g2 = Arc::clone(&g);
    wait_until("a background waiter", move || g2.stats().bg.waiting == 1);
    // E: a foreground waiter, second.
    let e = spawn_read(&g, IoClass::Foreground, 1, &flags[3]);
    let g2 = Arc::clone(&g);
    wait_until("a foreground waiter", move || g2.stats().fg.waiting == 1);
    // A's release admits E.
    b.blocker.release_offset(0);
    within("the foreground waiter after A's release", move || {
        a.join().unwrap();
        e.join().unwrap();
    });
    assert!(
        !flags[2].load(Ordering::SeqCst),
        "the background waiter ran with a background op in flight at B = 1"
    );
    assert_eq!(g.stats().bg.waiting, 1, "{:?}", g.stats());
    // C's release admits D.
    b.blocker.release_offset(8 * PAGE);
    within("the background waiter after C's release", move || {
        c.join().unwrap();
        d.join().unwrap();
    });
    quiet(&g.stats(), "after");
}

/// `close` wakes the waiters of both classes and admits everything from
/// then on, while the holders are still inside.
#[test]
fn close_wakes_waiters_of_both_classes() {
    let (b, g) = blocked_gate(ControlConfig::default());
    g.force_limits(Some((1, 1)));
    b.blocker.arm(&[0, 8 * PAGE]);
    let flags: Vec<_> = (0..4).map(|_| Arc::new(AtomicBool::new(false))).collect();
    let a = spawn_read(&g, IoClass::Foreground, 0, &flags[0]);
    let c = spawn_read(&g, IoClass::Background, 8, &flags[1]);
    let blocker = Arc::clone(&b.blocker);
    wait_until("both holders inside", move || blocker.held() == 2);
    let d = spawn_read(&g, IoClass::Background, 1, &flags[2]);
    let e = spawn_read(&g, IoClass::Foreground, 2, &flags[3]);
    let g2 = Arc::clone(&g);
    wait_until("a waiter of each class", move || {
        let s = g2.stats();
        s.fg.waiting == 1 && s.bg.waiting == 1
    });
    g.close();
    within("the waiters after close", move || {
        d.join().unwrap();
        e.join().unwrap();
    });
    let more: Vec<_> = (0..6)
        .map(|i| {
            let class = if i % 2 == 0 {
                IoClass::Foreground
            } else {
                IoClass::Background
            };
            // Pages 9 to 14: the blocker holds pages 0 and 8 until the
            // release below, so a read of an armed page would hang whatever
            // the gate does.
            spawn_read(&g, class, 9 + i, &Arc::new(AtomicBool::new(false)))
        })
        .collect();
    within("reads after close, holders still inside", move || {
        for h in more {
            h.join().unwrap();
        }
    });
    let s = g.stats();
    assert_eq!((s.fg.waiting, s.bg.waiting), (0, 0), "{s:?}");
    b.blocker.release();
    within("the holders", move || {
        a.join().unwrap();
        c.join().unwrap();
    });
    quiet(&g.stats(), "after");
}

// ---------------------------------------------------------------------------
// Err and panic

#[test]
fn a_failed_gated_op_releases_its_permit() {
    gated_err_releases_permit();
}

/// Panics in the inner read once when armed.
#[derive(Debug, Clone)]
struct PanicFs {
    inner: Arc<dyn Fs>,
    armed: Arc<AtomicBool>,
}

#[derive(Debug)]
struct PanicRead {
    inner: Arc<dyn ReadableFile>,
    armed: Arc<AtomicBool>,
}

impl ReadableFile for PanicRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        if self.armed.swap(false, Ordering::SeqCst) {
            panic!("planted panic inside a gated read");
        }
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        if self.armed.swap(false, Ordering::SeqCst) {
            panic!("planted panic inside a gated read_block");
        }
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for PanicFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(PanicRead {
            inner: self.inner.open(path)?,
            armed: Arc::clone(&self.armed),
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
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
}

/// A panic inside a gated read releases its permit (the guard drops on
/// unwind), in each class, for `read_exact_at` and `read_block`.
#[test]
fn a_panic_inside_a_gated_op_releases_its_permit() {
    let sim = sim_with(SimDevice::mac());
    write_table_file(&sim, &table(), 4);
    let armed = Arc::new(AtomicBool::new(false));
    let pfs = PanicFs {
        inner: Arc::new(sim),
        armed: Arc::clone(&armed),
    };
    let g = Arc::new(GatedFs::new(Arc::new(pfs), ControlConfig::default()));
    g.force_limits(Some((1, 1)));
    let f = g.open(&table()).unwrap();
    for class in [IoClass::Foreground, IoClass::Background] {
        for block in [false, true] {
            let ctx = format!("{class:?}, read_block {block}");
            armed.store(true, Ordering::SeqCst);
            let r = catch_unwind(AssertUnwindSafe(|| {
                with_class(class, || {
                    if block {
                        f.read_block(0, PAGE as usize, None).map(|_| ())
                    } else {
                        let mut buf = vec![0u8; PAGE as usize];
                        f.read_exact_at(0, &mut buf)
                    }
                })
            }));
            assert!(r.is_err(), "{ctx}: the planted panic did not fire");
            let s = g.stats();
            assert_eq!(
                (s.fg.in_flight, s.bg.in_flight),
                (0, 0),
                "{ctx}: a panicking read kept its permit: {s:?}"
            );
            let (g2, ctx2) = (Arc::clone(&g), ctx.clone());
            within(&ctx, move || {
                let f = g2.open(&table()).unwrap();
                let mut buf = vec![0u8; PAGE as usize];
                for _ in 0..4 {
                    with_class(class, || f.read_exact_at(PAGE, &mut buf))
                        .unwrap_or_else(|e| panic!("{ctx2}: {e}"));
                }
            });
        }
    }
    quiet(&g.stats(), "after");
}

// ---------------------------------------------------------------------------
// Stats

/// Ops per class, bytes, the gated write hand-overs, and the ungated ops
/// of files that are not tables.
#[test]
fn stats_count_ops_per_class_and_the_gated_writes() {
    let sim = sim_with(SimDevice::mac());
    write_table_file(&sim, &table(), 16);
    let cfs = CountingFs::new(Arc::new(sim));
    let g = GatedFs::new(cfs.arc(), ControlConfig::default());
    let f = g.open(&table()).unwrap();
    let mut buf = vec![0u8; PAGE as usize];
    for i in 0..100 {
        f.read_exact_at((i % 16) * PAGE, &mut buf).unwrap();
    }
    with_class(IoClass::Background, || {
        for i in 0..30 {
            let b = f
                .read_block((i % 8) * PAGE, 2 * PAGE as usize, None)
                .unwrap();
            assert_eq!(b.len(), 2 * PAGE as usize);
        }
    });
    let s = g.stats();
    assert_eq!((s.fg.ops, s.bg.ops), (100, 30), "reads: {s:?}");
    assert_eq!(
        (s.fg.bytes, s.bg.bytes),
        (100 * PAGE, 60 * PAGE),
        "read bytes: {s:?}"
    );
    assert_eq!(
        s.fg.ops + s.bg.ops,
        cfs.counts.snap().gated(),
        "against the counts below"
    );

    // A file that is not a table: counted as ungated, never per class.
    let m = Path::new("/t/MANIFEST-000001");
    let mut w = g.create(m).unwrap();
    w.append(&[1u8; 5000]).unwrap();
    w.sync().unwrap();
    drop(w);
    let mf = g.open(m).unwrap();
    for _ in 0..5 {
        mf.read_exact_at(0, &mut buf[..100]).unwrap();
    }
    let s2 = g.stats();
    assert_eq!(
        (s2.fg.ops, s2.bg.ops),
        (100, 30),
        "a non-table file was gated: {s2:?}"
    );
    let other = cfs.counts.snap().other_data_ops;
    assert!(
        s2.ungated.ops >= 5 && s2.ungated.ops <= other,
        "ungated ops {} outside [5 reads, {other} data ops on non-table files]: {s2:?}",
        s2.ungated.ops
    );

    // Table write hand-overs take background permits, from any class:
    // an append that takes the bytes since the last hand-over past 1 MiB,
    // a flush, a sync. Smaller appends are not gated.
    let before = cfs.counts.snap();
    let mut w = g.create(Path::new("/t/000002.gtb")).unwrap();
    w.append(&vec![2u8; 600 << 10]).unwrap(); // 600 KiB: not gated
    w.append(&vec![2u8; 600 << 10]).unwrap(); // past 1 MiB: gated
    w.flush().unwrap(); // gated
    w.append(&[3u8; 10]).unwrap(); // not gated
    w.sync().unwrap(); // gated
    w.append(&vec![4u8; 2 << 20]).unwrap(); // 2 MiB at once: gated
    let s3 = g.stats();
    let d = cfs.counts.snap().minus(&before);
    drop(w);
    assert_eq!(d.table_writes, 4, "fixture: the counting rule");
    assert_eq!(
        (s3.fg.ops, s3.bg.ops - s2.bg.ops),
        (100, 4),
        "table write hand-overs from a foreground thread: {s3:?}"
    );
    quiet(&s3, "after");
}

/// The gate's counters on a real file system (the RAM disk): reads of a
/// table through `StdFs::uncached()` are counted and leave nothing in
/// flight.
#[test]
fn stats_on_std_fs() {
    let dir = TempDir::new("gate-std");
    let fs = StdFs::uncached();
    let path = dir.0.join("000001.gtb");
    write_table_file(&*fs, &path, 8);
    let g = Arc::new(GatedFs::new(fs, ControlConfig::default()));
    let n = Arc::new(AtomicU64::new(0));
    let hs: Vec<_> = (0..4)
        .map(|t| {
            let (g, path, n) = (Arc::clone(&g), path.clone(), Arc::clone(&n));
            thread::spawn(move || {
                let f = g.open(&path).unwrap();
                let mut buf = vec![0u8; PAGE as usize];
                let mut rng = SimRng::new(t);
                for _ in 0..500 {
                    let p = rng.below(8);
                    f.read_exact_at(p * PAGE, &mut buf).unwrap();
                    assert_eq!(buf[0], p as u8);
                    n.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();
    within("4 readers on StdFs", move || {
        for h in hs {
            h.join().unwrap();
        }
    });
    let s = g.stats();
    assert_eq!(s.fg.ops, n.load(Ordering::SeqCst), "{s:?}");
    assert_ne!(
        s.mode,
        gluon_storage::fs::gate::IoMode::Static,
        "StdFs has a clock: {s:?}"
    );
    quiet(&s, "after");
}
