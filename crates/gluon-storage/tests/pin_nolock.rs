//! Fix F2 (`the design notes`), requirement 1: a
//! read pins the current version without taking a lock that the writer
//! path holds.
//!
//! # How this is observed through the public API
//!
//! This binary installs a global allocator that forwards to `System` but
//! can **stall the writer thread at an allocation**: when the writer thread
//! is armed, every allocation it makes outside a file-system call parks it
//! until the test releases it. While it is parked, the test waits for the
//! reader threads to finish `READERS + 1` more reads. Each reader has at
//! most one read in flight when the stall begins, so at least one of those
//! reads pinned the current version while the writer was stalled.
//!
//! The writer runs puts that force a memtable switch, a flush and a
//! compaction, then an explicit `flush` and `compact`, so it is stalled at
//! every allocation of every version install. If `pin` takes a lock that
//! the writer holds across any of those allocations (today: the `current`
//! mutex, held while the next `SuperVersion` is built and boxed), the
//! readers stop and the test fails, naming the stall.
//!
//! The writer is never stalled inside an `Fs` call (the test wraps the
//! `SimFs` and marks those calls): `SimFs` has its own internal locks,
//! which readers also take to read table blocks, and those are not what
//! this test is about.
//!
//! # Knobs
//!
//! - `GLUON_PIN_STALL_SPINS`: how many yields the test waits for reader
//!   progress at one stall before calling the readers blocked (default
//!   20,000,000: one to a few seconds). A bound in yields, not wall time.
//!   A lock-free pin needed at most about 10,000 in local runs.
//! - `GLUON_PIN_READERS`: reader threads (default 2).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::env;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;

use gluon_storage::fs::{Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::{Db, Options};

// ---------------------------------------------------------------------------
// Stalling allocator

struct Stalling;

thread_local! {
    // `const` initialisers and no destructors: reading these never
    // allocates, so the allocator can use them.
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static IN_FS: Cell<u32> = const { Cell::new(0) };
}

/// Whether armed threads stall at all; cleared to let the writer finish.
static ENABLED: AtomicBool = AtomicBool::new(false);
/// Stalls begun so far.
static STALLS: AtomicU64 = AtomicU64::new(0);
/// The test releases stall `n` by storing `n` here.
static RELEASED: AtomicU64 = AtomicU64::new(0);

fn maybe_stall() {
    let armed =
        ARMED.try_with(Cell::get).unwrap_or(false) && IN_FS.try_with(Cell::get).unwrap_or(1) == 0;
    if !armed || !ENABLED.load(Ordering::Acquire) {
        return;
    }
    let n = STALLS.fetch_add(1, Ordering::AcqRel) + 1;
    while RELEASED.load(Ordering::Acquire) < n && ENABLED.load(Ordering::Acquire) {
        std::hint::spin_loop();
        thread::yield_now();
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The stall runs before the
// forward, touches only atomics and `const` thread-locals, and never
// allocates.
unsafe impl GlobalAlloc for Stalling {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        maybe_stall();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        maybe_stall();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        maybe_stall();
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System` underneath.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Stalling = Stalling;

/// Runs `f` marked as inside a file-system call: no stalls.
fn in_fs<R>(f: impl FnOnce() -> R) -> R {
    IN_FS.with(|d| d.set(d.get() + 1));
    let r = f();
    IN_FS.with(|d| d.set(d.get() - 1));
    r
}

// ---------------------------------------------------------------------------
// An `Fs` that marks its calls

struct Marked(Arc<dyn Fs>);

impl fmt::Debug for Marked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Marked")
    }
}

#[derive(Debug)]
struct MarkedW(Option<Box<dyn WritableFile>>);

#[derive(Debug)]
struct MarkedR(Option<Arc<dyn ReadableFile>>);

impl Drop for MarkedW {
    fn drop(&mut self) {
        in_fs(|| drop(self.0.take()));
    }
}

impl Drop for MarkedR {
    fn drop(&mut self) {
        in_fs(|| drop(self.0.take()));
    }
}

impl WritableFile for MarkedW {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        in_fs(|| self.0.as_mut().unwrap().append(data))
    }
    fn flush(&mut self) -> io::Result<()> {
        in_fs(|| self.0.as_mut().unwrap().flush())
    }
    fn sync(&mut self) -> io::Result<()> {
        in_fs(|| self.0.as_mut().unwrap().sync())
    }
    fn len(&self) -> u64 {
        in_fs(|| self.0.as_ref().unwrap().len())
    }
}

impl ReadableFile for MarkedR {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        in_fs(|| self.0.as_ref().unwrap().read_exact_at(offset, buf))
    }
    fn len(&self) -> u64 {
        in_fs(|| self.0.as_ref().unwrap().len())
    }
}

impl Fs for Marked {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        in_fs(|| self.0.create_dir_all(path))
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let f = in_fs(|| self.0.create(path))?;
        Ok(Box::new(MarkedW(Some(f))))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let f = in_fs(|| self.0.open(path))?;
        Ok(Arc::new(MarkedR(Some(f))))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        in_fs(|| self.0.rename(from, to))
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        in_fs(|| self.0.remove(path))
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        in_fs(|| self.0.list(dir))
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        in_fs(|| self.0.sync_dir(dir))
    }
    fn exists(&self, path: &Path) -> bool {
        in_fs(|| self.0.exists(path))
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        in_fs(|| self.0.sync_file(path))
    }
    fn nonce(&self) -> u64 {
        in_fs(|| self.0.nonce())
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        in_fs(|| self.0.lock(path))
    }
    fn read_all(&self, path: &Path) -> io::Result<Vec<u8>> {
        in_fs(|| self.0.read_all(path))
    }
}

// ---------------------------------------------------------------------------
// The test

fn env_u64(name: &str) -> Option<u64> {
    env::var(name).ok().map(|s| {
        s.trim()
            .parse::<u64>()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

fn small() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 2048;
        o.wal_segment_bytes = 4096;
        o.block_bytes = 256;
        o.table_bytes = 2048;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 8192;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o
    }
}

fn key(k: u64) -> Vec<u8> {
    format!("k{k:04}").into_bytes()
}

fn tables(fs: &SimFs) -> Vec<String> {
    fs.list(Path::new("/db"))
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect()
}

#[test]
fn readers_pin_while_the_writer_is_stalled_inside_an_install() {
    const SEED: u64 = 0xF2;
    let readers = env_u64("GLUON_PIN_READERS").unwrap_or(2).max(1) as usize;
    let spins = env_u64("GLUON_PIN_STALL_SPINS").unwrap_or(20_000_000);

    let sim = SimFs::new();
    let db = Arc::new(
        Db::open(
            Arc::new(Marked(Arc::new(sim.clone()))),
            Path::new("/db"),
            small(),
        )
        .unwrap(),
    );
    // Prefill, unarmed: tables at L0 and L1 and a part-full memtable.
    for i in 0..400u64 {
        db.put(&key(i % 150), &i.to_le_bytes().repeat(3)).unwrap();
    }
    let tables_before = tables(&sim);

    let reads = Arc::new(AtomicU64::new(0));
    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::new();
    for r in 0..readers {
        let (db, reads, stop) = (Arc::clone(&db), Arc::clone(&reads), Arc::clone(&stop));
        handles.push(thread::spawn(move || {
            let mut rng = SimRng::new(SEED * 100 + r as u64);
            while !stop.load(Ordering::Acquire) {
                let k = rng.below(160);
                match rng.below(3) {
                    0 => {
                        db.get(&key(k)).unwrap();
                    }
                    1 => {
                        let ks = [key(k), key((k + 7) % 160), key((k + 31) % 160)];
                        let ks: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
                        db.multi_get(&ks).unwrap();
                    }
                    _ => {
                        db.scan(&key(k), None, 4).unwrap();
                    }
                }
                reads.fetch_add(1, Ordering::AcqRel);
            }
        }));
    }

    // The writer, armed: puts that fill the memtable (a switch, a flush and
    // a compaction), then an explicit flush and compaction.
    let done = Arc::new(AtomicBool::new(false));
    STALLS.store(0, Ordering::Release);
    RELEASED.store(0, Ordering::Release);
    ENABLED.store(true, Ordering::Release);
    let writer = {
        let (db, done) = (Arc::clone(&db), Arc::clone(&done));
        thread::spawn(move || {
            ARMED.with(|a| a.set(true));
            for i in 400..460u64 {
                db.put(&key(i % 150), &i.to_le_bytes().repeat(3)).unwrap();
            }
            db.flush().unwrap();
            db.compact().unwrap();
            ARMED.with(|a| a.set(false));
            done.store(true, Ordering::Release);
        })
    };

    let mut blocked: Option<String> = None;
    let mut max_wait = 0u64;
    loop {
        let n = STALLS.load(Ordering::Acquire);
        if n > RELEASED.load(Ordering::Acquire) {
            // The writer is parked at stall n. Wait for READERS + 1 reads.
            let c0 = reads.load(Ordering::Acquire);
            let mut waited = 0;
            while reads.load(Ordering::Acquire) < c0 + readers as u64 + 1 && waited < spins {
                thread::yield_now();
                waited += 1;
            }
            max_wait = max_wait.max(waited);
            if waited >= spins {
                blocked = Some(format!(
                    "seed {SEED}: readers completed {} of {} reads in {spins} yields while the \
                     writer was stalled at allocation #{n} of its armed section: a read is \
                     waiting on a lock the writer path holds (pin must not take one)",
                    reads.load(Ordering::Acquire) - c0,
                    readers + 1
                ));
                ENABLED.store(false, Ordering::Release);
            }
            RELEASED.store(n, Ordering::Release);
        } else if done.load(Ordering::Acquire) {
            break;
        } else {
            thread::yield_now();
        }
    }
    ENABLED.store(false, Ordering::Release);
    writer.join().unwrap();
    stop.store(true, Ordering::Release);
    for h in handles {
        h.join().unwrap();
    }

    let stalls = STALLS.load(Ordering::Acquire);
    eprintln!("stalls {stalls}, longest wait {max_wait} yields");
    if let Some(b) = blocked {
        panic!("{b}");
    }
    // The armed section did install new versions.
    assert!(stalls > 0, "the writer never stalled");
    assert_ne!(
        tables(&sim),
        tables_before,
        "the armed section created or removed no table"
    );
}
