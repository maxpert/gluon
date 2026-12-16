//! Slice 054 (the wired frame arena): shared helpers for
//! `tests/wired_frames_*.rs` in `gluon-storage`.
//!
//! Every file that includes this module declares `mod g3c_util; mod
//! g3d_util; mod g4_util; mod wired_util;`.
//!
//! # The interface under test (slice 054, the engine)
//!
//! ```text
//! Options::wire_frames: bool          default true: the cache's frames come from a
//!                                     wired arena (macOS; elsewhere allocated, not wired)
//! Db::frame_stats() -> FrameStats     #[doc(hidden)]
//! FrameStats { wired, arena_frames, wired_bytes, fallbacks }
//! gluon_sys::WiredFrames::fail_mlock(on)
//!                                     test hook: every mlock fails (process-wide)
//! gluon_sys::vm_wired(addr, len)      macOS oracle: the range is user-wired
//! page::canary::Canary::ArenaDoubleHandout   (--cfg gluon_canary)
//! ```
//!
//! # What "a frame read" is
//!
//! [`WiredFs`] wraps a file system and logs, for every `read_exact_at` of
//! a table file, its offset, length and destination address, and whether
//! the destination's VM pages were wired at the moment of the read
//! (`gluon_sys::vm_wired`, macOS; `None` elsewhere). A point miss that
//! reads one page reads it straight into its cache frame (slice 045,
//! `ReadScratch::read_frame`): a 4,096-byte `read_exact_at` into a
//! 4 KiB-aligned destination. Multi-page reads go through `read_block`
//! into a scratch buffer and are not frame reads.
//!
//! Seeds: `GLUON_WIRED_SEED` replays one seed; otherwise
//! `0..GLUON_WIRED_SEEDS` (default per test, at most 20 in the Small
//! loop). Every failure message names its seed.

#![allow(dead_code)]

use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::cache::PAGE_CHARGE;
use gluon_storage::db::FrameStats;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, WritableFile};
use gluon_storage::pipeline::SPARE_PAGES;
use gluon_storage::table2::PAGE_SIZE;
use gluon_storage::{Db, IterOptions, Options};

use crate::g3c_util::{self, show};
use crate::g4_util::{
    PAGE_COST, Region, Rng, Store, all_inline, assert_charge, quarter_runs, read_opts,
};

/// Bytes of a page.
pub const PS: usize = PAGE_SIZE;
/// The largest slab the arena wires at once.
pub const SLAB: u64 = 1 << 20;
/// The thread count the memory-budget bound allows spare frames for. The
/// spec's "threads × `SPARE_PAGES`" names no thread count; 64 is a generous
/// cap (the bench runs at most 8 readers).
pub const BOUND_THREADS: u64 = 64;
/// The spec's "small headroom", which it does not size: the bound allows
/// 1 MiB.
pub const HEADROOM: u64 = 1 << 20;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_WIRED_SEED` replays one seed; otherwise `0..GLUON_WIRED_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_WIRED_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_WIRED_SEEDS").unwrap_or(default)).collect()
}

// ---------------------------------------------------------------------------
// The memory-budget bound (acceptance 4)

/// The most bytes the arena of a store with a block cache of `cache` bytes
/// may hold: the cache's capacity, the spare frames of
/// [`BOUND_THREADS`] threads, and [`HEADROOM`].
pub fn arena_bound(cache: u64) -> u64 {
    cache + BOUND_THREADS * SPARE_PAGES as u64 * PS as u64 + HEADROOM
}

/// The most bytes it may have wired: [`arena_bound`] in whole slabs.
pub fn wired_bound(cache: u64) -> u64 {
    arena_bound(cache).next_multiple_of(SLAB)
}

/// Acceptance 4: the arena's size and its wired bytes are within the
/// bounds for a cache of `cache` bytes.
pub fn assert_within_bound(st: &FrameStats, cache: u64, ctx: &str) {
    let arena = st.arena_frames * PS as u64;
    assert!(
        arena <= arena_bound(cache),
        "{ctx}: the arena holds {} frames ({arena} B), past cache {cache} B + {BOUND_THREADS} \
         threads × {SPARE_PAGES} spares + {HEADROOM} B headroom = {} B",
        st.arena_frames,
        arena_bound(cache)
    );
    assert!(
        st.wired_bytes <= wired_bound(cache),
        "{ctx}: {} B wired, past {} B (the bound in whole 1 MiB slabs)",
        st.wired_bytes,
        wired_bound(cache)
    );
    assert!(
        st.wired_bytes <= arena.next_multiple_of(SLAB),
        "{ctx}: {} B wired, more than the arena's {arena} B in whole slabs",
        st.wired_bytes
    );
}

/// Frames a cache of `cache` bytes holds at most (each charged
/// `PAGE_CHARGE`, its entry aside): what the arena must at least hold.
pub fn cache_frames(cache: u64) -> u64 {
    cache / PAGE_CHARGE
}

// ---------------------------------------------------------------------------
// A file system that logs each table read's destination and wired state

/// One `read_exact_at` of a table file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WiredRead {
    pub offset: u64,
    pub len: usize,
    /// The address of the first byte the read filled.
    pub dest: usize,
    /// Whether `[dest, dest + len)` was wired when the read returned
    /// (macOS); `None` elsewhere.
    pub wired: Option<bool>,
}

impl WiredRead {
    /// A single-page read into a 4 KiB-aligned destination: a frame read.
    pub fn is_frame_read(&self) -> bool {
        self.len == PS && self.dest.is_multiple_of(PS)
    }
}

/// A wrapper `Fs` logging every `read_exact_at` of every table file
/// (`*.gtb`) with its destination and wired state; everything else is
/// forwarded.
#[derive(Debug, Clone)]
pub struct WiredFs {
    pub inner: Arc<dyn Fs>,
    pub log: Arc<Mutex<Vec<WiredRead>>>,
}

impl WiredFs {
    pub fn over(inner: Arc<dyn Fs>) -> WiredFs {
        WiredFs {
            inner,
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// The reads logged so far, emptying the log.
    pub fn take(&self) -> Vec<WiredRead> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[cfg(target_os = "macos")]
fn wired_now(dest: usize, len: usize) -> Option<bool> {
    (len > 0).then(|| gluon_sys::vm_wired(dest, len).expect("vm_wired"))
}

#[cfg(not(target_os = "macos"))]
fn wired_now(_: usize, _: usize) -> Option<bool> {
    None
}

#[derive(Debug)]
struct WiredReader {
    inner: Arc<dyn ReadableFile>,
    log: Option<Arc<Mutex<Vec<WiredRead>>>>,
}

impl ReadableFile for WiredReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let r = self.inner.read_exact_at(offset, buf);
        if let Some(l) = &self.log {
            let dest = buf.as_ptr().addr();
            let wired = wired_now(dest, buf.len());
            l.lock().unwrap().push(WiredRead {
                offset,
                len: buf.len(),
                dest,
                wired,
            });
        }
        r
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.inner.read_block(offset, len, spare)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for WiredFs {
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
        let table = path.extension().is_some_and(|e| e == "gtb");
        Ok(Arc::new(WiredReader {
            inner: self.inner.open(path)?,
            log: table.then(|| Arc::clone(&self.log)),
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
}

/// `s` reopened with `opts` over a [`WiredFs`], its table loaded, the log
/// empty.
pub fn open_wired(s: &Store, opts: Options, ctx: &str) -> (Db, WiredFs) {
    let wfs = WiredFs::over(Arc::new(s.sim.clone()));
    let db =
        Db::open(wfs.arc(), g3c_util::dir(), opts).unwrap_or_else(|e| panic!("{ctx}: reopen: {e}"));
    db.check_table_cache()
        .unwrap_or_else(|e| panic!("{ctx}: load the table: {e}"));
    wfs.take();
    (db, wfs)
}

/// Every key of `s` by `get` (in key order), against the model; the frame
/// reads they made.
pub fn gets_logging_frames(db: &Db, wfs: &WiredFs, s: &Store, ctx: &str) -> Vec<WiredRead> {
    wfs.take();
    g3c_util::check_gets(db, &s.model, &s.keys, ctx);
    wfs.take()
        .into_iter()
        .filter(WiredRead::is_frame_read)
        .collect()
}

// ---------------------------------------------------------------------------
// Concurrent reads (acceptance 5; the engine canary's named test)

/// Runs `f` on `threads` threads (index passed) and propagates the first
/// panic with its message. Under `--cfg gluon_canary` the calling
/// thread's planted bug is planted on each thread too.
pub fn on_threads(threads: usize, f: impl Fn(usize) + Sync) {
    #[cfg(gluon_canary)]
    let planted = gluon_storage::page::canary::planted();
    let f = &f;
    std::thread::scope(|sc| {
        let hs: Vec<_> = (0..threads)
            .map(|t| {
                sc.spawn(move || {
                    #[cfg(gluon_canary)]
                    gluon_storage::page::canary::plant(planted);
                    f(t)
                })
            })
            .collect();
        let mut first = None;
        for h in hs {
            if let Err(p) = h.join() {
                first.get_or_insert(p);
            }
        }
        if let Some(p) = first {
            std::panic::resume_unwind(p);
        }
    });
}

/// Acceptance 5: `threads` threads read `s` through `db` (a small cache,
/// so frames are evicted, recycled and given back to the arena all the
/// time), each from its own generator drawn from `seed`: `get`s of
/// random keys, `multi_get` batches, short scans, and iterators that seek
/// and step, all against the model. A frame handed out while another
/// reader or the cache still holds it serves another page's bytes: a
/// wrong answer, or a corruption error.
pub fn concurrent_reads_match_the_model(
    db: &Db,
    s: &Store,
    threads: usize,
    ops: usize,
    seed: u64,
    ctx: &str,
) {
    let n = s.keys.len() as u64;
    on_threads(threads, |t| {
        let ctx = format!("{ctx}: seed {seed}, thread {t}");
        let mut rng = Rng::new(seed ^ ((t as u64 + 1) << 32));
        for op in 0..ops {
            let k = &s.keys[rng.below(n) as usize];
            match rng.below(10) {
                0..=5 => {
                    let got = db
                        .get(k)
                        .unwrap_or_else(|e| panic!("{ctx}, op {op}: get {}: {e}", show(k)));
                    assert!(
                        got.as_ref() == s.model.get(k),
                        "{ctx}, op {op}: get {}: got {:?} B, want {:?} B",
                        show(k),
                        got.as_ref().map(Vec::len),
                        s.model.get(k).map(Vec::len)
                    );
                }
                6 => {
                    let batch: Vec<Vec<u8>> = (0..1 + rng.below(16))
                        .map(|_| s.keys[rng.below(n) as usize].clone())
                        .collect();
                    g3c_util::check_multi_get(db, &s.model, &batch, &format!("{ctx}, op {op}"));
                }
                7 | 8 => {
                    let limit = 1 + rng.below(40) as usize;
                    g3c_util::check_scan(db, &s.model, k, None, limit, &format!("{ctx}, op {op}"));
                }
                _ => {
                    let mut it = db
                        .iter(IterOptions::default())
                        .unwrap_or_else(|e| panic!("{ctx}, op {op}: iter: {e}"));
                    it.seek(k)
                        .unwrap_or_else(|e| panic!("{ctx}, op {op}: seek {}: {e}", show(k)));
                    let mut want = s.model.range(k.clone()..);
                    for step in 0..1 + rng.below(30) {
                        let w = want.next();
                        let got = it.key().zip(it.value());
                        assert!(
                            got == w.map(|(a, b)| (a.as_slice(), b.as_slice())),
                            "{ctx}, op {op}: iterator from {}, step {step}: got {:?}, want {:?}",
                            show(k),
                            got.map(|(a, _)| show(a)),
                            w.map(|(a, _)| show(a))
                        );
                        if w.is_none() {
                            break;
                        }
                        it.next()
                            .unwrap_or_else(|e| panic!("{ctx}, op {op}: next at step {step}: {e}"));
                    }
                }
            }
        }
    });
}

/// The store the wired-state and correctness tests read: 3,000 keys of
/// inline values, then 600 with a run value every fourth.
pub fn small_store(ctx: &str) -> Store {
    Store::build(
        ctx,
        &[
            Region::new("a", 3_000, all_inline),
            Region::new("b", 600, quarter_runs),
        ],
    )
}

/// The engine's frames are never wired off macOS: nothing to check there.
fn assert_some_wired(db: &Db, ctx: &str) {
    let st = db.frame_stats();
    #[cfg(target_os = "macos")]
    assert!(
        st.wired_bytes > 0,
        "{ctx}: no frame came from the wired arena: {st:?}"
    );
    #[cfg(not(target_os = "macos"))]
    let _ = (st, ctx);
}

/// Acceptance 5, 8 threads (named test of the engine canary
/// `ArenaDoubleHandout`): [`concurrent_reads_match_the_model`] through a
/// cache of 32 pages, the charge invariants after, and every key again.
pub fn concurrent_reads_case(seed: u64) {
    let ctx = format!("concurrent reads: seed {seed}");
    let s = small_store(&ctx);
    let cache = 32 * PAGE_COST;
    let (db, _wfs) = open_wired(&s, read_opts(cache), &ctx);
    concurrent_reads_match_the_model(&db, &s, 8, 1_500, seed, &ctx);
    assert_charge(&db, cache, &ctx);
    assert_some_wired(&db, &ctx);
    assert_within_bound(&db.frame_stats(), cache, &ctx);
    g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: every key after"));
    db.close().unwrap();
}

/// Acceptance 5, one thread (named test of the engine canary
/// `ArenaDoubleHandout`, deterministic): [`concurrent_reads_match_the_model`]
/// through a cache of 16 pages, so frames are evicted and given back to
/// the arena all the time.
pub fn recycled_reads_case(seed: u64) {
    let ctx = format!("recycled frames: seed {seed}");
    let s = small_store(&ctx);
    let cache = 16 * PAGE_COST;
    let (db, _wfs) = open_wired(&s, read_opts(cache), &ctx);
    concurrent_reads_match_the_model(&db, &s, 1, 6_000, seed, &ctx);
    assert_charge(&db, cache, &ctx);
    assert_some_wired(&db, &ctx);
    assert_within_bound(&db.frame_stats(), cache, &ctx);
    db.close().unwrap();
}
