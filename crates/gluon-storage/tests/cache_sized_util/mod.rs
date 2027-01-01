//! Shared helpers for the `tests/cache_sized_*.rs` tests: the block cache holds right-sized blocks.
//!
//! # The seam: `SizedFs`
//!
//! [`SizedFs`] wraps any [`Fs`] and controls what `read_block` hands the
//! engine, through a shared [`Ctl`]:
//!
//! - [`Mode::Forward`]: the inner file's own `read_block`. Exact-sized on
//!   `SimFs` and the cached `StdFs` (the trait default); the aligned buffer
//!   of the one aligned OS read on the uncached `StdFs`.
//! - [`Mode::Aligned`]: the block inside a fresh 4096-aligned buffer of
//!   `[floor(off, 4096), ceil(off + len, 4096))`, at `start = off % 4096`:
//!   where an unaligned block lands on a real uncached read.
//! - [`Mode::Wide`]: one more page in front, and the buffer at least three
//!   times the framed block: an oversized buffer well past 2x.
//!
//! In both oversized modes every byte outside the block's range is
//! [`JUNK`], so a copy of the wrong range is caught by the results.
//!
//! The wrapper also counts `read_block` calls (a cache hit makes none),
//! records the last framed length, counts its own fresh buffers, and can
//! refuse reads ([`Ctl::set_fail`]) or flip a byte inside the block
//! ([`Ctl::set_corrupt`]).
//!
//! The wrapper allocates nothing on `read_block` beyond its buffer (no
//! logging, no formatting), so allocation counts see only the engine.

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::hash::{BuildHasher, RandomState};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};

use gluon_storage::fs::{BlockBuf, Fs, ReadableFile, SimRng, WritableFile};
use gluon_storage::{Db, Options, WriteBatch};
use gluon_sys::AlignedBuf;

pub const PAGE: usize = 4096;
/// The byte every position outside the block's range holds.
pub const JUNK: u8 = 0xA5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    Forward,
    Aligned,
    Wide,
}

impl Mode {
    fn code(self) -> u8 {
        match self {
            Mode::Forward => 0,
            Mode::Aligned => 1,
            Mode::Wide => 2,
        }
    }

    fn of(code: u8) -> Mode {
        match code {
            1 => Mode::Aligned,
            2 => Mode::Wide,
            _ => Mode::Forward,
        }
    }

    /// `(start, buffer length)` of a read of `len` bytes at `offset` in
    /// this mode; `None` for `Forward`.
    pub fn layout(self, offset: u64, len: usize) -> Option<(usize, usize)> {
        let in_page = (offset % PAGE as u64) as usize;
        match self {
            Mode::Forward => None,
            Mode::Aligned => Some((in_page, (in_page + len).div_ceil(PAGE) * PAGE)),
            Mode::Wide => {
                let start = PAGE + in_page;
                Some((start, (start + 3 * len).div_ceil(PAGE) * PAGE))
            }
        }
    }
}

/// The wrapper's switches and counters, shared by every file it opens.
#[derive(Debug, Default)]
pub struct Ctl {
    mode: AtomicU8,
    fail: AtomicBool,
    corrupt: AtomicBool,
    /// `read_block` calls, refused ones included.
    pub reads: AtomicU64,
    /// The framed length of the last `read_block` call.
    pub last_len: AtomicU64,
    /// `read_block` results whose buffer was larger than the range.
    pub oversized: AtomicU64,
    /// The largest `alloc_len() - len` seen.
    pub max_excess: AtomicU64,
    /// Fresh buffers the wrapper allocated (oversized modes only).
    pub fresh: AtomicU64,
}

impl Ctl {
    pub fn mode(&self) -> Mode {
        Mode::of(self.mode.load(Ordering::SeqCst))
    }
    pub fn set_mode(&self, m: Mode) {
        self.mode.store(m.code(), Ordering::SeqCst);
    }
    /// Refuse every `read_block` with an I/O error.
    pub fn set_fail(&self, on: bool) {
        self.fail.store(on, Ordering::SeqCst);
    }
    /// Flip a byte in the middle of every block read (oversized modes).
    pub fn set_corrupt(&self, on: bool) {
        self.corrupt.store(on, Ordering::SeqCst);
    }
    pub fn reads(&self) -> u64 {
        self.reads.load(Ordering::SeqCst)
    }
    pub fn last_len(&self) -> u64 {
        self.last_len.load(Ordering::SeqCst)
    }
    pub fn oversized(&self) -> u64 {
        self.oversized.load(Ordering::SeqCst)
    }
    pub fn max_excess(&self) -> u64 {
        self.max_excess.load(Ordering::SeqCst)
    }
    pub fn fresh(&self) -> u64 {
        self.fresh.load(Ordering::SeqCst)
    }
}

/// See the module notes.
#[derive(Debug, Clone)]
pub struct SizedFs {
    pub inner: Arc<dyn Fs>,
    pub ctl: Arc<Ctl>,
}

impl SizedFs {
    pub fn new(inner: Arc<dyn Fs>, mode: Mode) -> SizedFs {
        let ctl = Arc::new(Ctl::default());
        ctl.set_mode(mode);
        SizedFs { inner, ctl }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

#[derive(Debug)]
struct SizedReader {
    inner: Arc<dyn ReadableFile>,
    ctl: Arc<Ctl>,
}

impl ReadableFile for SizedReader {
    /// A point read reads its key and value pages with `read_exact_at` into the engine's own buffer,
    /// so these are counted, refused and corrupted like `read_block` (there is no buffer to
    /// oversize).
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let ctl = &self.ctl;
        ctl.reads.fetch_add(1, Ordering::SeqCst);
        ctl.last_len.store(buf.len() as u64, Ordering::SeqCst);
        if ctl.fail.load(Ordering::SeqCst) {
            return Err(io::Error::other("cache_sized: read refused"));
        }
        self.inner.read_exact_at(offset, buf)?;
        if !buf.is_empty() && ctl.corrupt.load(Ordering::SeqCst) {
            let mid = buf.len() / 2;
            buf[mid] ^= 0x01;
        }
        Ok(())
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let ctl = &self.ctl;
        ctl.reads.fetch_add(1, Ordering::SeqCst);
        ctl.last_len.store(len as u64, Ordering::SeqCst);
        if ctl.fail.load(Ordering::SeqCst) {
            return Err(io::Error::other("cache_sized: read refused"));
        }
        let b = match ctl.mode().layout(offset, len) {
            None => self.inner.read_block(offset, len, spare)?,
            Some((start, total)) => {
                let mut buf = match spare.map(BlockBuf::into_inner) {
                    Some(b) if b.len() >= total => b,
                    _ => {
                        ctl.fresh.fetch_add(1, Ordering::SeqCst);
                        AlignedBuf::zeroed(total, PAGE)?
                    }
                };
                buf.fill(JUNK);
                self.inner
                    .read_exact_at(offset, &mut buf[start..start + len])?;
                if len > 0 && ctl.corrupt.load(Ordering::SeqCst) {
                    buf[start + len / 2] ^= 0x01;
                }
                BlockBuf::new(buf, start, len)?
            }
        };
        if b.alloc_len() > len {
            ctl.oversized.fetch_add(1, Ordering::SeqCst);
            ctl.max_excess
                .fetch_max((b.alloc_len() - len) as u64, Ordering::SeqCst);
        }
        Ok(b)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for SizedFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        Ok(Arc::new(SizedReader {
            inner,
            ctl: Arc::clone(&self.ctl),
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
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// Tables

/// The paths of the table files in `dir`, in name order.
pub fn tables(fs: &dyn Fs, dir: &Path) -> Vec<PathBuf> {
    fs.list(dir)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| dir.join(n))
        .collect()
}

// ---------------------------------------------------------------------------
// Stores

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// Options that keep one flush as one table and never compact on their
/// own: rows stay where the test put them.
pub fn opts(cache: u64) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.table_bytes = 256 << 20;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        o.level_base_bytes = 256 << 20;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        // These shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

/// `n` unique keys `key{:08}`. Values are `small` bytes (1 to `small`, or
/// exactly `small` if `fixed`), and one in 40 is 5,000 to 13,000 bytes if
/// `big`, so some blocks span several pages.
pub fn model(seed: u64, n: usize, small: u64, fixed: bool, big: bool) -> Model {
    let mut rng = SimRng::new(seed ^ 0x0021_CAC4E);
    let mut m = Model::new();
    while m.len() < n {
        let k = format!("key{:08}", rng.below(100_000_000)).into_bytes();
        let len = if big && rng.chance(1, 40) {
            5000 + rng.below(8000)
        } else if fixed {
            small
        } else {
            1 + rng.below(small)
        };
        let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        m.insert(k, v);
    }
    m
}

/// A store at `dir` on `fs` holding `m`, flushed to one table.
pub fn load(fs: Arc<dyn Fs>, dir: &Path, m: &Model, cache: u64) -> Db {
    load_with(fs, dir, m, opts(cache))
}

/// [`load`] with the options `o`.
pub fn load_with(fs: Arc<dyn Fs>, dir: &Path, m: &Model, o: Options) -> Db {
    let db = Db::open(fs, dir, o).unwrap();
    let mut b = WriteBatch::new();
    for (k, v) in m {
        b.put(k, v);
        if b.len() >= 256 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    if !b.is_empty() {
        db.write(&b, false).unwrap();
    }
    db.flush().unwrap();
    db
}

// ---------------------------------------------------------------------------
// Seeds and scratch directories

/// `GLUON_<var>_SEED` replays one seed; else `GLUON_<var>_SEEDS` seeds
/// (default `default`) from 0.
pub fn seeds(var: &str, default: u64) -> Vec<u64> {
    if let Some(s) = std::env::var(format!("GLUON_{var}_SEED"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var(format!("GLUON_{var}_SEEDS"))
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(default);
    (0..n).collect()
}

/// A fresh directory `$TMPDIR/gluon-sized-<name>-<random>`, removed again when the test passes. The
/// random part only keeps concurrent runs apart; no result depends on it.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = std::env::temp_dir().join(format!("gluon-sized-{name}-{r:016x}"));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}
