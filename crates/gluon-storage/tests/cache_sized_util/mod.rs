//! Shared helpers for the slice 021 tests (`tests/cache_sized_*.rs`): the
//! block cache holds right-sized blocks.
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
//! # Residency probe
//!
//! [`resident`] counts the cached blocks of a store without changing which
//! are cached: with reads refused, a `get` of a block's last key is `Ok`
//! exactly when the block is cached (a hit makes no `Fs` call); a miss is
//! an I/O error, and a failed read caches nothing and does not poison the
//! store (a read error is not a write error, `db.rs`).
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

use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::{BlockBuf, Fs, ReadableFile, SimRng, WritableFile};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::manifest::recover;
use gluon_storage::table2::{ObjectIdentity, PageCache, Table2};
use gluon_storage::{Db, Options, WriteBatch};
use gluon_sys::AlignedBuf;

pub const PAGE: usize = 4096;
/// The 16-byte trailer after every block payload (m0-plan §P3).
pub const TRAILER: u64 = 16;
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
    /// Slice 040: table v2 reads its key and run pages on a point read with
    /// `read_exact_at` into the engine's own buffer, so these are counted,
    /// refused and corrupted like `read_block` (there is no buffer to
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
// Table layout, read independently of the engine
//
// Slice 040 re-baseline: the engine writes table v2, whose cache unit is a
// 4 KiB page. A [`Block`] of an engine table is one group (key page): its
// last key, and the pages a `get` of that key pages in (the key page, and
// the run pages holding the value if it is a run value; a large value
// bypasses the cache), found by `Table2::get_value` on the table opened
// on its own under its manifest identity, through a fresh `PageCache`.
// [`v1_blocks`] still parses a v1 table that a test builds with the v1
// table API (not through the engine).

/// One data block (v1), or one group and the pages a `get` of its last
/// key caches (table v2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Block {
    /// The block's last user key (keys are unique in these tests, so a
    /// `get` of it resolves to this block).
    pub last_key: Vec<u8>,
    /// The block's (v1) or key page's (v2) offset in the file.
    pub offset: u64,
    /// v1: the payload length; the trailer follows. v2: the bytes of the
    /// pages a `get` of `last_key` caches, a multiple of [`PAGE`].
    pub len: u64,
}

impl Block {
    /// The 4 KiB pages a `get` of the last key caches (table v2).
    pub fn pages(&self) -> u64 {
        self.len / PAGE as u64
    }
}

/// The pages a `get` of each block's last key caches, summed (table v2).
pub fn pages(blocks: &[Block]) -> u64 {
    blocks.iter().map(Block::pages).sum()
}

fn varint(b: &[u8], at: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let x = b[*at];
        *at += 1;
        v |= u64::from(x & 0x7F) << shift;
        if x & 0x80 == 0 {
            return v;
        }
        shift += 7;
    }
}

fn le(b: &[u8], at: &mut usize, n: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..n {
        v |= u64::from(b[*at + i]) << (8 * i);
    }
    *at += n;
    v
}

/// The data blocks of the v1 table at `path`, from its footer and index
/// (m0-plan §P3): footer `0x20 index_off`, `0x28 index_len`; index entries
/// `{ varint key_len, key, u64 seq, u64 offset, u32 len }`.
pub fn v1_blocks(fs: &dyn Fs, path: &Path) -> Vec<Block> {
    let f = fs.read_all(path).unwrap();
    let footer = &f[f.len() - 64..];
    assert_eq!(&footer[..8], b"GLUONTBL");
    let mut at = 0x20;
    let index_off = le(footer, &mut at, 8) as usize;
    let index_len = le(footer, &mut at, 8) as usize;
    let idx = &f[index_off..index_off + index_len];
    let mut at = 0;
    let mut out = Vec::new();
    while at < idx.len() {
        let klen = varint(idx, &mut at) as usize;
        let key = idx[at..at + klen].to_vec();
        at += klen;
        let _seq = le(idx, &mut at, 8);
        let offset = le(idx, &mut at, 8);
        let len = le(idx, &mut at, 4);
        out.push(Block {
            last_key: key,
            offset,
            len,
        });
    }
    for w in out.windows(2) {
        assert_eq!(w[0].offset + w[0].len + TRAILER, w[1].offset, "index parse");
    }
    out
}

/// The paths of the table files in `dir`, in name order.
pub fn tables(fs: &dyn Fs, dir: &Path) -> Vec<PathBuf> {
    fs.list(dir)
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| dir.join(n))
        .collect()
}

/// The live tables of the store at `dir`, opened as table v2 under the
/// identities the manifest records; panics if one is not a table v2.
pub fn live_v2(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<Table2> {
    let v = recover(fs, dir).unwrap_or_else(|e| panic!("recover the manifest: {e}"));
    v.levels
        .into_iter()
        .flatten()
        .map(|m| {
            let path = dir.join(format!("{:016x}.gtb", m.number));
            let len = fs.open(&path).map(|f| f.len()).unwrap_or(0);
            assert!(
                len == m.size && len.is_multiple_of(PAGE as u64),
                "table {} ({len} B, manifest {} B) is not table v2: not whole 4 KiB pages",
                m.number,
                m.size
            );
            let id = ObjectIdentity {
                store_uuid: m.store_uuid,
                origin_shard: m.origin_shard,
                object_id: m.number,
                nonce: m.nonce,
            };
            Table2::open(fs, &path, (len / PAGE as u64) as u32, id)
                .unwrap_or_else(|e| panic!("table {} is not table v2: {e}", m.number))
        })
        .collect()
}

/// The groups of table v2 `t` as [`Block`]s (see the section notes).
pub fn v2_blocks(t: &Table2) -> Vec<Block> {
    let mut out = Vec::new();
    for ord in 0..t.footer().key_pages {
        let (key, _) = t.group_last(ord).unwrap();
        let key = key.to_vec();
        let mut pc = PageCache::new();
        let mut v = Vec::new();
        t.get_value(&key, MAX_SEQ, &mut pc, &mut v)
            .unwrap_or_else(|e| panic!("Table2::get_value: {e}"))
            .unwrap_or_else(|| panic!("group {ord}: its last key is missing"));
        out.push(Block {
            last_key: key,
            offset: u64::from(t.group(ord).unwrap().page) * PAGE as u64,
            len: pc.len() as u64 * PAGE as u64,
        });
    }
    out
}

/// Every page of `t`'s groups (key pages and run pages): what a full scan
/// through the cache may cache.
pub fn group_pages(t: &Table2) -> u64 {
    (0..t.footer().key_pages)
        .map(|o| 1 + u64::from(t.group(o).unwrap().run))
        .sum()
}

/// The blocks of the one table of the store at `dir` (table v2).
pub fn only_table_blocks(fs: &Arc<dyn Fs>, dir: &Path) -> Vec<Block> {
    let t = live_v2(fs, dir);
    assert_eq!(t.len(), 1, "expected one table, found {}", t.len());
    v2_blocks(&t[0])
}

/// [`group_pages`] of the one table of the store at `dir`.
pub fn only_table_group_pages(fs: &Arc<dyn Fs>, dir: &Path) -> u64 {
    let t = live_v2(fs, dir);
    assert_eq!(t.len(), 1, "expected one table, found {}", t.len());
    group_pages(&t[0])
}

// ---------------------------------------------------------------------------
// Charges

/// How far above `len` a right-sized buffer for a `len`-byte payload may
/// be: the 16-byte trailer (if the framed block is what is held), plus the
/// allocator's size-class rounding, taken as at most an eighth of the next
/// power of two (jemalloc's spacing, four classes per doubling; macOS's
/// 16 B and 512 B quanta are finer at these sizes), and at least 16.
pub fn slack(len: u64) -> u64 {
    TRAILER + (len.max(1).next_power_of_two() / 8).max(16)
}

/// `(low, high)` of a right-sized charge for `n` cached 4 KiB pages (slice
/// 040 re-baseline: the cache unit is a page; v1 summed each block's
/// `payload_len + ENTRY_OVERHEAD`): `n × (4096 + ENTRY_OVERHEAD)`, and
/// that plus each page's [`slack`].
pub fn right_sized_pages(n: u64) -> (u64, u64) {
    let lo = n * (PAGE as u64 + ENTRY_OVERHEAD);
    (lo, lo + n * slack(PAGE as u64))
}

/// [`right_sized_pages`] of the pages a `get` of each block's last key
/// caches.
pub fn right_sized(blocks: &[Block]) -> (u64, u64) {
    right_sized_pages(pages(blocks))
}

/// What the charge for `blocks` is if the cache holds `mode`'s whole read
/// buffers (the defect), for messages.
pub fn held_whole(blocks: &[Block], mode: Mode) -> u64 {
    blocks
        .iter()
        .map(|b| {
            let framed = (b.len + TRAILER) as usize;
            let total = mode.layout(b.offset, framed).map_or(framed, |(_, t)| t);
            total as u64 + ENTRY_OVERHEAD
        })
        .sum()
}

// ---------------------------------------------------------------------------
// Stores

pub type Model = BTreeMap<Vec<u8>, Vec<u8>>;

/// Options that keep one flush as one table and never compact on their
/// own: blocks stay where the test put them.
pub fn opts(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 256 << 20;
        o.l0_compaction_trigger = 64;
        o.l0_stop_trigger = 64;
        o.level_base_bytes = 256 << 20;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        // Slice 028: these shares exceed the 256 MiB default budget.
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
    let db = Db::open(fs, dir, opts(cache)).unwrap();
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

/// The number of `blocks` the store's cache holds; see the module notes.
/// Leaves the cache's contents and charge as they were.
pub fn resident(db: &Db, ctl: &Ctl, blocks: &[Block], ctx: &str) -> usize {
    let usage = db.cache_usage();
    ctl.set_fail(true);
    let mut n = 0;
    for b in blocks {
        match db.get(&b.last_key) {
            Ok(Some(_)) => n += 1,
            Ok(None) => {
                ctl.set_fail(false);
                panic!("{ctx}: a block's last key is missing")
            }
            Err(_) => {}
        }
    }
    ctl.set_fail(false);
    assert_eq!(
        db.cache_usage(),
        usage,
        "{ctx}: the residency probe changed the cache"
    );
    n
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

/// A fresh directory `$TMPDIR/gluon-021-<name>-<random>`, removed again
/// when the test passes. The random part only keeps concurrent runs apart;
/// no result depends on it.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> TempDir {
        let r = RandomState::new().hash_one((std::process::id(), name));
        let p = std::env::temp_dir().join(format!("gluon-021-{name}-{r:016x}"));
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
