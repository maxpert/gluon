//! Shared helpers for `tests/meta_*.rs`: stores whose table metadata does not
//! fit in memory.
//!
//! # The interface under test
//!
//! ```text
//! Options::meta_page_share: u8                      (default 50, 0..=100)
//! Options::metadata_limit: Option<u64>              (#[doc(hidden)]; caps the metadata share)
//! MemoryUsage::metadata_wanted: u64
//! TableCacheStats::{full, shells, full_loads, region_bytes, shell_loads, promotions,
//!     demotions, shell_evictions, meta_page_reads, meta_page_hits}
//! table_cache::{TableForm::{Full, Shell}, TableCharge { number, form, charge, wanted, pinned }}
//! Db::table_charges() -> Vec<TableCharge>          (#[doc(hidden)])
//! Db::cache_meta_usage() -> Vec<(u64, u64)>        (#[doc(hidden)]: per shard, (Meta charge, cap))
//! Db::demote_table(number) -> Result<bool>         (#[doc(hidden)] hook)
//! Db::promote_table(number) -> Result<bool>        (#[doc(hidden)] hook)
//! cache::Priority::Meta, BlockCache::{with_shares, meta_usage}
//! page::canary::Canary::{ShellReloadsRegion, PromotionEvicts, FilterMissIsAbsent,
//!     DescentSkipsSeparator, DescentSkipsLowerBound, SuccessorSkipsOrder,
//!     MetaAdmittedNormal, ShellChargeOmitsRoot}
//! ```
//!
//! # Fixtures
//!
//! - [`big`]: the main fixture. 600K keys of 16 + 100 B (seed 1; 120K in
//!   debug builds), `table_bytes` 2 MiB, `compact_all`: one level of about 40
//!   tables, `index_levels` 2. Built once per test binary on a `SimFs`; each
//!   test opens a [`SimFs::fork`] of it. (A 1 MiB table of this shape has
//!   fewer than 256 key pages, so its index would be one page, `index_levels`
//!   1.)
//! - [`long`]: the long-key variant, 1 KiB keys, `index_levels` at least 3.
//! - `M`, [`Store::m_full`]: `metadata.live` with an unlimited share once
//!   every table is loaded, less the page cache's staging slots
//!   ([`STAGING`]), which is the sum of the Full charges.
//! - Shares ([`Share`]): `TwoX` (`M / 2`), `ShellsOnly` (the sum of the shell
//!   charges + 64 KiB) and `BelowShells` (the sum of the shell charges / 2),
//!   each plus the staging slots where the store has them ([`staging`]: they
//!   are charged to metadata at open, before any table loads, so the tables'
//!   room is the share as named). A shell's charge is read once from
//!   `Db::table_charges` of a store at `TwoX` ([`shell_charge`]); every shell
//!   of one fixture has the same charge (equal key lengths), which is
//!   asserted.
//! - Block caches ([`Cache`]): 8 MiB (warm), 64 pages (cold) and off.
//!
//! # Reads
//!
//! [`LogFs`] logs every read through a table file: the table, offset and
//! length. [`TableInfo`] is a table's geometry, decoded from its footer
//! bytes (not through the engine), so a read is classified as
//! - a **tail read**: exactly `[pages − 2, pages)`, 8 KiB (a shell load);
//! - a **metadata page read**: exactly one 4 KiB page inside `[filter_first,
//!   footer)`;
//! - a **region read**: any other read longer than one page that touches
//!   `[filter_first, footer)` (a Full load or a whole-table reload).
//!
//! A [`LogFs`] can also **hold** the first read that matches a predicate
//! until the test releases it ([`LogFs::hold`]): the deterministic hook for
//! "a promotion in flight" and "a reader holding a form". No sleeps.
//!
//! Seeds: `GLUON_META_SEED` replays one seed; otherwise
//! `0..GLUON_META_SEEDS` (default per test). Every failure names its seed.

#![allow(dead_code)]

pub mod named;

use std::collections::BTreeMap;
use std::io;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, PoisonError};

use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};
use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
#[allow(unused_imports)]
pub use gluon_storage::fs::{SimFs as Sim, SimRng as Rng};
use gluon_storage::key::key_hash;
use gluon_storage::table_cache::{TableCacheStats, TableCharge, TableForm};
use gluon_storage::table2::{ObjectIdentity, PAGE_SIZE};
use gluon_storage::{Db, Error, Options, WriteBatch};
use gluon_sys::StagingSlots;

pub const KIB: u64 = 1 << 10;
pub const MIB: u64 = 1 << 20;
pub const PS: u64 = PAGE_SIZE as u64;
pub const DIR: &str = "/db";

/// Whether this is a release build (the full fixture sizes).
pub const RELEASE: bool = !cfg!(debug_assertions);

// ---------------------------------------------------------------------------
// Seeds, knobs, panics

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_META_SEED` replays one seed; otherwise `0..GLUON_META_SEEDS`
/// (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_META_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_META_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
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

/// Runs `f` for every seed; a failure names the seed and how to replay it.
pub fn for_each_seed(test: &str, default: u64, f: impl Fn(u64)) {
    for seed in seeds(default) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| f(seed))) {
            panic!(
                "{test}: seed {seed} failed (replay with GLUON_META_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}

pub fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

pub fn is_corruption<T>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

/// Shows a key: printable ASCII as is (shortened), else hex.
pub fn show(k: &[u8]) -> String {
    let s = if k.iter().all(|b| b.is_ascii_graphic()) {
        String::from_utf8_lossy(k).into_owned()
    } else {
        k.iter().map(|b| format!("{b:02x}")).collect()
    };
    if s.len() > 40 {
        format!("{}..({} B)", &s[..40], k.len())
    } else {
        s
    }
}

/// The bugs planted on this thread, to carry to a thread it spawns.
#[derive(Debug, Clone, Copy, Default)]
pub struct Planted {
    #[cfg(gluon_canary)]
    page: Option<gluon_storage::page::canary::Canary>,
}

impl Planted {
    pub fn here() -> Planted {
        Planted {
            #[cfg(gluon_canary)]
            page: gluon_storage::page::canary::planted(),
        }
    }

    pub fn plant(self) {
        #[cfg(gluon_canary)]
        gluon_storage::page::canary::plant(self.page);
    }
}

// ---------------------------------------------------------------------------
// Keys and values

/// Present key `i` of the big fixture: 16 bytes, `k` and the odd number
/// `2i + 1` in 15 digits. Even numbers are absent keys between them.
pub fn key(i: u64) -> Vec<u8> {
    format!("k{:015}", 2 * i + 1).into_bytes()
}

/// An absent key just before present key `i` (`2i`, inside the key range
/// for `i > 0`).
pub fn absent_key(i: u64) -> Vec<u8> {
    format!("k{:015}", 2 * i).into_bytes()
}

/// A key before every table ("a"), and after every table ("z").
pub const BEFORE: &[u8] = b"a";
pub const AFTER: &[u8] = b"z";

/// A deterministic value of `len` bytes for `key` and `tag`.
pub fn value(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    let mut rng = SimRng::new(key_hash(key) ^ tag.wrapping_mul(0x9E37_79B9_7F4A_7C15));
    let mut v = Vec::with_capacity(len);
    while v.len() < len {
        v.extend_from_slice(&rng.next_u64().to_le_bytes());
    }
    v.truncate(len);
    v
}

/// A 1 KiB key of the long-key fixture: random bytes (no shared prefix to
/// compress), ordered by `i` in their first 8 bytes.
pub fn long_key(i: u64) -> Vec<u8> {
    let mut k = (2 * i + 1).to_be_bytes().to_vec();
    k.extend_from_slice(&value(&k.clone(), 77, 1024 - 8));
    k
}

// ---------------------------------------------------------------------------
// LogFs: every table read, and a hold

/// One read through a table file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Read {
    pub table: u64,
    pub offset: u64,
    pub len: u64,
}

type Pred = Box<dyn Fn(&Read) -> bool + Send + Sync>;

#[derive(Default)]
struct HoldState {
    pred: Option<Pred>,
    /// A read matched and is held.
    held: Option<Read>,
    released: bool,
    /// The hold fired (once).
    fired: bool,
}

#[derive(Default)]
struct Log {
    /// Pages a read returns in place of the file's: `(table, page)`.
    patches: Mutex<BTreeMap<(u64, u32), Vec<u8>>>,
    patched: AtomicBool,
    on: AtomicBool,
    reads: Mutex<Vec<Read>>,
    count: AtomicU64,
    hold: Mutex<HoldState>,
    cv: Condvar,
    /// Fails the next read that matches, once (`LogFs::fail_once`).
    fail: Mutex<Option<Pred>>,
    /// Reads failed by `fail`.
    failed: AtomicU64,
    /// Table files opened above this number get one page damaged in every
    /// read (`LogFs::damage_new`).
    damage: Mutex<Option<(u64, Damage)>>,
    /// The tables `damage` damaged, and the page.
    damaged: Mutex<Vec<(u64, u32)>>,
}

/// Which page of a new table [`LogFs::damage_new`] damages.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Damage {
    /// The first filter page (`filter_first`).
    Filter,
    /// The first index page (`index_first`), of a table whose index has
    /// at least two levels (so it is not the root, which the tail read
    /// checks).
    Index,
}

impl Log {
    /// Whether this read is to fail (the armed `fail_once`).
    fn fails(&self, r: &Read) -> bool {
        let mut f = lock(&self.fail);
        if f.as_ref().is_some_and(|p| p(r)) {
            *f = None;
            self.failed.fetch_add(1, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Overlays the patched pages of `table` on `buf`, read at `offset`.
    fn overlay(&self, table: u64, offset: u64, buf: &mut [u8]) {
        if !self.patched.load(Ordering::Acquire) {
            return;
        }
        let end = offset + buf.len() as u64;
        for (&(t, p), bytes) in lock(&self.patches).iter() {
            let at = u64::from(p) * PS;
            if t != table || at + PS <= offset || at >= end {
                continue;
            }
            for (j, &b) in bytes.iter().enumerate() {
                let x = at + j as u64;
                if x >= offset && x < end {
                    buf[(x - offset) as usize] = b;
                }
            }
        }
    }

    fn record(&self, r: Read) {
        self.count.fetch_add(1, Ordering::Relaxed);
        if self.on.load(Ordering::Relaxed) {
            lock(&self.reads).push(r);
        }
        let mut h = lock(&self.hold);
        if h.fired || h.pred.as_ref().is_none_or(|p| !p(&r)) {
            return;
        }
        h.fired = true;
        h.held = Some(r);
        self.cv.notify_all();
        while !h.released {
            h = self.cv.wait(h).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// An [`Fs`] that logs every read through a table file (`*.gtb`), and can
/// hold one; clones share the log. See the module docs.
#[derive(Clone)]
pub struct LogFs {
    inner: Arc<dyn Fs>,
    log: Arc<Log>,
}

impl std::fmt::Debug for LogFs {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("LogFs")
    }
}

/// The table number of a table path (`{number:016x}.gtb`).
pub fn table_number(p: &Path) -> Option<u64> {
    if p.extension().is_none_or(|e| e != "gtb") {
        return None;
    }
    u64::from_str_radix(p.file_stem()?.to_str()?, 16).ok()
}

impl LogFs {
    pub fn over(inner: Arc<dyn Fs>) -> LogFs {
        let log = Log::default();
        log.on.store(true, Ordering::Relaxed);
        LogFs {
            inner,
            log: Arc::new(log),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// Turns logging on or off (the count of reads always runs).
    pub fn set_logging(&self, on: bool) {
        self.log.on.store(on, Ordering::Relaxed);
    }

    /// Reads logged so far.
    pub fn mark(&self) -> usize {
        lock(&self.log.reads).len()
    }

    /// The reads logged since `mark`.
    pub fn since(&self, mark: usize) -> Vec<Read> {
        lock(&self.log.reads)[mark..].to_vec()
    }

    /// Drops the log.
    pub fn clear(&self) {
        lock(&self.log.reads).clear();
    }

    /// Room for `n` more logged reads, so that logging them allocates
    /// nothing (for allocation counts taken around a logged read).
    pub fn reserve(&self, n: usize) {
        lock(&self.log.reads).reserve(n);
    }

    /// Table reads so far, logged or not.
    pub fn count(&self) -> u64 {
        self.log.count.load(Ordering::Relaxed)
    }

    /// Holds the first read from now on that `pred` matches until
    /// [`LogFs::release`].
    pub fn hold(&self, pred: impl Fn(&Read) -> bool + Send + Sync + 'static) {
        let mut h = lock(&self.log.hold);
        *h = HoldState {
            pred: Some(Box::new(pred)),
            ..HoldState::default()
        };
    }

    /// Waits until a read is held; returns it. A guard, not a sleep: fails
    /// after 120 s with no held read rather than hang.
    pub fn wait_held(&self) -> Read {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(120);
        let mut h = lock(&self.log.hold);
        loop {
            if let Some(r) = h.held {
                return r;
            }
            let now = std::time::Instant::now();
            assert!(now < deadline, "LogFs: no read matched the hold in 120 s");
            h = self
                .log
                .cv
                .wait_timeout(h, deadline - now)
                .unwrap_or_else(PoisonError::into_inner)
                .0;
        }
    }

    /// A guard that releases the hold when dropped (a failing test must
    /// not leave a reader parked).
    pub fn releaser(&self) -> Releaser {
        Releaser(self.clone())
    }

    /// Whether a read is held now.
    pub fn is_held(&self) -> bool {
        let h = lock(&self.log.hold);
        h.held.is_some() && !h.released
    }

    /// From now on, reads of `table`'s page `page` return `bytes` (one
    /// page) instead of the file's: a page that changes on disk while the
    /// store is open.
    pub fn patch(&self, table: u64, page: u32, bytes: &[u8]) {
        assert_eq!(bytes.len(), PAGE_SIZE);
        lock(&self.log.patches).insert((table, page), bytes.to_vec());
        self.log.patched.store(true, Ordering::Release);
    }

    /// Fails the next table read that matches `pred` with an I/O error,
    /// once. [`LogFs::failed`] counts the reads failed.
    pub fn fail_once(&self, pred: impl Fn(&Read) -> bool + Send + Sync + 'static) {
        *lock(&self.log.fail) = Some(Box::new(pred));
    }

    /// Reads failed by [`LogFs::fail_once`].
    pub fn failed(&self) -> u64 {
        self.log.failed.load(Ordering::Relaxed)
    }

    /// From now on, a table file numbered above `above` that is opened
    /// whole (its footer readable) gets page `which` damaged (one bit
    /// flipped) in every read through this file system: a page that went
    /// bad after the file was written and synced, before it was read
    /// back. The file's bytes are unchanged. [`LogFs::damaged`] lists the
    /// tables and pages.
    pub fn damage_new(&self, above: u64, which: Damage) {
        *lock(&self.log.damage) = Some((above, which));
    }

    /// Stops damaging new tables (pages damaged stay damaged).
    pub fn stop_damage(&self) {
        *lock(&self.log.damage) = None;
    }

    /// The `(table, page)`s [`LogFs::damage_new`] damaged.
    pub fn damaged(&self) -> Vec<(u64, u32)> {
        lock(&self.log.damaged).clone()
    }

    fn damage_on_open(&self, table: u64, f: &dyn ReadableFile) {
        let Some((above, which)) = *lock(&self.log.damage) else {
            return;
        };
        if table <= above || lock(&self.log.damaged).iter().any(|d| d.0 == table) {
            return;
        }
        let len = f.len();
        if len < 2 * PS || !len.is_multiple_of(PS) {
            return;
        }
        let mut footer = vec![0u8; PAGE_SIZE];
        if f.read_exact_at(len - PS, &mut footer).is_err() || &footer[..8] != b"GLUONTB2" {
            return;
        }
        let page = match which {
            Damage::Filter => le32(&footer, 0x50),
            Damage::Index => {
                let (levels, first, root) =
                    (footer[0x62], le32(&footer, 0x64), le32(&footer, 0x6C));
                if levels < 2 || first == root {
                    return;
                }
                first
            }
        };
        let mut bytes = vec![0u8; PAGE_SIZE];
        if f.read_exact_at(u64::from(page) * PS, &mut bytes).is_err() {
            return;
        }
        bytes[0x200] ^= 0x10;
        lock(&self.log.damaged).push((table, page));
        self.patch(table, page, &bytes);
    }

    /// Lets the held read go on, and disarms the hold.
    pub fn release(&self) {
        let mut h = lock(&self.log.hold);
        h.released = true;
        h.pred = None;
        self.log.cv.notify_all();
    }
}

/// Releases a [`LogFs`] hold on drop.
pub struct Releaser(LogFs);

impl Drop for Releaser {
    fn drop(&mut self) {
        self.0.release();
    }
}

struct LogReadable {
    inner: Arc<dyn ReadableFile>,
    table: u64,
    log: Arc<Log>,
}

impl std::fmt::Debug for LogReadable {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "LogReadable({})", self.table)
    }
}

impl ReadableFile for LogReadable {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let r = Read {
            table: self.table,
            offset,
            len: buf.len() as u64,
        };
        self.log.record(r);
        if self.log.fails(&r) {
            return Err(io::Error::other("LogFs: injected read failure"));
        }
        self.inner.read_exact_at(offset, buf)?;
        self.log.overlay(self.table, offset, buf);
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let r = Read {
            table: self.table,
            offset,
            len: len as u64,
        };
        self.log.record(r);
        if self.log.fails(&r) {
            return Err(io::Error::other("LogFs: injected read failure"));
        }
        let b = self.inner.read_block(offset, len, spare)?;
        if !self.log.patched.load(Ordering::Acquire) {
            return Ok(b);
        }
        let mut v = b.to_vec();
        self.log.overlay(self.table, offset, &mut v);
        let buf = gluon_sys::AlignedBuf::copy_from(&v, PAGE_SIZE)?;
        BlockBuf::new(buf, 0, v.len())
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for LogFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let f = self.inner.open(path)?;
        if let Some(table) = table_number(path) {
            self.damage_on_open(table, &*f);
        }
        match table_number(path) {
            Some(table) => Ok(Arc::new(LogReadable {
                inner: f,
                table,
                log: Arc::clone(&self.log),
            })),
            None => Ok(f),
        }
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
}

// ---------------------------------------------------------------------------
// Table geometry from the footer bytes

fn le16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn le32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// A table's geometry, decoded from its footer page's bytes (FORMAT.md
/// section 5.2), independent of the engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableInfo {
    pub number: u64,
    pub path: PathBuf,
    pub pages: u32,
    pub identity: ObjectIdentity,
    pub key_pages: u32,
    pub group_pages: u32,
    pub filter_first: u32,
    pub filter_ppp: u32,
    pub filter_blocks: u32,
    pub planes: u8,
    pub index_levels: u8,
    pub index_first: u32,
    pub index_pages: u32,
    pub index_root: u32,
    pub smallest: Vec<u8>,
    pub largest: Vec<u8>,
}

impl TableInfo {
    /// Decodes table `path` of `fs`.
    pub fn read(fs: &dyn Fs, path: &Path) -> TableInfo {
        let f = fs
            .open(path)
            .unwrap_or_else(|e| panic!("open {}: {e}", path.display()));
        let len = f.len();
        assert!(
            len.is_multiple_of(PS) && len >= 2 * PS,
            "{}: length {len}",
            path.display()
        );
        let pages = (len / PS) as u32;
        let mut b = vec![0u8; PAGE_SIZE];
        f.read_exact_at(len - PS, &mut b).unwrap();
        assert_eq!(&b[..8], b"GLUONTB2", "{}: not a table v2", path.display());
        let mut store_uuid = [0u8; 16];
        store_uuid.copy_from_slice(&b[0x20..0x30]);
        let sl = le16(&b, 0xA8) as usize;
        let ll = le16(&b, 0xAA) as usize;
        TableInfo {
            number: table_number(path).expect("a table path"),
            path: path.to_path_buf(),
            pages,
            identity: ObjectIdentity {
                store_uuid,
                origin_shard: le32(&b, 0x30),
                object_id: le64(&b, 0x10),
                nonce: le64(&b, 0x18),
            },
            key_pages: le32(&b, 0x34),
            group_pages: le32(&b, 0x38),
            filter_first: le32(&b, 0x50),
            filter_ppp: le32(&b, 0x54),
            filter_blocks: le32(&b, 0x58),
            planes: b[0x60],
            index_levels: b[0x62],
            index_first: le32(&b, 0x64),
            index_pages: le32(&b, 0x68),
            index_root: le32(&b, 0x6C),
            smallest: b[0x100..0x100 + sl].to_vec(),
            largest: b[0x500..0x500 + ll].to_vec(),
        }
    }

    /// `[filter_first, footer)` in bytes.
    pub fn meta_bytes(&self) -> (u64, u64) {
        (
            u64::from(self.filter_first) * PS,
            u64::from(self.pages - 1) * PS,
        )
    }

    /// The footer's two keys' bytes.
    pub fn key_bytes(&self) -> u64 {
        (self.smallest.len() + self.largest.len()) as u64
    }

    pub fn touches_meta(&self, r: &Read) -> bool {
        let (lo, hi) = self.meta_bytes();
        r.offset < hi && r.offset + r.len > lo
    }

    pub fn is_tail(&self, r: &Read) -> bool {
        r.offset == u64::from(self.pages - 2) * PS && r.len == 2 * PS
    }

    pub fn is_meta_page(&self, r: &Read) -> bool {
        r.len == PS && self.touches_meta(r) && !self.is_tail(r)
    }

    pub fn is_region(&self, r: &Read) -> bool {
        r.len > PS && self.touches_meta(r) && !self.is_tail(r)
    }

    /// Whether `key` is in the table's key range.
    pub fn covers(&self, key: &[u8]) -> bool {
        self.smallest.as_slice() <= key && key <= self.largest.as_slice()
    }

    /// The filter page (`q`, plane 0) `key`'s hash probes: block
    /// `((h >> 32) × n_blocks) >> 32`, page `block / (126 × planes)`.
    pub fn filter_page_of(&self, key: &[u8]) -> u32 {
        let h = key_hash(key);
        let blk = (((h >> 32) * u64::from(self.filter_blocks)) >> 32) as u32;
        blk / (126 * u32::from(self.planes))
    }

    /// The most metadata pages a get on this table as a shell reads
    /// (B, "Bound per get on a shell").
    pub fn meta_pages_per_get(&self) -> u64 {
        u64::from(self.index_levels) - 1 + u64::from(self.planes)
    }

    /// The Full charge the footer implies before the region is read
    /// (`Table2::implied_bytes`), plus the footer's keys: what the rule for
    /// loading Full compares with the free room, less the fixed per-table
    /// overhead.
    pub fn implied(&self) -> u64 {
        let f = gluon_storage::table2::Footer {
            object_id: 0,
            nonce: 0,
            store_uuid: [0; 16],
            origin_shard: 0,
            key_pages: self.key_pages,
            group_pages: self.group_pages,
            large_first: 0,
            large_pages: 0,
            filter_first: self.filter_first,
            filter_pages_per_plane: self.filter_ppp,
            filter_blocks: self.filter_blocks,
            filter_millibits_per_key: 0,
            filter_planes: self.planes,
            index_levels: self.index_levels,
            index_first: self.index_first,
            index_pages: self.index_pages,
            index_root: self.index_root,
            entries: 0,
            distinct_keys: 0,
            tombstones: 0,
            min_seq: 0,
            max_seq: 0,
            raw_key_bytes: 0,
            raw_value_bytes: 0,
            tcp_len: 0,
            run_value_bytes: 0,
            large_value_bytes: 0,
            inline_max: 0,
            old_inline_max: 0,
            smallest: Vec::new(),
            largest: Vec::new(),
            rd: None,
            ilv_map_pages: 0,
            codec: Default::default(),
            form: Default::default(),
        };
        gluon_storage::table2::Table2::implied_bytes(&f, self.pages) + self.key_bytes()
    }
}

/// Every table of the store in `fs` now, by number.
pub fn tables(fs: &dyn Fs) -> Vec<TableInfo> {
    let mut v: Vec<TableInfo> = fs
        .list(Path::new(DIR))
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .map(|n| TableInfo::read(fs, &Path::new(DIR).join(n)))
        .collect();
    v.sort_by_key(|t| t.number);
    v
}

/// The table a read went to.
pub fn info_of<'a>(ts: &'a [TableInfo], r: &Read) -> Option<&'a TableInfo> {
    ts.iter().find(|t| t.number == r.table)
}

/// The tables whose key range covers `key`.
pub fn covering<'a>(ts: &'a [TableInfo], key: &[u8]) -> Vec<&'a TableInfo> {
    ts.iter().filter(|t| t.covers(key)).collect()
}

/// What a list of reads holds, by class.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ReadClasses {
    pub reads: u64,
    pub bytes: u64,
    pub tails: u64,
    pub meta_pages: u64,
    pub regions: u64,
    pub region_bytes: u64,
    /// Reads that touch the metadata but are none of the above (a page
    /// read of another size).
    pub odd_meta: u64,
}

pub fn classify(ts: &[TableInfo], reads: &[Read]) -> ReadClasses {
    let mut c = ReadClasses::default();
    for r in reads {
        c.reads += 1;
        c.bytes += r.len;
        let Some(t) = info_of(ts, r) else { continue };
        if t.is_tail(r) {
            c.tails += 1;
        } else if t.is_meta_page(r) {
            c.meta_pages += 1;
        } else if t.is_region(r) {
            c.regions += 1;
            c.region_bytes += r.len;
        } else if t.touches_meta(r) {
            c.odd_meta += 1;
        }
    }
    c
}

// ---------------------------------------------------------------------------
// Options, shares, caches

/// Where the metadata share is set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Share {
    /// No cap: the resident reference.
    Unlimited,
    /// `M / 2`.
    TwoX,
    /// The sum of the shell charges + 64 KiB.
    ShellsOnly,
    /// The sum of the shell charges / 2.
    BelowShells,
    /// A given number of bytes.
    Bytes(u64),
}

/// The block cache a test runs with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Cache {
    /// 8 MiB.
    Warm,
    /// 64 pages.
    Cold,
    Off,
}

impl Cache {
    pub fn bytes(self) -> u64 {
        match self {
            Cache::Warm => 8 * MIB,
            Cache::Cold => 64 * (PAGE_CHARGE + ENTRY_OVERHEAD),
            Cache::Off => 0,
        }
    }
}

impl Cache {
    /// The staging slots a store with this cache and [`base_options`]
    /// holds ([`staging`]).
    pub fn staging(self) -> u64 {
        staging(&options(None, self))
    }
}

/// The page cache's packed staging slots (`StagingSlots`, `SLOTS` x
/// `SLOT_BYTES`, 256 KiB), charged to metadata at open.
pub const STAGING: u64 = (StagingSlots::SLOTS * StagingSlots::SLOT_BYTES) as u64;

/// The staging slots a store opened with `o` charges to metadata:
/// [`STAGING`] while the page cache has a frame arena (`block_cache_bytes
/// > 0` and `wire_frames`), else 0.
pub fn staging(o: &Options) -> u64 {
    if o.block_cache_bytes > 0 && o.wire_frames {
        STAGING
    } else {
        0
    }
}

pub const SHARES: [Share; 3] = [Share::TwoX, Share::ShellsOnly, Share::BelowShells];
pub const CACHES: [Cache; 3] = [Cache::Off, Cache::Cold, Cache::Warm];

/// The options every fixture store is built and opened with: 4 MiB
/// memtables, 1 MiB tables, the static I/O path (count-exact), entry cache
/// off.
pub fn base_options() -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 4 << 20;
    o.table_bytes = 1 << 20;
    o.background = Background::Inline;
    o.adaptive_io = false;
    o.entry_cache_share = 0;
    o
}

/// [`base_options`] at metadata limit `limit` (`None`: unlimited) and
/// cache `cache`.
pub fn options(limit: Option<u64>, cache: Cache) -> Options {
    let mut o = base_options();
    o.block_cache_bytes = cache.bytes();
    o.metadata_limit = limit;
    o
}

pub fn open(fs: Arc<dyn Fs>, o: Options) -> Db {
    Db::open(fs, Path::new(DIR), o).unwrap_or_else(|e| panic!("open: {e}"))
}

// ---------------------------------------------------------------------------
// Fixtures

/// A built store, closed, on a `SimFs` that tests fork.
pub struct Store {
    pub name: &'static str,
    pub sim: SimFs,
    /// Present keys: `key_of(i)` for `i < n`.
    pub n: u64,
    pub key_of: fn(u64) -> Vec<u8>,
    pub value_len: usize,
    /// Keys `i` with [`is_deleted`] hold a tombstone (in the table files).
    pub deletes: bool,
    pub tables: Vec<TableInfo>,
    /// `M`: the sum of the Full charges, `metadata.live` at an unlimited
    /// share with every table loaded, less the staging slots ([`STAGING`]).
    pub m_full: u64,
    /// Each table's Full charge at an unlimited share, by number, measured
    /// lazily ([`full_charges`]).
    full: OnceLock<BTreeMap<u64, u64>>,
    /// A shell's charge ([`shell_charge`]).
    shell: OnceLock<u64>,
}

impl Store {
    /// A store of `n` keys `key(i)` of 100 B values, its `m_full` 0 until
    /// the caller sets it.
    pub fn from_parts(name: &'static str, sim: SimFs, n: u64, tables: Vec<TableInfo>) -> Store {
        Store {
            name,
            sim,
            n,
            key_of: key,
            value_len: 100,
            deletes: false,
            tables,
            m_full: 0,
            full: OnceLock::new(),
            shell: OnceLock::new(),
        }
    }

    pub fn key(&self, i: u64) -> Vec<u8> {
        (self.key_of)(i)
    }

    pub fn value(&self, i: u64) -> Vec<u8> {
        value(&self.key(i), 1, self.value_len)
    }

    /// Whether key `i` reads as deleted.
    pub fn deleted(&self, i: u64) -> bool {
        self.deletes && is_deleted(i)
    }

    /// A fresh copy of the store's file system.
    pub fn fork(&self) -> SimFs {
        self.sim.fork()
    }

    /// Opens a fork through a [`LogFs`].
    pub fn open(&self, share: Share, cache: Cache) -> (Db, LogFs) {
        self.open_with(share, cache, |_| {})
    }

    /// As [`Store::open`], with `edit` applied to the options last.
    pub fn open_with(
        &self,
        share: Share,
        cache: Cache,
        edit: impl FnOnce(&mut Options),
    ) -> (Db, LogFs) {
        let fs = LogFs::over(Arc::new(self.fork()));
        let mut o = options(self.limit(share, cache), cache);
        edit(&mut o);
        assert_eq!(
            staging(&o),
            cache.staging(),
            "test bug: `edit` changed the staging slots the share counts"
        );
        (open(fs.arc(), o), fs)
    }

    /// The metadata limit of `share` with cache `cache`: a named share plus
    /// the staging slots the store holds with `cache`; `Bytes` as given.
    pub fn limit(&self, share: Share, cache: Cache) -> Option<u64> {
        let staging = cache.staging();
        match share {
            Share::Unlimited => None,
            Share::TwoX => Some(staging + self.m_full / 2),
            Share::ShellsOnly => Some(staging + self.shell_sum() + 64 * KIB),
            Share::BelowShells => Some(staging + self.shell_sum() / 2),
            Share::Bytes(b) => Some(b),
        }
    }

    /// The sum of the shell charges, each table's own (shells may differ by
    /// their footer keys): every table opened at a 1-byte share, one at a
    /// time.
    pub fn shell_sum_each(&self) -> u64 {
        let (db, _fs) = self.open(Share::Bytes(1), Cache::Warm);
        let mut sum = 0;
        for t in &self.tables {
            let k = self.key(self.range_of(t).0);
            db.get(&k).unwrap();
            let c = db
                .table_charges()
                .into_iter()
                .find(|c| c.number == t.number)
                .unwrap_or_else(|| {
                    panic!("{}: table {} not loaded after a get", self.name, t.number)
                });
            assert_eq!(
                c.form,
                TableForm::Shell,
                "{}: at a 1-byte share: {c:?}",
                self.name
            );
            sum += c.charge;
        }
        db.close().unwrap();
        sum
    }

    /// The sum of the shell charges: every table's shell charge.
    pub fn shell_sum(&self) -> u64 {
        shell_charge(self) * self.tables.len() as u64
    }

    /// The table holding present key `i`.
    pub fn table_of(&self, i: u64) -> &TableInfo {
        let k = self.key(i);
        self.tables
            .iter()
            .find(|t| t.covers(&k))
            .unwrap_or_else(|| panic!("{}: no table holds key {i}", self.name))
    }

    /// The present keys' indexes `[lo, hi)` table `t` holds.
    pub fn range_of(&self, t: &TableInfo) -> (u64, u64) {
        let lo = self.partition(|k| k < t.smallest.as_slice());
        let hi = self.partition(|k| k <= t.largest.as_slice());
        (lo, hi)
    }

    /// The first index whose key fails `pred` (keys ascend with `i`).
    fn partition(&self, pred: impl Fn(&[u8]) -> bool) -> u64 {
        let (mut lo, mut hi) = (0, self.n);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if pred(&self.key(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

pub fn build(
    name: &'static str,
    n: u64,
    key_of: fn(u64) -> Vec<u8>,
    value_len: usize,
    table_bytes: u64,
    deletes: bool,
) -> Store {
    let sim = SimFs::new();
    let mut o = options(None, Cache::Warm);
    o.table_bytes = table_bytes;
    // One merge. A merge split by key range ends each part with a short table,
    // whose index may be a single page (`index_levels` 1).
    o.compaction_threads = 1;
    let db = open(Arc::new(sim.clone()), o);
    let mut i = 0;
    while i < n {
        let mut b = WriteBatch::new();
        for j in i..(i + 1000).min(n) {
            let k = key_of(j);
            b.put(&k, &value(&k, 1, value_len));
        }
        db.write(&b, false).unwrap();
        i += 1000;
    }
    // Tombstones a snapshot keeps through the compaction (and in the files
    // after the store reopens).
    let snap = db.snapshot();
    if deletes {
        for j in (0..n).filter(|&j| is_deleted(j)) {
            db.delete(&key_of(j)).unwrap();
        }
    }
    db.compact_all().unwrap();
    drop(snap);
    let shape = db.shape();
    db.close().unwrap();
    let tables = tables(&sim);
    assert_eq!(
        shape.tables.iter().filter(|&&c| c > 0).count(),
        1,
        "{name}: fixture: not one level: {shape:?}"
    );
    // M: every table loaded at an unlimited share, less the staging slots.
    let db = open(Arc::new(sim.fork()), options(None, Cache::Warm));
    assert_eq!(db.check_table_cache().unwrap(), tables.len() as u64);
    let m_full = m_of(&db, Cache::Warm, name);
    db.close().unwrap();
    Store {
        name,
        sim,
        n,
        key_of,
        value_len,
        deletes,
        tables,
        m_full,
        full: OnceLock::new(),
        shell: OnceLock::new(),
    }
}

/// `M` of an open store with cache `cache` and every table loaded at an
/// unlimited share: `metadata.live` less the staging slots.
pub fn m_of(db: &Db, cache: Cache, name: &str) -> u64 {
    let live = db.memory_usage().metadata.live;
    live.checked_sub(cache.staging()).unwrap_or_else(|| {
        panic!(
            "{name}: metadata.live {live} B is below the staging slots {} B",
            cache.staging()
        )
    })
}

/// The keys a fixture with deletes deletes: `i % 10 == 3`.
pub fn is_deleted(i: u64) -> bool {
    i % 10 == 3
}

/// A small fixture: 100K keys of 16 + 100 B (40K in debug builds) at 2 MiB
/// tables, every tenth deleted (tombstones kept in the files): about 6
/// tables, `index_levels` 2.
pub fn small() -> &'static Store {
    static S: OnceLock<Store> = OnceLock::new();
    S.get_or_init(|| {
        let n = if RELEASE { 100_000 } else { 40_000 };
        let s = build("small", n, key, 100, 2 << 20, true);
        assert!(
            s.tables.len() >= 2,
            "small: fixture: {} tables",
            s.tables.len()
        );
        let levels: Vec<u8> = s.tables.iter().map(|t| t.index_levels).collect();
        assert!(
            s.tables[1].index_levels == 2,
            "small: fixture: index_levels {levels:?} (table 1 must have 2)"
        );
        s
    })
}

/// Present keys of the big fixture: 600K (300K in debug builds: enough
/// tables that 2x holds at least 4 unpinned Full tables), or
/// `GLUON_META_KEYS`.
pub fn big_keys() -> u64 {
    knob("GLUON_META_KEYS", if RELEASE { 600_000 } else { 300_000 })
}

/// The big fixture (see the module docs), built once per test binary.
pub fn big() -> &'static Store {
    static S: OnceLock<Store> = OnceLock::new();
    S.get_or_init(|| {
        let s = build("big", big_keys(), key, 100, 2 << 20, false);
        let levels: Vec<u8> = s.tables.iter().map(|t| t.index_levels).collect();
        assert!(
            s.tables.len() >= if RELEASE { 30 } else { 6 },
            "big: fixture: only {} tables",
            s.tables.len()
        );
        assert!(
            levels.iter().all(|&l| l == 2),
            "big: fixture: index_levels {levels:?}, want 2"
        );
        assert!(s.tables.iter().all(|t| t.planes == 1));
        s
    })
}

/// The long-key fixture: 1 KiB keys, 16 B values; `index_levels` ≥ 3.
pub fn long() -> &'static Store {
    static S: OnceLock<Store> = OnceLock::new();
    S.get_or_init(|| {
        let n = if RELEASE { 4_000 } else { 1_500 };
        let s = build("long", n, long_key, 16, 1 << 20, false);
        let levels: Vec<u8> = s.tables.iter().map(|t| t.index_levels).collect();
        assert!(
            levels.iter().all(|&l| l >= 3),
            "long: fixture: index_levels {levels:?}, want at least 3"
        );
        s
    })
}

/// A store's tables' charges now, by number, asserting the list is sane.
pub fn charges(db: &Db) -> BTreeMap<u64, TableCharge> {
    db.table_charges()
        .into_iter()
        .map(|c| (c.number, c))
        .collect()
}

/// A shell's charge in `s`, read once from `Db::table_charges` of a store
/// at `M / 2` with every table loaded. Every shell has the same charge
/// (all keys of a fixture have one length), which is asserted.
pub fn shell_charge(s: &Store) -> u64 {
    *s.shell.get_or_init(|| {
        let (db, _fs) = s.open(Share::TwoX, Cache::Warm);
        db.check_table_cache().unwrap();
        let shells: Vec<u64> = db
            .table_charges()
            .iter()
            .filter(|c| c.form == TableForm::Shell)
            .map(|c| c.charge)
            .collect();
        assert!(
            !shells.is_empty(),
            "{}: fixture: no shell at M / 2 = {} B",
            s.name,
            s.m_full / 2
        );
        assert!(
            shells.iter().all(|&c| c == shells[0]),
            "{}: shells of equal keys charge differently: {shells:?}",
            s.name
        );
        shells[0]
    })
}

/// Each table's Full charge, by number, at an unlimited share.
pub fn full_charges(s: &Store) -> &BTreeMap<u64, u64> {
    s.full.get_or_init(|| {
        let (db, _fs) = s.open(Share::Unlimited, Cache::Warm);
        db.check_table_cache().unwrap();
        let m: BTreeMap<u64, u64> = db
            .table_charges()
            .iter()
            .map(|c| {
                assert_eq!(
                    c.form,
                    TableForm::Full,
                    "{}: a shell at an unlimited share: {c:?}",
                    s.name
                );
                (c.number, c.charge)
            })
            .collect();
        assert_eq!(
            m.values().sum::<u64>(),
            s.m_full,
            "{}: the Full charges do not add up to M",
            s.name
        );
        m
    })
}

// ---------------------------------------------------------------------------
// Stats

/// `b - a` for every counter (the gauges `full`, `shells`, `open`,
/// `pinned` as they are in `b`).
pub fn delta(a: &TableCacheStats, b: &TableCacheStats) -> TableCacheStats {
    let mut d = *b;
    d.opened = b.opened - a.opened;
    d.evicted = b.evicted - a.evicted;
    d.full_loads = b.full_loads - a.full_loads;
    d.region_bytes = b.region_bytes - a.region_bytes;
    d.shell_loads = b.shell_loads - a.shell_loads;
    d.promotions = b.promotions - a.promotions;
    d.demotions = b.demotions - a.demotions;
    d.shell_evictions = b.shell_evictions - a.shell_evictions;
    d.meta_page_reads = b.meta_page_reads - a.meta_page_reads;
    d.meta_page_hits = b.meta_page_hits - a.meta_page_hits;
    d.promote_failures = b.promote_failures - a.promote_failures;
    d
}

// ---------------------------------------------------------------------------
// Gets

/// `get(key(i))` must be the fixture's value.
#[track_caller]
pub fn get_ok(s: &Store, db: &Db, i: u64, ctx: &str) {
    let k = s.key(i);
    let got = db
        .get(&k)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(&k)));
    let want = (!s.deleted(i)).then(|| s.value(i));
    assert!(
        got == want,
        "{ctx}: get {}: wrong value ({:?} B)",
        show(&k),
        got.map(|v| v.len())
    );
}

/// `get(k)` must be `None`.
#[track_caller]
pub fn get_none(db: &Db, k: &[u8], ctx: &str) {
    let got = db
        .get(k)
        .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
    assert!(got.is_none(), "{ctx}: get {}: found a value", show(k));
}

/// `n` uniform present-key indexes from `seed`.
pub fn uniform(s: &Store, seed: u64, n: usize) -> Vec<u64> {
    let mut rng = SimRng::new(seed);
    (0..n).map(|_| rng.below(s.n)).collect()
}

/// The measurement phase of the reads tests: one warm-up scan of every key,
/// then `warm` uniform gets of present keys.
pub fn warm_up(s: &Store, db: &Db, warm: usize, ctx: &str) {
    let all = db
        .scan(b"", None, usize::MAX)
        .unwrap_or_else(|e| panic!("{ctx}: warm-up scan: {e}"));
    let live = (0..s.n).filter(|&i| !s.deleted(i)).count() as u64;
    assert_eq!(all.len() as u64, live, "{ctx}: warm-up scan: entries");
    for i in uniform(s, 0xA11CE, warm) {
        get_ok(s, db, i, ctx);
    }
}
