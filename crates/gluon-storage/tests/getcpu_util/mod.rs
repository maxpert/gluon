//! Slice 045 (CPU of the point `get`): shared helpers for
//! `tests/getcpu_*.rs`.
//!
//! Every file that includes this module declares `mod g3c_util; mod
//! g3d_util; mod g4_util; mod g5_util; mod getcpu_util;`.
//!
//! # The interface under test (slice 045)
//!
//! ```text
//! CachedPage::bytes()                         a 4 KiB-aligned frame: the buffer the
//!                                             page's single-page read filled
//! gluon_storage::pipeline::SPARE_PAGES        4: spare frames a thread keeps
//! gluon_storage::pipeline::testing::page_copies() -> Option<u64>
//!                                             pages copied into frames on this thread
//!                                             (debug builds; None in release)
//! gluon_storage::page::testing::tag_pass(keys, out)
//!                                             the batched tag pass: out[i] =
//!                                             tag(key_hash(keys[i]))
//! Table2::get_value_hashed(key, hash, snapshot, cache, out, g)
//!                                             get_value_gap with the caller's key_hash
//! page::canary::Canary::{AdmitBeforeVerify, SpareSkipsUniqueness,
//!                        TagPassSkipsLastLane}  (--cfg gluon_canary)
//! ```
//!
//! # What "the read's destination" is
//!
//! [`AddrFs`] wraps a file system and logs, for every read of a table
//! file, its offset, its length and the address of the first byte the read
//! filled: `buf.as_ptr()` for `read_exact_at`, and the returned
//! `BlockBuf`'s first byte for `read_block` (whose inner file reads into
//! the spare it is given, or a buffer of its own). A page admitted "as
//! read" has `bytes().as_ptr()` equal to that address.
//!
//! Seeds: `GLUON_GETCPU_SEED` replays one seed; otherwise
//! `0..GLUON_GETCPU_SEEDS` (default per test, at most 20 in the Small
//! loop). Every failure message names its seed.

#![allow(dead_code)]

pub mod named;

use std::collections::BTreeSet;
use std::io;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::cache::Priority;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::table2::{CachedPage, PAGE_SIZE, PageClass, Table2, Table2Cache};

use crate::g3d_util::PageClass2;
use crate::g5_util::{DIR, Fixture, G5Cache};

/// Bytes of a page.
pub const PS: u64 = PAGE_SIZE as u64;

// ---------------------------------------------------------------------------
// Seeds

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_GETCPU_SEED` replays one seed; otherwise
/// `0..GLUON_GETCPU_SEEDS` (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_GETCPU_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_GETCPU_SEEDS").unwrap_or(default)).collect()
}

/// Runs `f` on a fresh thread (no spare frames, no read scratch yet) and
/// propagates its panic with its message. Under `--cfg gluon_canary` the
/// calling thread's planted bug is planted on the new thread too.
pub fn on_fresh_thread<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    #[cfg(gluon_canary)]
    let planted = gluon_storage::page::canary::planted();
    std::thread::scope(|s| {
        let h = s.spawn(move || {
            #[cfg(gluon_canary)]
            gluon_storage::page::canary::plant(planted);
            f()
        });
        match h.join() {
            Ok(r) => r,
            Err(p) => std::panic::resume_unwind(p),
        }
    })
}

// ---------------------------------------------------------------------------
// A file system that logs each read's destination

/// One read of a table file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddrRead {
    pub offset: u64,
    pub len: u64,
    /// The address of the first byte the read filled.
    pub dest: usize,
}

impl AddrRead {
    /// `(first page, pages)`.
    pub fn pages(&self) -> (u32, u64) {
        assert!(
            self.offset.is_multiple_of(PS) && self.len.is_multiple_of(PS) && self.len > 0,
            "a read of {} B at {} is not whole pages",
            self.len,
            self.offset
        );
        ((self.offset / PS) as u32, self.len / PS)
    }

    /// Whether `addr` lies inside the bytes this read filled.
    pub fn holds(&self, addr: usize) -> bool {
        addr >= self.dest && addr < self.dest + self.len as usize
    }
}

/// A wrapper `Fs` logging every read of every table file (`*.gtb`) with
/// its destination address; everything else is forwarded.
#[derive(Debug, Clone)]
pub struct AddrFs {
    pub inner: Arc<dyn Fs>,
    pub log: Arc<Mutex<Vec<AddrRead>>>,
}

impl AddrFs {
    pub fn over(inner: Arc<dyn Fs>) -> AddrFs {
        AddrFs {
            inner,
            log: Arc::new(Mutex::new(Vec::new())),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// The reads logged so far, emptying the log.
    pub fn take(&self) -> Vec<AddrRead> {
        std::mem::take(&mut *self.log.lock().unwrap())
    }
}

#[derive(Debug)]
struct AddrReader {
    inner: Arc<dyn ReadableFile>,
    log: Option<Arc<Mutex<Vec<AddrRead>>>>,
}

impl AddrReader {
    fn note(&self, offset: u64, len: usize, dest: *const u8) {
        if let Some(l) = &self.log {
            l.lock().unwrap().push(AddrRead {
                offset,
                len: len as u64,
                dest: dest.addr(),
            });
        }
    }
}

impl ReadableFile for AddrReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let r = self.inner.read_exact_at(offset, buf);
        self.note(offset, buf.len(), buf.as_ptr());
        r
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let b = self.inner.read_block(offset, len, spare)?;
        self.note(offset, len, b.as_ptr());
        Ok(b)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for AddrFs {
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
        Ok(Arc::new(AddrReader {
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

/// `fx`'s table bytes, opened through an [`AddrFs`] over a fresh `SimFs`
/// (the open's reads are not in the log).
pub fn open_addr(fx: &Fixture) -> (Table2, AddrFs) {
    let raw: Arc<dyn Fs> = Arc::new(SimFs::new());
    raw.create_dir_all(Path::new(DIR)).unwrap();
    let path = Path::new(DIR).join(format!("{:016x}.gtb", fx.id.object_id));
    let mut f = raw.create(&path).unwrap();
    f.append(&fx.bytes).unwrap();
    f.sync().unwrap();
    raw.sync_dir(Path::new(DIR)).unwrap();
    let addr = AddrFs::over(raw);
    let pages = (fx.bytes.len() / PAGE_SIZE) as u32;
    let t = Table2::open(&addr.arc(), &path, pages, fx.id)
        .unwrap_or_else(|e| panic!("{}: test bug: open through AddrFs: {e}", fx.name));
    addr.take();
    (t, addr)
}

// ---------------------------------------------------------------------------
// Caches

/// A [`Table2Cache`] that keeps nothing (the cache off): every page a
/// table admits is dropped by the cache at once, so the table holds the
/// only reference when the operation ends. Counts the inserts.
#[derive(Debug, Default)]
pub struct DropCache {
    pub inserts: u64,
}

impl Table2Cache for DropCache {
    fn get(&mut self, _: u64, _: u32, _: PageClass) -> Option<Arc<CachedPage>> {
        None
    }

    fn insert(&mut self, _: u64, _: u32, _: PageClass, value: Arc<CachedPage>) {
        self.inserts += 1;
        drop(value);
    }

    fn insert_with(&mut self, _: u64, _: u32, _: PageClass, value: Arc<CachedPage>, _: Priority) {
        self.inserts += 1;
        drop(value);
    }
}

/// The page `(page, class)` of `cache`, if resident (through
/// `Table2Cache::get`).
pub fn resident_page(
    cache: &mut G5Cache,
    object_id: u64,
    page: u32,
    class: PageClass2,
) -> Option<Arc<CachedPage>> {
    let c = match class {
        PageClass2::Key => PageClass::Key,
        PageClass2::Run => PageClass::Run,
    };
    cache.get(object_id, page, c)
}

/// The address of a cached page's bytes.
pub fn addr_of(p: &CachedPage) -> usize {
    p.bytes().as_ptr().addr()
}

/// Every page `cache` holds has exactly the file's bytes at that page, its
/// class, and a 4 KiB-aligned frame when `aligned`: a recycled frame never
/// serves another page's bytes.
pub fn assert_resident_is_the_file(cache: &mut G5Cache, fx: &Fixture, aligned: bool, ctx: &str) {
    let id = fx.id.object_id;
    let resident: BTreeSet<(u32, PageClass2)> = cache.resident();
    for (p, c) in resident {
        let page = resident_page(cache, id, p, c).expect("resident");
        let at = p as usize * PAGE_SIZE;
        let want = &fx.bytes[at..at + PAGE_SIZE];
        assert!(
            &page.bytes()[..] == want,
            "{ctx}: resident page {p} ({c:?}) does not hold the file's bytes of page {p}"
        );
        assert_eq!(
            PageClass2::from(page.class()),
            c,
            "{ctx}: resident page {p} cached as {c:?} has class {:?}",
            page.class()
        );
        if aligned {
            assert!(
                addr_of(&page).is_multiple_of(PAGE_SIZE),
                "{ctx}: resident page {p} ({c:?}) is not in a 4 KiB-aligned frame \
                 (address {:#x})",
                addr_of(&page)
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Pages

/// Header fields of a key page used to aim flips (design 04 §1.3).
#[derive(Debug, Clone, Copy)]
pub struct KeyHdr {
    pub n: usize,
    pub seq_w: usize,
    pub seq_off: usize,
    pub vend_off: usize,
    pub kheap_off: usize,
    pub kheap_len: usize,
    pub vheap_off: usize,
    pub vheap_len: usize,
    pub run_pages: usize,
    pub rend_off: usize,
    pub rhash_off: usize,
}

fn le16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

pub fn key_hdr(page: &[u8]) -> KeyHdr {
    KeyHdr {
        n: le16(page, 0x04),
        seq_w: usize::from(page[0x08]),
        seq_off: le16(page, 0x0A),
        vend_off: le16(page, 0x0C),
        kheap_off: le16(page, 0x0E),
        kheap_len: le16(page, 0x10),
        vheap_off: le16(page, 0x12),
        vheap_len: le16(page, 0x14),
        run_pages: le16(page, 0x16),
        rend_off: le16(page, 0x2C),
        rhash_off: le16(page, 0x2E),
    }
}

/// Offset of entry `i`'s tag byte in a key page: group `i / 16` (128 bytes
/// each from `0x80`), then its tags column at `+0x40` (`layout.rs`
/// `G_TAGS`; design 03: heads `+0x00`, tags `+0x40`, `kend` `+0x50`, kinds
/// `+0x70`).
pub fn tag_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x40 + i % 16
}

/// Rewrites a page's trailer checksum (K1: XXH3-64 of bytes `0..0xFF8`
/// with the object seed), so a flip reaches the rules past K1.
pub fn reseal(page: &mut [u8], seed: u64) {
    let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&page[..0xFF8], seed);
    page[0xFF8..0x1000].copy_from_slice(&sum.to_le_bytes());
}

/// One bit flip of a page: where, why, and whether the checksum is
/// rewritten after it.
#[derive(Debug, Clone)]
pub struct Flip {
    pub region: String,
    pub at: usize,
    pub mask: u8,
    pub resealed: bool,
}

/// One unresealed bit flip in every region of key page `page` (design 04
/// §1.3): trailer, header, hints, groups (heads, `kend`, kinds), tags,
/// sections (seq, `vend`, `rend`, `rhash`), key heap and value heap; then
/// resealed flips the rules past K1 must catch: every entry's tag, the
/// first hint, and `n`.
pub fn key_page_flips(page: &[u8]) -> Vec<Flip> {
    let h = key_hdr(page);
    assert!(h.n >= 1, "test bug: a key page with no entries");
    let mut out = Vec::new();
    let mut add = |region: &str, at: usize, mask: u8, resealed: bool| {
        out.push(Flip {
            region: region.to_owned(),
            at,
            mask,
            resealed,
        });
    };
    add("trailer (first byte)", 0xFE8, 0x01, false);
    add("trailer (checksum)", 0xFFC, 0x10, false);
    add("header (n)", 0x04, 0x01, false);
    add("header (kheap_off)", 0x0E, 0x08, false);
    add("hints", 0x40, 0x02, false);
    add("groups (heads)", 0x80, 0x04, false);
    add("groups (kend)", 0x80 + 0x50, 0x01, false);
    add("groups (kinds)", 0x80 + 0x70, 0x40, false);
    add("tags", tag_at(h.n - 1), 0x20, false);
    if h.seq_w > 0 {
        add("sections (seq)", h.seq_off, 0x01, false);
    }
    add("sections (vend)", h.vend_off, 0x01, false);
    if h.rend_off > 0 {
        add("sections (rend)", h.rend_off, 0x01, false);
    }
    if h.rhash_off > 0 {
        add("sections (rhash)", h.rhash_off, 0x80, false);
    }
    if h.kheap_len > 0 {
        add("key heap", h.kheap_off + h.kheap_len / 2, 0x01, false);
    }
    if h.vheap_len > 0 {
        add("value heap", h.vheap_off + h.vheap_len / 2, 0x01, false);
    }
    for i in 0..h.n {
        add(
            &format!("tag of entry {i} (resealed)"),
            tag_at(i),
            0x01,
            true,
        );
    }
    add("hints (resealed)", 0x40, 0x01, true);
    add("header n (resealed)", 0x04, 0x01, true);
    out
}

/// Flips of a run page: first byte, middle, last byte.
pub fn run_page_flips() -> Vec<Flip> {
    [
        ("run page (first byte)", 0usize),
        ("run page (middle)", 2_048),
        ("run page (last byte)", 4_095),
    ]
    .into_iter()
    .map(|(r, at)| Flip {
        region: r.to_owned(),
        at,
        mask: 0x04,
        resealed: false,
    })
    .collect()
}

/// `fx` with `flip` applied to page `page` (resealed with the table's
/// object seed when the flip says so).
pub fn flipped(fx: &Fixture, page: u32, flip: &Flip) -> Fixture {
    let mut b = fx.bytes.clone();
    let at = page as usize * PAGE_SIZE;
    let p = &mut b[at..at + PAGE_SIZE];
    p[flip.at] ^= flip.mask;
    if flip.resealed {
        reseal(p, fx.id.seed());
    }
    Fixture::from_bytes(
        &format!(
            "{} (page {page} {}: byte {} ^ {:#04x})",
            fx.name, flip.region, flip.at, flip.mask
        ),
        fx.config,
        fx.id,
        fx.entries.clone(),
        b,
    )
}

/// A sanity check of [`reseal`]: resealing an intact page changes
/// nothing.
pub fn assert_reseal_is_identity(fx: &Fixture, page: u32) {
    let at = page as usize * PAGE_SIZE;
    let mut p = fx.bytes[at..at + PAGE_SIZE].to_vec();
    reseal(&mut p, fx.id.seed());
    assert!(
        p == fx.bytes[at..at + PAGE_SIZE],
        "{}: test bug: resealing intact page {page} changed it (wrong seed)",
        fx.name
    );
}
