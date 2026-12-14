//! Slice 047 (CPU of the get path, second pass): shared helpers for
//! `tests/getpath_*.rs`.
//!
//! Every file that includes this module declares `mod g3c_util; mod
//! g3d_util; mod g4_util; mod g5_util; mod getcpu_util; mod getpath_util;`.
//! The gate helpers (`getpath_util/gate.rs`) are included on their own,
//! with `#[path]`, by the files that need them.
//!
//! # The interface under test (slice 047, this red commit)
//!
//! ```text
//! gluon_storage::fs::gate::FG_SAMPLE = 8            G: Steady samples 1 foreground read in 8
//! ClassStats::samples                               G: the ops sampled (clock read, latency
//!                                                   counted, controller fed)
//! Controller::on_complete_weighted(&Sample, w)      G: a sample standing for `w` ops
//! gluon_storage::page::testing::{fused_check, FusedAnswer}
//!                                                   F: the verifier with the fused probe
//! gluon_storage::table2::{key_page_checks, KeyPageChecks}
//!                                                   V: full and identity key-page checks
//! page::canary::Canary::{FusedFindSkipsLast, FusedSeparatorIgnoresSeq,
//!     FusedFindIgnoresSnapshot, StitchDropsLastByte16, MemCountAfterPublish,
//!     CacheInsertSkipsExisting, VerifiedRecordedAtK1, VerifiedTrustsTrailer}
//! fs::control::canary::Canary::{GNeverSamples, GCountsSampledOnly}
//!                                                   (--cfg gluon_canary)
//! ```
//!
//! # Fixtures
//!
//! - [`PathStore`]: a store on `SimFs` holding one L0 table, written in a
//!   shuffled order (so the seqs of a key page are not monotone in key
//!   order), with key families that give head ties ([`tie_key`]), and the
//!   table's pages, geometry and object seed.
//! - [`SwapFs`]: a wrapper `Fs` whose table pages the test may replace
//!   while a store is open (a page that changes on disk after a good read).
//! - [`forge`]: checksum-valid forged key pages (slice 042's
//!   `g42_hostile` constructions, on an engine table): a wrong tag, a last
//!   entry that is not level 0's separator (in key, and in seq alone),
//!   broken tie order, `kend` past the key heap. Each forgery checks that
//!   it breaks exactly what it says: a page-level forgery fails the
//!   verifier (`test_check`); a separator forgery passes it.
//!
//! Seeds: `GLUON_GETPATH_SEED` replays one seed; otherwise
//! `0..GLUON_GETPATH_SEEDS` (default per test, at most 20 in the Small
//! loop). Every failure message names its seed.

#![allow(dead_code)]

pub mod named;

use std::collections::{BTreeMap, HashMap};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::key::{MAX_SEQ, Seq, key_hash, tag};
use gluon_storage::page::KeyPageView;
use gluon_storage::page::testing::test_check;
use gluon_storage::table2::{PAGE_SIZE, TableContext};
use gluon_storage::{Db, Error, Options};

use crate::g3c_util::{self, LiveTable};
use crate::g3d_util::{Geometry, table_file};
use crate::g4_util;
use crate::getcpu_util::{key_hdr, reseal, tag_at};

/// Bytes of a page.
pub const PS: u64 = PAGE_SIZE as u64;

/// One page.
pub type Page = [u8; PAGE_SIZE];

// ---------------------------------------------------------------------------
// Seeds, panics, threads

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().map(|s| {
        s.trim()
            .parse()
            .unwrap_or_else(|_| panic!("{name} must be a u64"))
    })
}

/// `GLUON_GETPATH_SEED` replays one seed; otherwise
/// `0..GLUON_GETPATH_SEEDS` (default `default`).
pub fn seeds(default: u64) -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_GETPATH_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_GETPATH_SEEDS").unwrap_or(default)).collect()
}

/// A knob from the environment.
pub fn knob(name: &str, default: u64) -> u64 {
    env_u64(name).unwrap_or(default)
}

/// The text of a caught panic.
pub fn panic_text(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "a panic with a non-string payload".to_string()
    }
}

/// The bugs planted on this thread (both canary tables), to plant on a
/// thread it spawns.
#[derive(Debug, Clone, Copy, Default)]
pub struct Planted {
    #[cfg(gluon_canary)]
    page: Option<gluon_storage::page::canary::Canary>,
    #[cfg(gluon_canary)]
    control: Option<gluon_storage::fs::control::canary::Canary>,
}

impl Planted {
    /// The bugs planted on this thread.
    pub fn here() -> Planted {
        Planted {
            #[cfg(gluon_canary)]
            page: gluon_storage::page::canary::planted(),
            #[cfg(gluon_canary)]
            control: gluon_storage::fs::control::canary::planted(),
        }
    }

    /// Plants them on this thread.
    pub fn plant(self) {
        #[cfg(gluon_canary)]
        {
            gluon_storage::page::canary::plant(self.page);
            gluon_storage::fs::control::canary::plant(self.control);
        }
    }
}

/// Runs `f` on a fresh thread with this thread's planted bugs, and
/// propagates its panic.
pub fn on_fresh_thread<R: Send>(f: impl FnOnce() -> R + Send) -> R {
    let planted = Planted::here();
    std::thread::scope(|s| {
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

/// Shows a key: printable ASCII as is, else hex.
pub fn show(k: &[u8]) -> String {
    g3c_util::show(k)
}

pub fn is_corruption<T>(r: &gluon_storage::Result<T>) -> bool {
    matches!(r, Err(Error::Corruption(_)))
}

// ---------------------------------------------------------------------------
// Keys and values

/// A key of the tie family: `{i:02}tie{j:06}` (11 bytes). Keys of one
/// `i` share their first 5 bytes; a key page spans a few `i`, so its
/// `cp_len` is 0 or 1 and the keys of one `i` tie on their 4 head bytes.
pub fn tie_key(i: usize, j: usize) -> Vec<u8> {
    format!("{:02}tie{j:06}", i % 100).into_bytes()
}

/// A 16-byte key of the plain family.
pub fn plain_key(i: usize) -> Vec<u8> {
    g4_util::key("p", i)
}

/// A deterministic value naming its key.
pub fn value(key: &[u8], tag: u64, len: usize) -> Vec<u8> {
    g3c_util::value(key, tag, len)
}

// ---------------------------------------------------------------------------
// A store with one table

/// What a [`PathStore`] is written from: key, value (`None`: deleted).
pub type Spec = Vec<(Vec<u8>, Option<Vec<u8>>)>;

/// A store on `SimFs` holding one L0 table.
pub struct PathStore {
    pub name: String,
    pub sim: SimFs,
    /// The live keys and their values.
    pub model: BTreeMap<Vec<u8>, Vec<u8>>,
    /// Every key written, deleted ones included, sorted.
    pub keys: Vec<Vec<u8>>,
    pub live: LiveTable,
    pub geo: Geometry,
    /// The table's path in the store.
    pub path: PathBuf,
    /// The table file's bytes.
    pub bytes: Vec<u8>,
    /// The table's object seed (K1's).
    pub seed: u64,
}

impl PathStore {
    /// Writes `spec` in an order drawn from `shuffle` (each key put once;
    /// a deleted key put, then deleted), flushes it into one L0 table and
    /// closes the store.
    pub fn build(name: &str, spec: &Spec, shuffle: u64) -> PathStore {
        let sim = SimFs::new();
        let db = Db::open(
            Arc::new(sim.clone()),
            g3c_util::dir(),
            g4_util::build_opts(),
        )
        .unwrap_or_else(|e| panic!("{name}: open: {e}"));
        let mut order: Vec<usize> = (0..spec.len()).collect();
        let mut rng = SimRng::new(shuffle);
        for i in (1..order.len()).rev() {
            let j = rng.below(i as u64 + 1) as usize;
            order.swap(i, j);
        }
        let mut model = BTreeMap::new();
        for &i in &order {
            let (k, v) = &spec[i];
            let put = v.clone().unwrap_or_else(|| value(k, 0, 20));
            db.put(k, &put)
                .unwrap_or_else(|e| panic!("{name}: put: {e}"));
            match v {
                Some(v) => {
                    model.insert(k.clone(), v.clone());
                }
                None => {
                    db.delete(k)
                        .unwrap_or_else(|e| panic!("{name}: delete: {e}"));
                }
            }
        }
        db.flush().unwrap_or_else(|e| panic!("{name}: flush: {e}"));
        let shape = db.shape();
        assert_eq!(
            shape.tables.iter().sum::<usize>(),
            1,
            "{name}: test bug: not one table: {shape:?}"
        );
        db.close().unwrap_or_else(|e| panic!("{name}: close: {e}"));
        let fs: Arc<dyn Fs> = Arc::new(sim.clone());
        let mut ts = g3c_util::assert_store_v2(&fs, name);
        let live = ts.pop().expect("one table");
        let geo = Geometry::of(&live.table);
        let path = g3c_util::table_path(live.meta.number);
        let bytes = sim.read_all(&path).unwrap();
        let seed = g3c_util::identity(&live.meta).seed();
        let mut keys: Vec<Vec<u8>> = spec.iter().map(|(k, _)| k.clone()).collect();
        keys.sort();
        keys.dedup();
        PathStore {
            name: name.to_owned(),
            sim,
            model,
            keys,
            live,
            geo,
            path,
            bytes,
            seed,
        }
    }

    /// The table file's name.
    pub fn file(&self) -> String {
        table_file(self.live.meta.number)
    }

    /// The table's context (what the verifier takes).
    pub fn context(&self) -> TableContext {
        self.live.table.context()
    }

    /// Page `p` of the table file.
    pub fn page(&self, p: u32) -> Page {
        let at = p as usize * PAGE_SIZE;
        self.bytes[at..at + PAGE_SIZE].try_into().unwrap()
    }

    /// Group `o`'s key page number.
    pub fn key_page(&self, o: u32) -> u32 {
        self.geo.page[o as usize]
    }

    /// The live keys (in the model) of group `o`, in order.
    pub fn live_keys_of(&self, o: u32) -> Vec<Vec<u8>> {
        let page = self.page(self.key_page(o));
        let v = self.view(&page, self.key_page(o));
        let mut out: Vec<Vec<u8>> = Vec::new();
        for i in 0..v.len() {
            let e = v.entry(i);
            if self.model.contains_key(&e.key) && out.last() != Some(&e.key) {
                out.push(e.key);
            }
        }
        out
    }

    /// A verified view of `page` at `p`.
    pub fn view<'a>(&self, page: &'a Page, p: u32) -> KeyPageView<'a> {
        KeyPageView::parse_with_kernels(page, p, &self.context(), gluon_simd::kernels())
            .unwrap_or_else(|e| panic!("{}: test bug: key page {p} rejected: {e}", self.name))
    }

    /// The store opened with `opts` over a [`SwapFs`] on a fork of its file
    /// system, its table loaded.
    pub fn open(&self, opts: Options, ctx: &str) -> (Db, SwapFs) {
        let swap = SwapFs::over(Arc::new(self.sim.fork()));
        let db = Db::open(swap.arc(), g3c_util::dir(), opts)
            .unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        db.check_table_cache()
            .unwrap_or_else(|e| panic!("{ctx}: load the table: {e}"));
        (db, swap)
    }

    /// Every key's answer through `get` against the model.
    pub fn check_gets(&self, db: &Db, ctx: &str) {
        for k in &self.keys {
            let got = db
                .get(k)
                .unwrap_or_else(|e| panic!("{ctx}: get {}: {e}", show(k)));
            assert!(
                got.as_ref() == self.model.get(k),
                "{ctx}: get {}: got {:?} B, want {:?} B",
                show(k),
                got.as_ref().map(Vec::len),
                self.model.get(k).map(Vec::len)
            );
        }
    }
}

/// A store of `n` tie-family keys (10 per `i`) and `n` plain keys, 100 B
/// values (inline at the default `C`), every 13th key deleted, written in
/// an order drawn from `shuffle`.
pub fn inline_spec(n: usize) -> Spec {
    let mut spec = Vec::new();
    for x in 0..n {
        let k = tie_key(x / 10, x);
        spec.push((k.clone(), (x % 13 != 5).then(|| value(&k, 1, 100))));
    }
    for x in 0..n {
        let k = plain_key(x);
        spec.push((k.clone(), (x % 13 != 5).then(|| value(&k, 2, 100))));
    }
    spec
}

/// [`inline_spec`] with every fourth value a 1,500 B run value.
pub fn mixed_spec(n: usize) -> Spec {
    let mut spec = inline_spec(n);
    for (i, (k, v)) in spec.iter_mut().enumerate() {
        if i % 4 == 0
            && let Some(v) = v
        {
            *v = value(k, 3, 1_500);
        }
    }
    spec
}

// ---------------------------------------------------------------------------
// SwapFs: table pages replaced under an open store

type Overrides = HashMap<(PathBuf, u64), Vec<u8>>;

/// A wrapper `Fs` that serves replaced bytes for chosen pages of chosen
/// files ([`SwapFs::set_page`]) from the next read on, whoever opened the
/// file; everything else is forwarded (`io_clock` included).
#[derive(Debug, Clone)]
pub struct SwapFs {
    pub inner: Arc<dyn Fs>,
    over: Arc<Mutex<Overrides>>,
    /// How many pages are replaced now (a read with none takes no lock).
    count: Arc<AtomicU64>,
}

impl SwapFs {
    pub fn over(inner: Arc<dyn Fs>) -> SwapFs {
        SwapFs {
            inner,
            over: Arc::new(Mutex::new(HashMap::new())),
            count: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn arc(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }

    /// Page `page` of `path` reads as `bytes` from now on.
    pub fn set_page(&self, path: &Path, page: u32, bytes: &[u8]) {
        assert_eq!(bytes.len(), PAGE_SIZE, "test bug: a page is 4 KiB");
        let mut o = self.over.lock().unwrap();
        o.insert((path.to_path_buf(), u64::from(page)), bytes.to_vec());
        self.count.store(o.len() as u64, Ordering::SeqCst);
    }

    /// Page `page` of `path` reads as the file again.
    pub fn restore_page(&self, path: &Path, page: u32) {
        let mut o = self.over.lock().unwrap();
        o.remove(&(path.to_path_buf(), u64::from(page)));
        self.count.store(o.len() as u64, Ordering::SeqCst);
    }
}

#[derive(Debug)]
struct SwapRead {
    inner: Arc<dyn ReadableFile>,
    path: PathBuf,
    over: Arc<Mutex<Overrides>>,
    count: Arc<AtomicU64>,
}

impl SwapRead {
    /// Whether a replaced page overlaps `[offset, offset + len)`.
    fn touches(&self, offset: u64, len: usize) -> bool {
        if self.count.load(Ordering::SeqCst) == 0 || len == 0 {
            return false;
        }
        let o = self.over.lock().unwrap();
        let (first, last) = (offset / PS, (offset + len as u64 - 1) / PS);
        (first..=last).any(|p| o.contains_key(&(self.path.clone(), p)))
    }

    /// Applies the replaced pages to `buf`, read at `offset`.
    fn patch(&self, offset: u64, buf: &mut [u8]) {
        let o = self.over.lock().unwrap();
        for ((path, p), bytes) in o.iter() {
            if *path != self.path {
                continue;
            }
            let (ps, pe) = (p * PS, (p + 1) * PS);
            let (s, e) = (offset.max(ps), (offset + buf.len() as u64).min(pe));
            if s < e {
                buf[(s - offset) as usize..(e - offset) as usize]
                    .copy_from_slice(&bytes[(s - ps) as usize..(e - ps) as usize]);
            }
        }
    }
}

impl ReadableFile for SwapRead {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)?;
        if self.touches(offset, buf.len()) {
            self.patch(offset, buf);
        }
        Ok(())
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        if !self.touches(offset, len) {
            return self.inner.read_block(offset, len, spare);
        }
        let b = self.inner.read_block(offset, len, spare)?;
        let mut v = b.to_vec();
        self.patch(offset, &mut v);
        let a = gluon_sys::AlignedBuf::copy_from(&v, PAGE_SIZE)?;
        BlockBuf::new(a, 0, len)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for SwapFs {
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
        Ok(Arc::new(SwapRead {
            inner: self.inner.open(path)?,
            path: path.to_path_buf(),
            over: Arc::clone(&self.over),
            count: Arc::clone(&self.count),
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
    fn io_clock(&self) -> Option<Arc<dyn gluon_storage::fs::IoClock>> {
        self.inner.io_clock()
    }
}

// ---------------------------------------------------------------------------
// Key page fields

fn le16(b: &[u8], at: usize) -> usize {
    usize::from(u16::from_le_bytes([b[at], b[at + 1]]))
}

fn put16(b: &mut [u8], at: usize, v: usize) {
    b[at..at + 2].copy_from_slice(&(v as u16).to_le_bytes());
}

fn le64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

/// Offset of entry `i`'s `kend` (group `i / 16`, column `+0x50`).
pub fn kend_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x50 + 2 * (i % 16)
}

/// Offset of entry `i`'s kinds byte (column `+0x70`).
pub fn kinds_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x70 + i % 16
}

/// `SAME_KEY` in a kinds byte (design 04 §1.3).
pub const SAME_KEY: u8 = 0x80;

/// Entry `i`'s suffix in the key heap: `[start, end)` page offsets (the
/// heap holds the `cp_len` prefix, then each entry's suffix).
pub fn suffix_range(page: &[u8], i: usize) -> (usize, usize) {
    let h = key_hdr(page);
    let cp = le16(page, 0x06);
    let start = if i == 0 {
        cp
    } else {
        le16(page, kend_at(i - 1))
    };
    let end = le16(page, kend_at(i));
    (h.kheap_off + start, h.kheap_off + end)
}

// ---------------------------------------------------------------------------
// Forged key pages

/// A checksum-valid forgery of a key page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Forge {
    /// One entry's tag (a middle one) off by one bit.
    WrongTag,
    /// The last entry's key raised by one in its last byte (its tag
    /// rewritten): a valid page whose last key is not level 0's separator.
    LastKey,
    /// The last entry's seq moved to another seq inside `[seq_base,
    /// seq_max]` that no entry holds: a valid page whose last entry differs
    /// from level 0's separator in seq alone.
    LastSeq,
    /// The suffixes of two adjacent entries whose heads tie swapped (their
    /// tags rewritten): the tie order is broken.
    TieOrder,
    /// The last entry's `kend` one past the key heap.
    KendPastHeap,
}

pub const FORGES: [Forge; 5] = [
    Forge::WrongTag,
    Forge::LastKey,
    Forge::LastSeq,
    Forge::TieOrder,
    Forge::KendPastHeap,
];

impl Forge {
    /// Whether the page alone is invalid (else only the level 0 check
    /// catches it).
    pub fn page_invalid(self) -> bool {
        !matches!(self, Forge::LastKey | Forge::LastSeq)
    }
}

/// The key of entry `i` of a verified view.
fn key_of(v: &KeyPageView<'_>, i: usize) -> Vec<u8> {
    v.entry(i).key
}

/// Key page `p` of `s` forged as `f`, resealed with the table's seed; `None`
/// when the page offers no place for it (no tie, a last key ending in
/// `FF`, no free seq). Checks that the forgery breaks what it says: a
/// page-level forgery fails the verifier at every level; a separator
/// forgery passes it.
pub fn forge(s: &PathStore, p: u32, f: Forge) -> Option<Page> {
    let orig = s.page(p);
    let v = s.view(&orig, p);
    let n = v.len();
    let mut b = orig;
    match f {
        Forge::WrongTag => {
            let i = n / 2;
            b[tag_at(i)] ^= 0x01;
        }
        Forge::LastKey => {
            let (st, en) = suffix_range(&b, n - 1);
            if en <= st || b[en - 1] == 0xFF {
                return None;
            }
            b[en - 1] += 1;
            let mut k = key_of(&v, n - 1);
            let last = k.len() - 1;
            k[last] += 1;
            b[tag_at(n - 1)] = tag(key_hash(&k));
        }
        Forge::LastSeq => {
            if b[kinds_at(n - 1)] & SAME_KEY != 0 {
                return None;
            }
            let h = key_hdr(&b);
            let (base, max) = (le64(&b, 0x18), le64(&b, 0x20));
            let seqs: Vec<Seq> = (0..n).map(|i| v.entry(i).seq).collect();
            let s0 = seqs[n - 1];
            if s0 == base || s0 == max {
                return None;
            }
            let s1 = (base + 1..max).find(|x| !seqs.contains(x) && *x != s0)?;
            let w = h.seq_w;
            assert!(w > 0, "test bug: seq_w 0 with base < max");
            let d = (s1 - base).to_le_bytes();
            let at = h.seq_off + (n - 1) * w;
            b[at..at + w].copy_from_slice(&d[..w]);
        }
        Forge::TieOrder => {
            // Two adjacent middle entries whose keys share their first
            // `cp + 4` bytes and whose suffixes have one length.
            let cp = le16(&b, 0x06);
            let i = (1..n.saturating_sub(2)).find(|&i| {
                let (a, c) = (key_of(&v, i), key_of(&v, i + 1));
                let (ra, rc) = (suffix_range(&b, i), suffix_range(&b, i + 1));
                a.len() >= cp + 5
                    && c.len() == a.len()
                    && a[..cp + 4] == c[..cp + 4]
                    && a != c
                    && ra.1 - ra.0 == rc.1 - rc.0
                    && ra.1 > ra.0
                    && b[kinds_at(i + 1)] & SAME_KEY == 0
            })?;
            let (ra, rc) = (suffix_range(&b, i), suffix_range(&b, i + 1));
            let sa = b[ra.0..ra.1].to_vec();
            let sc = b[rc.0..rc.1].to_vec();
            b[ra.0..ra.1].copy_from_slice(&sc);
            b[rc.0..rc.1].copy_from_slice(&sa);
            let (ka, kc) = (key_of(&v, i), key_of(&v, i + 1));
            b[tag_at(i)] = tag(key_hash(&kc));
            b[tag_at(i + 1)] = tag(key_hash(&ka));
        }
        Forge::KendPastHeap => {
            let h = key_hdr(&b);
            put16(&mut b, kend_at(n - 1), h.kheap_len + 1);
        }
    }
    reseal(&mut b, s.seed);
    let ctx = s.context();
    for level in gluon_simd::SimdLevel::available() {
        let k = gluon_simd::Kernels::for_level(level).unwrap();
        let r = test_check(&b, p, &ctx, None, k, false);
        if f.page_invalid() {
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{}: test bug: forgery {f:?} of key page {p} passes the verifier at {level:?}",
                s.name
            );
        } else {
            assert!(
                r.is_ok(),
                "{}: test bug: forgery {f:?} of key page {p} fails the verifier at {level:?}: \
                 {:?}",
                s.name,
                r.err()
            );
        }
    }
    Some(b)
}

/// The first group from `from` (wrapping) whose key page takes forgery
/// `f` and holds a live key, with the forged page.
pub fn forge_somewhere(s: &PathStore, from: u32, f: Forge) -> (u32, Page) {
    let g = s.geo.groups();
    for d in 0..g {
        let o = (from + d) % g;
        if o + 1 == g {
            // The last key page is also the footer's `largest`.
            continue;
        }
        if s.live_keys_of(o).is_empty() {
            continue;
        }
        if let Some(b) = forge(s, s.key_page(o), f) {
            return (o, b);
        }
    }
    panic!("{}: test bug: no key page takes forgery {f:?}", s.name)
}

/// The newest snapshot of nothing: reads at `MAX_SEQ`.
pub const LATEST: Seq = MAX_SEQ;
