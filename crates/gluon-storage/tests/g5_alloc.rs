//! Slice 044a, acceptance 4 (allocation bounds, `get`): **whole-group and
//! coalesced reads keep `get_alloc_*`'s bounds**: a hit allocates exactly
//! 1 (the value); a miss allocates the value and at most 2 per page it
//! admits (the page buffer and the cache entry), however many pages the
//! read moved, so a read-through page costs no allocation of its own.
//!
//! This binary installs a global allocator that forwards to `System` and
//! counts the allocations (`alloc`, `alloc_zeroed`, `realloc`) of the
//! thread that armed it. The file system wrapper counts reads and pages
//! with atomics only (no allocation).
//!
//! The store: 8,000 keys, every fourth value 701 B (a run value at `C` =
//! 512), the others 101 B (inline), so groups have short runs (2 or 3
//! pages: read whole at `g` = 4, and at `g` = 1 for runs of 2). The cache
//! (256 KiB, about 60 pages, against about 700 pages of groups) is in
//! steady eviction, as `get_alloc_counts`' `Uncached`: warmed by three
//! passes over every key; before each measured miss the test reads the
//! upper half of the store (more key pages than the cache holds, so even
//! the protected key pages of the lower half go), so a key of the lower
//! half misses. The measured key's admitted pages are at most its key page and
//! its value's pages.
//!
//! The premise is checked per measured `get`: it read (a miss). The test
//! also checks that some measured inline `get`s moved more than one page
//! (whole-group reads), so the bound covered read-through pages.

mod g3c_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{PageCache, ValueLoc};
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static VALUES: Cell<usize> = const { Cell::new(0) };
    static VLEN: Cell<usize> = const { Cell::new(0) };
}

fn count(size: usize) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
        if VLEN.try_with(Cell::get).unwrap_or(0) == size {
            let _ = VALUES.try_with(|c| c.set(c.get() + 1));
        }
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size);
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which
        // is `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// The allocations `f` makes on this thread, and of them those of `vlen`
/// bytes (the value's).
fn measure<R>(vlen: usize, f: impl FnOnce() -> R) -> (usize, usize, R) {
    ALLOCS.with(|c| c.set(0));
    VALUES.with(|c| c.set(0));
    VLEN.with(|c| c.set(vlen));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), VALUES.with(Cell::get), r)
}

// ---------------------------------------------------------------------------
// A file system that counts table reads and pages, without allocating

#[derive(Debug, Clone)]
struct CountFs {
    inner: Arc<dyn Fs>,
    reads: Arc<AtomicU64>,
    pages: Arc<AtomicU64>,
}

#[derive(Debug)]
struct CountReader {
    inner: Arc<dyn ReadableFile>,
    fs: Option<CountFs>,
}

impl CountReader {
    fn note(&self, len: usize) {
        if let Some(f) = &self.fs {
            f.reads.fetch_add(1, Ordering::Relaxed);
            f.pages
                .fetch_add((len as u64).div_ceil(4096), Ordering::Relaxed);
        }
    }
}

impl ReadableFile for CountReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.note(buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.note(len);
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountFs {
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
        Ok(Arc::new(CountReader {
            inner: self.inner.open(path)?,
            fs: table.then(|| self.clone()),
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

// ---------------------------------------------------------------------------
// The store

const UN: u32 = 8_000;
/// Per page admitted: the page buffer and the cache entry.
const PAGE_ALLOCS: usize = 2;

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn vlen(i: u32) -> usize {
    if i.is_multiple_of(4) { 701 } else { 101 }
}

fn value(i: u32) -> Vec<u8> {
    let mut v = format!("{i:06}:").into_bytes();
    v.resize(vlen(i), b'v');
    v
}

struct Store {
    fs: CountFs,
    db: Db,
    /// The run pages each key's value needs (0 for inline values).
    needed: Vec<usize>,
}

impl Store {
    fn new(g: u8) -> Store {
        let fs = CountFs {
            inner: Arc::new(SimFs::new()),
            reads: Arc::new(AtomicU64::new(0)),
            pages: Arc::new(AtomicU64::new(0)),
        };
        let mut o = Options::legacy_runs();
        o.l0_compaction_trigger = 64;
        o.block_cache_bytes = 256 << 10;
        // Key pages may hold half the cache: a group's run pages stay
        // beside its key page in a cache this small.
        o.key_page_share = 50;
        o.read_gap_pages = g;
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap();
        let mut b = WriteBatch::new();
        for i in 0..UN {
            b.put(&key(i), &value(i));
            if b.len() >= 512 {
                db.write(&b, false).unwrap();
                b = WriteBatch::new();
            }
        }
        db.write(&b, false).unwrap();
        db.flush().unwrap();
        let raw: Arc<dyn Fs> = Arc::clone(&fs.inner);
        let ts = g3c_util::assert_store_v2_in(&raw, Path::new("/db"), "alloc store");
        assert_eq!(ts.len(), 1, "test bug: one table");
        let t = &ts[0].table;
        let mut c = PageCache::new();
        let needed = (0..UN)
            .map(|i| {
                let f = t.get(&key(i), MAX_SEQ, &mut c).unwrap().unwrap();
                match f.value {
                    ValueLoc::Run { start, end } => ((end - 1) / 4096 - start / 4096 + 1) as usize,
                    _ => 0,
                }
            })
            .collect();
        for _ in 0..3 {
            for i in 0..UN {
                black_box(db.get(&key(i)).unwrap());
            }
        }
        Store { fs, db, needed }
    }

    /// Reads the upper half of the store but its first 200 keys, so a key
    /// of the lower half was evicted.
    fn evict(&self) {
        for j in UN / 2 + 200..UN {
            black_box(self.db.get(&key(j)).unwrap());
        }
    }
}

#[test]
fn a_cold_get_allocates_the_value_and_at_most_2_per_page_admitted() {
    for g in [1u8, 4] {
        let s = Store::new(g);
        let mut multi_page_inline = 0;
        let mut cases = 0;
        for i in (0..UN / 2).step_by(97) {
            s.evict();
            let k = key(i);
            let (r0, p0) = (
                s.fs.reads.load(Ordering::Relaxed),
                s.fs.pages.load(Ordering::Relaxed),
            );
            let (total, values, got) = measure(vlen(i), || s.db.get(&k).unwrap());
            let reads = s.fs.reads.load(Ordering::Relaxed) - r0;
            let pages = s.fs.pages.load(Ordering::Relaxed) - p0;
            let ctx = format!("gap {g}: key {i} ({} B)", vlen(i));
            assert_eq!(got, Some(value(i)), "{ctx}: wrong value");
            assert!(reads >= 1, "{ctx}: test bug: the get did not miss");
            assert_eq!(values, 1, "{ctx}: one value allocation");
            let admitted = 1 + s.needed[i as usize];
            eprintln!("{ctx}: {total} allocations, {reads} reads, {pages} pages");
            assert!(
                total - values <= PAGE_ALLOCS * admitted,
                "{ctx}: {} allocations besides the value for at most {admitted} pages \
                 admitted ({reads} reads of {pages} pages)",
                total - values
            );
            if s.needed[i as usize] == 0 && pages > 1 {
                multi_page_inline += 1;
            }
            cases += 1;
        }
        assert!(cases >= 30, "test bug");
        assert!(
            multi_page_inline >= 5,
            "gap {g}: only {multi_page_inline} inline gets read their group whole"
        );
    }
}

#[test]
fn a_hit_after_a_whole_group_read_allocates_only_the_value() {
    for g in [1u8, 4] {
        let s = Store::new(g);
        for i in (0..UN / 2).step_by(211) {
            s.evict();
            let k = key(i);
            black_box(s.db.get(&k).unwrap());
            black_box(s.db.get(&k).unwrap());
            let r0 = s.fs.reads.load(Ordering::Relaxed);
            let (total, values, got) = measure(vlen(i), || s.db.get(&k).unwrap());
            let ctx = format!("gap {g}: key {i}");
            assert_eq!(got, Some(value(i)), "{ctx}");
            assert_eq!(
                s.fs.reads.load(Ordering::Relaxed),
                r0,
                "{ctx}: test bug: the third get read"
            );
            assert!(
                total == 1 && values == 1,
                "{ctx}: a hit made {total} allocations"
            );
        }
    }
}
