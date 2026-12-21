//! Slice 040 (G3c), acceptance 4: the block cache holds 4 KiB pages of
//! table v2, keyed by (table, logical page, class).
//!
//! The fixture is one store on `SimFs` (through `g3c_util::IoFs`, which
//! counts every file read) holding one L0 table, flushed from 200 keys
//! whose values are, by `i % 5`: 100 bytes (inline at the default `C` =
//! 512), 600 bytes (a run value), 5,000 bytes (a run value over two or
//! three run pages), 70,000 bytes for `i % 25 == 3` and empty otherwise
//! (a large value, or an empty inline one), and a tombstone.
//!
//! What a `get` should touch is computed outside the engine, from the
//! table file opened as a `Table2` with a `PageCache` of its own: the key
//! page, and the run pages the value's range covers (a large value is read
//! from the large region and bypasses the cache).
//!
//! - **Cold, then warm.** A cold `get` verifies the key page and each run
//!   page it pages in (`table2::page_checks`, the thread-local count of
//!   K1/K4 verifications), inserts exactly those pages, and charges one
//!   page-sized entry each. The same `get` again reads nothing from `Fs`,
//!   verifies nothing, and changes neither the entries nor the charge;
//!   except that a large value is read again (it bypasses the cache) and
//!   still caches nothing more.
//! - **Charge.** Every entry is charged the same: one page plus
//!   `cache::ENTRY_OVERHEAD`, plus at most [`HANDLE_SLACK`] bytes for the
//!   page's shared handle (its reference counts and derived layout); so
//!   `cache_usage() == cache_entries() × per-entry`. This bound on the
//!   handle is our reading ("charging stays as today": an entry charges
//!   its allocation plus the overhead).
//! - **Keys.** Page 0 of two tables are two entries; a key page and a run
//!   page are two entries.
//! - **Bounds.** Under a 64 KiB cache, random `get`s of a larger store
//!   keep `cache_usage()` within the capacity.
//! - **Run pages are verified when paged in.** A flipped byte in a run
//!   page, a key page or the large region is `Corruption` for the `get`s
//!   whose value it holds, on every attempt (nothing bad is cached), and
//!   never a panic; other keys still read.
//! - **Fill rules.** Flush and compaction fill nothing; a user scan fills
//!   the cache, and a second scan of a store without large values reads
//!   nothing and verifies nothing.
//! - **Allocations per cached `get`.** Counted by this binary's global
//!   allocator: an inline or run hit allocates exactly 1 (the value), a
//!   cached tombstone 0 (slice 020's bound, kept). The counts are printed
//!   (`--nocapture`) for the v1 comparison before the v2 check runs.
//!
//! Before 040 every test here fails at the v2 check (`assert_store_v2`):
//! the engine writes table v1.

mod g3c_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::Path;
use std::sync::Arc;

use g3c_util::*;
use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::db::Background;
use gluon_storage::fs::{CrashKind, Fs, SimFs, SimRng};
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table2::{PAGE_SIZE, PageCache, ValueLoc, page_checks};
use gluon_storage::{Db, Error, Options};

/// Bytes an entry may charge past one page and `ENTRY_OVERHEAD`: the
/// page's handle (an `Arc`'s two counts and the derived layout).
const HANDLE_SLACK: u64 = 128;

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
}

fn count() {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged, so `System`'s guarantees carry over. The counter only touches
// thread-locals with `const` initialisers, which never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds `alloc`'s contract.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        // SAFETY: forwarded unchanged; the caller upholds the contract.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count();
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

/// The allocations `f` makes on this thread, after two unmeasured calls
/// (thread registration, cache fill).
fn steady_allocs<R>(mut f: impl FnMut() -> R) -> (usize, R) {
    drop(black_box(f()));
    drop(black_box(f()));
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = black_box(f());
    ARMED.with(|a| a.set(false));
    (ALLOCS.with(Cell::get), r)
}

// ---------------------------------------------------------------------------
// The fixture

const N: u32 = 200;

fn key(i: u32) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// The value of key `i`, or `None` for a tombstone.
fn val(i: u32) -> Option<Vec<u8>> {
    let len = match i % 5 {
        0 => 100,
        1 => 600,
        2 => 5_000,
        3 if i % 25 == 3 => 70_000,
        3 => 0,
        _ => return None,
    };
    Some(value(&key(i), u64::from(i), len))
}

fn opts(cache: u64) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

struct Store {
    io: IoFs,
    fs: Arc<dyn Fs>,
    db: Db,
    m: Model,
}

impl Store {
    /// The fixture's keys `range`, flushed into one table, with every table
    /// loaded (`check_table_cache`), so that a `get` reads only pages.
    fn new(cache: u64) -> Store {
        let sim = SimFs::new();
        let s = Store::open(sim, cache);
        s.load(0..N);
        s
    }

    fn open(sim: SimFs, cache: u64) -> Store {
        let io = IoFs::over(Arc::new(sim.clone()));
        let fs = io.arc();
        let db = Db::open(Arc::clone(&fs), dir(), opts(cache)).expect("open");
        Store {
            io,
            fs,
            db,
            m: Model::new(),
        }
    }

    fn load(&self, range: std::ops::Range<u32>) {
        for i in range {
            match val(i) {
                Some(v) => self.db.put(&key(i), &v).unwrap(),
                None => self.db.delete(&key(i)).unwrap(),
            };
        }
        self.db.flush().unwrap();
        self.db.check_table_cache().unwrap();
    }

    fn model(&mut self, range: std::ops::Range<u32>) {
        for i in range {
            match val(i) {
                Some(v) => self.m.insert(key(i), v),
                None => self.m.remove(&key(i)),
            };
        }
    }

    /// Reads, page checks, cache entries and charge a `get` of `k` adds.
    fn probe(&self, k: &[u8]) -> (Probe, Option<Vec<u8>>) {
        let (r0, c0, e0, u0) = (
            self.io.reads(),
            page_checks(),
            self.db.cache_entries(),
            self.db.cache_usage(),
        );
        let got = self
            .db
            .get(k)
            .unwrap_or_else(|e| panic!("get {}: {e}", show(k)));
        let p = Probe {
            reads: self.io.reads() - r0,
            checks: page_checks() - c0,
            entries: self.db.cache_entries() as i64 - e0 as i64,
            usage: self.db.cache_usage() as i64 - u0 as i64,
        };
        (p, got)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Probe {
    reads: u64,
    checks: u64,
    entries: i64,
    usage: i64,
}

/// The pages a `get` of `k` should page in, from the table opened on its
/// own: the key page and the run pages its value covers; and whether the
/// value is large.
fn pages_of(fs: &Arc<dyn Fs>, k: &[u8], ctx: &str) -> (u64, bool) {
    let ts = assert_store_v2(fs, ctx);
    assert_eq!(ts.len(), 1, "{ctx}: fixture: one table");
    let mut pc = PageCache::new();
    let f = ts[0]
        .table
        .get(k, MAX_SEQ, &mut pc)
        .unwrap_or_else(|e| panic!("{ctx}: Table2::get: {e}"))
        .unwrap_or_else(|| panic!("{ctx}: Table2::get found no entry"));
    match f.value {
        ValueLoc::Run { start, end } => {
            let ps = PAGE_SIZE as u32;
            (1 + u64::from((end - 1) / ps - start / ps + 1), false)
        }
        ValueLoc::Large(_) => (1, true),
        _ => (1, false),
    }
}

/// The charge of one entry, checked against the bound above.
fn per_entry(db: &Db, ctx: &str) -> u64 {
    let (u, e) = (db.cache_usage(), db.cache_entries());
    assert!(e > 0, "{ctx}: the cache holds nothing");
    assert_eq!(
        u % e,
        0,
        "{ctx}: usage {u} over {e} entries: entries are not charged alike"
    );
    let per = u / e;
    let lo = PAGE_SIZE as u64 + ENTRY_OVERHEAD;
    assert!(
        (lo..=lo + HANDLE_SLACK).contains(&per),
        "{ctx}: an entry charges {per}, not one page plus the overhead ({lo}..={})",
        lo + HANDLE_SLACK
    );
    per
}

// ---------------------------------------------------------------------------
// Cold and warm gets

#[test]
fn cold_get_verifies_what_it_pages_in_and_a_warm_get_reads_and_verifies_nothing() {
    // Inline, empty inline, run over one page, run over two or three pages,
    // large, tombstone.
    for i in [10u32, 8, 11, 12, 3, 14] {
        let s = Store::new(64 << 20);
        let k = key(i);
        let ctx = format!("key {} ({:?} B)", show(&k), val(i).map(|v| v.len()));
        let (want_pages, large) = pages_of(&s.fs, &k, &ctx);
        assert_eq!(s.db.cache_entries(), 0, "{ctx}: flush filled the cache");

        let (cold, got) = s.probe(&k);
        assert_eq!(got, val(i), "{ctx}: cold get");
        assert!(cold.reads > 0, "{ctx}: a cold get read nothing: {cold:?}");
        if large {
            // The key page; the extent is verified by its own check, which
            // `page_checks` may or may not count.
            assert!(
                cold.checks >= 1,
                "{ctx}: the key page was not verified: {cold:?}"
            );
        } else {
            assert_eq!(
                cold.checks, want_pages,
                "{ctx}: a cold get verifies the key page and each run page it pages in: \
                 {cold:?}"
            );
        }
        assert_eq!(
            cold.entries, want_pages as i64,
            "{ctx}: a cold get caches the key page and its run pages (a large value \
             bypasses the cache): {cold:?}"
        );
        let per = per_entry(&s.db, &ctx);
        assert_eq!(cold.usage, cold.entries * per as i64, "{ctx}: charge");

        let (warm, got) = s.probe(&k);
        assert_eq!(got, val(i), "{ctx}: warm get");
        if !large {
            assert_eq!(warm.checks, 0, "{ctx}: a warm get re-verified: {warm:?}");
        }
        assert_eq!(
            (warm.entries, warm.usage),
            (0, 0),
            "{ctx}: a warm get changed the cache: {warm:?}"
        );
        if large {
            assert!(
                warm.reads > 0,
                "{ctx}: a large value is read from the file every time (it bypasses the \
                 cache): {warm:?}"
            );
        } else {
            assert_eq!(warm.reads, 0, "{ctx}: a warm get read the file: {warm:?}");
        }
    }
}

/// Page 0 of two tables are two entries; a run value's key page and run
/// page are two entries.
#[test]
fn entries_are_keyed_by_table_page_and_class() {
    let s = Store::new(64 << 20);
    // A second table, flushed from other keys.
    for i in 0..20u32 {
        let k = format!("z{i:04}").into_bytes();
        s.db.put(&k, &value(&k, 1, 100)).unwrap();
    }
    s.db.flush().unwrap();
    s.db.check_table_cache().unwrap();
    let ts = assert_store_v2(&s.fs, "two tables");
    assert_eq!(ts.len(), 2, "fixture: two tables");

    // The first key of each table is on its logical page 0.
    let (a, _) = s.probe(&key(0));
    let (b, _) = s.probe(b"z0000");
    assert_eq!(
        (a.entries, b.entries),
        (1, 1),
        "page 0 of two tables: one entry each ({a:?}, {b:?})"
    );
    assert_eq!(s.db.cache_entries(), 2);

    // Key 1, a run value: if its key page is key 0's (cached), the get adds
    // only its run pages, a class of their own.
    let t = &ts
        .iter()
        .find(|t| t.table.footer().smallest == key(0))
        .expect("fixture: the table of k0000")
        .table;
    let mut pc = PageCache::new();
    let g0 = t
        .get(&key(0), MAX_SEQ, &mut pc)
        .unwrap()
        .unwrap()
        .group
        .page;
    let f1 = t.get(&key(1), MAX_SEQ, &mut pc).unwrap().unwrap();
    let ValueLoc::Run { start, end } = f1.value else {
        panic!("fixture: key 1 is not a run value: {:?}", f1.value);
    };
    let ps = PAGE_SIZE as u32;
    let run_pages = i64::from((end - 1) / ps - start / ps + 1);
    let key_page = i64::from(f1.group.page != g0);
    let (c, got) = s.probe(&key(1));
    assert_eq!(got, val(1));
    assert_eq!(
        (c.entries, c.checks as i64),
        (key_page + run_pages, key_page + run_pages),
        "key 1: {key_page} key page and {run_pages} run page(s) are new entries, each \
         verified once: {c:?}"
    );
    per_entry(&s.db, "two tables");
}

/// Under a 64 KiB cache (16 page entries at most), random `get`s of a
/// store far larger keep the charge within the capacity, and every entry
/// page-sized.
#[test]
fn usage_stays_within_a_small_capacity() {
    const CAP: u64 = 64 << 10;
    let mut s = Store::new(CAP);
    s.model(0..N);
    assert_store_v2(&s.fs, "64 KiB cache");
    let mut rng = SimRng::new(40);
    for j in 0..3000 {
        let i = rng.below(u64::from(N)) as u32;
        let got = s.db.get(&key(i)).unwrap();
        assert_eq!(got, s.m.get(&key(i)).cloned(), "get {j}: key {i}");
        let u = s.db.cache_usage();
        assert!(u <= CAP, "get {j}: cache_usage {u} above {CAP}");
        if s.db.cache_entries() > 0 {
            per_entry(&s.db, &format!("get {j}"));
        }
    }
    assert!(s.db.cache_entries() > 0, "the cache held nothing");
}

// ---------------------------------------------------------------------------
// Corruption

/// Rewrites `path` on a process-crash image of `base` with byte `at`
/// flipped, and returns the image.
fn flipped(base: &SimFs, path: &Path, at: u64) -> SimFs {
    let sim = base.crash(CrashKind::Process, &mut SimRng::new(0));
    let mut b = sim.read_all(path).unwrap();
    b[at as usize] ^= 0x20;
    sim.remove(path).unwrap();
    let mut f = sim.create(path).unwrap();
    f.append(&b).unwrap();
    f.sync().unwrap();
    sim.sync_dir(dir()).unwrap();
    sim
}

/// Which pages a `get` of each key reads, from the intact table: its key
/// page, its run pages, or its large extent's pages.
fn page_sets(fs: &Arc<dyn Fs>) -> Vec<(u32, Vec<u32>)> {
    let ts = assert_store_v2(fs, "corruption fixture");
    assert_eq!(ts.len(), 1, "corruption fixture: one table");
    let t = &ts[0].table;
    let f = t.footer();
    let mut out = Vec::new();
    for i in 0..N {
        let mut pc = PageCache::new();
        let found = t.get(&key(i), MAX_SEQ, &mut pc).unwrap().unwrap();
        let kp = found.group.page;
        let mut pages = vec![kp];
        match found.value {
            ValueLoc::Run { start, end } => {
                let ps = PAGE_SIZE as u32;
                pages.extend((start / ps..=(end - 1) / ps).map(|j| kp + 1 + j));
            }
            ValueLoc::Large(r) => {
                let first = f.large_first + r.first_page;
                let n = (u64::from(r.len)).div_ceil(PAGE_SIZE as u64) as u32 + 1;
                pages.extend(first..first + n);
            }
            _ => {}
        }
        out.push((i, pages));
    }
    out
}

#[test]
fn a_flipped_byte_in_a_run_key_or_large_page_is_corruption_and_never_cached() {
    let base = SimFs::new();
    {
        let s = Store::open(base.clone(), 64 << 20);
        s.load(0..N);
        s.db.close().unwrap();
    }
    let fs: Arc<dyn Fs> = Arc::new(base.clone());
    let sets = page_sets(&fs);
    let live = live_tables(&fs).unwrap();
    let number = live[0].1.number;
    let path = table_path(number);
    let t = &assert_store_v2(&fs, "corruption fixture")[0].table;
    let f = t.footer().clone();

    // A run page of a group with a run, a key page, and a large page.
    let run_group = (0..f.key_pages)
        .filter_map(|o| t.group(o))
        .find(|g| g.run > 0)
        .expect("fixture: a group with a run");
    let targets = [
        ("run page", run_group.page + 1),
        ("key page", run_group.page),
        ("large region", f.large_first + f.large_pages / 2),
    ];
    for (what, page) in targets {
        for off in [0x10u64, 0x800, 0xFF9] {
            let at = u64::from(page) * PAGE_SIZE as u64 + off;
            let ctx = format!("{what} {page}, byte {off:#x}");
            let img = flipped(&base, &path, at);
            let s = Store::open(img, 64 << 20);
            let mut hit = 0;
            for (i, pages) in &sets {
                let r = catch_unwind(AssertUnwindSafe(|| {
                    (0..3).map(|_| s.db.get(&key(*i))).collect::<Vec<_>>()
                }))
                .unwrap_or_else(|p| panic!("{ctx}: get key {i} panicked: {}", panic_text(&*p)));
                if pages.contains(&page) {
                    hit += 1;
                    for (a, x) in r.iter().enumerate() {
                        assert!(
                            matches!(x, Err(Error::Corruption(_))),
                            "{ctx}: key {i}, attempt {a}, whose value is on that page: {:?}",
                            x.as_ref().map(|v| v.as_ref().map(Vec::len))
                        );
                    }
                } else {
                    for x in &r {
                        assert_eq!(
                            x.as_ref().ok().cloned().flatten(),
                            val(*i),
                            "{ctx}: key {i}, not on that page"
                        );
                    }
                }
            }
            assert!(hit > 0, "{ctx}: fixture: no key reads that page");
        }
    }
}

// ---------------------------------------------------------------------------
// Fill rules

#[test]
fn flush_and_compaction_do_not_fill_and_a_cached_scan_reads_nothing() {
    let s = Store::open(SimFs::new(), 64 << 20);
    // No large values: a second scan is served from the cache alone.
    let mut m = Model::new();
    for round in 0..3u64 {
        for i in 0..300u32 {
            let k = key(i);
            let len = [100, 600, 5_000, 0][(i as usize + round as usize) % 4];
            let v = value(&k, round, len);
            s.db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        s.db.flush().unwrap();
    }
    s.db.compact().unwrap();
    assert_store_v2(&s.fs, "fill rules");
    assert_eq!(
        (s.db.cache_entries(), s.db.cache_usage()),
        (0, 0),
        "flush and compaction filled the cache"
    );
    let (r0, c0) = (s.io.reads(), page_checks());
    check_scan(&s.db, &m, b"", None, usize::MAX, "first scan");
    assert!(s.db.cache_entries() > 0, "a user scan filled nothing");
    assert!(
        s.io.reads() > r0 && page_checks() > c0,
        "the first scan read and verified"
    );
    per_entry(&s.db, "after a scan");
    let (r1, c1, e1) = (s.io.reads(), page_checks(), s.db.cache_entries());
    check_scan(&s.db, &m, b"", None, usize::MAX, "second scan");
    assert_eq!(
        (s.io.reads() - r1, page_checks() - c1, s.db.cache_entries()),
        (0, 0, e1),
        "a scan over cached pages read, verified or cached something"
    );
}

// ---------------------------------------------------------------------------
// Allocations

#[test]
fn allocations_per_cached_get() {
    let s = Store::new(64 << 20);
    let cases = [
        ("inline 100 B", 10u32, 1usize),
        ("inline empty", 8, 1),
        ("run 600 B", 11, 1),
        ("run 5,000 B", 12, 1),
        ("tombstone", 14, 0),
    ];
    let mut report = Vec::new();
    let mut failed = Vec::new();
    for (name, i, bound) in cases {
        let k = key(i);
        let (n, got) = steady_allocs(|| s.db.get(&k).unwrap());
        assert_eq!(got, val(i), "{name}");
        report.push(format!("{name}: {n}"));
        // An empty value allocates nothing (an empty `Vec`).
        let bound = if got.as_ref().is_some_and(Vec::is_empty) {
            0
        } else {
            bound
        };
        if n > bound {
            failed.push(format!("{name}: {n} allocations, at most {bound}"));
        }
    }
    eprintln!("allocations per cached get: {}", report.join(", "));
    assert!(
        failed.is_empty(),
        "cached gets allocate past the bound: {failed:?}"
    );
    assert_store_v2(&s.fs, "allocations");
}
