//! Slice 021 (the block cache holds right-sized blocks), acceptance 1, 2
//! and 3, and requirements 3 and 4.
//!
//! - **Acceptance 1, charge.** Under an `Fs` whose `read_block` returns
//!   each block inside an oversized 4096-aligned buffer at a non-zero
//!   start (`SizedFs`, modes `Aligned` and `Wide`; see
//!   `cache_sized_util`), after every block of a table is cached,
//!   `cache_usage()` is the sum of `payload_len + ENTRY_OVERHEAD`, or
//!   within the allocator's size class of it (`slack`), and not the sum of
//!   the buffers' sizes. Checked for each fill path: `get`, `multi_get`, a
//!   full scan and seeks.
//! - **Acceptance 2, capacity.** At a fixed capacity, after the same
//!   workload, the number of resident blocks under the oversized `Fs`
//!   equals the number under an exact-size `Fs`, within one block per
//!   shard. One shard (256 KiB) and four (2 MiB).
//! - **Acceptance 3.** Both on a real uncached `StdFs`
//!   (`uncached_with_alignment(4096)`) in `$TMPDIR/gluon-021-*`, against
//!   the cached `StdFs` for capacity.
//! - **Requirement 3.** An exact-sized read is cached as is: the charge is
//!   the framed block (payload plus trailer) plus `ENTRY_OVERHEAD`, as
//!   before this slice.
//! - **Requirement 4.** A hit makes no `Fs` call and returns the same
//!   values; a block that fails verification in an oversized buffer is an
//!   error and is not cached; the padding around the block never matters.
//!
//! Readings (see the red-commit report):
//!
//! - "Within the allocator's size class" is taken per block as the 16-byte
//!   trailer (the copy may hold the framed block or the payload) plus an
//!   eighth of the payload's next power of two (`slack`).
//! - Resident blocks are counted without disturbing the cache: with reads
//!   refused, a `get` of a block's last key succeeds exactly when the
//!   block is cached (`resident`).
//!
//! Slice 040 re-baseline: the engine writes table v2, whose cache unit is a
//! 4 KiB page; a "block" here is a group (`cache_sized_util`), the charge
//! is per cached page (`right_sized_pages`), and the v1 premises on
//! unaligned reads are gone (see each test).
//!
//! Seeds: `GLUON_CACHE_SIZED_SEEDS` (default 2); `GLUON_CACHE_SIZED_SEED`
//! replays one. Failure messages name the seed and mode.

mod cache_sized_util;

use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cache_sized_util::{
    Block, Mode, SizedFs, TempDir, held_whole, load, model, only_table_blocks,
    only_table_group_pages, pages, resident, right_sized_pages, seeds,
};
use gluon_storage::cache::shard_count;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, SimRng, StdFs, WritableFile};
use gluon_storage::{Db, Error};
use gluon_sys::Alignment;

const DIR: &str = "/db";
const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;

/// How a test fills the cache.
#[derive(Debug, Clone, Copy)]
enum Fill {
    /// `get` of each block's last key.
    Get,
    /// `multi_get` of every block's last key, 64 at a time.
    MultiGet,
    /// One full scan.
    Scan,
    /// A one-pair scan from each block's last key: a seek into it.
    Seek,
}

const FILLS: [Fill; 4] = [Fill::Get, Fill::MultiGet, Fill::Scan, Fill::Seek];

/// Fills the cache with every block of `blocks` by `fill`, checking the
/// results against `m`.
fn fill_all(db: &Db, m: &cache_sized_util::Model, blocks: &[Block], fill: Fill, ctx: &str) {
    match fill {
        Fill::Get => {
            for b in blocks {
                let got = db.get(&b.last_key).unwrap();
                assert_eq!(got.as_ref(), m.get(&b.last_key), "{ctx}: get");
            }
        }
        Fill::MultiGet => {
            for chunk in blocks.chunks(64) {
                let keys: Vec<&[u8]> = chunk.iter().map(|b| b.last_key.as_slice()).collect();
                let got = db.multi_get(&keys).unwrap();
                for (b, g) in chunk.iter().zip(&got) {
                    assert_eq!(g.as_ref(), m.get(&b.last_key), "{ctx}: multi_get");
                }
            }
        }
        Fill::Scan => {
            let got = db.scan(b"", None, usize::MAX).unwrap();
            let want: Vec<(Vec<u8>, Vec<u8>)> =
                m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            assert!(got == want, "{ctx}: scan differs from the model");
        }
        Fill::Seek => {
            for b in blocks {
                let got = db.scan(&b.last_key, None, 1).unwrap();
                assert_eq!(got.len(), 1, "{ctx}: seek");
                assert_eq!(got[0].0, b.last_key, "{ctx}: seek lands on the key");
                assert_eq!(Some(&got[0].1), m.get(&b.last_key), "{ctx}: seek value");
            }
        }
    }
}

/// The cached pages each fill path must leave (slice 040: the cache unit is
/// a 4 KiB page): `get` and `multi_get` of the blocks' last keys cache
/// exactly the pages those gets read ([`pages`]); a full scan caches every
/// group page; seeks read ahead, so they cache at least one page per group
/// and at most every group page.
fn want_entries(blocks: &[Block], group: u64, fill: Fill) -> (u64, u64) {
    match fill {
        Fill::Get | Fill::MultiGet => (pages(blocks), pages(blocks)),
        Fill::Scan => (group, group),
        Fill::Seek => (blocks.len() as u64, group),
    }
}

/// The blocks' last keys hit: no `Fs` read, the right value, no change in
/// the charge (requirement 4). With `full` (every group page is cached),
/// every third key and a full scan hit too. (v1 cached whole blocks, so
/// every key hit after any fill; in v2 a run value of a key other than a
/// group's last is on run pages a `get` of the last key does not read.)
fn assert_hits(
    db: &Db,
    fs: &SizedFs,
    m: &cache_sized_util::Model,
    blocks: &[Block],
    full: bool,
    ctx: &str,
) {
    let reads = fs.ctl.reads();
    let usage = db.cache_usage();
    for b in blocks {
        assert_eq!(
            db.get(&b.last_key).unwrap().as_ref(),
            m.get(&b.last_key),
            "{ctx}: hit value"
        );
    }
    if full {
        for (k, v) in m.iter().step_by(3) {
            assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: hit value");
        }
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert_eq!(got.len(), m.len(), "{ctx}: warm scan");
    }
    assert_eq!(fs.ctl.reads(), reads, "{ctx}: a cache hit read the file");
    assert_eq!(db.cache_usage(), usage, "{ctx}: a hit changed the charge");
}

/// Asserts that the cache holds the pages `fill` must leave and that
/// `usage` is their right-sized charge.
fn assert_right_sized(db: &Db, blocks: &[Block], group: u64, fill: Fill, mode: Mode, ctx: &str) {
    let (usage, n) = (db.cache_usage(), db.cache_entries());
    let (lo_n, hi_n) = want_entries(blocks, group, fill);
    assert!(
        (lo_n..=hi_n).contains(&n),
        "{ctx}: {n} cached pages; filling by {fill:?} must cache {lo_n}..={hi_n}"
    );
    let (lo, hi) = right_sized_pages(n);
    let whole = held_whole(blocks, mode);
    assert!(
        usage >= lo,
        "{ctx}: usage {usage} is below {n} pages plus ENTRY_OVERHEAD each ({lo}): \
         the charge must cover what is held"
    );
    assert!(
        usage <= hi,
        "{ctx}: usage {usage} for {n} pages is above the pages plus ENTRY_OVERHEAD \
         plus size-class slack ({lo}..={hi}); holding whole read buffers would \
         charge about {whole}"
    );
}

/// The reads a fill must make. For `get` and `multi_get`: at most one per
/// page it caches, plus the table's two open reads (if the table cache opens
/// it on first use); at least one per distinct key page the fill touches,
/// since the cache starts empty and every last key is in its own group, whose
/// key page no other group's read covers. At least one for a scan or seeks.
///
/// Slice 044a re-baseline (G5, design 04 §3.1, §3.2): a cold `get` whose
/// group run is at most `min(g + 1, 63)` pages caches the key page and the
/// run pages it needs from one coalesced read, so the reads can be fewer
/// than the pages cached. The old premise (one read per page cached) became
/// the upper bound; the lower bound is the distinct cold key pages. The
/// charge checks (`assert_right_sized`) are unchanged.
fn assert_fill_reads(reads: u64, blocks: &[Block], fill: Fill, ctx: &str) {
    match fill {
        Fill::Get | Fill::MultiGet => {
            let p = pages(blocks);
            let key_pages = blocks
                .iter()
                .map(|b| b.offset)
                .collect::<std::collections::BTreeSet<u64>>()
                .len() as u64;
            assert!(
                (key_pages..=p + 2).contains(&reads),
                "{ctx}: {reads} reads; expected at least one per distinct cold key page \
                 ({key_pages}) and at most one per page cached ({p}) plus the table's 2 \
                 open reads (premise)"
            );
        }
        Fill::Scan | Fill::Seek => assert!(reads > 0, "{ctx}: no read (premise)"),
    }
}

/// Acceptance 1 under `SimFs` with oversized buffers, for every fill path.
/// Slice 040 re-baseline: the unit is a 4 KiB page. Table v2 reads whole
/// pages at page offsets, so `Aligned` returns exact buffers, and a point
/// read uses `read_exact_at` into the engine's buffer; `Wide` oversizes
/// the `read_block` of scans and seeks (read-ahead).
#[test]
fn charge_is_payload_plus_overhead_under_oversized_buffers() {
    for seed in seeds("CACHE_SIZED", 2) {
        let m = model(seed, 1500, 200, false, true);
        for mode in [Mode::Aligned, Mode::Wide] {
            for fill in FILLS {
                let ctx = format!("seed {seed}, {mode:?}, fill by {fill:?}");
                let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
                let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
                let blocks = only_table_blocks(&fs.inner, Path::new(DIR));
                let group = only_table_group_pages(&fs.inner, Path::new(DIR));
                assert!(blocks.len() > 30, "{ctx}: only {} blocks", blocks.len());
                assert_eq!(db.cache_usage(), 0, "{ctx}: flush filled the cache");

                let reads = fs.ctl.reads();
                fill_all(&db, &m, &blocks, fill, &ctx);
                assert_fill_reads(fs.ctl.reads() - reads, &blocks, fill, &ctx);
                if mode == Mode::Wide && matches!(fill, Fill::Scan | Fill::Seek) {
                    assert!(fs.ctl.oversized() > 0, "{ctx}: premise");
                }
                assert_right_sized(&db, &blocks, group, fill, mode, &ctx);
                assert_hits(&db, &fs, &m, &blocks, matches!(fill, Fill::Scan), &ctx);
                assert_right_sized(
                    &db,
                    &blocks,
                    group,
                    fill,
                    mode,
                    &format!("{ctx}, after hits"),
                );
            }
        }
    }
}

/// Counts, under an exact `Fs`, where each oversized `read_block` buffer
/// came from (slice 041): `reused` is the caller's spare (the same
/// allocation, the same length), `fresh` is any other buffer, which an
/// exact `Fs` must never return oversized.
#[derive(Debug, Default)]
struct SpareLog {
    reused: AtomicU64,
    fresh: AtomicU64,
}

/// An `Fs` between `SizedFs` (in `Mode::Forward`) and the exact `SimFs`
/// that logs, per `read_block`, whether an oversized result is the spare
/// the caller passed in ([`SpareLog`]). Everything else is forwarded.
#[derive(Debug)]
struct SpareFs {
    inner: Arc<dyn Fs>,
    log: Arc<SpareLog>,
}

#[derive(Debug)]
struct SpareReader {
    inner: Arc<dyn ReadableFile>,
    log: Arc<SpareLog>,
}

impl ReadableFile for SpareReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)
    }

    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let had = spare.as_ref().map(|b| (b.as_ptr() as usize, b.alloc_len()));
        let b = self.inner.read_block(offset, len, spare)?;
        if b.alloc_len() > len {
            let counter = if had == Some((b.as_ptr() as usize, b.alloc_len())) {
                &self.log.reused
            } else {
                &self.log.fresh
            };
            counter.fetch_add(1, Ordering::SeqCst);
        }
        Ok(b)
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for SpareFs {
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
        let inner = self.inner.open(path)?;
        Ok(Arc::new(SpareReader {
            inner,
            log: Arc::clone(&self.log),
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

/// Requirement 3: an exact-sized read (`SimFs`'s default `read_block`) is
/// cached as is. Slice 040 re-baseline: v1 charged the framed block plus
/// `ENTRY_OVERHEAD` exactly; table v2 caches 4 KiB pages, each charged a
/// page plus `ENTRY_OVERHEAD`, within its size-class slack.
///
/// Slice 041 re-baseline: a scan's read-ahead now reuses any spare buffer
/// at least as large as the read (`SlotFile::read_block`), so its shorter
/// last read at a table's end lands in the larger spare, which `SizedFs`
/// counts as oversized. The premise is narrowed: point-read fills (`get`,
/// `multi_get`) still see only exact reads; for scan and seek fills, every
/// oversized buffer is the caller's reused spare (the same allocation and
/// length, logged by [`SpareFs`]), never a fresh larger buffer from the
/// `Fs`. The cached pages are still right-sized (`assert_right_sized`).
#[test]
fn exact_reads_are_cached_as_is() {
    for seed in seeds("CACHE_SIZED", 2) {
        let m = model(seed, 1500, 200, false, true);
        for fill in FILLS {
            let ctx = format!("seed {seed}, exact SimFs, fill by {fill:?}");
            let log = Arc::new(SpareLog::default());
            let spare_fs = SpareFs {
                inner: Arc::new(SimFs::new()),
                log: Arc::clone(&log),
            };
            let fs = SizedFs::new(Arc::new(spare_fs), Mode::Forward);
            let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
            let blocks = only_table_blocks(&fs.inner, Path::new(DIR));
            let group = only_table_group_pages(&fs.inner, Path::new(DIR));
            fill_all(&db, &m, &blocks, fill, &ctx);
            let (fresh, reused) = (
                log.fresh.load(Ordering::SeqCst),
                log.reused.load(Ordering::SeqCst),
            );
            assert_eq!(
                fresh, 0,
                "{ctx}: premise: the exact Fs returned {fresh} fresh oversized buffer(s)"
            );
            assert_eq!(
                fs.ctl.oversized(),
                reused,
                "{ctx}: premise: every oversized buffer is a reused spare"
            );
            if matches!(fill, Fill::Get | Fill::MultiGet) {
                assert_eq!(fs.ctl.oversized(), 0, "{ctx}: premise: exact reads");
            }
            assert_right_sized(&db, &blocks, group, fill, Mode::Forward, &ctx);
            assert_hits(&db, &fs, &m, &blocks, matches!(fill, Fill::Scan), &ctx);
        }
    }
}

/// The same workload on two stores: a full scan, then seeded random gets.
fn churn(db: &Db, m: &cache_sized_util::Model, seed: u64, gets: usize, ctx: &str) {
    churn_scan(db, m, ctx);
    churn_gets(db, m, seed, gets, ctx);
}

/// [`churn`]'s full scan.
fn churn_scan(db: &Db, m: &cache_sized_util::Model, ctx: &str) {
    let got = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(got.len(), m.len(), "{ctx}: scan");
}

/// [`churn`]'s seeded random gets.
fn churn_gets(db: &Db, m: &cache_sized_util::Model, seed: u64, gets: usize, ctx: &str) {
    let keys: Vec<&Vec<u8>> = m.keys().collect();
    let mut rng = SimRng::new(seed ^ 0xC4A);
    for _ in 0..gets {
        let k = keys[rng.below(keys.len() as u64) as usize];
        assert_eq!(db.get(k).unwrap().as_ref(), m.get(k), "{ctx}: get");
    }
}

/// Resident blocks of the exact store and the oversized store after the
/// same workload at capacity `cap`: equal within one block per shard.
fn assert_same_residency(
    exact: (&Db, &SizedFs),
    over: (&Db, &SizedFs),
    blocks: &[Block],
    cap: u64,
    ctx: &str,
) {
    let shards = shard_count(
        std::thread::available_parallelism().map_or(1, |n| n.get()),
        cap,
    );
    let re = resident(exact.0, &exact.1.ctl, blocks, ctx);
    let ro = resident(over.0, &over.1.ctl, blocks, ctx);
    assert!(
        re > 0 && re < blocks.len(),
        "{ctx}: premise: the exact store holds {re} of {} blocks; the cache must evict",
        blocks.len()
    );
    assert!(
        ro.abs_diff(re) <= shards,
        "{ctx}: {ro} blocks resident under oversized reads against {re} under exact reads \
         ({shards} shard(s), capacity {cap}; usage {} against {})",
        over.0.cache_usage(),
        exact.0.cache_usage()
    );
    for (name, db) in [("exact", exact.0), ("oversized", over.0)] {
        assert!(
            db.cache_usage() <= cap,
            "{ctx}: {name} usage {} above capacity {cap}",
            db.cache_usage()
        );
    }
}

/// Acceptance 2 under `SimFs`: one shard (256 KiB) and four (2 MiB).
#[test]
fn resident_blocks_match_exact_reads_at_fixed_capacity() {
    for seed in seeds("CACHE_SIZED", 2) {
        // About 34 entries of 100-byte values per 4 KiB block; the data is
        // about 1.6 times the capacity.
        for (cap, n) in [(256 * KIB, 3500usize), (2 * MIB, 26_000)] {
            let m = model(seed, n, 100, true, false);
            let efs = SizedFs::new(Arc::new(SimFs::new()), Mode::Forward);
            let edb = load(efs.arc(), Path::new(DIR), &m, cap);
            let blocks = only_table_blocks(&efs.inner, Path::new(DIR));
            let gets = 2 * blocks.len();
            churn(&edb, &m, seed, gets, &format!("seed {seed}, exact"));
            for mode in [Mode::Aligned, Mode::Wide] {
                let ctx = format!("seed {seed}, {mode:?}, capacity {cap}");
                let ofs = SizedFs::new(Arc::new(SimFs::new()), mode);
                let odb = load(ofs.arc(), Path::new(DIR), &m, cap);
                assert_eq!(
                    only_table_blocks(&ofs.inner, Path::new(DIR)),
                    blocks,
                    "{ctx}: the two stores' tables differ"
                );
                churn(&odb, &m, seed, gets, &ctx);
                // Slice 040: only `Wide` oversizes page-aligned reads.
                if mode == Mode::Wide {
                    assert!(ofs.ctl.oversized() > 0, "{ctx}: premise");
                }
                assert_same_residency((&edb, &efs), (&odb, &ofs), &blocks, cap, &ctx);
            }
        }
    }
}

fn uncached_4k() -> Arc<dyn Fs> {
    StdFs::uncached_with_alignment(Alignment {
        offset: 4096,
        memory: 4096,
    })
    .unwrap()
}

/// Acceptance 3: the charge and the residency on a real uncached `StdFs`
/// with a 4096-byte alignment. Slice 040 re-baseline: table v2 reads whole
/// pages at page offsets, so the uncached `StdFs` returns exact buffers;
/// the premises that it returned oversized ones are gone (the alignment of
/// the engine's reads is `aligned_blocks`'s).
///
/// Slice 041 re-baseline: an engine full scan (`limit usize::MAX`) now
/// reads 64 pages from its first read (ruling R1), and a table's shorter
/// last read reuses the iterator's 64-page spare (`SlotFile::read_block`
/// reuses any spare at least as large as the read), which `SizedFs` counts
/// as oversized. Before R1 reads only grew, so the premise that the cached
/// `StdFs` reads exactly held by accident. As in
/// `exact_reads_are_cached_as_is`, the premise is narrowed: the cached
/// `StdFs` returns no fresh oversized buffer, every oversized buffer is the
/// caller's reused spare (the same allocation and length, logged by
/// [`SpareFs`]), and the point reads (`churn`'s gets) stay exact. The
/// charge and capacity checks are unchanged.
#[test]
fn real_uncached_std_fs_charge_and_capacity() {
    let dir = TempDir::new("real");
    let seed = seeds("CACHE_SIZED", 1)[0];

    // Charge: every group page cached by a full scan.
    let ctx = format!("seed {seed}, uncached StdFs, charge");
    let m = model(seed, 1500, 200, false, true);
    let fs = SizedFs::new(uncached_4k(), Mode::Forward);
    let path = dir.0.join("charge");
    let db = load(fs.arc(), &path, &m, 64 * MIB);
    let blocks = only_table_blocks(&fs.inner, &path);
    let group = only_table_group_pages(&fs.inner, &path);
    fill_all(&db, &m, &blocks, Fill::Scan, &ctx);
    assert_right_sized(&db, &blocks, group, Fill::Scan, Mode::Aligned, &ctx);
    assert_hits(&db, &fs, &m, &blocks, true, &ctx);
    drop(db);

    // Capacity: against the cached `StdFs`.
    let cap = 256 * KIB;
    let ctx = format!("seed {seed}, uncached StdFs, capacity {cap}");
    let m = model(seed, 3500, 100, true, false);
    let log = Arc::new(SpareLog::default());
    let spare_fs = SpareFs {
        inner: Arc::new(StdFs),
        log: Arc::clone(&log),
    };
    let efs = SizedFs::new(Arc::new(spare_fs), Mode::Forward);
    let epath = dir.0.join("exact");
    let edb = load(efs.arc(), &epath, &m, cap);
    let ufs = SizedFs::new(uncached_4k(), Mode::Forward);
    let upath = dir.0.join("uncached");
    let udb = load(ufs.arc(), &upath, &m, cap);
    let blocks = only_table_blocks(&efs.inner, &epath);
    assert_eq!(
        only_table_blocks(&ufs.inner, &upath),
        blocks,
        "{ctx}: tables differ"
    );
    let gets = 2 * blocks.len();
    churn_scan(&edb, &m, &ctx);
    let scanned = efs.ctl.oversized();
    churn_gets(&edb, &m, seed, gets, &ctx);
    churn(&udb, &m, seed, gets, &ctx);
    let (fresh, reused) = (
        log.fresh.load(Ordering::SeqCst),
        log.reused.load(Ordering::SeqCst),
    );
    assert_eq!(
        fresh, 0,
        "{ctx}: premise: the cached StdFs returned {fresh} fresh oversized buffer(s)"
    );
    assert_eq!(
        efs.ctl.oversized(),
        reused,
        "{ctx}: premise: every oversized buffer is a reused spare"
    );
    assert_eq!(
        efs.ctl.oversized(),
        scanned,
        "{ctx}: premise: the cached StdFs's point reads are exact"
    );
    assert_same_residency((&edb, &efs), (&udb, &ufs), &blocks, cap, &ctx);
}

/// Requirement 4: a page that fails verification is an error and is not
/// cached, by a get or a scan; once reads are sound again the page is read
/// and cached. The junk around a `read_block` buffer's range never shows
/// in a result (the differential tests compare every value). Slice 040
/// re-baseline: the wrapper also flips a byte in the middle of every
/// `read_exact_at` (a v2 point read). The charge is checked to be 0 after
/// the failed gets and before the scan: a scan's read-ahead caches the
/// sound groups it read before the corrupt one (`Table2::iter_cached`).
#[test]
fn corrupt_block_in_oversized_buffer_is_not_cached() {
    let m = model(7, 1500, 200, false, false);
    for mode in [Mode::Aligned, Mode::Wide] {
        let ctx = format!("{mode:?}");
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
        let blocks = only_table_blocks(&fs.inner, Path::new(DIR));
        let k = &blocks[blocks.len() / 2].last_key;
        fs.ctl.set_corrupt(true);
        for attempt in 0..3 {
            let r = db.get(k);
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{ctx}, attempt {attempt}: get of a corrupt block: {r:?}"
            );
        }
        assert_eq!(db.cache_usage(), 0, "{ctx}: a corrupt page was cached");
        let r = db.scan(b"", None, usize::MAX);
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{ctx}: scan over corrupt blocks: {:?}",
            r.map(|v| v.len())
        );
        fs.ctl.set_corrupt(false);
        assert_eq!(db.get(k).unwrap().as_ref(), m.get(k), "{ctx}: after repair");
        assert!(
            db.cache_usage() > 0,
            "{ctx}: the sound block was not cached"
        );
        let reads = fs.ctl.reads();
        assert_eq!(db.get(k).unwrap().as_ref(), m.get(k), "{ctx}: hit");
        assert_eq!(fs.ctl.reads(), reads, "{ctx}: the hit read the file");
    }
}
