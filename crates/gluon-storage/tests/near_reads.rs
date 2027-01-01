//! Reads of nearby keys and of ranges with an upper bound.
//!
//! `Db::multi_get` finds the pages its keys need in memory and reads
//! neighbours in one read: the next key's pages start at most 16 pages past the
//! read so far, and a read is at most 64 pages. An iterator with an upper bound
//! reads a range of at most 4 pages at once; a wider one starts at one frame
//! and doubles, or, with `IterOptions::whole_range`, is read in reads of up to
//! 64 pages from the first. No read goes past the frame the bound falls in.
//!
//! The reads of table files are logged by [`TestFs`], which can also fail or
//! damage every read of one page. `multi_get` is compared with one `get` per
//! key: same values, and the same error as the first `get` that fails in key
//! order.

use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

const PAGE: u64 = 4096;

#[derive(Debug, Clone, Copy, PartialEq)]
enum Fault {
    Fail,
    Damage,
}

#[derive(Debug, Default)]
struct State {
    /// Pages of each read of a table file.
    log: Vec<Range<u64>>,
    /// Every read of this page of a table file fails or is damaged.
    fault: Option<(u64, Fault)>,
}

#[derive(Debug, Clone)]
struct TestFs {
    inner: SimFs,
    st: Arc<Mutex<State>>,
}

#[derive(Debug)]
struct TestFile {
    inner: Arc<dyn ReadableFile>,
    st: Option<Arc<Mutex<State>>>,
}

impl TestFile {
    /// Logs a read; the place in it of the damaged page, if it holds one.
    fn note(&self, offset: u64, len: usize) -> io::Result<Option<usize>> {
        let Some(st) = &self.st else { return Ok(None) };
        let mut st = st.lock().unwrap();
        let end = offset + len as u64;
        st.log.push(offset / PAGE..end.div_ceil(PAGE));
        match st.fault {
            Some((p, f)) if offset <= p * PAGE && (p + 1) * PAGE <= end => match f {
                Fault::Fail => Err(io::Error::other(format!("page {p} cannot be read"))),
                Fault::Damage => Ok(Some((p * PAGE - offset) as usize)),
            },
            _ => Ok(None),
        }
    }
}

impl ReadableFile for TestFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        let bad = self.note(offset, buf.len())?;
        self.inner.read_exact_at(offset, buf)?;
        if let Some(at) = bad {
            buf[at + 100] ^= 0x40;
        }
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let bad = self.note(offset, len)?;
        let mut b = self.inner.read_block(offset, len, spare)?;
        if let Some(at) = bad {
            b[at + 100] ^= 0x40;
        }
        Ok(b)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for TestFs {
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
        Ok(Arc::new(TestFile {
            inner: self.inner.open(path)?,
            st: table.then(|| Arc::clone(&self.st)),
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

fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Key `i`; odd numbers are between two keys of the store.
fn key(i: u64) -> Vec<u8> {
    format!("key{i:012}").into_bytes()
}

/// `len` bytes that do not compress.
fn value(i: u64, len: usize) -> Vec<u8> {
    (0..len as u64)
        .map(|j| mix(i * 1_000_003 + j) as u8)
        .collect()
}

struct Store {
    db: Db,
    fs: TestFs,
    opts: Options,
}

impl Store {
    fn new(cache: u64) -> Store {
        let mut opts = Options::default();
        opts.block_cache_bytes = cache;
        // The default one has no room for the larger caches.
        opts.memory_budget = 512 << 20;
        opts.entry_cache_share = 0;
        opts.reserve_bytes = Some(0);
        opts.adaptive_io = false;
        opts.background = Background::Inline;
        opts.sync_writes = false;
        let fs = TestFs {
            inner: SimFs::new(),
            st: Arc::default(),
        };
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts.clone()).unwrap();
        Store { db, fs, opts }
    }

    fn put(&self, rows: impl Iterator<Item = (u64, usize)>) {
        for (i, len) in rows {
            self.db.put(&key(i), &value(i, len)).unwrap();
        }
    }

    /// One sorted run, its tables loaded, nothing of it cached.
    fn settle(self) -> Store {
        self.db.flush().unwrap();
        self.db.compact_all().unwrap();
        self.reopen()
    }

    fn reopen(self) -> Store {
        let Store { db, fs, opts } = self;
        db.close().unwrap();
        let db = Db::open(Arc::new(fs.clone()), Path::new("/db"), opts.clone()).unwrap();
        db.multi_get(&[b"key"]).unwrap();
        let s = Store { db, fs, opts };
        // Loads every table; a filter may let the keys through.
        s.db.scan(b"", None, 1).unwrap();
        s.reads();
        s
    }

    /// The reads of table files since the last call.
    fn reads(&self) -> Vec<Range<u64>> {
        std::mem::take(&mut self.fs.st.lock().unwrap().log)
    }

    fn fault(&self, f: Option<(u64, Fault)>) {
        self.fs.st.lock().unwrap().fault = f;
    }

    /// `multi_get` of `keys`, checked against one `get` per key; its reads and
    /// those of the gets. For a store with no cache.
    fn check(&self, keys: &[Vec<u8>], ctx: &str) -> (Vec<Range<u64>>, Vec<Range<u64>>) {
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        self.reads();
        let many = self.db.multi_get(&refs);
        let joined = self.reads();
        let one: Vec<_> = refs.iter().map(|k| self.db.get(k)).collect();
        let single = self.reads();
        match many {
            Ok(got) => {
                assert_eq!(got.len(), keys.len(), "{ctx}");
                let fault = self.fs.st.lock().unwrap().fault;
                for ((k, g), o) in keys.iter().zip(got).zip(one) {
                    let o = match (o, fault) {
                        (Ok(o), _) => o,
                        // A get reads its frame and value page at once, with
                        // the pages between. When an earlier key of the batch
                        // brought the frame, only the value's pages are read,
                        // so a page between them cannot fail the batch.
                        (Err(_), Some((_, Fault::Fail))) => {
                            self.fault(None);
                            let o = self.db.get(k).unwrap();
                            self.fault(fault);
                            o
                        }
                        (Err(e), _) => panic!("{ctx}: get failed alone: {e}"),
                    };
                    assert!(g == o, "{ctx}: {}", String::from_utf8_lossy(k));
                }
            }
            Err(e) => {
                let mut errs: Vec<_> = keys
                    .iter()
                    .zip(&one)
                    .filter_map(|(k, r)| r.as_ref().err().map(|e| (k, e.to_string())))
                    .collect();
                errs.sort();
                let first = errs
                    .first()
                    .unwrap_or_else(|| panic!("{ctx}: only multi_get: {e}"));
                assert_eq!(e.to_string(), first.1, "{ctx}");
            }
        }
        (joined, single)
    }
}

fn keys(it: impl IntoIterator<Item = u64>) -> Vec<Vec<u8>> {
    it.into_iter().map(key).collect()
}

fn pages(r: &[Range<u64>]) -> u64 {
    r.iter().map(|r| r.end - r.start).sum()
}

/// 20,000 rows of 100 B (about 30 to a page), one level, no cache.
fn small_rows(cache: u64) -> Store {
    let s = Store::new(cache);
    s.put((0..20_000).map(|i| (2 * i, 100)));
    s.settle()
}

/// Rows of mixed sizes: values in the frame, in value pages, above 64 KiB.
fn mixed_len(i: u64) -> usize {
    match mix(i) % 100 {
        0 => 70_000,
        1..4 => 20_000,
        4..14 => 5_000,
        14..34 => 900,
        34..37 => 0,
        r => 20 + r as usize,
    }
}

// ───────────────────────────── multi_get ─────────────────────────────

#[test]
fn nearby_keys_are_one_read() {
    let s = small_rows(0);
    for a in [0, 5_000, 12_345] {
        let ks = keys((0..16).map(|j| 2 * (a + 15 * j + j % 3)));
        let (joined, single) = s.check(&ks, "16 nearby keys");
        assert_eq!(single.len(), 16);
        assert_eq!(joined.len(), 1, "{joined:?}");
        assert!(pages(&joined) <= 12, "{joined:?}");
    }
}

#[test]
fn far_keys_read_no_page_more() {
    let s = small_rows(0);
    let ks = keys((0..16).map(|j| 2 * (300 + 1_200 * j)));
    let (joined, mut single) = s.check(&ks, "16 far keys");
    single.sort_by_key(|r| r.start);
    assert_eq!(joined, single);
}

#[test]
fn two_places_are_two_reads() {
    let s = small_rows(0);
    let ks = keys((0..8).flat_map(|j| [2 * (100 + 9 * j), 2 * (15_000 + 9 * j)]));
    let (joined, _) = s.check(&ks, "two places");
    assert_eq!(joined.len(), 2, "{joined:?}");
}

/// The rule itself, on keys whose pages are known from their gets.
#[test]
fn a_joined_read_keeps_the_gap_and_the_size() {
    let s = small_rows(0);
    // One key per page: the first of each page the gets show.
    let mut of_page: Vec<(u64, u64)> = Vec::new();
    for i in 0..6_000 {
        s.db.get(&key(2 * i)).unwrap();
        let p = s.reads()[0].start;
        if of_page.last().is_none_or(|l| l.0 != p) {
            of_page.push((p, 2 * i));
        }
    }
    let at = |n: usize| of_page[n].1;
    assert!(of_page.windows(2).all(|w| w[1].0 == w[0].0 + 1));
    let run = |ns: &[usize]| s.check(&keys(ns.iter().map(|&n| at(n))), "rule").0;
    // 16 pages between: one read; 17: two reads of one page.
    assert_eq!(pages(&run(&[3, 20])), 18);
    assert_eq!(run(&[3, 20]).len(), 1);
    assert_eq!(run(&[3, 21]).len(), 2);
    assert_eq!(pages(&run(&[3, 21])), 2);
    // 100 pages in a row: reads of at most 64.
    let all: Vec<usize> = (0..100).collect();
    let r = run(&all);
    assert_eq!(r.len(), 2, "{r:?}");
    assert!(r.iter().all(|r| r.end - r.start <= 64));
    assert_eq!(pages(&r), 100);
}

#[test]
fn only_pages_asked_for_are_cached_and_cached_ones_are_not_read() {
    let s = small_rows(8 << 20);
    // Three keys about 6 pages apart.
    let ks = keys([2_000, 2_400, 2_800]);
    let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
    let n0 = s.db.cache_entries();
    s.db.multi_get(&refs).unwrap();
    let r = s.reads();
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(pages(&r) > 10, "{r:?}");
    assert_eq!(s.db.cache_entries() - n0, 3);
    s.db.multi_get(&refs).unwrap();
    assert!(s.reads().is_empty());
    // A key past them: its page alone, not the cached ones.
    let more = keys([2_000, 2_400, 2_800, 3_200]);
    let refs: Vec<&[u8]> = more.iter().map(Vec::as_slice).collect();
    s.db.multi_get(&refs).unwrap();
    assert_eq!(pages(&s.reads()), 1);
}

/// With some of the pages cached: the reads start and end at pages that are not.
#[test]
fn cached_pages_do_not_widen_a_read() {
    let s = small_rows(8 << 20);
    for round in 0..40u64 {
        let ks = keys((0..12).map(|j| round * 1_000 + 40 * j));
        let mut cached = Vec::new();
        for (j, k) in ks.iter().enumerate() {
            if mix(round * 100 + j as u64).is_multiple_of(2) {
                s.db.get(k).unwrap();
                cached.extend(s.reads().into_iter().flatten());
            }
        }
        let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
        let got = s.db.multi_get(&refs).unwrap();
        for (j, g) in got.iter().enumerate() {
            let i = round * 1_000 + 40 * j as u64;
            assert!(*g == Some(value(i, 100)), "round {round}, key {i}");
        }
        for r in s.reads() {
            assert!(!cached.contains(&r.start), "{r:?} of {cached:?}");
            assert!(!cached.contains(&(r.end - 1)), "{r:?} of {cached:?}");
        }
    }
}

/// Two equal stores with the same pages cached: `multi_get` on one gives what
/// single gets give on the other, with fewer reads, and leaves as many pages
/// cached.
#[test]
fn multi_get_with_some_pages_cached() {
    let [a, b] = [(); 2].map(|()| {
        let s = Store::new(16 << 20);
        s.put((0..8_000).map(|i| (2 * i, mixed_len(i))));
        s.settle()
    });
    let (mut fewer, mut more) = (0, 0);
    for round in 0..40u64 {
        // Keys no round before touched.
        let ks = keys((0..24).map(|j| round * 400 + mix(round * 100 + j) % 300));
        for (j, k) in ks.iter().enumerate() {
            if mix(round * 100 + 50 + j as u64).is_multiple_of(3) {
                assert!(a.db.get(k).unwrap() == b.db.get(k).unwrap());
            }
        }
        a.reads();
        b.reads();
        let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
        let many = a.db.multi_get(&refs).unwrap();
        for (k, g) in ks.iter().zip(many) {
            let one = b.db.get(k).unwrap();
            assert!(g == one, "{}", String::from_utf8_lossy(k));
        }
        let (joined, single) = (a.reads(), b.reads());
        assert!(joined.len() <= single.len(), "{joined:?} {single:?}");
        assert_eq!(a.db.cache_entries(), b.db.cache_entries());
        fewer += joined.len();
        more += single.len();
    }
    assert!(fewer * 2 < more, "{fewer} reads against {more}");
}

/// `multi_get` against `get`: memtable, L0 and deeper levels, versions kept by
/// a snapshot, deletes, range deletes, every value size; keys unsorted, twice,
/// absent.
#[test]
fn multi_get_is_one_get_per_key() {
    let s = Store::new(0);
    s.put((0..4_000).map(|i| (2 * i, mixed_len(i))));
    s.db.flush().unwrap();
    s.db.compact_all().unwrap();
    let snap = s.db.snapshot();
    s.put((0..4_000).step_by(3).map(|i| (2 * i, mixed_len(i + 7))));
    for i in (0..4_000).step_by(11) {
        s.db.delete(&key(2 * i)).unwrap();
    }
    s.db.delete_range(&key(3_000), Some(&key(3_300))).unwrap();
    s.db.flush().unwrap();
    s.put((0..4_000).step_by(17).map(|i| (2 * i, 50)));
    s.db.delete_range(&key(5_000), Some(&key(5_050))).unwrap();
    let (mut fewer, mut more) = (0, 0);
    for round in 0..150u64 {
        let a = mix(round) % 7_000;
        let width = [40, 400, 8_000][(round % 3) as usize];
        let mut ks = keys((0..24).map(|j| a + mix(round * 100 + j) % width));
        ks.push(ks[3].clone());
        let (joined, single) = s.check(&ks, &format!("round {round}"));
        fewer += joined.len();
        more += single.len();
    }
    assert!(fewer * 2 < more, "{fewer} reads against {more}");
    drop(snap);
}

/// A page that fails or is damaged gives `multi_get` the error of the first key
/// that needs it, and none when it only lies between the pages needed.
#[test]
fn errors_belong_to_the_keys_that_need_the_page() {
    let s = Store::new(0);
    s.put((0..4_000).map(|i| (2 * i, mixed_len(i) % 20_000)));
    let s = s.settle();
    let (mut errors, mut between) = (0, 0);
    for round in 0..40u64 {
        let a = mix(round) % 7_000;
        let ks = keys((0..8).map(|j| a + 2 * (mix(round * 50 + j) % 40)));
        let (joined, single) = s.check(&ks, "no fault");
        for r in joined {
            for p in r {
                for f in [Fault::Fail, Fault::Damage] {
                    s.fault(Some((p, f)));
                    s.check(&ks, &format!("round {round}, page {p}, {f:?}"));
                    let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
                    match s.db.multi_get(&refs) {
                        Err(_) => errors += 1,
                        Ok(_) if !single.iter().any(|r| r.contains(&p)) => between += 1,
                        Ok(_) => {}
                    }
                    s.fault(None);
                }
            }
        }
    }
    assert!(errors > 50 && between > 50, "{errors} {between}");
}

// ───────────────────────────── ranges ─────────────────────────────

/// `whole_range` for a walk to the end, `keys_only` for one over keys.
#[derive(Clone, Copy, PartialEq)]
enum How {
    Default,
    Whole,
    WholeKeys,
}

/// Walks the first `stop` rows of the range `[a, b)`, with their values of 100 B
/// unless only keys are read; its reads.
fn walk(s: &Store, a: u64, b: u64, stop: usize, how: How) -> Vec<Range<u64>> {
    let (lo, hi) = (key(a), key(b));
    let mut o = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
    if how != How::Default {
        o = o.whole_range();
    }
    if how == How::WholeKeys {
        o = o.keys_only();
    }
    s.reads();
    let mut it = s.db.iter(o).unwrap();
    it.seek_to_first().unwrap();
    let mut i = a;
    while let Some(k) = it.key() {
        assert_eq!(k, key(i));
        // A block goes to the cache when a value of it is asked for.
        if how != How::WholeKeys {
            assert!(it.value() == Some(&value(i, 100)[..]), "row {i}");
        }
        i += 2;
        if ((i - a) / 2) as usize == stop {
            break;
        }
        it.next().unwrap();
    }
    assert_eq!(((i - a) / 2) as usize, stop.min(((b - a) / 2) as usize));
    s.reads()
}

const ALL: usize = usize::MAX;

#[test]
fn a_small_range_is_read_at_once() {
    let s = small_rows(0);
    for rows in [10, 40, 60] {
        for a in [8_000, 8_010, 8_020, 8_030] {
            let r = walk(&s, a, a + 2 * rows, ALL, How::Default);
            assert_eq!(r.len(), 1, "{rows} rows: {r:?}");
            // Nothing past the frame the bound falls in.
            assert!(pages(&r) <= rows / 20 + 2, "{rows} rows: {r:?}");
        }
    }
}

/// A range wider than 4 pages starts with one frame, so a caller that stops
/// after 10 rows reads one or two; read to the end, its reads double.
#[test]
fn a_range_left_early_reads_one_frame() {
    let s = small_rows(0);
    for rows in [250, 1_000, 14_000] {
        let r = walk(&s, 2_000, 2_000 + 2 * rows, 10, How::Default);
        assert!(pages(&r) <= 3, "{rows} rows: {r:?}");
    }
    let r = walk(&s, 2_000, 4_000, ALL, How::Default);
    let sizes: Vec<u64> = r.iter().map(|r| r.end - r.start).collect();
    assert_eq!(sizes[..4], [1, 2, 4, 8], "{r:?}");
}

#[test]
fn the_option_reads_the_range_at_once() {
    let s = small_rows(0);
    // 10 to 1,500 rows, at most 64 pages.
    for rows in [10, 100, 1_000, 1_500] {
        let r = walk(&s, 8_000, 8_000 + 2 * rows, ALL, How::Whole);
        assert_eq!(r.len(), 1, "{rows} rows: {r:?}");
        // Nothing past the frame the bound falls in.
        assert!(pages(&r) <= rows / 20 + 2, "{rows} rows: {r:?}");
    }
    // Wider: every read but the last is full.
    for rows in [2_500, 10_000] {
        let r = walk(&s, 8_000, 8_000 + 2 * rows, ALL, How::Whole);
        assert!(r.len() > 1, "{r:?}");
        assert!(
            r[..r.len() - 1].iter().all(|r| r.end - r.start == 64),
            "{r:?}"
        );
    }
}

/// A range over the level's tables, with the option: one read of each.
#[test]
fn the_option_reads_each_table_at_once() {
    let mut s = Store::new(0);
    s.opts.table_bytes = 64 << 10;
    let s = s.reopen();
    s.put((0..4_000).map(|i| (2 * i, 100)));
    let s = s.settle();
    let tables: usize = s.db.shape().tables.iter().sum();
    assert!(tables > 4, "{tables}");
    let r = walk(&s, 0, 8_000, ALL, How::Whole);
    assert_eq!(r.len(), tables, "{r:?}");
}

#[test]
fn keys_only_over_mixed_rows() {
    let s = Store::new(0);
    s.put((0..4_000).map(|i| (2 * i, mixed_len(i).min(900))));
    let s = s.settle();
    let r = walk(&s, 1_000, 1_500, ALL, How::WholeKeys);
    assert_eq!(r.len(), 1, "{r:?}");
}

/// Through a cache, the first read stops before a long stretch the cache holds,
/// and passes over a short one.
#[test]
fn a_range_mostly_cached_reads_what_is_missing() {
    let s = small_rows(8 << 20);
    walk(&s, 8_200, 10_000, ALL, How::Whole);
    let r = walk(&s, 8_000, 10_000, ALL, How::Whole);
    assert!(pages(&r) <= 5, "{r:?}");
    assert!(walk(&s, 8_000, 10_000, ALL, How::Whole).is_empty());
    s.db.get(&key(20_400)).unwrap();
    s.db.get(&key(20_800)).unwrap();
    assert_eq!(walk(&s, 20_000, 21_200, ALL, How::Whole).len(), 1);
}

#[test]
fn a_scan_does_not_read_past_its_end() {
    let s = small_rows(0);
    let got =
        s.db.scan(&key(8_000), Some(&key(8_200)), usize::MAX)
            .unwrap();
    assert_eq!(got.len(), 100);
    let r = s.reads();
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(pages(&r) <= 7, "{r:?}");
}

/// Bounded walks and scans over several levels, deletes and large values give
/// what the unbounded walk gives between the same keys.
#[test]
fn bounded_ranges_give_the_same_rows() {
    for cache in [0, 1 << 20] {
        let s = Store::new(cache);
        s.put((0..3_000).map(|i| (2 * i, mixed_len(i))));
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        s.put((0..3_000).step_by(5).map(|i| (2 * i, mixed_len(i + 3))));
        let mut b = WriteBatch::new();
        for i in (0..3_000).step_by(7) {
            b.delete(&key(2 * i));
        }
        s.db.write(&b, false).unwrap();
        s.db.delete_range(&key(2_000), Some(&key(2_400))).unwrap();
        s.db.flush().unwrap();
        s.put((0..3_000).step_by(13).map(|i| (2 * i, 10)));
        let all = s.db.scan(b"", None, usize::MAX).unwrap();
        for round in 0..60u64 {
            let a = mix(round) % 6_000;
            let b = a + 1 + mix(round + 999) % [50, 1_000, 6_000][(round % 3) as usize];
            let (lo, hi) = (key(a), key(b));
            let want: Vec<_> = all.iter().filter(|(k, _)| *k >= lo && *k < hi).collect();
            let got = s.db.scan(&lo, Some(&hi), usize::MAX).unwrap();
            assert!(got.iter().eq(want.iter().copied()), "scan, round {round}");
            let mut o = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
            if round % 2 == 1 {
                o = o.whole_range();
            }
            let mut it = s.db.iter(o).unwrap();
            it.seek_to_first().unwrap();
            for (k, v) in &want {
                assert_eq!(it.key(), Some(k.as_slice()), "round {round}");
                assert!(it.value() == Some(v.as_slice()), "round {round}");
                it.next().unwrap();
            }
            assert!(!it.valid(), "round {round}");
            // And back over the same rows.
            it.seek_to_last().unwrap();
            for (k, _) in want.iter().rev() {
                assert_eq!(it.key(), Some(k.as_slice()), "back, round {round}");
                it.prev().unwrap();
            }
        }
    }
}
