//! Values above 64 KiB, which a table keeps behind their frame, cut into pieces.
//!
//! - **A scan reads such a value only when it is asked for**: a walk over keys,
//!   a hidden version and a skipped entry read none of its bytes from the
//!   device. `value()` reads it once. (A value that fits one read of 256 KiB with
//!   its frame may come with it.) `Db::scan` reads the values it returns
//!   and no other.
//! - **Errors follow the read**: a damaged value, or a read that fails, shows
//!   at `value()` (`None`, then the error from the next call that moves the
//!   iterator), and does not stop a walk that never asks for the value.
//! - **Memory**: a get, and a scan's pair, allocate the value once and nothing
//!   else of its size: a value of 5 MB is read in steps of 1 MiB. An iterator holds at most the one it lends, charged
//!   to the budget, and lets it go when it moves.
//! - **The bytes are the same** as a model's, for gets, scans both ways,
//!   seeks, direction switches and snapshots, with lengths at the limits.
//!
//! Device bytes are counted by [`Watch`], a wrapper around the file system.
//! Everything is deterministic: no threads, no sleeps.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, StdFs, WritableFile};
use gluon_storage::{Db, DbIter, Error, IterOptions, Options, WriteBatch};

const MIB: usize = 1 << 20;
/// Room for the frames, index and filter a walk reads besides values.
const PAGES: u64 = 256 << 10;

// ───────────────────────── the allocator ─────────────────────────

thread_local! {
    static LIVE: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

struct Peak;

fn moved(by: isize) {
    let _ = LIVE.try_with(|l| {
        let now = l.get() + by;
        l.set(now);
        let _ = PEAK.try_with(|p| p.set(p.get().max(now)));
    });
}

// SAFETY: every call goes to `System` unchanged; the counters are plain
// thread-local cells that allocate nothing.
unsafe impl GlobalAlloc for Peak {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        moved(l.size() as isize);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        moved(l.size() as isize);
        // SAFETY: the caller's contract, passed on.
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        moved(-(l.size() as isize));
        // SAFETY: the caller's contract, passed on.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        // Old and new may live at once.
        moved(n as isize);
        moved(-(l.size() as isize));
        // SAFETY: the caller's contract, passed on.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static ALLOC: Peak = Peak;

/// The most bytes this thread held above what it held before, while `f` ran.
fn peak<T>(f: impl FnOnce() -> T) -> (usize, T) {
    let before = LIVE.with(Cell::get);
    PEAK.with(|p| p.set(before));
    let r = f();
    ((PEAK.with(Cell::get) - before) as usize, r)
}

// ───────────────────────── the file system ─────────────────────────

/// What a read that holds a marked value does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Harm {
    /// One bit of what it returns is flipped.
    Flip,
    /// It fails.
    Fail,
}

#[derive(Debug, Default)]
struct State {
    /// Bytes read from table files.
    read: AtomicU64,
    /// Some bytes of a value, and what reading them does.
    harm: Mutex<Option<(Vec<u8>, Harm)>>,
}

/// A file system that counts the bytes read from table files and can damage
/// the reads of one value.
#[derive(Debug, Clone)]
struct Watch {
    inner: Arc<dyn Fs>,
    st: Arc<State>,
}

impl Watch {
    fn new(inner: Arc<dyn Fs>) -> Watch {
        Watch {
            inner,
            st: Arc::default(),
        }
    }

    /// Table bytes read while `f` ran.
    fn during<T>(&self, f: impl FnOnce() -> T) -> (u64, T) {
        let before = self.st.read.load(Ordering::Relaxed);
        let r = f();
        (self.st.read.load(Ordering::Relaxed) - before, r)
    }

    /// Harms what is read of `value` from byte 100,000 on: that is past its first
    /// piece, which may lie in the page of its keys.
    fn harm(&self, value: &[u8], how: Harm) {
        *self.st.harm.lock().unwrap() = Some((value[100_000..100_064].to_vec(), how));
    }

    fn heal(&self) {
        *self.st.harm.lock().unwrap() = None;
    }
}

#[derive(Debug)]
struct WatchFile {
    inner: Arc<dyn ReadableFile>,
    st: Arc<State>,
}

impl WatchFile {
    fn saw(&self, b: &mut [u8]) -> io::Result<()> {
        self.st.read.fetch_add(b.len() as u64, Ordering::Relaxed);
        let harm = self.st.harm.lock().unwrap();
        let Some((mark, how)) = harm.as_ref() else {
            return Ok(());
        };
        if let Some(at) = b.windows(mark.len()).position(|w| w == mark) {
            match how {
                Harm::Fail => return Err(io::Error::other("planted read error")),
                Harm::Flip => b[at + 10] ^= 4,
            }
        }
        Ok(())
    }
}

impl ReadableFile for WatchFile {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)?;
        self.saw(buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let mut b = self.inner.read_block(offset, len, spare)?;
        self.saw(&mut b)?;
        Ok(b)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for Watch {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let inner = self.inner.open(path)?;
        if path.extension().is_none_or(|e| e != "gtb") {
            return Ok(inner);
        }
        Ok(Arc::new(WatchFile {
            inner,
            st: Arc::clone(&self.st),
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
}

// ───────────────────────── stores ─────────────────────────

const DIR: &str = "/db";

/// Tables stay where a flush puts them until a compaction is asked for.
fn opts(cache: u64) -> Options {
    let mut o = Options::default();
    o.memtable_bytes = 32 << 20;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o.l0_compaction_trigger = 50;
    o.l0_stop_trigger = 100;
    o.adaptive_io = false;
    o
}

fn sim(o: &Options) -> (Watch, Db) {
    let w = Watch::new(Arc::new(SimFs::new()));
    let db = Db::open(Arc::new(w.clone()), Path::new(DIR), o.clone()).unwrap();
    (w, db)
}

/// `len` bytes that differ from page to page and from tag to tag.
fn value(tag: u64, len: usize) -> Vec<u8> {
    let mut x = tag.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = Vec::with_capacity(len + 8);
    while v.len() < len {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.truncate(len);
    v
}

fn key(i: usize) -> Vec<u8> {
    format!("key{i:04}").into_bytes()
}

/// Every key the iterator passes from where it stands, forward or back.
fn keys_from(it: &mut DbIter<'_>, back: bool) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    while let Some(k) = it.key() {
        out.push(k.to_vec());
        if back { it.prev() } else { it.next() }.unwrap();
    }
    out
}

fn metadata(db: &Db) -> i64 {
    db.memory_usage().metadata.live as i64
}

// ───────────────────────── device bytes ─────────────────────────

/// Eight values of 1 MiB. A walk that never asks for one, key-only or not,
/// forward or back, reads none; `value()` reads one, once.
#[test]
fn a_walk_over_keys_reads_no_large_value() {
    for cache in [0, 8 << 20] {
        let (w, db) = sim(&opts(cache));
        let want: Vec<_> = (0..8).map(key).collect();
        for i in 0..8 {
            db.put(&key(i), &value(i as u64, MIB)).unwrap();
        }
        db.flush().unwrap();
        for keys_only in [true, false] {
            for back in [false, true] {
                let mut o = IterOptions::default();
                o.keys_only = keys_only;
                let mut it = db.iter(o).unwrap();
                let t = std::time::Instant::now();
                let (read, got) = w.during(|| {
                    if back {
                        it.seek_to_last()
                    } else {
                        it.seek_to_first()
                    }
                    .unwrap();
                    keys_from(&mut it, back)
                });
                let ctx = format!("cache {cache}, keys_only {keys_only}, back {back}");
                eprintln!("{ctx}: {read} B read in {:?}", t.elapsed());
                let mut want = want.clone();
                if back {
                    want.reverse();
                }
                assert_eq!(got, want, "{ctx}");
                assert!(read < PAGES, "{ctx}: {read} B read for keys alone");
            }
        }
        // One value, read once however often it is asked for.
        for back in [false, true] {
            let mut it = db.iter(IterOptions::default()).unwrap();
            if back {
                it.seek_for_prev(&key(3))
            } else {
                it.seek(&key(3))
            }
            .unwrap();
            let (read, ()) = w.during(|| {
                for _ in 0..3 {
                    assert!(it.value() == Some(&value(3, MIB)[..]));
                }
            });
            assert!(
                (MIB as u64..MIB as u64 + PAGES).contains(&read),
                "cache {cache}, back {back}: {read} B read for one value"
            );
        }
        // A key-only iterator has no value to give, and reads none.
        let mut it = db.iter(IterOptions::default().keys_only()).unwrap();
        it.seek(&key(3)).unwrap();
        let (read, len) = w.during(|| it.value().map(<[u8]>::len));
        assert_eq!((read, len), (0, Some(0)), "cache {cache}: key-only value");
        drop(it);
        db.close().unwrap();
    }
}

/// Three versions of every key, all kept by snapshots, in one table or in
/// three. A scan and an iterator read the visible one of each and no other.
#[test]
fn hidden_versions_are_not_read() {
    const KEYS: usize = 3;
    for one_table in [true, false] {
        let (w, db) = sim(&opts(0));
        let mut snaps = Vec::new();
        for ver in 0..3u64 {
            for i in 0..KEYS {
                db.put(&key(i), &value(100 * ver + i as u64, MIB)).unwrap();
            }
            snaps.push(db.snapshot());
            if !one_table {
                db.flush().unwrap();
            }
        }
        db.flush().unwrap();
        // Table metadata is loaded once, before anything is counted.
        db.scan(b"", None, 1).unwrap();
        let bound = (KEYS * MIB) as u64..(KEYS * MIB) as u64 + PAGES;
        for (ver, snap) in snaps.iter().enumerate() {
            let ctx = format!("one table {one_table}, version {ver}");
            let want: Vec<_> = (0..KEYS)
                .map(|i| (key(i), value((100 * ver + i) as u64, MIB)))
                .collect();
            let (read, got) = w.during(|| db.scan_at(snap, b"", None, 10).unwrap());
            assert!(got == want, "{ctx}: scan");
            assert!(bound.contains(&read), "{ctx}: the scan read {read} B");
            for back in [false, true] {
                let mut it = db.iter(IterOptions::default().snapshot(snap)).unwrap();
                let (read, mut got) = w.during(|| {
                    if back {
                        it.seek_to_last()
                    } else {
                        it.seek_to_first()
                    }
                    .unwrap();
                    let mut got = Vec::new();
                    while let Some(k) = it.key() {
                        got.push((k.to_vec(), it.value().unwrap().to_vec()));
                        if back { it.prev() } else { it.next() }.unwrap();
                    }
                    got
                });
                if back {
                    got.reverse();
                }
                assert!(got == want, "{ctx}, back {back}: iterator");
                assert!(bound.contains(&read), "{ctx}, back {back}: {read} B read");
            }
        }
        drop(snaps);
        db.close().unwrap();
    }
}

// ───────────────────────── contents ─────────────────────────

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

const LENS: [usize; 12] = [
    65_537,
    0,
    65_536,
    MIB,
    100,
    65_536 + 4096,
    3000,
    MIB + 1,
    131_072,
    131_073,
    1_234_567,
    69_633,
];

fn check(db: &Db, m: &Model, snap: Option<&gluon_storage::Snapshot>, ctx: &str) {
    let get = |k: &[u8]| match snap {
        Some(s) => db.get_at(s, k).unwrap(),
        None => db.get(k).unwrap(),
    };
    for i in 0..2 * LENS.len() {
        assert!(get(&key(i)).as_ref() == m.get(&key(i)), "{ctx}: get {i}");
    }
    let all: Vec<_> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let got = match snap {
        Some(s) => db.scan_at(s, b"", None, 100).unwrap(),
        None => db.scan(b"", None, 100).unwrap(),
    };
    assert!(got == all, "{ctx}: scan");

    let mut o = IterOptions::default();
    o.snapshot = snap;
    let mut it = db.iter(o).unwrap();
    let on = |it: &DbIter<'_>, want: Option<(&Vec<u8>, &Vec<u8>)>, what: &str| {
        assert_eq!(it.key(), want.map(|w| &w.0[..]), "{ctx}: {what}: key");
        assert!(it.value() == want.map(|w| &w.1[..]), "{ctx}: {what}: value");
    };
    it.seek_to_first().unwrap();
    for e in m {
        on(&it, Some(e), "forward");
        it.next().unwrap();
    }
    on(&it, None, "forward, past the end");
    it.seek_to_last().unwrap();
    for e in m.iter().rev() {
        on(&it, Some(e), "back");
        it.prev().unwrap();
    }
    on(&it, None, "back, before the start");
    // Seeks to keys there and not there, and a turn each way on every
    // entry, with its value read before and not.
    for i in 0..2 * LENS.len() {
        let k = key(i);
        let mut up = m.range(k.clone()..);
        let mut down = m.range(..=k.clone()).rev();
        it.seek(&k).unwrap();
        let at = up.next();
        on(&it, at, "seek");
        if let Some((k, _)) = at {
            it.prev().unwrap();
            on(&it, m.range(..k.clone()).next_back(), "a turn back");
        }
        it.seek_for_prev(&k).unwrap();
        if i % 2 == 0 {
            on(&it, down.next(), "seek_for_prev");
        }
        if let Some(k) = it.key().map(<[u8]>::to_vec) {
            it.next().unwrap();
            let above = m.range(k..).nth(1);
            on(&it, above, "a turn forward");
        }
    }
}

/// Gets, scans, walks, seeks and turns against a model, now and at a
/// snapshot, from the memtable, from L0 and compacted; with the plain and the default options,
/// with a block cache and without, through [`SimFs`] and direct reads.
#[test]
fn contents_match_a_model() {
    for (cache, plain, direct) in [
        (0, false, false),
        (8 << 20, false, true),
        (8 << 20, true, false),
        (0, true, true),
    ] {
        let mut o = if plain {
            Options::plain()
        } else {
            Options::default()
        };
        let base = opts(cache);
        o.memtable_bytes = base.memtable_bytes;
        o.block_cache_bytes = cache;
        o.background = Background::Inline;
        o.l0_compaction_trigger = base.l0_compaction_trigger;
        o.l0_stop_trigger = base.l0_stop_trigger;
        let tmp = Scratch::new("contents");
        let (fs, dir): (Arc<dyn Fs>, PathBuf) = if direct {
            (StdFs::uncached(), tmp.0.join("db"))
        } else {
            (Arc::new(SimFs::new()), PathBuf::from(DIR))
        };
        let db = Db::open(fs, &dir, o).unwrap();
        let mut m = Model::new();
        for (i, len) in LENS.into_iter().enumerate() {
            let v = value(i as u64, len);
            db.put(&key(2 * i), &v).unwrap();
            m.insert(key(2 * i), v);
        }
        let old = (db.snapshot(), m.clone());
        db.flush().unwrap();
        // Every third deleted, every third given another length.
        for i in 0..LENS.len() {
            match i % 3 {
                0 => {
                    db.delete(&key(2 * i)).unwrap();
                    m.remove(&key(2 * i));
                }
                1 => {
                    let v = value(50 + i as u64, LENS[LENS.len() - 1 - i]);
                    db.put(&key(2 * i), &v).unwrap();
                    m.insert(key(2 * i), v);
                }
                _ => {}
            }
        }
        for stage in ["memtable", "L0", "compacted"] {
            match stage {
                "L0" => db.flush().unwrap(),
                "compacted" => db.compact_all().unwrap(),
                _ => {}
            }
            let ctx = format!("cache {cache}, plain {plain}, direct {direct}, {stage}");
            check(&db, &m, None, &ctx);
            check(&db, &old.1, Some(&old.0), &format!("{ctx}, snapshot"));
        }
        drop(old);
        db.close().unwrap();
    }
}

/// Every version of every key through a flush, a merge that keeps them all, and
/// one that drops the hidden ones: large values under small, empty and deleted
/// ones and over them. A merge or a scan that took an unread large value for
/// an empty one would show here, at the snapshot that sees it.
#[test]
fn merges_and_scans_keep_large_versions_apart_from_empty_ones() {
    const KEYS: usize = 2 * LENS.len();
    for cache in [0, 8 << 20] {
        let (_w, db) = sim(&opts(cache));
        let mut m = Model::new();
        let mut old = Vec::new();
        for ver in 0..5usize {
            for i in 0..KEYS {
                match (i + 2 * ver) % 7 {
                    0 => {
                        db.delete(&key(i)).unwrap();
                        m.remove(&key(i));
                    }
                    n => {
                        let len = [70_000, 0, 200_000, 50, 65_537, 0][n - 1];
                        let v = value((1000 * ver + i) as u64, len);
                        db.put(&key(i), &v).unwrap();
                        m.insert(key(i), v);
                    }
                }
            }
            old.push((db.snapshot(), m.clone()));
            // Versions 1 and 2 share a table, so one table hides some too.
            if ver != 1 {
                db.flush().unwrap();
            }
        }
        for stage in ["flushed", "merged with snapshots", "merged without"] {
            match stage {
                "merged with snapshots" => db.compact_all().unwrap(),
                "merged without" => {
                    old.clear();
                    db.put(&key(0), b"last").unwrap();
                    m.insert(key(0), b"last".to_vec());
                    db.compact_all().unwrap();
                }
                _ => {}
            }
            let ctx = format!("cache {cache}, {stage}");
            check(&db, &m, None, &ctx);
            for (n, (snap, m)) in old.iter().enumerate() {
                check(&db, m, Some(snap), &format!("{ctx}, snapshot {n}"));
            }
        }
        db.close().unwrap();
    }
}

/// `value()` twice at one position lends the same bytes, in the same place,
/// and reads the device once. The value may have come with a step before, so the bytes
/// are counted over the walk.
#[test]
fn a_value_asked_for_twice_is_read_once() {
    let (w, db) = sim(&opts(0));
    for i in 0..3 {
        db.put(&key(i), &value(i as u64, 100_000)).unwrap();
    }
    db.flush().unwrap();
    for back in [false, true] {
        // A new one: it holds nothing of the walk before.
        let mut it = db.iter(IterOptions::default()).unwrap();
        let (total, ()) = w.during(|| {
            if back {
                it.seek_to_last()
            } else {
                it.seek_to_first()
            }
            .unwrap();
            for step in 0..3 {
                let i = if back { 2 - step } else { step };
                let a = it.value().unwrap();
                let (second, b) = w.during(|| it.value().unwrap());
                assert!(a == value(i as u64, 100_000), "back {back}, key {i}");
                assert!(std::ptr::eq(a, b), "back {back}, key {i}: moved");
                assert_eq!(second, 0, "back {back}, key {i}: read again");
                if back { it.prev() } else { it.next() }.unwrap();
            }
        });
        // No value twice.
        assert!(
            (300_000..400_000).contains(&total),
            "back {back}: {total} B read for 3 values"
        );
    }
    db.close().unwrap();
}

// ───────────────────────── damage ─────────────────────────

/// Key 2 of five is damaged, or cannot be read. Walks that do not ask for its
/// value pass it; whoever asks gets the error and never a byte.
#[test]
fn a_damaged_value_fails_where_it_is_read() {
    for how in [Harm::Flip, Harm::Fail] {
        let right = |e: &Error| match how {
            Harm::Flip => matches!(e, Error::Corruption(_)),
            Harm::Fail => matches!(e, Error::Io(_)),
        };
        let (w, db) = sim(&opts(0));
        let bad = value(2, MIB);
        for i in 0..5 {
            db.put(&key(i), &value(i as u64, MIB)).unwrap();
        }
        db.flush().unwrap();
        w.harm(&bad, how);

        for back in [false, true] {
            let ctx = format!("{how:?}, back {back}");
            for keys_only in [true, false] {
                let mut o = IterOptions::default();
                o.keys_only = keys_only;
                let mut it = db.iter(o).unwrap();
                if back {
                    it.seek_to_last()
                } else {
                    it.seek_to_first()
                }
                .unwrap();
                assert_eq!(keys_from(&mut it, back).len(), 5, "{ctx}: keys alone");
            }
            let mut it = db.iter(IterOptions::default()).unwrap();
            if back {
                it.seek_for_prev(&key(2))
            } else {
                it.seek(&key(2))
            }
            .unwrap();
            assert_eq!(it.key(), Some(&key(2)[..]), "{ctx}");
            assert_eq!(it.value(), None, "{ctx}: no damaged byte");
            assert_eq!(it.value(), None, "{ctx}: asked again");
            assert!(it.valid(), "{ctx}: the key is still there");
            let e = if back { it.prev() } else { it.next() }.unwrap_err();
            assert!(right(&e), "{ctx}: {e}");
            assert!(
                !it.valid() && it.value().is_none(),
                "{ctx}: after the error"
            );
            it.seek(&key(3)).unwrap();
            assert!(it.value() == Some(&value(3, MIB)[..]), "{ctx}: seeked on");
        }

        let e = db.get(&key(2)).unwrap_err();
        assert!(right(&e), "{how:?}: get: {e}");
        let e = db.scan(b"", None, 10).unwrap_err();
        assert!(right(&e), "{how:?}: scan: {e}");
        assert_eq!(db.scan(&key(3), None, 10).unwrap().len(), 2);
        assert_eq!(db.scan(b"", None, 2).unwrap().len(), 2);

        // Hidden by a newer version, it is never read.
        let snap = db.snapshot();
        db.put(&key(2), b"new").unwrap();
        db.flush().unwrap();
        assert_eq!(db.scan(b"", None, 10).unwrap()[2].1, b"new");
        drop(snap);
        w.heal();
        assert!(db.get(&key(3)).unwrap().is_some());
        db.close().unwrap();
    }
}

// ───────────────────────── a table merged away ─────────────────────────

/// An iterator stands on a large value it has not read while a compaction
/// replaces its table. The table's file stays until the iterator has gone, and
/// the value reads as it was.
#[test]
fn a_table_merged_away_still_serves_the_value() {
    for back in [false, true] {
        let mut o = opts(0);
        // Nothing keeps the file open between reads but its slot.
        o.max_open_files = Some(64);
        let (w, db) = sim(&o);
        let tables = || -> Vec<String> {
            let mut t = w.list(Path::new(DIR)).unwrap();
            t.retain(|n| n.ends_with(".gtb"));
            t
        };
        for i in 0..3 {
            db.put(&key(i), &value(i as u64, MIB)).unwrap();
        }
        db.flush().unwrap();
        let before = tables();
        assert_eq!(before.len(), 1);
        let mut it = db.iter(IterOptions::default()).unwrap();
        if back {
            it.seek_for_prev(&key(1))
        } else {
            it.seek(&key(1))
        }
        .unwrap();

        for i in 0..3 {
            db.put(&key(i), &value(10 + i as u64, 70_000)).unwrap();
        }
        db.compact_all().unwrap();
        let held = tables();
        assert!(
            held.contains(&before[0]),
            "the iterator's table was removed"
        );
        assert!(held.len() > 1, "test bug: no compaction: {held:?}");

        assert_eq!(it.key(), Some(&key(1)[..]));
        assert!(it.value() == Some(&value(1, MIB)[..]), "back {back}");
        it.next().unwrap();
        assert!(it.value() == Some(&value(2, MIB)[..]), "back {back}: next");
        drop(it);
        while db.run_background_once().unwrap() {}
        assert!(!tables().contains(&before[0]), "the old table stayed");
        assert!(db.get(&key(1)).unwrap() == Some(value(11, 70_000)));
        db.close().unwrap();
    }
}

// ───────────────────────── memory ─────────────────────────

struct Scratch(PathBuf);

impl Scratch {
    fn new(test: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("gluon-large-{}-{test}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A get allocates the value and no second buffer of its size, with direct
/// reads and with ordinary ones, besides the buffer that it reads the pieces of a longer
/// value into, 1 MiB at a time. So does a scan, for its pair. With a block cache
/// there may be one more: the entry that the cache admits, inside its own capacity.
#[test]
fn a_read_holds_one_copy_of_the_value() {
    for (direct, cache) in [(true, 0), (false, 0), (true, 8 << 20), (false, 8 << 20)] {
        let tmp = Scratch::new("peak");
        let fs: Arc<dyn Fs> = if direct {
            StdFs::uncached()
        } else {
            Arc::new(StdFs)
        };
        let db = Db::open(fs, &tmp.0.join("db"), opts(cache)).unwrap();
        let lens = [65_537, MIB, MIB + 5, 5_000_000];
        for (i, len) in lens.into_iter().enumerate() {
            db.put(&key(i), &value(i as u64, len)).unwrap();
        }
        db.flush().unwrap();
        for (i, len) in lens.into_iter().enumerate() {
            let ctx = format!("direct {direct}, cache {cache}, {len} B");
            let copies = if cache > 0 { 2 * len } else { len };
            // The buffer of a get shows only for a value of several steps.
            let step = if len > 2 * MIB { MIB } else { 0 };
            db.get(&key(i)).unwrap();
            let (get, v) = peak(|| db.get(&key(i)).unwrap().unwrap());
            assert!(v == value(i as u64, len), "{ctx}");
            drop(v);
            db.scan(&key(i), None, 1).unwrap();
            let (scan, v) = peak(|| db.scan(&key(i), None, 1).unwrap());
            assert!(v[0].1 == value(i as u64, len), "{ctx}: scan");
            eprintln!("{ctx}: peak {get} B in a get, {scan} B in a scan");
            assert!(get < copies + step + (32 << 10), "{ctx}: get held {get} B");
            // Its read and entry buffers besides.
            assert!(
                scan < copies + MIB + (64 << 10),
                "{ctx}: scan held {scan} B"
            );
        }
        db.close().unwrap();
    }
}

/// Standing on a large value costs nothing until it is read. Then the
/// iterator is charged for it, holds one at a time, and lets it go with
/// the next move.
#[test]
fn an_iterator_holds_and_charges_one_value_at_a_time() {
    let (_w, db) = sim(&opts(8 << 20));
    // Four tables that each hold a version of every key: four sources
    // stand on large values at once.
    let snaps: Vec<_> = (0..4u64)
        .map(|t| {
            let mut b = WriteBatch::default();
            for i in 0..4 {
                b.put(&key(i), &value(10 * t + i as u64, MIB));
            }
            db.write(&b, false).unwrap();
            db.flush().unwrap();
            db.snapshot()
        })
        .collect();
    // Tables and pages loaded first.
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek_to_first().unwrap();
    keys_from(&mut it, false);
    drop(it);

    let (one, slack) = (MIB as i64, 600 << 10);
    for back in [false, true] {
        let (held, ()) = peak(|| {
            let base = metadata(&db);
            let mut it = db.iter(IterOptions::default()).unwrap();
            if back {
                it.seek_to_last()
            } else {
                it.seek_to_first()
            }
            .unwrap();
            for step in 0..4 {
                let ctx = format!("back {back}, step {step}");
                let unread = metadata(&db) - base;
                assert!(unread < slack, "{ctx}: {unread} B charged before a read");
                assert_eq!(it.value().map(<[u8]>::len), Some(MIB), "{ctx}");
                let read = metadata(&db) - base;
                assert!(
                    (one..one + slack).contains(&read),
                    "{ctx}: {read} B charged with the value read"
                );
                if back { it.prev() } else { it.next() }.unwrap();
            }
            drop(it);
            assert_eq!(metadata(&db), base, "back {back}: a charge was left");
        });
        // `SimFs` hands its bytes over through a buffer of the read's size.
        assert!(held < 2 * MIB + (700 << 10), "back {back}: {held} B held");
    }
    drop(snaps);
    db.close().unwrap();
}
