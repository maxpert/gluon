//! `Db::scan_into`, and reads whose sources end one after the other.
//!
//! While only one source (memtable, table or level) has rows left below the
//! upper bound, scans and iterators read it without a merge. These tests compare
//! `scan`, `scan_into` and the iterator, forward, backward and with seeks in
//! between, with a model of the store at every stage: one level, then more
//! sources over parts of the keys, snapshots, deletes, range deletes, many
//! versions of a key, and a compaction that keeps all of it in one level.
//!
//! The binary counts the allocations of the thread that asks, to show that a
//! buffer that is used again needs no memory per row.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Codec, Db, DbIter, IterOptions, Options, RangeBuf, Snapshot};

struct Counting;

thread_local! {
    static ALLOCS: Cell<Option<u64>> = const { Cell::new(None) };
}

fn count() {
    let _ = ALLOCS.try_with(|c| c.set(c.get().map(|n| n + 1)));
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged. The counter is a thread-local with a `const` initialiser, which
// never allocates.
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
        // SAFETY: forwarded unchanged; `ptr` came from this allocator, which is
        // `System`'s.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: forwarded unchanged; `ptr` came from `System`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// Allocations `f` makes on this thread.
fn allocations(f: impl FnOnce()) -> u64 {
    ALLOCS.with(|c| c.set(Some(0)));
    f();
    ALLOCS.with(Cell::take).unwrap()
}

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn key(i: u64) -> Vec<u8> {
    format!("key{i:09}").into_bytes()
}

/// Value `v` of row `i`: in the frame, in value pages, or above 64 KiB; some
/// compress and some do not.
fn value(i: u64, v: u64) -> Vec<u8> {
    let len = match (i + v) % 97 {
        0 => 70_000,
        1 | 2 => 20_000,
        3..=9 => 5_000,
        10..=13 => 0,
        r => 20 + 8 * r as usize,
    };
    if i.is_multiple_of(3) {
        let mut z = i * 1_000_003 + v;
        let noise = |_| {
            z = (z ^ (z >> 29)).wrapping_mul(0xBF58_476D_1CE4_E5B9) + 1;
            (z >> 32) as u8
        };
        (0..len).map(noise).collect()
    } else {
        let words = format!("row {i} has version {v} of its value; ");
        words.bytes().cycle().take(len).collect()
    }
}

fn options(cache: u64, codec: Option<Codec>) -> Options {
    let mut o = Options::default();
    o.block_cache_bytes = cache;
    o.entry_cache_share = 0;
    o.reserve_bytes = Some(0);
    o.adaptive_io = false;
    o.background = Background::Inline;
    if let Some(c) = codec {
        o.compression.codec = c;
    }
    o
}

struct Store {
    db: Db,
    now: Model,
    snaps: Vec<(Snapshot, Model)>,
}

impl Store {
    fn new(o: Options) -> Store {
        let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), o).unwrap();
        Store {
            db,
            now: Model::new(),
            snaps: Vec::new(),
        }
    }
    fn put(&mut self, rows: impl IntoIterator<Item = u64>, v: u64) {
        for i in rows {
            self.db.put(&key(i), &value(i, v)).unwrap();
            self.now.insert(key(i), value(i, v));
        }
    }
    fn delete(&mut self, rows: impl IntoIterator<Item = u64>) {
        for i in rows {
            self.db.delete(&key(i)).unwrap();
            self.now.remove(&key(i));
        }
    }
    fn delete_range(&mut self, a: u64, b: u64) {
        self.db.delete_range(&key(a), Some(&key(b))).unwrap();
        self.now.retain(|k, _| *k < key(a) || *k >= key(b));
    }
    fn snapshot(&mut self) {
        self.snaps.push((self.db.snapshot(), self.now.clone()));
    }

    /// Every read against the model, now and at every snapshot, in ranges that
    /// start and end at `marks`.
    fn check(&self, marks: &[u64], buf: &mut RangeBuf, ctx: &str) {
        let snaps = self.snaps.iter().map(|(s, m)| (Some(s), m));
        for (n, (snap, model)) in snaps.chain([(None, &self.now)]).enumerate() {
            for (x, &a) in marks.iter().enumerate() {
                let (lo, hi) = (key(a), key(marks[(x * 5 + 3) % marks.len()]));
                let all = [None, Some(hi.as_slice()).filter(|h| **h > *lo)];
                for end in all {
                    let ctx = format!("{ctx}, view {n}, from {a} to {end:?}");
                    self.ranges(snap, model, &lo, end, buf, &ctx);
                    self.walk(snap, model, &lo, end, marks, &ctx);
                }
            }
        }
    }

    fn ranges(
        &self,
        snap: Option<&Snapshot>,
        model: &Model,
        lo: &[u8],
        end: Option<&[u8]>,
        buf: &mut RangeBuf,
        ctx: &str,
    ) {
        let top = end.map_or(Unbounded, Excluded);
        for limit in [0, 1, 40, usize::MAX] {
            let want: Vec<(&[u8], &[u8])> = model
                .range::<[u8], _>((Included(lo), top))
                .take(limit)
                .map(|(k, v)| (&k[..], &v[..]))
                .collect();
            let old = match snap {
                Some(s) => self.db.scan_at(s, lo, end, limit),
                None => self.db.scan(lo, end, limit),
            };
            let old = old.unwrap();
            assert!(
                old.iter().map(|(k, v)| (&k[..], &v[..])).eq(want.clone()),
                "scan: {ctx}, limit {limit}"
            );
            match snap {
                Some(s) => self.db.scan_into_at(s, lo, end, limit, buf),
                None => self.db.scan_into(lo, end, limit, buf),
            }
            .unwrap();
            assert_eq!(buf.len(), want.len(), "scan_into: {ctx}, limit {limit}");
            assert!(buf.iter().eq(want), "scan_into: {ctx}, limit {limit}");
        }
    }

    /// The iterator: a walk forward, one backward, and one that seeks and turns.
    fn walk(
        &self,
        snap: Option<&Snapshot>,
        model: &Model,
        lo: &[u8],
        end: Option<&[u8]>,
        marks: &[u64],
        ctx: &str,
    ) {
        let mut o = IterOptions::default().lower_bound(lo);
        o.snapshot = snap;
        o.upper_bound = end;
        let mut it = self.db.iter(o).unwrap();
        let top = end.map_or(Unbounded, Excluded);
        let rows: Vec<(&[u8], &[u8])> = model
            .range::<[u8], _>((Included(lo), top))
            .map(|(k, v)| (&k[..], &v[..]))
            .collect();
        it.seek_to_first().unwrap();
        for i in 0..=rows.len() {
            same(&it, rows.get(i), ctx);
            it.next().unwrap();
        }
        it.seek_to_last().unwrap();
        for i in (0..rows.len()).rev() {
            same(&it, rows.get(i), ctx);
            it.prev().unwrap();
        }
        assert!(!it.valid(), "{ctx}");
        for (step, &m) in marks.iter().enumerate() {
            let k = key(m);
            // The row the iterator is on.
            let mut at = if step % 3 == 2 {
                it.seek_for_prev(&k).unwrap();
                rows.partition_point(|r| *r.0 <= *k).checked_sub(1)
            } else {
                it.seek(&k).unwrap();
                Some(rows.partition_point(|r| *r.0 < *k))
            };
            // Past the point where a source ends, back over it, and on.
            for (n, forward) in [(7, true), (4, false), (12, true), (20, false), (3, true)] {
                for _ in 0..n {
                    let row = at.and_then(|i| rows.get(i));
                    same(&it, row, ctx);
                    if row.is_none() {
                        break;
                    }
                    if forward {
                        it.next().unwrap();
                        at = at.map(|i| i + 1);
                    } else {
                        it.prev().unwrap();
                        at = at.and_then(|i| i.checked_sub(1));
                    }
                }
            }
        }
    }
}

fn same(it: &DbIter<'_>, row: Option<&(&[u8], &[u8])>, ctx: &str) {
    assert_eq!(it.key(), row.map(|r| r.0), "iterator: {ctx}");
    assert!(it.value() == row.map(|r| r.1), "iterator: {ctx}");
}

#[test]
fn all_reads_equal_the_model_at_every_stage() {
    // Where sources start and end, and one key to each side.
    let marks = [
        0, 99, 100, 131, 199, 200, 260, 299, 301, 349, 352, 399, 400, 455, 499, 599, 650, 700,
    ];
    let mut buf = RangeBuf::new();
    for (cache, codec) in [
        (0, None),
        (0, Some(Codec::None)),
        (4 << 20, None),
        (4 << 20, Some(Codec::None)),
    ] {
        let mut o = options(cache, codec);
        // Several tables in a level.
        o.table_bytes = 256 << 10;
        let mut s = Store::new(o);
        let mut stage = |s: &Store, name: &str| {
            s.check(
                &marks,
                &mut buf,
                &format!("cache {cache}, {codec:?}, {name}"),
            );
        };
        s.put(0..600, 0);
        stage(&s, "memtable");
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        stage(&s, "one level");
        s.snapshot();
        // A second source that ends inside the level: versions, then deletes
        // as its last rows.
        s.put(100..200, 1);
        s.delete(200..230);
        s.db.flush().unwrap();
        stage(&s, "a table over the start");
        s.snapshot();
        for v in 2..12 {
            s.put(350..352, v);
        }
        s.delete_range(260, 300);
        s.db.flush().unwrap();
        stage(&s, "range delete and many versions");
        s.snapshot();
        // Two sources that start inside the level; one ends past it.
        s.put((400..700).step_by(7), 20);
        s.db.flush().unwrap();
        s.put([131, 455, 456], 21);
        s.delete([0, 599, 650]);
        s.delete_range(290, 310);
        stage(&s, "memtable over tables");
        // All versions the snapshots need, in one source.
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        stage(&s, "one level with old versions");
        s.snaps.clear();
        s.db.compact_all().unwrap();
        stage(&s, "one level, compacted");
    }
}

/// An iterator whose only source left is a memtable goes on when that is
/// flushed, and one whose memtable has ended reads on in the level.
#[test]
fn a_flush_under_an_open_iterator() {
    for (cache, over) in [(0, 300..800), (4 << 20, 300..800), (0, 0..300)] {
        let mut s = Store::new(options(cache, None));
        s.put(0..500, 0);
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        s.put(over, 1);
        let model = s.now.clone();
        let rows: Vec<(&[u8], &[u8])> = model.iter().map(|(k, v)| (&k[..], &v[..])).collect();
        for at in [10, 295, 320, 499, 600] {
            let s2 = Store::new(options(cache, None));
            for (k, v) in &model {
                s2.db.put(k, v).unwrap();
            }
            // The same rows from the level and the memtable.
            s2.db.flush().unwrap();
            s2.db.compact_all().unwrap();
            for (k, v) in model.iter().filter(|(k, _)| **k >= key(300)) {
                s2.db.put(k, v).unwrap();
            }
            let hi = key(790);
            let rows = &rows[..rows.partition_point(|r| *r.0 < *hi)];
            let at = at.min(rows.len() - 1);
            let mut it = s2.db.iter(IterOptions::default().upper_bound(&hi)).unwrap();
            it.seek_to_first().unwrap();
            for r in &rows[..at] {
                same(&it, Some(r), "before the flush");
                it.next().unwrap();
            }
            s2.db.flush().unwrap();
            s2.db.put(&key(5), b"new").unwrap();
            s2.db.delete(&key(700)).unwrap();
            s2.db.compact_all().unwrap();
            for r in &rows[at..] {
                same(&it, Some(r), "after the flush");
                it.next().unwrap();
            }
            assert!(!it.valid());
            it.seek_to_last().unwrap();
            for r in rows.iter().rev() {
                same(&it, Some(r), "back after the flush");
                it.prev().unwrap();
            }
        }
        // The store whose memtable covers only a part, flushed at its end.
        let mut it = s.db.iter(IterOptions::default()).unwrap();
        it.seek_to_first().unwrap();
        for (i, r) in rows.iter().enumerate() {
            if i == rows.len() - 100 {
                s.db.flush().unwrap();
            }
            same(&it, Some(r), "flushed near the end");
            it.next().unwrap();
        }
        assert!(!it.valid());
    }
}

/// A damaged page in the middle of a range: the error `scan` gives, no rows, and
/// a buffer that works again.
#[test]
fn an_error_halfway_leaves_no_rows() {
    for cache in [0, 4 << 20] {
        let fs = SimFs::new();
        let open = || Db::open(Arc::new(fs.clone()), Path::new("/db"), options(cache, None));
        let db = open().unwrap();
        for i in 0..3_000 {
            db.put(&key(i), &value(i, 0)).unwrap();
        }
        db.flush().unwrap();
        db.compact_all().unwrap();
        db.close().unwrap();
        // One byte in the middle of the only table.
        let mut names = fs.list(Path::new("/db")).unwrap();
        names.retain(|n| n.ends_with(".gtb"));
        assert_eq!(names.len(), 1, "{names:?}");
        let path = PathBuf::from("/db").join(&names[0]);
        let f = fs.open(&path).unwrap();
        let mut bytes = vec![0; f.len() as usize];
        f.read_exact_at(0, &mut bytes).unwrap();
        let mid = bytes.len() / 4096 / 2 * 4096 + 100;
        bytes[mid] ^= 0x40;
        fs.remove(&path).unwrap();
        let mut w = fs.create(&path).unwrap();
        w.append(&bytes).unwrap();
        w.sync().unwrap();
        drop(w);

        let db = open().unwrap();
        let mut buf = RangeBuf::new();
        db.scan_into(b"", None, 50, &mut buf).unwrap();
        assert_eq!(buf.len(), 50);
        let old = db.scan(b"", None, usize::MAX).unwrap_err();
        let new = db.scan_into(b"", None, usize::MAX, &mut buf).unwrap_err();
        assert_eq!(old.to_string(), new.to_string());
        assert!(buf.is_empty());
        assert_eq!(buf.get(0), None);
        assert_eq!(buf.iter().count(), 0);
        db.scan_into(b"", None, 50, &mut buf).unwrap();
        assert_eq!(buf.len(), 50);
        assert_eq!(buf.get(49).unwrap().0, key(49));
        assert_eq!(buf.get(50), None);
    }
}

/// The second read into the same buffer allocates as often for 4,000 rows as
/// for 200, and the buffer does not grow.
#[test]
fn a_used_buffer_needs_no_memory_per_row() {
    for cache in [0, 8 << 20] {
        let db = Db::open(
            Arc::new(SimFs::new()),
            Path::new("/db"),
            options(cache, None),
        )
        .unwrap();
        for i in 0..5_000u64 {
            let v = format!("row {i} of a table with small rows; ").repeat(6);
            db.put(&key(i), v.as_bytes()).unwrap();
        }
        db.flush().unwrap();
        db.compact_all().unwrap();
        let mut n = Vec::new();
        for rows in [200, 4_000] {
            let mut buf = RangeBuf::new();
            let (lo, hi) = (key(300), key(300 + rows));
            for _ in 0..2 {
                db.scan_into(&lo, Some(&hi), usize::MAX, &mut buf).unwrap();
            }
            let held = buf.memory_bytes();
            n.push(allocations(|| {
                db.scan_into(&lo, Some(&hi), usize::MAX, &mut buf).unwrap();
            }));
            assert_eq!(buf.len() as u64, rows);
            assert_eq!(buf.memory_bytes(), held);
        }
        println!("cache {cache}: allocations for 200 and 4,000 rows: {n:?}");
        assert!(n[1] <= n[0] + 8, "{n:?}");
    }
}
