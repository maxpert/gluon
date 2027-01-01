//! Packed values are decoded with their table's dictionary read where it is:
//! no read copies one, and no memory is held or charged to copy one into.
//!
//! The store has 20 L0 tables with a dictionary each. Key `i` is in table
//! `i % 20`, so a scan needs another dictionary for each value.
//!
//! - **No copy:** once every table's dictionary is loaded, no allocation of a
//!   get, a `multi_get` or a scan can hold a dictionary, and the store holds
//!   no buffer that a dictionary was copied into before a decode.
//! - **No charge:** the metadata share is all that the memtables, the block
//!   cache and the background reserve leave of the budget.
//! - **The model:** 8 threads read by get, `multi_get`, scan and iterator,
//!   both ways.
//! - **Tables that go away:** an iterator that stands on a value it has not
//!   decoded yet still gives it after a compaction dropped its table and the
//!   table cache was emptied; so does every read of 8 threads meanwhile.
//!
//! Run: `cargo test -p gluon-storage --release --test dict_in_place`.

mod audit_util;
mod cc_util;
mod verify_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Barrier, Mutex};

use gluon_storage::compress::Codec;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, IterOptions, Options};

use cc_util::{Texts, key, opts, packed_keys};
use verify_util::{TableInfo, arc, dir, sim_tables};

/// More than the 8 decoders a store once held by default.
const TABLES: u64 = 20;
const KEYS: u64 = TABLES * 300;

// ───────────────────────────── allocator ─────────────────────────────

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    /// The largest block this thread asked for while armed.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// What a decode context of `simdlz` holds that copies a dictionary of 65,535 B: the
/// dictionary and the largest block behind it.
const DECODER_CONTEXT_BYTES: usize = 131_391;

/// Live blocks of that size, of any thread.
static CONTEXTS: AtomicIsize = AtomicIsize::new(0);

fn count(size: usize, by: isize) {
    if size == DECODER_CONTEXT_BYTES {
        CONTEXTS.fetch_add(by, Ordering::Relaxed);
    }
    if by > 0 && ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = LARGEST.try_with(|c| c.set(c.get().max(size)));
    }
}

// SAFETY: every method forwards to `System` with the caller's arguments
// unchanged. The counters never allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size(), 1);
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size(), 1);
        // SAFETY: forwarded unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(layout.size(), -1);
        count(new_size, 1);
        // SAFETY: forwarded unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(layout.size(), -1);
        // SAFETY: forwarded unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// `CONTEXTS` counts every thread, so the tests run one at a time.
static ONE: Mutex<()> = Mutex::new(());

fn one_at_a_time() -> std::sync::MutexGuard<'static, ()> {
    ONE.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The largest block `f` asks for on this thread.
fn largest<R>(f: impl FnOnce() -> R) -> (usize, R) {
    LARGEST.with(|c| c.set(0));
    ARMED.with(|c| c.set(true));
    let r = f();
    ARMED.with(|c| c.set(false));
    (LARGEST.with(Cell::get), r)
}

// ───────────────────────────── the store ─────────────────────────────

type Pairs = Vec<(Vec<u8>, Vec<u8>)>;

/// Key `i`'s value, made of the texts of its table: 700 to 1,500 B, or for one key in
/// 10 of each table 9,000 B, longer than a block.
fn value(i: u64, texts: &Texts) -> Vec<u8> {
    let mut r = SimRng::new(i);
    let n = if i / TABLES % 10 == 9 {
        9_000
    } else {
        700 + r.below(800) as usize
    };
    texts.value(&mut r, n)
}

struct Store {
    fs: SimFs,
    opts: Options,
    /// The tables in L0.
    tables: Vec<TableInfo>,
    /// Every pair, in key order.
    want: Pairs,
}

impl Store {
    fn new() -> Store {
        let fs = SimFs::new();
        let mut o = opts();
        o.compression.codec = Codec::Simdlz;
        o.block_cache_bytes = 32 << 20;
        let db = Db::open(arc(&fs), dir(), o.clone()).expect("open");
        let mut want = Pairs::new();
        for t in 0..TABLES {
            let texts = Texts::new(t);
            for i in (t..KEYS).step_by(TABLES as usize) {
                let v = value(i, &texts);
                db.put(&key(i), &v).expect("put");
                want.push((key(i), v));
            }
            db.flush().expect("flush");
        }
        db.close().expect("close");
        want.sort();
        let tables = sim_tables(&fs);
        let ids: BTreeSet<u64> = tables
            .iter()
            .flat_map(|t| t.footer.codec.dicts.iter().map(|d| d.dict_id))
            .collect();
        let packed: usize = tables.iter().map(|t| packed_keys(t).0.len()).sum();
        assert!(
            ids.len() == TABLES as usize && tables.len() == ids.len() && packed > KEYS as usize / 2,
            "fixture: {} tables, {} dictionaries, {packed} packed values",
            tables.len(),
            ids.len()
        );
        Store {
            fs,
            opts: o,
            tables,
            want,
        }
    }

    fn open(&self) -> Db {
        Db::open(arc(&self.fs), dir(), self.opts.clone()).expect("open")
    }

    /// The bytes of the smallest dictionary.
    fn dict(&self) -> usize {
        let dicts = self.tables.iter().flat_map(|t| &t.footer.codec.dicts);
        dicts.map(|d| d.len as usize).min().expect("a dictionary")
    }
}

fn walk(db: &Db, back: bool) -> Pairs {
    let mut it = db.iter(IterOptions::default()).expect("iter");
    if back {
        it.seek_to_last().expect("seek_to_last");
    } else {
        it.seek_to_first().expect("seek_to_first");
    }
    let mut got = Vec::new();
    while let Some(k) = it.key() {
        got.push((k.to_vec(), it.value().expect("value").to_vec()));
        if back {
            it.prev().expect("prev");
        } else {
            it.next().expect("next");
        }
    }
    if back {
        got.reverse();
    }
    got
}

/// `n` reads of random keys, by get, `multi_get`, scan and iterator.
fn read(db: &Db, want: &Pairs, r: &mut SimRng, n: usize) {
    for _ in 0..n {
        let i = r.below(KEYS) as usize;
        let (k, v) = &want[i];
        assert!(db.get(k).expect("get").as_ref() == Some(v), "get {i}");
        let to = (i + 25).min(want.len());
        let some = &want[i..to];
        let keys: Vec<&[u8]> = some.iter().map(|(k, _)| &k[..]).collect();
        let got = db.multi_get(&keys).expect("multi_get");
        assert!(
            got.iter()
                .zip(some)
                .all(|(g, (_, v))| g.as_ref() == Some(v)),
            "multi_get from {i}"
        );
        let got = db.scan(k, None, some.len()).expect("scan");
        assert!(got == some, "scan from {i}");
        let mut it = db.iter(IterOptions::default()).expect("iter");
        it.seek(k).expect("seek");
        for (k, v) in some {
            assert!(
                it.key() == Some(k) && it.value() == Some(v),
                "iterator from {i}"
            );
            it.next().expect("next");
        }
    }
}

// ───────────────────────────── tests ─────────────────────────────

#[test]
fn no_read_copies_a_dictionary() {
    let _one = one_at_a_time();
    let s = Store::new();
    let db = s.open();
    // Every dictionary loaded, every value cached.
    for _ in 0..2 {
        for (k, v) in &s.want {
            assert!(db.get(k).expect("get").as_ref() == Some(v), "a first get");
        }
    }
    assert!(db.scan(b"", None, usize::MAX).expect("scan") == s.want);
    let dict = s.dict();
    let small: Vec<_> = s.want.iter().filter(|(_, v)| v.len() < 2_000).collect();
    let (mut most, mut spare) = (0, 0);
    let mut seen = |n: usize, got: &Vec<u8>| {
        most = most.max(n);
        spare = spare.max(got.capacity() - got.len());
    };
    for (k, v) in small.iter().take(20 * TABLES as usize) {
        let (n, got) = largest(|| db.get(k).expect("get").expect("live"));
        assert!(got == *v, "a get");
        seen(n, &got);
    }
    for some in small[..20 * TABLES as usize].chunks(TABLES as usize) {
        let keys: Vec<&[u8]> = some.iter().map(|(k, _)| &k[..]).collect();
        let (n, got) = largest(|| db.multi_get(&keys).expect("multi_get"));
        for (g, (_, v)) in got.iter().zip(some) {
            let g = g.as_ref().expect("live");
            assert!(g == v, "a multi_get");
            seen(n, g);
        }
        let (n, got) = largest(|| db.scan(&some[0].0, None, 5).expect("scan"));
        assert!(got.len() == 5 && got[0] == *some[0], "a scan");
        for (_, v) in &got {
            seen(n, v);
        }
    }
    println!(
        "dict_in_place report: dictionaries of at least {dict} B; largest block of a read \
         {most} B, spare capacity {spare} B"
    );
    assert!(
        most < dict,
        "a read allocated {most} B, enough for a dictionary of {dict} B"
    );
    assert!(spare <= 256, "{spare} B of spare capacity");
    assert_eq!(
        CONTEXTS.load(Ordering::Relaxed),
        0,
        "buffers of {DECODER_CONTEXT_BYTES} B that dictionaries are copied into"
    );
    db.close().expect("close");
}

#[test]
fn the_metadata_share_is_all_that_the_others_leave() {
    let _one = one_at_a_time();
    for codec in [Codec::None, Codec::Simdlz] {
        let mut o = opts();
        o.compression.codec = codec;
        let db = Db::open(arc(&SimFs::new()), dir(), o).expect("open");
        let u = db.memory_usage();
        assert_eq!(
            u.metadata.limit,
            u.budget - u.memtables.limit - u.block_cache.limit - u.background.limit,
            "{codec:?}: {u:?}"
        );
        db.close().expect("close");
    }
}

#[test]
fn eight_threads_read_the_model() {
    let _one = one_at_a_time();
    let s = Store::new();
    let db = s.open();
    let go = Barrier::new(8);
    std::thread::scope(|sc| {
        for t in 0..8 {
            let (db, s, go) = (&db, &s, &go);
            sc.spawn(move || {
                go.wait();
                read(db, &s.want, &mut SimRng::new(t), 30);
            });
        }
    });
    for back in [false, true] {
        assert!(walk(&db, back) == s.want, "back {back}");
    }
    db.close().expect("close");
}

#[test]
fn a_value_outlives_its_table() {
    let _one = one_at_a_time();
    let s = Store::new();
    let db = s.open();
    let mut its: Vec<_> = (0..2 * TABLES as usize)
        .map(|i| {
            let at = 19 * i;
            let mut it = db.iter(IterOptions::default()).expect("iter");
            it.seek(&s.want[at].0).expect("seek");
            (at, it)
        })
        .collect();
    db.compact_all().expect("compact_all");
    db.empty_table_cache();
    assert!(
        sim_tables(&s.fs)
            .iter()
            .all(|t| s.tables.iter().all(|old| old.meta.number != t.meta.number)),
        "fixture: every L0 table was merged away"
    );
    for (at, it) in &mut its {
        for (k, v) in &s.want[*at..*at + 25] {
            assert!(it.key() == Some(k) && it.value() == Some(v), "from {at}");
            it.next().expect("next");
        }
    }
    drop(its);
    db.close().expect("close");
}

#[test]
fn reads_race_a_compaction_and_evictions() {
    let _one = one_at_a_time();
    for round in 0..3 {
        let s = Store::new();
        let db = s.open();
        let stop = AtomicBool::new(false);
        let go = Barrier::new(9);
        std::thread::scope(|sc| {
            let (db, s, stop, go) = (&db, &s, &stop, &go);
            let readers: Vec<_> = (0..8)
                .map(|t| {
                    sc.spawn(move || {
                        go.wait();
                        read(db, &s.want, &mut SimRng::new(round * 8 + t), 20)
                    })
                })
                .collect();
            sc.spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    db.empty_table_cache();
                    std::thread::yield_now();
                }
            });
            go.wait();
            let compacted = db.compact_all();
            let ended: Vec<_> = readers.into_iter().map(|h| h.join()).collect();
            stop.store(true, Ordering::Relaxed);
            for r in ended {
                r.expect("reader");
            }
            compacted.expect("compact_all");
        });
        db.close().expect("close");
    }
}
