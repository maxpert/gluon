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
mod cd_util;
mod verify_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicIsize, Ordering};
use std::sync::{Barrier, Mutex};

use gluon_storage::compress::{Codec, DECODER_CONTEXT_BYTES};
use gluon_storage::db::ValueLayout;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, IterOptions};

use cc_util::{Twin, ilv4, key, opts};
use cd_util::{Multi, TableSpec, dict_of, live, several_tables};

/// More than the 8 decoders a store once held by default.
const TABLES: u64 = 20;
const KEYS: u64 = TABLES * 40;
/// The bytes of a dictionary.
const DICT: usize = 40_000;

// ───────────────────────────── allocator ─────────────────────────────

struct Counting;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    /// The largest block this thread asked for while armed.
    static LARGEST: Cell<usize> = const { Cell::new(0) };
}

/// Live blocks, of any thread, of the size of a buffer for the largest
/// dictionary and the largest block behind it.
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

/// Key `i`'s value: pieces of its table's dictionary, 700 to 1,500 B, or for
/// one key in 10 of each table 9,000 B, stored out of line.
fn value(i: u64, dict: &[u8]) -> Vec<u8> {
    let mut r = SimRng::new(i);
    let n = if i / TABLES % 10 == 9 {
        9_000
    } else {
        700 + r.below(800) as usize
    };
    let mut v = Vec::new();
    while v.len() < n {
        let at = r.below(dict.len() as u64 - 60) as usize;
        v.extend_from_slice(&dict[at..at + 60]);
    }
    v.truncate(n);
    v
}

struct Store {
    m: Multi,
    /// Every pair, in key order.
    want: Pairs,
}

impl Store {
    fn new(layout: ValueLayout) -> Store {
        let tables: Vec<TableSpec> = (0..TABLES)
            .map(|t| {
                let dict = dict_of(DICT, t);
                let pairs = (t..KEYS)
                    .step_by(TABLES as usize)
                    .map(|i| (key(i), value(i, &dict)))
                    .collect();
                (pairs, Some(dict))
            })
            .collect();
        let mut m = several_tables(layout, &tables, Twin::Packed, "20 dictionaries");
        m.opts.compression.codec = Codec::Simdlz;
        m.opts.block_cache_bytes = 16 << 20;
        let ids: BTreeSet<u64> = m
            .tables
            .iter()
            .flat_map(|t| t.footer.codec.dicts.iter().map(|d| d.dict_id))
            .collect();
        assert_eq!(
            (ids.len(), m.packed()),
            (TABLES as usize, KEYS as usize),
            "fixture: a dictionary of its own for each table, every value packed"
        );
        let want = live(&m.model);
        Store { m, want }
    }

    fn open(&self) -> Db {
        self.m.open(self.m.opts.clone())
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
    for layout in [ValueLayout::Runs, ilv4()] {
        let s = Store::new(layout);
        let db = s.open();
        // Every dictionary loaded, every page cached.
        assert!(db.scan(b"", None, usize::MAX).expect("scan") == s.want);
        let small: Vec<_> = s.want.iter().filter(|(_, v)| v.len() < 2_000).collect();
        let (mut most, mut spare) = (0, 0);
        for (k, v) in small.iter().take(20 * TABLES as usize) {
            let (n, got) = largest(|| db.get(k).expect("get").expect("live"));
            assert!(got == *v, "a get");
            most = most.max(n);
            spare = spare.max(got.capacity() - got.len());
        }
        for some in small[..20 * TABLES as usize].chunks(TABLES as usize) {
            let keys: Vec<&[u8]> = some.iter().map(|(k, _)| &k[..]).collect();
            let (n, got) = largest(|| db.multi_get(&keys).expect("multi_get"));
            most = most.max(n);
            for (g, (_, v)) in got.iter().zip(some) {
                let g = g.as_ref().expect("live");
                assert!(g == v, "a multi_get");
                spare = spare.max(g.capacity() - g.len());
            }
        }
        println!(
            "dict_in_place report: {layout:?}: dictionaries of {} B; largest block of a read {most} B, spare capacity {spare} B",
            DICT
        );
        assert!(
            most < DICT,
            "{layout:?}: a read allocated {most} B, enough for a dictionary of {} B",
            DICT
        );
        assert!(spare <= 256, "{layout:?}: {spare} B of spare capacity");
        assert_eq!(
            CONTEXTS.load(Ordering::Relaxed),
            0,
            "{layout:?}: buffers of {DECODER_CONTEXT_BYTES} B that dictionaries are copied into"
        );
        db.close().expect("close");
    }
}

#[test]
fn the_metadata_share_is_all_that_the_others_leave() {
    let _one = one_at_a_time();
    for codec in [Codec::None, Codec::Simdlz] {
        let mut o = opts(ValueLayout::Runs);
        o.compression.codec = codec;
        let db = Db::open(verify_util::arc(&SimFs::new()), verify_util::dir(), o).expect("open");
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
    for layout in [ValueLayout::Runs, ilv4()] {
        let s = Store::new(layout);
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
            assert!(walk(&db, back) == s.want, "{layout:?}: back {back}");
        }
        db.close().expect("close");
    }
}

#[test]
fn a_value_outlives_its_table() {
    let _one = one_at_a_time();
    for layout in [ValueLayout::Runs, ilv4()] {
        let s = Store::new(layout);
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
            verify_util::sim_tables(&s.m.fs).iter().all(|t| s
                .m
                .tables
                .iter()
                .all(|old| old.number != t.meta.number)),
            "{layout:?}: fixture: every L0 table was merged away"
        );
        for (at, it) in &mut its {
            for (k, v) in &s.want[*at..*at + 25] {
                assert!(
                    it.key() == Some(k) && it.value() == Some(v),
                    "{layout:?}: from {at}"
                );
                it.next().expect("next");
            }
        }
        drop(its);
        db.close().expect("close");
    }
}

#[test]
fn reads_race_a_compaction_and_evictions() {
    let _one = one_at_a_time();
    for round in 0..6 {
        let s = Store::new(if round % 2 == 0 {
            ValueLayout::Runs
        } else {
            ilv4()
        });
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
