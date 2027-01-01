//! Block reads of `multi_get`, and keys that no table's range covers.
//!
//! - `multi_get` sorts each table's probes by block, so the keys of
//!   one block are searched after one block read even when the request
//!   interleaves blocks.
//! - A key in the gap between two L1 tables, or below an L0
//!   table's smallest key, never reaches a table: the bounds checks skip
//!   the table before its filter is probed. The keys used here pass the
//!   skipped table's filter (a false positive), so a read that ignored the
//!   bounds would read one of its blocks.
//!
//! Every store runs with the block cache off, so each block read is a file
//! read. Same counting allocator as `get_alloc_counts`.
//!
//! Block reads are counted as `Fs` reads; a "block" is a frame, which has one page:
//! the values are [`VLEN`] = 501 bytes.

mod g3c_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, Options, WriteBatch};

// ---------------------------------------------------------------------------
// Counting allocator

struct Counting;

const LOG: usize = 256;

thread_local! {
    static ARMED: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static SIZES: [Cell<usize>; LOG] = const { [const { Cell::new(0) }; LOG] };
}

fn count(size: usize) {
    if ARMED.try_with(Cell::get).unwrap_or(false) {
        let _ = ALLOCS.try_with(|c| {
            let n = c.get();
            if n < LOG {
                let _ = SIZES.try_with(|s| s[n].set(size));
            }
            c.set(n + 1);
        });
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

#[derive(Debug)]
struct Allocs {
    total: usize,
    sizes: Vec<usize>,
}

fn measure<R>(f: impl FnOnce() -> R) -> (Allocs, R) {
    ALLOCS.with(|c| c.set(0));
    ARMED.with(|a| a.set(true));
    let r = f();
    ARMED.with(|a| a.set(false));
    let total = ALLOCS.with(Cell::get);
    let sizes = SIZES.with(|s| s[..total.min(LOG)].iter().map(Cell::get).collect());
    (Allocs { total, sizes }, r)
}

/// `f` twice unmeasured (thread registration with the memtable's epoch and
/// the version pin), then measured.
fn steady<R>(mut f: impl FnMut() -> R) -> (Allocs, R) {
    drop(f());
    drop(f());
    measure(f)
}

// ---------------------------------------------------------------------------
// Fixtures

/// Value length: about 7 rows per frame.
const VLEN: usize = 501;
const DIR: &str = "/db";
const N: u32 = 2000;

fn key(i: u32) -> Vec<u8> {
    format!("key{i:06}").into_bytes()
}

fn value(i: u32) -> Vec<u8> {
    let mut v = format!("{i:06}:").into_bytes();
    v.resize(VLEN, b'v');
    v
}

struct Store {
    fs: Arc<dyn Fs>,
    io: g3c_util::IoFs,
    db: Db,
}

impl Store {
    /// A store with the block cache off.
    fn open(table_bytes: u64) -> Store {
        let io = g3c_util::IoFs::over(Arc::new(SimFs::new()));
        let fs: Arc<dyn Fs> = io.arc();
        let opts = {
            let mut o = Options::plain();
            o.block_cache_bytes = 0;
            o.table_bytes = table_bytes;
            o.l0_compaction_trigger = 64;
            o
        };
        let db = Db::open(Arc::clone(&fs), Path::new(DIR), opts).unwrap();
        Store { fs, io, db }
    }

    fn put_range(&self, keys: impl Iterator<Item = u32>) {
        let mut b = WriteBatch::new();
        for i in keys {
            b.put(&key(i), &value(i));
        }
        self.db.write(&b, false).unwrap();
    }

    /// Every live table, with its key bounds, in key order.
    fn tables(&self) -> Vec<(g3c_util::LiveTable, Vec<u8>, Vec<u8>)> {
        let mut v: Vec<_> = g3c_util::assert_store(&self.fs, "tables")
            .into_iter()
            .map(|t| {
                let (first, last) = (
                    t.table.footer.smallest.clone(),
                    t.table.footer.largest.clone(),
                );
                (t, first, last)
            })
            .collect();
        v.sort_by(|a, b| a.1.cmp(&b.1));
        v
    }
}

/// 2,000 absent keys `base ‖ "g" ‖ j`.
fn behind(base: &[u8]) -> Vec<Vec<u8>> {
    let key = |j: u32| [base, format!("g{j}").as_bytes()].concat();
    (0..2_000).map(key).collect()
}

/// A filter passes some of 2,000 absent keys: those inside the key range of a table
/// that make it read are some, but not all.
fn assert_filters_pass_some(s: &Store, inside: &[u8]) {
    let before = s.io.reads();
    for k in behind(inside) {
        assert_eq!(s.db.get(&k).unwrap(), None);
    }
    let passed = s.io.reads() - before;
    assert!(
        (1..200).contains(&passed),
        "test bug: {passed} of 2,000 pass"
    );
}

/// `get` and `multi_get` of `keys`, which lie in no table, read nothing, and `get`
/// allocates nothing.
fn assert_not_read(s: &Store, keys: &[Vec<u8>], what: &str) {
    let r0 = s.io.reads();
    let (a, found) = steady(|| {
        let get = |k: &Vec<u8>| s.db.get(k).unwrap().is_some();
        keys.iter().filter(|k| get(k)).count()
    });
    assert_eq!(found, 0, "{what}: get");
    assert_eq!(a.total, 0, "{what}: get allocates; sizes {:?}", a.sizes);
    let of: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    assert!(s.db.multi_get(&of).unwrap().iter().all(Option::is_none));
    for k in &of {
        assert_eq!(s.db.multi_get(&[*k]).unwrap(), [None], "{what}");
    }
    assert_eq!(s.io.reads(), r0, "{what}: reads of get and multi_get");
}

// ---------------------------------------------------------------------------
// multi_get groups interleaved keys by block

#[test]
fn multi_get_interleaved_blocks_reads_each_block_once() {
    let s = Store::open(64 << 20);
    s.put_range(0..N);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let tables = s.tables();
    assert_eq!(tables.len(), 1);
    let t = &tables[0].0;
    let block = |b: usize| -> Vec<Vec<u8>> {
        let rows = &t.table.frames[b].rows;
        rows.iter().map(|r| r.key.clone()).collect()
    };
    let (b4, b5, b6) = (block(4), block(5), block(6));
    assert!(b4.len() >= 3 && b5.len() >= 3 && b6.len() >= 3);
    // Alternate the blocks key by key: 4, 5, 6, 4, 5, 6, ...
    let mut keys: Vec<&[u8]> = Vec::new();
    for j in 0..3 {
        keys.extend([b4[j].as_slice(), b5[j].as_slice(), b6[j].as_slice()]);
    }
    let r0 = s.io.reads();
    let (a, got) = steady(|| s.db.multi_get(&keys).unwrap());
    // Three calls (two to warm up), one read of the 3 blocks each.
    let reads = s.io.reads() - r0;
    assert!(got.iter().all(Option::is_some));
    eprintln!(
        "multi_get of 3 interleaved blocks, cache off: sizes {:?}",
        a.sizes
    );
    assert_eq!(
        reads,
        3,
        "{} keys interleaving 3 neighbouring blocks must read them at once per call (3 calls); sizes {:?}",
        keys.len(),
        a.sizes
    );
}

// ---------------------------------------------------------------------------
// Gap keys skip the table without probing it

/// Keys between two adjacent L1 tables, some of which the filters would pass.
/// Neither `get` nor `multi_get` may read a block for them.
#[test]
fn gap_between_l1_tables_reads_no_block() {
    let s = Store::open(16 << 10);
    s.put_range(0..N);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let tables = s.tables();
    assert!(tables.len() >= 8, "only {} L1 tables", tables.len());
    assert_filters_pass_some(&s, &tables[3].1);
    // Behind table w's last key, before table w + 1's first.
    for w in tables.windows(2).take(3) {
        let keys = behind(&w[0].2);
        assert!(
            keys.iter().all(|k| w[0].2 < *k && *k < w[1].1),
            "not in a gap"
        );
        assert_not_read(&s, &keys, "a gap of L1");
    }
}

/// Keys below the only L0 table's smallest key, some of which its filter would pass.
/// Neither `get` nor `multi_get` may read a block for them.
#[test]
fn key_below_l0_table_reads_no_block() {
    let s = Store::open(64 << 20);
    s.put_range(1000..N);
    s.db.flush().unwrap();
    let tables = s.tables();
    assert_eq!(tables.len(), 1);
    assert_filters_pass_some(&s, &tables[0].1);
    let keys = behind(&key(500));
    assert!(keys.iter().all(|k| *k < tables[0].1));
    assert_not_read(&s, &keys, "below the L0 table");
}
