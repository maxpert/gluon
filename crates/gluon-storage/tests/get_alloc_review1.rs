//! Slice 020 review 1: test gaps L1 and L2.
//!
//! - **L1.** `multi_get` sorts each table's probes by block, so the keys of
//!   one block are searched after one block read even when the request
//!   interleaves blocks (guardrail G3).
//! - **L2.** A key in the gap between two L1 tables, or below an L0
//!   table's smallest key, never reaches a table: the bounds checks skip
//!   the table before its filter is probed. The keys used here pass the
//!   skipped table's filter (a false positive), so a read that ignored the
//!   bounds would read one of its blocks.
//!
//! Every store runs with the block cache off, so each block read is a file
//! read. Same counting allocator as `get_alloc_counts`.
//!
//! Slice 040 re-baseline: block reads are counted as `Fs` reads (they were
//! counted as allocations of block size, which depend on how a format reads
//! its pages); the tables are opened as table v2 and a "block" is a key
//! page (index level 0); the values are [`VLEN`] = 501 bytes (was 1,001), so
//! they are inline at the default `C` = 512 and a key's read is one page.

mod g3c_util;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::key::key_hash;
use gluon_storage::table2::Table2;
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

/// Value length: about 7 entries per 4 KiB block or key page.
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
            let mut o = Options::legacy_runs();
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

    /// Every live table, opened on its own as a table v2, with its key
    /// bounds, in key order.
    fn tables(&self) -> Vec<(Arc<Table2>, Vec<u8>, Vec<u8>)> {
        let mut v: Vec<_> = g3c_util::assert_store_v2(&self.fs, "tables")
            .into_iter()
            .map(|t| {
                let (first, last) = (
                    t.table.footer().smallest.clone(),
                    t.table.footer().largest.clone(),
                );
                (Arc::new(t.table), first, last)
            })
            .collect();
        v.sort_by(|a, b| a.1.cmp(&b.1));
        v
    }
}

/// `base ‖ "g" ‖ j` for the first `j` whose hash `t`'s filter passes.
fn false_positive_after(t: &Table2, base: &[u8]) -> Option<Vec<u8>> {
    (0..20_000u32).find_map(|j| {
        let mut k = base.to_vec();
        k.extend_from_slice(format!("g{j}").as_bytes());
        t.may_contain(key_hash(&k)).then_some(k)
    })
}

// ---------------------------------------------------------------------------
// L1: multi_get groups interleaved keys by block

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
        let lo = t.group_last(b as u32 - 1).unwrap().0.to_vec();
        let hi = t.group_last(b as u32).unwrap().0.to_vec();
        (0..N).map(key).filter(|k| *k > lo && *k <= hi).collect()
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
    // Three calls (two to warm up), the same reads each.
    let reads = s.io.reads() - r0;
    assert!(got.iter().all(Option::is_some));
    eprintln!(
        "multi_get of 3 interleaved blocks, cache off: sizes {:?}",
        a.sizes
    );
    assert_eq!(
        reads,
        9,
        "{} keys interleaving 3 blocks must read each block once per call (3 calls); sizes {:?}",
        keys.len(),
        a.sizes
    );
}

// ---------------------------------------------------------------------------
// L2: gap keys skip the table without probing it

/// A key between two adjacent L1 tables that the upper table's filter
/// passes. Neither `get` nor `multi_get` may read a block for it.
#[test]
fn gap_between_l1_tables_reads_no_block() {
    let s = Store::open(16 << 10);
    s.put_range(0..N);
    s.db.flush().unwrap();
    s.db.compact().unwrap();
    let tables = s.tables();
    assert!(tables.len() >= 8, "only {} L1 tables", tables.len());
    // The gap after table w's last key, before table w + 1's first.
    let gap = tables
        .windows(2)
        .find_map(|w| {
            let k = false_positive_after(&w[1].0, &w[0].2)?;
            assert!(w[0].2 < k && k < w[1].1, "not a gap key");
            Some(k)
        })
        .expect("no filter false positive in any L1 gap");

    let (a, got) = steady(|| s.db.get(&gap).unwrap());
    assert_eq!(got, None);
    eprintln!("get of an L1 gap key: sizes {:?}", a.sizes);
    assert_eq!(
        a.total, 0,
        "an L1 gap key read a table; sizes {:?}",
        a.sizes
    );

    let keys: Vec<&[u8]> = vec![gap.as_slice()];
    let r0 = s.io.reads();
    let (a, got) = steady(|| s.db.multi_get(&keys).unwrap());
    // Three calls (two to warm up), the same reads each.
    let reads = s.io.reads() - r0;
    assert_eq!(got, vec![None]);
    eprintln!("multi_get of an L1 gap key: sizes {:?}", a.sizes);
    assert_eq!(
        reads, 0,
        "multi_get of an L1 gap key read a block; sizes {:?}",
        a.sizes
    );
}

/// A key below the only L0 table's smallest key that its filter passes.
/// Neither `get` nor `multi_get` may read a block for it.
#[test]
fn key_below_l0_table_reads_no_block() {
    let s = Store::open(64 << 20);
    s.put_range(1000..N);
    s.db.flush().unwrap();
    let tables = s.tables();
    assert_eq!(tables.len(), 1);
    let (t, first, _) = &tables[0];
    let below = false_positive_after(t, &key(500)).expect("no filter false positive");
    assert!(below < *first);

    let (a, got) = steady(|| s.db.get(&below).unwrap());
    assert_eq!(got, None);
    eprintln!("get below an L0 table: sizes {:?}", a.sizes);
    assert_eq!(
        a.total, 0,
        "a key below the L0 table read it; sizes {:?}",
        a.sizes
    );

    let keys: Vec<&[u8]> = vec![below.as_slice()];
    let r0 = s.io.reads();
    let (a, got) = steady(|| s.db.multi_get(&keys).unwrap());
    // Three calls (two to warm up), the same reads each.
    let reads = s.io.reads() - r0;
    assert_eq!(got, vec![None]);
    eprintln!("multi_get below an L0 table: sizes {:?}", a.sizes);
    assert_eq!(
        reads, 0,
        "multi_get of a key below the L0 table read a block; sizes {:?}",
        a.sizes
    );
}
