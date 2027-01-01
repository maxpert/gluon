//! The block cache holds the blocks of frames, never the buffers they were read into.
//!
//! An `Fs` may return a read inside a larger buffer: an uncached one reads whole
//! aligned units. `SizedFs` (`cache_sized_util`) returns exact buffers (`Forward`),
//! aligned ones (`Aligned`) and ones three times the read (`Wide`).
//!
//! - **What a filled cache holds.** Filled by gets, joined gets, a scan or seeks, it
//!   has the same entries and the same charge for every size of buffer, and the heap it
//!   leaves allocated is at most its charge and one read buffer. A hit reads nothing.
//! - **At a fixed capacity** the same workload leaves the same entries and charge, and
//!   never more than the capacity: in one shard (256 KiB) and in several (2 MiB), and
//!   on a real uncached `StdFs` against the cached one.
//! - **A damaged page** in a large buffer is an error and is not cached.
//! - Without a cache there are no entries.
//!
//! The charge of one entry is tested in `frame_get.rs` and `frame_memory_read.rs`.
//!
//! Seeds: `GLUON_CACHE_SIZED_SEEDS` (default 2); `GLUON_CACHE_SIZED_SEED`
//! replays one. Failure messages name the seed and mode.

#[path = "frame_util/alloc.rs"]
mod alloc;
mod cache_sized_util;

use std::path::Path;
use std::sync::Arc;

use cache_sized_util::{Mode, Model, SizedFs, TempDir, load_with, model, opts, seeds};
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
use gluon_storage::{Db, Error};
use gluon_sys::Alignment;

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

const DIR: &str = "/db";
const KIB: u64 = 1 << 10;
const MIB: u64 = 1 << 20;
/// The largest buffer of a read of 64 pages in `Mode::Wide`, and some room for what a
/// thread keeps between its reads.
const BUFFER: u64 = (1 + 3 * 64) * 4096 + 256 * KIB;

/// How a test fills the cache.
#[derive(Debug, Clone, Copy)]
enum Fill {
    /// `get` of every key.
    Get,
    /// `multi_get` of every key, 64 at a time.
    MultiGet,
    /// One full scan.
    Scan,
    /// A scan of one row from every fifth key.
    Seek,
}

const FILLS: [Fill; 4] = [Fill::Get, Fill::MultiGet, Fill::Scan, Fill::Seek];

/// Fills the cache by `fill`, checking the results against `m`.
fn fill_all(db: &Db, m: &Model, fill: Fill, ctx: &str) {
    match fill {
        Fill::Get => {
            for (k, v) in m {
                assert!(db.get(k).unwrap().as_ref() == Some(v), "{ctx}: get");
            }
        }
        Fill::MultiGet => {
            let rows: Vec<_> = m.iter().collect();
            for chunk in rows.chunks(64) {
                let keys: Vec<&[u8]> = chunk.iter().map(|r| r.0.as_slice()).collect();
                let got = db.multi_get(&keys).unwrap();
                let want = chunk.iter().map(|r| Some(r.1));
                assert!(got.iter().map(Option::as_ref).eq(want), "{ctx}: multi_get");
            }
        }
        Fill::Scan => {
            let got = db.scan(b"", None, usize::MAX).unwrap();
            assert!(
                got.iter().map(|(k, v)| (k, v)).eq(m),
                "{ctx}: scan differs from the model"
            );
        }
        Fill::Seek => {
            for (k, v) in m.iter().step_by(5) {
                let got = db.scan(k, None, 1).unwrap();
                assert!(got == [(k.clone(), v.clone())], "{ctx}: seek");
            }
        }
    }
}

/// Fills a cache that holds everything: its charge and entries.
fn filled(m: &Model, mode: Mode, fill: Fill, ctx: &str) -> (u64, u64) {
    let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
    let mut o = opts(64 * MIB);
    // The arena takes its slabs whole.
    o.wire_frames = false;
    let db = load_with(fs.arc(), Path::new(DIR), m, o);
    // Loads the table, and what a thread needs once.
    assert!(db.get(b"absent").unwrap().is_none());
    assert_eq!(db.cache_usage(), 0, "{ctx}: flush filled the cache");
    let before = alloc::held();
    fill_all(&db, m, fill, ctx);
    let held = (alloc::held() - before) as u64;
    let usage = db.cache_usage();
    eprintln!("{ctx}: charge {usage} B, heap {held} B");
    // A joined get reads into a buffer of its own.
    if mode == Mode::Wide && !matches!(fill, Fill::MultiGet) {
        assert!(fs.ctl.oversized() > 0, "{ctx}: premise: large buffers");
    }
    assert!(
        held <= usage + BUFFER,
        "{ctx}: {held} B stay allocated for a charge of {usage} B: the cache keeps read \
         buffers"
    );
    // Again: every read is a hit. (A seek also reads ahead, past what the cache keeps.)
    if matches!(fill, Fill::Seek) {
        return (usage, db.cache_entries());
    }
    let reads = fs.ctl.reads();
    fill_all(&db, m, fill, ctx);
    assert_eq!(fs.ctl.reads(), reads, "{ctx}: a cache hit read the file");
    assert_eq!(db.cache_usage(), usage, "{ctx}: a hit changed the charge");
    (usage, db.cache_entries())
}

#[test]
fn a_cache_holds_no_read_buffers() {
    for seed in seeds("CACHE_SIZED", 2) {
        let m = model(seed, 12_000, 500, false, true);
        for fill in FILLS {
            let ctx = |mode: Mode| format!("seed {seed}, {mode:?}, fill by {fill:?}");
            let exact = filled(&m, Mode::Forward, fill, &ctx(Mode::Forward));
            assert!(
                exact.0 > 3 * BUFFER / 2,
                "{fill:?}: premise: {} B cached are little beside a read buffer",
                exact.0
            );
            for mode in [Mode::Aligned, Mode::Wide] {
                let got = filled(&m, mode, fill, &ctx(mode));
                assert_eq!(got, exact, "{}: (charge, entries)", ctx(mode));
            }
        }
    }
}

/// A full scan, then seeded random gets, on a cache of `cap` bytes: its charge and
/// entries.
fn churned(fs: Arc<dyn Fs>, dir: &Path, m: &Model, cap: u64, seed: u64, ctx: &str) -> (u64, u64) {
    let db = load_with(fs, dir, m, opts(cap));
    let within = |at: &str| {
        let u = db.cache_usage();
        assert!(u <= cap, "{ctx}, {at}: {u} B of {cap} B");
    };
    fill_all(&db, m, Fill::Scan, ctx);
    within("after the scan");
    let rows: Vec<_> = m.iter().collect();
    let mut rng = SimRng::new(seed ^ 0xC4A);
    for _ in 0..m.len() / 8 {
        let (k, v) = rows[rng.below(rows.len() as u64) as usize];
        assert!(db.get(k).unwrap().as_ref() == Some(v), "{ctx}: get");
        within("after a get");
    }
    (db.cache_usage(), db.cache_entries())
}

#[test]
fn a_full_cache_holds_the_same_for_every_size_of_buffer() {
    for seed in seeds("CACHE_SIZED", 2) {
        // The data is about 1.6 times the capacity.
        for (cap, n) in [(256 * KIB, 3_500), (2 * MIB, 26_000)] {
            let m = model(seed, n, 100, true, false);
            let run = |mode: Mode| {
                let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
                let ctx = format!("seed {seed}, {mode:?}, capacity {cap}");
                churned(fs.arc(), Path::new(DIR), &m, cap, seed, &ctx)
            };
            let exact = run(Mode::Forward);
            assert!(exact.0 * 2 > cap, "premise: the cache is full: {exact:?}");
            for mode in [Mode::Aligned, Mode::Wide] {
                assert_eq!(run(mode), exact, "seed {seed}, {mode:?}, capacity {cap}");
            }
        }
    }
}

#[test]
fn a_real_uncached_file_system_leaves_the_same_in_the_cache() {
    let dir = TempDir::new("real");
    let uncached = StdFs::uncached_with_alignment(Alignment {
        offset: 4096,
        memory: 4096,
    })
    .unwrap();
    let cap = 256 * KIB;
    let m = model(0, 3_500, 100, true, false);
    let run = |fs: Arc<dyn Fs>, name: &str| churned(fs, &dir.0.join(name), &m, cap, 0, name);
    assert_eq!(run(uncached, "uncached"), run(Arc::new(StdFs), "cached"));
}

/// The junk around a buffer's range never shows in a result: the tests above compare
/// every value.
#[test]
fn a_damaged_page_in_a_large_buffer_is_not_cached() {
    let m = model(7, 1_500, 200, false, false);
    for mode in [Mode::Aligned, Mode::Wide] {
        let ctx = format!("{mode:?}");
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load_with(fs.arc(), Path::new(DIR), &m, opts(64 * MIB));
        let (k, v) = m.iter().nth(700).unwrap();
        assert!(db.get(b"absent").unwrap().is_none());
        fs.ctl.set_corrupt(true);
        for attempt in 0..3 {
            let r = db.get(k);
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{ctx}, attempt {attempt}: get of a damaged page: {r:?}"
            );
        }
        assert_eq!(db.cache_usage(), 0, "{ctx}: a damaged page was cached");
        // It keeps the sound blocks of its read.
        let r = db.scan(b"", None, usize::MAX);
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{ctx}: scan over damaged pages: {:?}",
            r.map(|v| v.len())
        );
        fs.ctl.set_corrupt(false);
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: sound again");
        assert!(db.cache_entries() > 0, "{ctx}: the block was not cached");
        let reads = fs.ctl.reads();
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: hit");
        assert_eq!(fs.ctl.reads(), reads, "{ctx}: the hit read the file");
    }
}

#[test]
fn no_cache_has_no_entries() {
    let m = model(32, 1_500, 200, false, true);
    let fs = SizedFs::new(Arc::new(SimFs::new()), Mode::Wide);
    let db = load_with(fs.arc(), Path::new(DIR), &m, opts(0));
    fill_all(&db, &m, Fill::Scan, "no cache");
    fill_all(&db, &m, Fill::Get, "no cache");
    assert_eq!((db.cache_usage(), db.cache_entries()), (0, 0));
}
