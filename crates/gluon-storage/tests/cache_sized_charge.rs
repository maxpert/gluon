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
//! Seeds: `GLUON_CACHE_SIZED_SEEDS` (default 2); `GLUON_CACHE_SIZED_SEED`
//! replays one. Failure messages name the seed and mode.

mod cache_sized_util;

use std::path::Path;
use std::sync::Arc;

use cache_sized_util::{
    Block, Mode, SizedFs, TRAILER, TempDir, held_whole, load, model, only_table_blocks, resident,
    right_sized, seeds,
};
use gluon_storage::cache::{ENTRY_OVERHEAD, shard_count};
use gluon_storage::fs::{Fs, SimFs, SimRng, StdFs};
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

/// Every key of every block hits: no `Fs` read, the right value, no change
/// in the charge (requirement 4).
fn assert_hits(db: &Db, fs: &SizedFs, m: &cache_sized_util::Model, ctx: &str) {
    let reads = fs.ctl.reads();
    let usage = db.cache_usage();
    for (k, v) in m.iter().step_by(3) {
        assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: hit value");
    }
    let got = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(got.len(), m.len(), "{ctx}: warm scan");
    assert_eq!(fs.ctl.reads(), reads, "{ctx}: a cache hit read the file");
    assert_eq!(db.cache_usage(), usage, "{ctx}: a hit changed the charge");
}

/// Asserts that `usage` is the right-sized charge of `blocks`.
fn assert_right_sized(usage: u64, blocks: &[Block], mode: Mode, ctx: &str) {
    let (lo, hi) = right_sized(blocks);
    let whole = held_whole(blocks, mode);
    assert!(
        usage >= lo,
        "{ctx}: usage {usage} is below the payloads plus ENTRY_OVERHEAD ({lo}): \
         the charge must cover what is held"
    );
    assert!(
        usage <= hi,
        "{ctx}: usage {usage} for {} blocks is above the payloads plus ENTRY_OVERHEAD \
         plus size-class slack ({lo}..={hi}); holding the whole read buffers would \
         charge {whole}",
        blocks.len()
    );
}

/// Acceptance 1 under `SimFs` with oversized buffers, for every fill path.
#[test]
fn charge_is_payload_plus_overhead_under_oversized_buffers() {
    for seed in seeds("CACHE_SIZED", 2) {
        let m = model(seed, 1500, 200, false, true);
        for mode in [Mode::Aligned, Mode::Wide] {
            for fill in FILLS {
                let ctx = format!("seed {seed}, {mode:?}, fill by {fill:?}");
                let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
                let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
                let blocks = only_table_blocks(&*fs.inner, Path::new(DIR));
                assert!(blocks.len() > 30, "{ctx}: only {} blocks", blocks.len());
                assert_eq!(db.cache_usage(), 0, "{ctx}: flush filled the cache");

                let reads = fs.ctl.reads();
                fill_all(&db, &m, &blocks, fill, &ctx);
                assert_eq!(
                    fs.ctl.reads() - reads,
                    blocks.len() as u64,
                    "{ctx}: expected one block read per block (premise)"
                );
                if mode == Mode::Wide {
                    assert_eq!(fs.ctl.oversized(), blocks.len() as u64, "{ctx}: premise");
                } else {
                    assert!(fs.ctl.oversized() > 0, "{ctx}: premise");
                }
                assert_right_sized(db.cache_usage(), &blocks, mode, &ctx);
                assert_hits(&db, &fs, &m, &ctx);
                assert_right_sized(
                    db.cache_usage(),
                    &blocks,
                    mode,
                    &format!("{ctx}, after hits"),
                );
            }
        }
    }
}

/// Requirement 3: an exact-sized read (`SimFs`'s default `read_block`) is
/// cached as is, so the charge is the framed block plus `ENTRY_OVERHEAD`,
/// exactly, for every fill path.
#[test]
fn exact_reads_are_cached_as_is() {
    for seed in seeds("CACHE_SIZED", 2) {
        let m = model(seed, 1500, 200, false, true);
        for fill in FILLS {
            let ctx = format!("seed {seed}, exact SimFs, fill by {fill:?}");
            let fs = SizedFs::new(Arc::new(SimFs::new()), Mode::Forward);
            let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
            let blocks = only_table_blocks(&*fs.inner, Path::new(DIR));
            fill_all(&db, &m, &blocks, fill, &ctx);
            assert_eq!(fs.ctl.oversized(), 0, "{ctx}: premise: exact reads");
            let want: u64 = blocks
                .iter()
                .map(|b| b.len + TRAILER + ENTRY_OVERHEAD)
                .sum();
            assert_eq!(
                db.cache_usage(),
                want,
                "{ctx}: an exact-sized block is charged its framed length plus ENTRY_OVERHEAD"
            );
            assert_hits(&db, &fs, &m, &ctx);
        }
    }
}

/// The same workload on two stores: a full scan, then seeded random gets.
fn churn(db: &Db, m: &cache_sized_util::Model, seed: u64, gets: usize, ctx: &str) {
    let got = db.scan(b"", None, usize::MAX).unwrap();
    assert_eq!(got.len(), m.len(), "{ctx}: scan");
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
            let blocks = only_table_blocks(&*efs.inner, Path::new(DIR));
            let gets = 2 * blocks.len();
            churn(&edb, &m, seed, gets, &format!("seed {seed}, exact"));
            for mode in [Mode::Aligned, Mode::Wide] {
                let ctx = format!("seed {seed}, {mode:?}, capacity {cap}");
                let ofs = SizedFs::new(Arc::new(SimFs::new()), mode);
                let odb = load(ofs.arc(), Path::new(DIR), &m, cap);
                assert_eq!(
                    only_table_blocks(&*ofs.inner, Path::new(DIR)),
                    blocks,
                    "{ctx}: the two stores' tables differ"
                );
                churn(&odb, &m, seed, gets, &ctx);
                assert!(ofs.ctl.oversized() > 0, "{ctx}: premise");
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
/// with a 4096-byte alignment, which returns each block in the aligned
/// buffer of its OS read.
#[test]
fn real_uncached_std_fs_charge_and_capacity() {
    let dir = TempDir::new("real");
    let seed = seeds("CACHE_SIZED", 1)[0];

    // Charge: every block cached by a full scan.
    let ctx = format!("seed {seed}, uncached StdFs, charge");
    let m = model(seed, 1500, 200, false, true);
    let fs = SizedFs::new(uncached_4k(), Mode::Forward);
    let path = dir.0.join("charge");
    let db = load(fs.arc(), &path, &m, 64 * MIB);
    let blocks = only_table_blocks(&*fs.inner, &path);
    fill_all(&db, &m, &blocks, Fill::Scan, &ctx);
    assert!(
        fs.ctl.oversized() > 0 && fs.ctl.max_excess() >= 512,
        "{ctx}: premise: the uncached StdFs returned no oversized buffer"
    );
    let (lo, hi) = right_sized(&blocks);
    let usage = db.cache_usage();
    assert!(
        (lo..=hi).contains(&usage),
        "{ctx}: usage {usage} for {} blocks is not the payloads plus ENTRY_OVERHEAD \
         ({lo}..={hi}); holding the aligned buffers would charge {}",
        blocks.len(),
        held_whole(&blocks, Mode::Aligned)
    );
    assert_hits(&db, &fs, &m, &ctx);
    drop(db);

    // Capacity: against the cached `StdFs`, whose reads are exact.
    let cap = 256 * KIB;
    let ctx = format!("seed {seed}, uncached StdFs, capacity {cap}");
    let m = model(seed, 3500, 100, true, false);
    let efs = SizedFs::new(Arc::new(StdFs), Mode::Forward);
    let epath = dir.0.join("exact");
    let edb = load(efs.arc(), &epath, &m, cap);
    let ufs = SizedFs::new(uncached_4k(), Mode::Forward);
    let upath = dir.0.join("uncached");
    let udb = load(ufs.arc(), &upath, &m, cap);
    let blocks = only_table_blocks(&*efs.inner, &epath);
    assert_eq!(
        only_table_blocks(&*ufs.inner, &upath),
        blocks,
        "{ctx}: tables differ"
    );
    let gets = 2 * blocks.len();
    churn(&edb, &m, seed, gets, &ctx);
    churn(&udb, &m, seed, gets, &ctx);
    assert_eq!(
        efs.ctl.oversized(),
        0,
        "{ctx}: premise: the cached StdFs reads exactly"
    );
    assert!(ufs.ctl.oversized() > 0, "{ctx}: premise");
    assert_same_residency((&edb, &efs), (&udb, &ufs), &blocks, cap, &ctx);
}

/// Requirement 4: a block that fails verification inside an oversized
/// buffer is an error and is not cached, by a get or a scan; once reads
/// are sound again the block is read and cached. The junk around the
/// block never shows in a result (the differential tests compare every
/// value).
#[test]
fn corrupt_block_in_oversized_buffer_is_not_cached() {
    let m = model(7, 1500, 200, false, false);
    for mode in [Mode::Aligned, Mode::Wide] {
        let ctx = format!("{mode:?}");
        let fs = SizedFs::new(Arc::new(SimFs::new()), mode);
        let db = load(fs.arc(), Path::new(DIR), &m, 64 * MIB);
        let blocks = only_table_blocks(&*fs.inner, Path::new(DIR));
        let k = &blocks[blocks.len() / 2].last_key;
        fs.ctl.set_corrupt(true);
        for attempt in 0..3 {
            let r = db.get(k);
            assert!(
                matches!(r, Err(Error::Corruption(_))),
                "{ctx}, attempt {attempt}: get of a corrupt block: {r:?}"
            );
        }
        let r = db.scan(b"", None, usize::MAX);
        assert!(
            matches!(r, Err(Error::Corruption(_))),
            "{ctx}: scan over corrupt blocks: {:?}",
            r.map(|v| v.len())
        );
        assert_eq!(db.cache_usage(), 0, "{ctx}: a corrupt block was cached");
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
