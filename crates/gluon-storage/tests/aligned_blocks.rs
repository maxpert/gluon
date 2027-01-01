//! Aligned uncached reads, through `Db`: every table read the engine makes is whole
//! 4 KiB pages (see below), a cache hit issues no OS read, and the results are those of
//! the naive model (a `BTreeMap`).
//!
//! The seam is `gluon_sys::record_preads` (see `tests/aligned_reads.rs`):
//! the uncached `StdFs` issues its table reads through `gluon_sys::pread`.
//! The alignments are explicit overrides, so the expected reads are exact.
//!
//! Seeds: `GLUON_ALIGNED_SEEDS` (default 4); `GLUON_ALIGNED_SEED` replays
//! one. Failure messages name the seed. Files live under
//! `GLUON_ALIGNED_TMPDIR` if set, else `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

mod g3c_util;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, Options};
use gluon_sys::{Alignment, Pread, record_preads};

struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_ALIGNED_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!(
            "gluon-aligned_blocks-{name}-{}",
            std::process::id()
        ));
        if p.exists() {
            std::fs::remove_dir_all(&p).unwrap();
        }
        std::fs::create_dir_all(&p).unwrap();
        TempDir(p)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if !std::thread::panicking() {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
}

fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_ALIGNED_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_ALIGNED_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(4u64);
    (0..n).collect()
}

/// Every recorded read is aligned: offset and length to `a.offset`,
/// buffer to `a.memory`.
fn assert_aligned(recs: &[Pread], a: Alignment, ctx: &str) {
    for r in recs {
        assert!(
            r.offset % a.offset as u64 == 0 && r.len % a.offset == 0 && r.addr % a.memory == 0,
            "{ctx}: unaligned OS read {r:?} for {a:?}; all reads: {recs:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// Through `Db`: the O_DIRECT premise on tables
//
// The unit of the engine's table format is the 4 KiB page, and table objects are opened direct
// (`O_DIRECT`, `F_NOCACHE`), which needs 4 KiB alignment of offset and length. So every read the
// engine makes of a table file has an offset and a length that are whole 4,096-byte pages: frames,
// read-ahead spans, and the footer and the filter-and-index read at open. The engine's reads are logged by a wrapper `Fs` (`g3c_util::IoFs::logging`)
// over an uncached `StdFs`; the OS reads under it are recorded too, and with a 4,096-byte alignment
// they cover exactly the bytes the engine asked for (no read grows to an alignment unit).
//
// The charge per cached 4 KiB page is tested in `frame_get.rs` and `frame_memory_read.rs`; that a
// cache hit makes no read is tested below.

use g3c_util::{TableRead, assert_store_in};

fn db_opts(cache: u64) -> Options {
    {
        let mut o = Options::plain();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o
    }
}

/// Unique keys with values of every size: empty,
/// short (1 to 200 B), long (600 to 13,000 B) and cut into pieces (70,000 B).
fn db_model(seed: u64, n: usize) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut rng = SimRng::new(seed ^ 0x040A);
    let mut m = BTreeMap::new();
    while m.len() < n {
        let k = format!("k{:07}", rng.below(10_000_000)).into_bytes();
        let len = if rng.chance(1, 80) {
            70_000
        } else if rng.chance(1, 15) {
            600 + rng.below(12_400) as usize
        } else if rng.chance(1, 50) {
            0
        } else {
            1 + rng.below(200) as usize
        };
        let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        m.insert(k, v);
    }
    m
}

/// Loads `m` into a store at `path` and flushes it to one table.
fn load(fs: &Arc<dyn Fs>, path: &Path, m: &BTreeMap<Vec<u8>, Vec<u8>>, cache: u64) -> Db {
    let db = Db::open(Arc::clone(fs), path, db_opts(cache)).unwrap();
    for (k, v) in m {
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    db
}

/// Every logged table read is whole 4 KiB pages, at a page offset.
fn assert_pages(log: &[TableRead], ctx: &str) {
    for r in log {
        assert!(
            r.len > 0 && r.offset.is_multiple_of(4096) && r.len.is_multiple_of(4096),
            "{ctx}: the engine read a table at offset {} for {} bytes ({}): not whole \
             4 KiB pages; {} table reads, the first: {:?}",
            r.offset,
            r.len,
            if r.block {
                "read_block"
            } else {
                "read_exact_at"
            },
            log.len(),
            &log[..log.len().min(8)]
        );
    }
}

/// The bytes `log` asked for.
fn asked(log: &[TableRead]) -> u64 {
    log.iter().map(|r| r.len).sum()
}

/// With a 4,096-byte alignment the OS reads are aligned and cover exactly
/// the bytes the engine asked for.
fn assert_os_matches(recs: &[Pread], log: &[TableRead], a: Alignment, ctx: &str) {
    assert_aligned(recs, a, ctx);
    let os: u64 = recs.iter().map(|r| r.len as u64).sum();
    assert_eq!(
        os,
        asked(log),
        "{ctx}: the OS read {os} bytes for {} bytes of page reads ({} OS reads, {} engine \
         reads): a read grew past its pages",
        asked(log),
        recs.len(),
        log.len()
    );
}

/// Every table read of a store on an uncached `StdFs` (4,096-byte
/// alignment) is whole 4 KiB pages: flush, compaction, open, cold `get`,
/// `multi_get`, scans and seeks. The OS reads cover exactly those bytes,
/// and a cache hit (a value not large) reads nothing.
#[test]
fn db_table_reads_are_whole_aligned_pages() {
    let dir = TempDir::new("db");
    let a = Alignment {
        offset: 4096,
        memory: 4096,
    };
    for seed in seeds() {
        let ctx = format!("seed {seed} (replay with GLUON_ALIGNED_SEED={seed})");
        let raw = StdFs::uncached_with_alignment(a).unwrap();
        let io = g3c_util::IoFs::logging(Arc::clone(&raw));
        let fs = io.arc();
        let path = dir.0.join(format!("db-{seed}"));
        let mut m = db_model(seed, 1500);
        let db = load(&fs, &path, &m, 8 << 20);
        // A second flush overwriting a third of the keys, then a
        // compaction of both tables.
        let mut rng = SimRng::new(seed ^ 0x0C0B);
        let keys: Vec<Vec<u8>> = m.keys().cloned().collect();
        for k in keys.iter().step_by(3) {
            let v: Vec<u8> = (0..1 + rng.below(900))
                .map(|_| rng.next_u64() as u8)
                .collect();
            db.put(k, &v).unwrap();
            m.insert(k.clone(), v);
        }
        db.flush().unwrap();
        db.compact().unwrap();
        let tables = assert_store_in(&raw, &path, &ctx);
        assert!(!tables.is_empty(), "{ctx}: no table");
        let large = m.values().filter(|v| v.len() > 65_536).count();
        assert!(large > 0, "{ctx}: fixture: a large value");
        let log = io.take_log();
        assert!(!log.is_empty(), "{ctx}: the compaction read nothing");
        assert_pages(&log, &format!("{ctx}: flush and compaction"));

        // Cold gets of every key.
        let (_, recs) = record_preads(|| {
            for (k, v) in &m {
                assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: cold get");
            }
        });
        let log = io.take_log();
        assert!(!log.is_empty(), "{ctx}: cold gets read nothing");
        assert_pages(&log, &format!("{ctx}: cold gets"));
        assert_os_matches(&recs, &log, a, &format!("{ctx}: cold gets"));

        // Warm gets of values that are not large: no read at all.
        let (_, recs) = record_preads(|| {
            for (k, v) in m.iter().filter(|(_, v)| v.len() <= 65_536) {
                assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{ctx}: warm get");
            }
        });
        let log = io.take_log();
        assert!(
            log.is_empty() && recs.is_empty(),
            "{ctx}: cache hits read tables: {} engine reads, {} OS reads",
            log.len(),
            recs.len()
        );

        // Reopen (the cache starts empty): open and multi_get.
        drop(db);
        let db = Db::open(Arc::clone(&fs), &path, db_opts(8 << 20)).unwrap();
        let log = io.take_log();
        assert_pages(&log, &format!("{ctx}: reopen"));
        let (_, recs) = record_preads(|| {
            for chunk in keys.chunks(97) {
                let refs: Vec<&[u8]> = chunk.iter().map(Vec::as_slice).collect();
                let got = db.multi_get(&refs).unwrap();
                for (k, g) in chunk.iter().zip(&got) {
                    assert_eq!(g.as_ref(), m.get(k), "{ctx}: multi_get");
                }
            }
        });
        let log = io.take_log();
        assert!(!log.is_empty(), "{ctx}: multi_get read nothing");
        assert_pages(&log, &format!("{ctx}: multi_get"));
        assert_os_matches(&recs, &log, a, &format!("{ctx}: multi_get"));
        drop(db);

        // A cold full scan.
        let db = Db::open(Arc::clone(&fs), &path, db_opts(8 << 20)).unwrap();
        assert_pages(&io.take_log(), &format!("{ctx}: reopen"));
        let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let (got, recs) = record_preads(|| db.scan(b"", None, usize::MAX).unwrap());
        assert!(got == want, "{ctx}: scan differs from the model");
        let log = io.take_log();
        assert!(!log.is_empty(), "{ctx}: a cold scan read nothing");
        assert_pages(&log, &format!("{ctx}: cold scan"));
        assert_os_matches(&recs, &log, a, &format!("{ctx}: cold scan"));
        drop(db);

        // Cold seeks: short scans from every 41st key.
        let db = Db::open(Arc::clone(&fs), &path, db_opts(8 << 20)).unwrap();
        assert_pages(&io.take_log(), &format!("{ctx}: reopen"));
        let (_, recs) = record_preads(|| {
            for k in keys.iter().step_by(41) {
                let got = db.scan(k, None, 5).unwrap();
                let want: Vec<(Vec<u8>, Vec<u8>)> = m
                    .range(k.clone()..)
                    .take(5)
                    .map(|(k, v)| (k.clone(), v.clone()))
                    .collect();
                assert!(got == want, "{ctx}: seek to {}", String::from_utf8_lossy(k));
            }
        });
        let log = io.take_log();
        assert!(!log.is_empty(), "{ctx}: seeks read nothing");
        assert_pages(&log, &format!("{ctx}: seeks"));
        assert_os_matches(&recs, &log, a, &format!("{ctx}: seeks"));
    }
}

/// Without a cache, every get of a present key reads whole 4 KiB pages,
/// however often it repeats; with a 16 KiB alignment the OS reads under
/// them are aligned to 16 KiB.
#[test]
fn db_without_cache_reads_whole_pages_per_get() {
    let dir = TempDir::new("nocache");
    let a = Alignment {
        offset: 16384,
        memory: 16384,
    };
    let raw = StdFs::uncached_with_alignment(a).unwrap();
    let io = g3c_util::IoFs::logging(Arc::clone(&raw));
    let fs = io.arc();
    let path = dir.0.join("db");
    let m = db_model(5, 800);
    let db = load(&fs, &path, &m, 0);
    assert_store_in(&raw, &path, "no cache");
    io.take_log();
    for (k, v) in m.iter().step_by(7) {
        for round in 0..2 {
            let ctx = format!("get {} round {round}", String::from_utf8_lossy(k));
            let (got, recs) = record_preads(|| db.get(k));
            assert_eq!(got.unwrap().as_ref(), Some(v), "{ctx}");
            let log = io.take_log();
            assert!(!log.is_empty(), "{ctx}: no table read with the cache off");
            assert_pages(&log, &ctx);
            assert!(!recs.is_empty(), "{ctx}: no OS read");
            assert_aligned(&recs, a, &ctx);
        }
    }
    assert_eq!(db.cache_usage(), 0);
}
