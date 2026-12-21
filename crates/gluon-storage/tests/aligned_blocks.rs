//! Slice 015 (aligned uncached reads), block level.
//!
//! - **Acceptance 2, device traffic.** On an uncached `StdFs`, each data
//!   block read (a point read, a seek or a scan step that misses the cache)
//!   issues exactly one OS read, and that read is
//!   `[floor(off, A), ceil(off + framed, A))` into a buffer aligned to `M`,
//!   where `off` and `framed` (payload plus the 16-byte trailer) come from
//!   the table's index. Table open (footer, filter, index) reads are
//!   aligned too.
//! - **Requirement 3.** A cache hit issues no OS read.
//! - **Through `Db` (slice 040 re-baseline):** the engine reads table v2,
//!   and every table read it makes is whole 4 KiB pages (see the section
//!   "Through `Db`" below). The block-level tests above build v1 tables
//!   with the table API and are unchanged.
//! - **Requirement 5.** Results are those of the naive model (a
//!   `BTreeMap`).
//!
//! The seam is `gluon_sys::record_preads` (see `tests/aligned_reads.rs`):
//! the uncached `StdFs` issues its table reads through `gluon_sys::pread`.
//! The alignments are explicit overrides, so the expected reads are exact;
//! one test runs on the detected alignment and checks alignment only.
//!
//! Block handles are parsed from the table file here (footer and index,
//! m0-plan §P3), independently of the engine's parser.
//!
//! Seeds: `GLUON_ALIGNED_SEEDS` (default 4); `GLUON_ALIGNED_SEED` replays
//! one. Failure messages name the seed. Files live under
//! `GLUON_ALIGNED_TMPDIR` if set, else `CARGO_TARGET_TMPDIR`.

#![cfg(any(target_os = "macos", target_os = "linux"))]

mod g3c_util;

use std::collections::BTreeMap;
use std::fs::File;
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::key::{Kind, MAX_SEQ};
use gluon_storage::testing::{Table, TableBuilder, TableOptions, table_path};
use gluon_storage::{Db, Options};
use gluon_sys::{Alignment, Pread, io_alignment, record_preads};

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

fn floor(x: u64, a: u64) -> u64 {
    x / a * a
}

fn ceil(x: u64, a: u64) -> u64 {
    x.div_ceil(a) * a
}

const TRAILER: u64 = 16;

/// One data block as the index names it.
#[derive(Debug, Clone)]
struct Block {
    last_key: Vec<u8>,
    offset: u64,
    /// Payload length; the trailer follows.
    len: u64,
}

impl Block {
    /// The one OS read an uncached read of this block must issue with
    /// offset alignment `a`: `(offset, len)`.
    fn aligned(&self, a: u64) -> (u64, u64) {
        let lo = floor(self.offset, a);
        (lo, ceil(self.offset + self.len + TRAILER, a) - lo)
    }
}

fn varint(b: &[u8], at: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let x = b[*at];
        *at += 1;
        v |= u64::from(x & 0x7F) << shift;
        if x & 0x80 == 0 {
            return v;
        }
        shift += 7;
    }
}

fn le(b: &[u8], at: &mut usize, n: usize) -> u64 {
    let mut v = 0u64;
    for i in 0..n {
        v |= u64::from(b[*at + i]) << (8 * i);
    }
    *at += n;
    v
}

/// The data blocks of the table at `path`, from its footer and index
/// (m0-plan §P3): footer `0x20 index_off`, `0x28 index_len` (payload);
/// index entries `{ varint key_len, key, u64 seq, u64 offset, u32 len }`.
fn blocks(path: &Path) -> Vec<Block> {
    let f = std::fs::read(path).unwrap();
    let footer = &f[f.len() - 64..];
    assert_eq!(&footer[..8], b"GLUONTBL");
    let mut at = 0x20;
    let index_off = le(footer, &mut at, 8) as usize;
    let index_len = le(footer, &mut at, 8) as usize;
    let idx = &f[index_off..index_off + index_len];
    let mut at = 0;
    let mut out = Vec::new();
    while at < idx.len() {
        let klen = varint(idx, &mut at) as usize;
        let key = idx[at..at + klen].to_vec();
        at += klen;
        let _seq = le(idx, &mut at, 8);
        let offset = le(idx, &mut at, 8);
        let len = le(idx, &mut at, 4);
        out.push(Block {
            last_key: key,
            offset,
            len,
        });
    }
    for w in out.windows(2) {
        assert_eq!(w[0].offset + w[0].len + TRAILER, w[1].offset, "index parse");
    }
    out
}

/// The block that holds `key` (keys are unique): the first whose last key
/// is `>= key`.
fn block_of(blocks: &[Block], key: &[u8]) -> usize {
    blocks.partition_point(|b| b.last_key.as_slice() < key)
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

/// The recorded reads, as `(offset, len)`, after checking each buffer.
fn shape(recs: &[Pread], a: Alignment, ctx: &str) -> Vec<(u64, u64)> {
    assert_aligned(recs, a, ctx);
    recs.iter().map(|r| (r.offset, r.len as u64)).collect()
}

fn overrides() -> [Alignment; 3] {
    [
        Alignment {
            offset: 4096,
            memory: 4096,
        },
        Alignment {
            offset: 16384,
            memory: 4096,
        },
        Alignment {
            offset: 65536,
            memory: 16384,
        },
    ]
}

/// Sorted unique keys with values: mostly small, some larger than a
/// block, so blocks span one to several alignment units.
fn model(seed: u64, n: usize) -> BTreeMap<Vec<u8>, Vec<u8>> {
    let mut rng = SimRng::new(seed ^ 0xB10C);
    let mut m = BTreeMap::new();
    while m.len() < n {
        let k = format!("key{:08}", rng.below(1_000_000)).into_bytes();
        let len = if rng.chance(1, 40) {
            5000 + rng.below(8000) as usize
        } else {
            1 + rng.below(200) as usize
        };
        let v: Vec<u8> = (0..len).map(|_| rng.next_u64() as u8).collect();
        m.insert(k, v);
    }
    m
}

fn build(fs: &Arc<dyn Fs>, path: &Path, number: u64, m: &BTreeMap<Vec<u8>, Vec<u8>>) {
    let opts = TableOptions {
        block_bytes: 4096,
        ..TableOptions::default()
    };
    let mut b = TableBuilder::new(fs, path, number, opts).unwrap();
    for (i, (k, v)) in m.iter().enumerate() {
        b.add(k, 1 + i as u64, Kind::Value, v).unwrap();
    }
    b.finish().unwrap();
}

/// Acceptance 2 through the table API: every get, seek and scan step that
/// reads a block issues exactly the one aligned OS read the index implies.
#[test]
fn each_table_block_read_is_one_exact_aligned_os_read() {
    let dir = TempDir::new("table");
    for seed in seeds() {
        for (i, a) in overrides().into_iter().enumerate() {
            let ctx = format!("seed {seed}, {a:?}");
            let fs = StdFs::uncached_with_alignment(a).unwrap();
            let number = 1 + seed * 10 + i as u64;
            let path = table_path(&dir.0, number);
            let m = model(seed, 600);
            build(&fs, &path, number, &m);
            let bl = blocks(&path);
            assert!(bl.len() > 10, "{ctx}: only {} blocks", bl.len());
            let au = a.offset as u64;

            // Open: footer, filter and index reads, all aligned.
            let (t, recs) = record_preads(|| Table::open(&fs, &path, number));
            let t = t.unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
            assert!(!recs.is_empty(), "{ctx}: open issued no recorded OS read");
            assert_aligned(&recs, a, &format!("{ctx}: open"));

            // Point reads: one exact read each (the table has no cache).
            for (k, v) in &m {
                let (got, recs) = record_preads(|| t.get(k, MAX_SEQ));
                let got = got.unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                assert_eq!(
                    got.map(|(_, kind, v)| (kind, v)),
                    Some((Kind::Value, v.clone())),
                    "{ctx}: get {}",
                    String::from_utf8_lossy(k)
                );
                let b = &bl[block_of(&bl, k)];
                assert_eq!(
                    shape(&recs, a, &ctx),
                    vec![b.aligned(au)],
                    "{ctx}: get {} (block at {} + {} + 16)",
                    String::from_utf8_lossy(k),
                    b.offset,
                    b.len
                );
            }

            // Absent keys: no read, or one aligned read.
            for k in [&b"a"[..], b"key00000000x", b"key5", b"zzz"] {
                let (got, recs) = record_preads(|| t.get(k, MAX_SEQ));
                assert_eq!(got.unwrap(), None, "{ctx}: absent key");
                assert!(recs.len() <= 1, "{ctx}: absent key: {recs:?}");
                assert_aligned(&recs, a, &ctx);
            }

            // Seek: one exact read of the block holding the key.
            for (k, _) in m.iter().step_by(37) {
                let mut it = t.iter();
                let (r, recs) = record_preads(|| it.seek(k));
                r.unwrap();
                let b = &bl[block_of(&bl, k)];
                assert_eq!(
                    shape(&recs, a, &ctx),
                    vec![b.aligned(au)],
                    "{ctx}: seek {}",
                    String::from_utf8_lossy(k)
                );
                let e = it.next().unwrap().unwrap();
                assert_eq!(&e.key, k, "{ctx}: seek lands on the key");
            }

            // Full scan: one exact read per block, in order.
            let mut it = t.iter();
            let (got, recs) = record_preads(|| {
                let mut got = Vec::new();
                while let Some(e) = it.next().unwrap() {
                    got.push((e.key, e.value));
                }
                got
            });
            let want: Vec<(Vec<u8>, Vec<u8>)> =
                m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
            assert!(got == want, "{ctx}: scan differs from the model");
            let want_reads: Vec<(u64, u64)> = bl.iter().map(|b| b.aligned(au)).collect();
            assert_eq!(shape(&recs, a, &ctx), want_reads, "{ctx}: scan reads");
        }
    }
}

/// With the detected alignment, every block read is still one OS read,
/// aligned to `io_alignment` of the table file and covering the block.
#[test]
fn detected_alignment_block_reads_are_one_aligned_read_each() {
    let dir = TempDir::new("detected");
    let fs = StdFs::uncached();
    let number = 7;
    let path = table_path(&dir.0, number);
    let m = model(99, 600);
    build(&fs, &path, number, &m);
    let a = io_alignment(File::open(&path).unwrap().as_fd());
    let bl = blocks(&path);
    let t = Table::open(&fs, &path, number).unwrap();
    for (k, v) in m.iter().step_by(3) {
        let (got, recs) = record_preads(|| t.get(k, MAX_SEQ));
        assert_eq!(got.unwrap().map(|(_, _, v)| v).as_ref(), Some(v));
        let ctx = format!("detected {a:?}: get {}", String::from_utf8_lossy(k));
        assert_eq!(recs.len(), 1, "{ctx}: {recs:?}");
        assert_aligned(&recs, a, &ctx);
        let b = &bl[block_of(&bl, k)];
        let r = recs[0];
        assert!(
            r.offset <= b.offset && r.offset + r.len as u64 >= b.offset + b.len + TRAILER,
            "{ctx}: read {r:?} does not cover the block at {} + {} + 16",
            b.offset,
            b.len
        );
        assert!(
            r.offset + 65536 > b.offset
                && (r.offset + r.len as u64) < b.offset + b.len + TRAILER + 65536,
            "{ctx}: read {r:?} reaches more than 64 KiB past the block"
        );
    }
}

// ---------------------------------------------------------------------------
// Through `Db`: the O_DIRECT premise on table v2
//
// Slice 040 re-baseline (maintainer ruling 2). The engine reads table v2,
// whose unit is the 4 KiB page; design 03 §4.3 opens table objects direct
// (`O_DIRECT`, `F_NOCACHE`) and §4.2's `SimQueue` asserts 4 KiB alignment
// of page and length. So every read the engine makes of a table file has
// an offset and a length that are whole 4,096-byte pages: key pages, run
// pages, read-ahead spans, the footer and the filter-and-index read at
// open, and large-value extents (`table2.rs` reads a large extent as whole
// pages too, so they are held to the same rule). The engine's reads are
// logged by a wrapper `Fs` (`g3c_util::IoFs::logging`) over an uncached
// `StdFs`; the OS reads under it are recorded too, and with a 4,096-byte
// alignment they cover exactly the bytes the engine asked for (no read
// grows to an alignment unit).
//
// The v1 tests these replace parsed the v1 index from the footer and
// expected one OS read per v1 block (`[floor(off, A), ceil(off + framed,
// A))`) and a right-sized charge per block; the charge per 4 KiB page is
// `g3c_cache`'s (`per_entry`), and a hit making no read is kept below.

use g3c_util::{TableRead, assert_store_v2_in};

fn db_opts(cache: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 64 << 20;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o.sync_writes = false;
        o.block_cache_bytes = cache;
        o
    }
}

/// Unique keys with every value class at the default `C` = 512: empty,
/// inline (1 to 200 B), run (600 to 13,000 B) and large (70,000 B).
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
        let tables = assert_store_v2_in(&raw, &path, &ctx);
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
    assert_store_v2_in(&raw, &path, "no cache");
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
