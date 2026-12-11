//! Slice 015 (aligned uncached reads), block level.
//!
//! - **Acceptance 2, device traffic.** On an uncached `StdFs`, each data
//!   block read (a point read, a seek or a scan step that misses the cache)
//!   issues exactly one OS read, and that read is
//!   `[floor(off, A), ceil(off + framed, A))` into a buffer aligned to `M`,
//!   where `off` and `framed` (payload plus the 16-byte trailer) come from
//!   the table's index. Table open (footer, filter, index) reads are
//!   aligned too.
//! - **Requirement 3.** A cache hit issues no OS read. The cache charges a
//!   block its right-sized length plus `ENTRY_OVERHEAD` (amended by slice
//!   021: the cache no longer holds the aligned read buffer).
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

use std::collections::BTreeMap;
use std::fs::File;
use std::os::fd::AsFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::cache::ENTRY_OVERHEAD;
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

fn db_opts(cache: u64) -> Options {
    {
        let mut o = Options::default();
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

fn only_table(dir: &Path) -> PathBuf {
    let tables: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "gtb"))
        .collect();
    assert_eq!(tables.len(), 1, "{tables:?}");
    tables.into_iter().next().unwrap()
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

/// Acceptance 2 and requirement 3 through `Db`: a miss is one exact
/// aligned read, a hit is none, and the cache charges the aligned buffer.
#[test]
fn db_miss_is_one_aligned_read_hit_is_none_and_charge_is_aligned_size() {
    let dir = TempDir::new("db");
    for seed in seeds() {
        let a = Alignment {
            offset: 4096,
            memory: 4096,
        };
        let au = a.offset as u64;
        let ctx = format!("seed {seed}");
        let fs = StdFs::uncached_with_alignment(a).unwrap();
        let path = dir.0.join(format!("db-{seed}"));
        let mut m = BTreeMap::new();
        let mut rng = SimRng::new(seed);
        while m.len() < 2500 {
            let k = format!("k{:07}", rng.below(10_000_000)).into_bytes();
            let v: Vec<u8> = (0..100).map(|_| rng.next_u64() as u8).collect();
            m.insert(k, v);
        }
        let db = load(&fs, &path, &m, 8 << 20);
        let bl = blocks(&only_table(&path));
        assert!(bl.len() > 20, "{ctx}: {} blocks", bl.len());
        assert_eq!(db.cache_usage(), 0, "{ctx}: flush filled the cache");

        // Cold get: one exact read. Again: none. Charge: aligned size.
        let keys: Vec<&Vec<u8>> = m.keys().collect();
        let k = keys[keys.len() / 2];
        let first = block_of(&bl, k);
        let (got, recs) = record_preads(|| db.get(k));
        assert_eq!(got.unwrap().as_ref(), m.get(k), "{ctx}: cold get");
        assert_eq!(
            shape(&recs, a, &ctx),
            vec![bl[first].aligned(au)],
            "{ctx}: cold get"
        );
        for _ in 0..3 {
            let (got, recs) = record_preads(|| db.get(k));
            assert_eq!(got.unwrap().as_ref(), m.get(k), "{ctx}: warm get");
            assert!(
                recs.is_empty(),
                "{ctx}: a cache hit issued OS reads: {recs:?}"
            );
        }
        // Slice 021 amended this: the cache holds the block right-sized
        // (its payload, or the framed block), not the aligned read buffer.
        let one = bl[first].len;
        let u = db.cache_usage();
        assert!(
            (one + ENTRY_OVERHEAD..=one + TRAILER + ENTRY_OVERHEAD).contains(&u),
            "{ctx}: one cached block is charged {u}, not its right-sized payload ({one} B, +{TRAILER} B trailer at most) plus ENTRY_OVERHEAD"
        );

        // Cold scan: one exact read per block not yet cached, in order.
        let (got, recs) = record_preads(|| db.scan(b"", None, usize::MAX));
        let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert!(got.unwrap() == want, "{ctx}: scan differs from the model");
        let want_reads: Vec<(u64, u64)> = bl
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != first)
            .map(|(_, b)| b.aligned(au))
            .collect();
        assert_eq!(shape(&recs, a, &ctx), want_reads, "{ctx}: cold scan reads");
        let total = db.cache_usage();
        let lo: u64 = bl.iter().map(|b| b.len + ENTRY_OVERHEAD).sum();
        let hi: u64 = bl.iter().map(|b| b.len + TRAILER + ENTRY_OVERHEAD).sum();
        assert!(
            (lo..=hi).contains(&total),
            "{ctx}: usage {total} is not the blocks' right-sized lengths plus ENTRY_OVERHEAD each ({lo}..={hi})"
        );

        // Warm scan and gets: no OS read at all, usage unchanged.
        let (got, recs) = record_preads(|| db.scan(b"", None, usize::MAX));
        assert!(got.unwrap() == want, "{ctx}: warm scan differs");
        assert!(
            recs.is_empty(),
            "{ctx}: warm scan issued OS reads: {recs:?}"
        );
        let (_, recs) = record_preads(|| {
            for k in keys.iter().step_by(11) {
                assert_eq!(db.get(k).unwrap().as_ref(), m.get(*k), "{ctx}: warm get");
            }
        });
        assert!(
            recs.is_empty(),
            "{ctx}: warm gets issued OS reads: {recs:?}"
        );
        assert_eq!(db.cache_usage(), total, "{ctx}: usage after hits");
        drop(db);

        // Reopen: the cache starts empty; a get is one exact read again.
        let db = Db::open(Arc::clone(&fs), &path, db_opts(8 << 20)).unwrap();
        let (got, recs) = record_preads(|| db.get(k));
        assert_eq!(got.unwrap().as_ref(), m.get(k), "{ctx}: get after reopen");
        assert_eq!(
            shape(&recs, a, &ctx),
            vec![bl[first].aligned(au)],
            "{ctx}: get after reopen"
        );
    }
}

/// Without a cache, every get of a present key is exactly one aligned
/// OS read, however often it repeats.
#[test]
fn db_without_cache_reads_once_per_get() {
    let dir = TempDir::new("nocache");
    let a = Alignment {
        offset: 16384,
        memory: 16384,
    };
    let au = a.offset as u64;
    let fs = StdFs::uncached_with_alignment(a).unwrap();
    let path = dir.0.join("db");
    let m = model(5, 800);
    let db = load(&fs, &path, &m, 0);
    let bl = blocks(&only_table(&path));
    for (k, v) in m.iter().step_by(7) {
        for round in 0..2 {
            let (got, recs) = record_preads(|| db.get(k));
            let ctx = format!("get {} round {round}", String::from_utf8_lossy(k));
            assert_eq!(got.unwrap().as_ref(), Some(v), "{ctx}");
            assert_eq!(
                shape(&recs, a, &ctx),
                vec![bl[block_of(&bl, k)].aligned(au)],
                "{ctx}"
            );
        }
    }
    assert_eq!(db.cache_usage(), 0);
}
