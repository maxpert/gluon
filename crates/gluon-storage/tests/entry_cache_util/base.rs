//! The part of the slice 025 helpers that names no slice 025 API, so that
//! it builds on `main` before the entry cache exists: the store's
//! options without the cache fields, batches, values, and the fixed
//! workload whose bytes on disk `entry_cache_baseline.rs` pins with a
//! golden hash and `entry_cache_off.rs` compares with the cache on.
//!
//! `entry_cache_util` re-exports all of it; a test file that must build
//! without the entry cache includes this file alone:
//!
//! ```ignore
//! #[path = "entry_cache_util/base.rs"]
//! mod base;
//! ```

#![allow(dead_code)]

use std::path::Path;
use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, WriteBatch};

pub const DIR: &str = "/db";

pub fn dir() -> &'static Path {
    Path::new(DIR)
}

pub fn open(fs: Arc<dyn Fs>, opts: Options) -> gluon_storage::Result<Db> {
    Db::open(fs, dir(), opts)
}

/// The slice 025 store's options with the entry cache fields at their
/// defaults: 8 MiB of block (page) cache and small sizes, so flushes and
/// compactions happen often. `entry_cache_util::on` adds the share.
///
/// `Options` is `#[non_exhaustive]` (slice 028), so it is built field by
/// field from the default. `block_bytes` is not set: table v2 ignores it
/// (slice 040). `inline_value_max` stays at its default, 512: values above
/// it are run values, and values above 65,536 bytes large values.
pub fn base(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 10;
    o.wal_segment_bytes = 32 << 10;
    o.table_bytes = 16 << 10;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.sync_writes = false;
    o.block_cache_bytes = 8 << 20;
    o.background = mode;
    o.max_imms = 4;
    o.l0_stop_trigger = 24;
    o
}

/// A batch's ops: (key, value or `None` for a delete).
pub type Ops = Vec<(Vec<u8>, Option<Vec<u8>>)>;

pub fn batch_of(ops: &Ops) -> WriteBatch {
    let mut b = WriteBatch::new();
    for (k, v) in ops {
        match v {
            Some(v) => b.put(k, v),
            None => b.delete(k),
        };
    }
    b
}

/// A value of exactly `len` bytes that names its seq-independent tag.
pub fn value(tag: &str, len: usize) -> Vec<u8> {
    let mut v = tag.as_bytes().to_vec();
    v.resize(len.max(v.len()), b'.');
    v
}

// ---------------------------------------------------------------------------
// Bytes on disk (§4.8 "Off means off"; acceptance 2)

/// A fixed workload: puts, deletes, batches, gets (which fill the entry
/// cache when it is on), snapshot reads, scans, flushes, compactions and
/// reopens. Values up to 1,200 bytes: inline and run values.
pub fn workload(opts: Options) -> SimFs {
    let fs = SimFs::new();
    let mut rng = SimRng::new(0x0025_0FF0);
    let mut db = open(Arc::new(fs.clone()), opts.clone()).unwrap();
    for round in 0..3 {
        for i in 0..400u32 {
            let k = format!("key{:03}", rng.below(120)).into_bytes();
            match rng.below(10) {
                0 => {
                    db.delete(&k).unwrap();
                }
                1 => {
                    let ops: Ops = (0..1 + rng.below(4))
                        .map(|j| {
                            let k = format!("key{:03}", rng.below(120)).into_bytes();
                            (k, (j % 3 != 2).then(|| vec![b'b'; 1 + (i as usize % 50)]))
                        })
                        .collect();
                    db.write(&batch_of(&ops), i % 7 == 0).unwrap();
                }
                _ => {
                    let len = rng.below(1200) as usize;
                    db.put(&k, &value(&format!("{round}-{i}"), len)).unwrap();
                }
            }
            if rng.chance(1, 3) {
                let _ = db.get(&k).unwrap();
                let _ = db.get(&k).unwrap();
            }
            if rng.chance(1, 50) {
                let s = db.snapshot();
                let _ = db.get_at(&s, &k).unwrap();
            }
            if rng.chance(1, 80) {
                let _ = db.scan(b"key0", Some(b"key1"), 30).unwrap();
            }
        }
        db.flush().unwrap();
        if round == 1 {
            db.compact().unwrap();
        }
        db.close().unwrap();
        db = open(Arc::new(fs.clone()), opts.clone()).unwrap();
    }
    db.compact_all().unwrap();
    db.close().unwrap();
    fs
}

/// Every file of the store and of its `wal/`, sorted by path: (path,
/// bytes). Subdirectories are listed by their own entries, not read.
pub fn files(fs: &SimFs) -> Vec<(String, Vec<u8>)> {
    let mut out = Vec::new();
    for d in [dir().to_path_buf(), dir().join("wal")] {
        for name in fs.list(&d).unwrap() {
            if name == "wal" || name == "lost" {
                continue;
            }
            let p = d.join(&name);
            out.push((p.display().to_string(), fs.read_all(&p).unwrap()));
        }
    }
    out.sort();
    out
}

/// XXH3-64 (seed `0x025`) over every file's path, length and bytes.
pub fn digest(files: &[(String, Vec<u8>)]) -> u64 {
    let mut h = xxhash_rust::xxh3::Xxh3::with_seed(0x025);
    for (p, b) in files {
        h.update(p.as_bytes());
        h.update(&(b.len() as u64).to_le_bytes());
        h.update(b);
    }
    h.digest()
}
