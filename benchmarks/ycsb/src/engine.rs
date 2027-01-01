//! Gluon and RocksDB, with the same calls and the same settings.
use crate::rocks;
use crate::rows::Key;
use gluon_bench::counting_fs::{CountingFs, thread_read_counts};
use gluon_storage::{Codec, Db, IterOptions, Options, WriteBatch, fs::StdFs};
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// One thread's way to a store.
pub trait Session {
    fn get(&mut self, k: &[u8], f: impl FnOnce(&[u8]));
    /// At most `limit` rows from `k` on, one step for each row.
    fn scan(&mut self, k: &[u8], limit: usize, f: &mut impl FnMut(&[u8], &[u8]));
    fn put(&mut self, k: &[u8], v: &[u8]);
    /// Read calls and bytes of this thread so far.
    fn reads(&self) -> (u64, u64);
}
pub trait Engine: Sync {
    type S<'a>: Session
    where
        Self: 'a;
    fn session(&self) -> Self::S<'_>;
    fn put_all(&self, rows: &[(Key, &[u8])]);
    /// Writes the memtable to a table and waits until no background work is left.
    fn settle(&self);
    fn full_merge(&self);
    /// Rows of each level that is in use, with older versions.
    fn levels(&self) -> Vec<u64>;
    /// Bytes written to files so far.
    fn written(&self) -> u64;
    /// Stops if the store does not compress as it should.
    fn check_codec(&self);
    fn end(self);
}
pub struct Gluon {
    db: Db,
    fs: CountingFs,
    /// The compression that the store must report.
    codec: &'static str,
}
pub struct GluonSession<'a>(&'a Db);
impl Session for GluonSession<'_> {
    #[inline]
    fn get(&mut self, k: &[u8], f: impl FnOnce(&[u8])) {
        if let Some(v) = self.0.get_pinned(k).unwrap() {
            f(&v)
        }
    }
    #[inline]
    fn scan(&mut self, k: &[u8], limit: usize, f: &mut impl FnMut(&[u8], &[u8])) {
        let mut it = self.0.iter(IterOptions::default().lower_bound(k)).unwrap();
        it.seek_to_first().unwrap();
        // As the RocksDB binding of YCSB: also after the last row it goes on by one.
        for _ in 0..limit {
            if !it.valid() {
                break;
            }
            f(it.key().unwrap(), it.value().unwrap());
            it.next().unwrap();
        }
    }
    #[inline]
    fn put(&mut self, k: &[u8], v: &[u8]) {
        self.0.put(k, v).unwrap();
    }
    fn reads(&self) -> (u64, u64) {
        thread_read_counts()
    }
}
impl Engine for Gluon {
    fn check_codec(&self) {
        assert_eq!(
            format!("{:?}", self.db.compression_mode()),
            self.codec,
            "compression"
        );
    }
    type S<'a> = GluonSession<'a>;
    fn session(&self) -> GluonSession<'_> {
        GluonSession(&self.db)
    }
    fn put_all(&self, rows: &[(Key, &[u8])]) {
        let mut b = WriteBatch::new();
        for (k, v) in rows {
            b.put(k, v);
        }
        self.db.write(&b, false).unwrap();
    }
    fn settle(&self) {
        self.db.flush().unwrap();
        let t = Instant::now();
        while self.db.shape().imms > 0 || self.db.stats().compaction_backlog_bytes > 0 {
            assert!(
                t.elapsed().as_secs() < 3600,
                "not idle: {:?}",
                self.db.shape()
            );
            std::thread::sleep(Duration::from_millis(2));
        }
    }
    fn full_merge(&self) {
        self.db.compact_all().unwrap();
    }
    fn levels(&self) -> Vec<u64> {
        self.db
            .shape()
            .entries
            .iter()
            .copied()
            .filter(|&r| r > 0)
            .collect()
    }
    fn written(&self) -> u64 {
        self.fs.counts().write_bytes
    }
    fn end(self) {
        self.db.close().unwrap();
    }
}
/// RocksDB, and the compression that its tables must name.
pub struct Rocks {
    store: rocks::Store,
    codec: &'static str,
}
pub struct RocksSession<'a>(&'a rocks::Store, rocks::Reader<'a>);
impl Session for RocksSession<'_> {
    #[inline]
    fn get(&mut self, k: &[u8], f: impl FnOnce(&[u8])) {
        if let Some(v) = self.1.get(k) {
            f(v)
        }
    }
    #[inline]
    fn scan(&mut self, k: &[u8], limit: usize, f: &mut impl FnMut(&[u8], &[u8])) {
        self.1.scan(k, limit, f)
    }
    #[inline]
    fn put(&mut self, k: &[u8], v: &[u8]) {
        self.0.put(k, v)
    }
    fn reads(&self) -> (u64, u64) {
        rocks::thread_reads()
    }
}
impl Engine for Rocks {
    fn check_codec(&self) {
        assert_eq!(self.store.compression(), self.codec, "compression");
    }
    type S<'a> = RocksSession<'a>;
    fn session(&self) -> RocksSession<'_> {
        RocksSession(&self.store, self.store.reader())
    }
    fn put_all(&self, rows: &[(Key, &[u8])]) {
        let (k, v): (Vec<&[u8]>, Vec<&[u8]>) = rows.iter().map(|(k, v)| (&**k, *v)).unzip();
        self.store.put_all(&k, &v);
    }
    fn settle(&self) {
        self.store.flush();
        self.store.wait();
    }
    fn full_merge(&self) {
        // When the merge ends in a level that is then over its size, RocksDB moves a part of it one level down by
        // itself; the next merge brings all rows there.
        for _ in 0..3 {
            self.store.compact();
            self.store.wait();
            if self.levels().len() == 1 {
                break;
            }
        }
    }
    fn levels(&self) -> Vec<u64> {
        self.store.levels()
    }
    fn written(&self) -> u64 {
        rocks::written()
    }
    fn end(self) {
        self.store.close();
    }
}
/// Bytes of memtable, table and first level, and the number of background threads.
pub struct Sizes {
    memtable: u64,
    table: u64,
    base: u64,
    threads: u8,
}
impl Sizes {
    /// From "64,64,256,4": the first three in MiB.
    pub fn parse(text: &str) -> Sizes {
        let v: Vec<u64> = text.split(',').map(|x| x.parse().unwrap()).collect();
        Sizes {
            memtable: v[0] << 20,
            table: v[1] << 20,
            base: v[2] << 20,
            threads: v[3] as u8,
        }
    }
}
/// No cache. What is not named here is the engine's default.
pub fn open_gluon(compress: bool, dir: &str, s: &Sizes) -> Gluon {
    let mut o = Options::default();
    o.memtable_bytes = s.memtable as usize;
    o.table_bytes = s.table;
    o.level_base_bytes = s.base;
    o.compaction_threads = s.threads;
    o.compression.threads = s.threads;
    if !compress {
        o.compression.codec = Codec::None; // Also that of the last level, which follows it.
    }
    o.memory_budget = 6 << 30;
    o.block_cache_bytes = 0;
    o.entry_cache_share = 0;
    o.reserve_bytes = Some(0);
    let fs = CountingFs::new(StdFs::uncached());
    let db = Db::open(Arc::new(fs.clone()), Path::new(dir), o).unwrap();
    Gluon {
        db,
        fs,
        codec: if compress { "Dictionaries" } else { "Off" },
    }
}
/// No cache. The form of the tables is the best one for reads of single rows that we found: every key
/// whole in its block, values apart from the keys, for ZSTD also the interpolating search of the index.
pub fn open_rocks(codec: &str, dir: &str, s: &Sizes) -> Rocks {
    let (number, name) = match codec {
        "plain" => (0, ";;"),
        "lz4" => (1, "BuiltinV2;04;"),
        "zstd" => (2, "BuiltinV2;07;"),
        _ => panic!("codec {codec}"),
    };
    let store = rocks::Store::open(
        dir,
        &rocks::Config {
            codec: number,
            interpolate: (codec == "zstd") as i32,
            threads: s.threads as i32,
            memtable: s.memtable,
            table: s.table,
            base: s.base,
        },
    );
    Rocks { store, codec: name }
}
