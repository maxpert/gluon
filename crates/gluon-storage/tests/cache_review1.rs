//! Slice 012, review 1 regression tests (implementer).
//!
//! - **L2.** A scan's iterator must not carry a large block's buffer into
//!   the blocks after it: those are cached and charged at their own size
//!   (payload plus the 16-byte trailer, plus `ENTRY_OVERHEAD`), even when
//!   the large block itself is too big to cache.
//! - **L3.** `StdFs::uncached()` leaves files that are not tables (WAL,
//!   manifest, anything not named `*.gtb`) in the page cache: their
//!   descriptors lack `F_NOCACHE` (macOS).

use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::cache::ENTRY_OVERHEAD;
use gluon_storage::fs::{Fs, ReadableFile, SimFs, WritableFile};
use gluon_storage::{Db, Options};

const DIR: &str = "/db";

// ---------------------------------------------------------------------------
// L2

/// Forwards to a `SimFs` and records the length of every
/// `read_exact_at` on the files it opens.
#[derive(Debug, Clone)]
struct RecordingFs {
    inner: SimFs,
    reads: Arc<Mutex<Vec<usize>>>,
}

#[derive(Debug)]
struct RecordingReader {
    inner: Arc<dyn ReadableFile>,
    reads: Arc<Mutex<Vec<usize>>>,
}

impl ReadableFile for RecordingReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.reads.lock().unwrap().push(buf.len());
        self.inner.read_exact_at(offset, buf)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for RecordingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.inner.create(path)
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(RecordingReader {
            inner: self.inner.open(path)?,
            reads: Arc::clone(&self.reads),
        }))
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

impl RecordingFs {
    /// The read lengths recorded while `f` ran.
    fn during<T>(&self, f: impl FnOnce() -> T) -> (Vec<usize>, T) {
        self.reads.lock().unwrap().clear();
        let r = f();
        (std::mem::take(&mut *self.reads.lock().unwrap()), r)
    }
}

/// Where the data blocks of table `path` end (the footer's `filter_off`):
/// the framed size (payload + 16-byte trailer) of all its data blocks.
fn data_bytes(sim: &SimFs, path: &Path) -> u64 {
    let bytes = sim.read_all(path).unwrap();
    let footer = &bytes[bytes.len() - 64..];
    u64::from_le_bytes(footer[0x10..0x18].try_into().unwrap())
}

fn only_table(sim: &SimFs) -> PathBuf {
    let tables: Vec<String> = sim
        .list(Path::new(DIR))
        .unwrap()
        .into_iter()
        .filter(|n| n.ends_with(".gtb"))
        .collect();
    assert_eq!(tables.len(), 1, "{tables:?}");
    PathBuf::from(DIR).join(&tables[0])
}

/// L2: a value larger than the cache's one shard sits between small
/// blocks. After a scan, every small block is cached (a second scan reads
/// only the large block) and the usage is exactly the small blocks' framed
/// bytes plus `ENTRY_OVERHEAD` each.
#[test]
fn large_uncacheable_block_does_not_spoil_the_blocks_after_it() {
    const CAP: u64 = 256 << 10; // One shard by `shard_count`.
    let sim = SimFs::new();
    let fs = RecordingFs {
        inner: sim.clone(),
        reads: Arc::new(Mutex::new(Vec::new())),
    };
    let opts = {
        let mut o = Options::default();
        o.memtable_bytes = 64 << 20;
        o.wal_segment_bytes = 64 << 20;
        o.block_bytes = 4096;
        o.table_bytes = 8 << 20;
        o.l0_compaction_trigger = 64;
        o.level_base_bytes = 64 << 20;
        o.sync_writes = false;
        o.block_cache_bytes = CAP;
        o
    };
    let db = Db::open(Arc::new(fs.clone()), Path::new(DIR), opts).unwrap();
    let mut want = Vec::new();
    for i in 0..150u32 {
        let (k, v) = (
            format!("a{i:04}"),
            format!("small-a-{i}-{}", "x".repeat(30)),
        );
        want.push((k.into_bytes(), v.into_bytes()));
    }
    // Larger than the shard's whole share: never cached.
    want.push((b"b".to_vec(), vec![0xBB; 300 << 10]));
    for i in 0..300u32 {
        let (k, v) = (
            format!("c{i:04}"),
            format!("small-c-{i}-{}", "y".repeat(30)),
        );
        want.push((k.into_bytes(), v.into_bytes()));
    }
    for (k, v) in &want {
        db.put(k, v).unwrap();
    }
    db.flush().unwrap();
    let table = only_table(&sim);
    assert_eq!(db.cache_usage(), 0);

    let (cold, got) = fs.during(|| db.scan(b"", None, usize::MAX).unwrap());
    assert!(got == want, "first scan differs");
    let big = cold.iter().copied().max().unwrap();
    assert!(big > 300 << 10, "the large block was read: {cold:?}");
    let blocks = cold.len() as u64;
    assert!(blocks > 4, "the small values span several blocks");

    let (warm, got) = fs.during(|| db.scan(b"", None, usize::MAX).unwrap());
    assert!(got == want, "second scan differs");
    assert_eq!(
        warm,
        vec![big],
        "the second scan should read only the uncacheable large block; \
         the small blocks after it were not cached"
    );

    let small_framed = data_bytes(&sim, &table) - big as u64;
    assert_eq!(
        db.cache_usage(),
        small_framed + (blocks - 1) * ENTRY_OVERHEAD,
        "usage is not the small blocks' framed bytes plus the overhead"
    );
}

// ---------------------------------------------------------------------------
// L3 (macOS)

#[cfg(target_os = "macos")]
mod l3 {
    use super::*;
    use gluon_storage::fs::StdFs;

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> TempDir {
            let root = std::env::var_os("GLUON_CACHE_TMPDIR")
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
            let p = root.join(format!("gluon-cache_review1-{name}-{}", std::process::id()));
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

    /// The `F_NOCACHE` state of every descriptor this process has open on
    /// `path`.
    fn nocache_of_fds_on(path: &Path) -> Vec<bool> {
        let want = std::fs::canonicalize(path).unwrap();
        let fds: Vec<i32> = std::fs::read_dir("/dev/fd")
            .unwrap()
            .filter_map(|e| e.ok()?.file_name().to_str()?.parse().ok())
            .collect();
        fds.into_iter()
            .filter(|&fd| gluon_sys::fd_path(fd).is_ok_and(|p| p == want))
            .map(|fd| gluon_sys::nocache(fd).unwrap())
            .collect()
    }

    /// Files that are not tables, created and opened through
    /// `StdFs::uncached()`, keep the page cache.
    #[test]
    fn uncached_fs_leaves_other_files_cached() {
        let dir = TempDir::new("names");
        let fs = StdFs::uncached();
        for name in [
            "0000000000000001.log",
            "MANIFEST-0000000000000002",
            "CURRENT",
            "0000000000000003.gtb.tmp",
            "gtb",
        ] {
            let path = dir.0.join(name);
            let mut w = fs.create(&path).unwrap();
            w.append(b"bytes").unwrap();
            w.sync().unwrap();
            let flags = nocache_of_fds_on(&path);
            assert!(!flags.is_empty(), "{name}: no descriptor found");
            assert!(
                flags.iter().all(|&on| !on),
                "{name}: written with F_NOCACHE: {flags:?}"
            );
            drop(w);
            let r = fs.open(&path).unwrap();
            let flags = nocache_of_fds_on(&path);
            assert!(!flags.is_empty(), "{name}: no descriptor found");
            assert!(
                flags.iter().all(|&on| !on),
                "{name}: opened with F_NOCACHE: {flags:?}"
            );
            drop(r);
        }
    }

    /// A store on `StdFs::uncached()`: its WAL segment and manifest
    /// descriptors lack `F_NOCACHE`; its table descriptors have it.
    #[test]
    fn store_on_uncached_fs_keeps_wal_and_manifest_cached() {
        let dir = TempDir::new("store");
        let path = dir.0.join("db");
        let db = Db::open(StdFs::uncached(), &path, Options::default()).unwrap();
        for i in 0..100u32 {
            db.put(format!("k{i:04}").as_bytes(), b"value").unwrap();
        }
        db.flush().unwrap();
        db.put(b"after", b"flush").unwrap();

        let names = |d: &Path| -> Vec<PathBuf> {
            let mut v: Vec<PathBuf> = std::fs::read_dir(d)
                .unwrap()
                .map(|e| e.unwrap().path())
                .filter(|p| p.is_file())
                .collect();
            v.sort();
            v
        };
        let wal: Vec<PathBuf> = names(&path.join("wal"))
            .into_iter()
            .filter(|p| p.extension().is_some_and(|e| e == "log"))
            .collect();
        let top = names(&path);
        let manifests: Vec<&PathBuf> = top
            .iter()
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("MANIFEST-"))
            })
            .collect();
        let tables: Vec<&PathBuf> = top
            .iter()
            .filter(|p| p.extension().is_some_and(|e| e == "gtb"))
            .collect();
        assert!(!tables.is_empty(), "the flush wrote a table");

        let mut wal_fds = 0;
        for p in &wal {
            let flags = nocache_of_fds_on(p);
            wal_fds += flags.len();
            assert!(
                flags.iter().all(|&on| !on),
                "WAL {} has F_NOCACHE: {flags:?}",
                p.display()
            );
        }
        assert!(wal_fds > 0, "no open WAL descriptor found");
        let mut manifest_fds = 0;
        for p in &manifests {
            let flags = nocache_of_fds_on(p);
            manifest_fds += flags.len();
            assert!(
                flags.iter().all(|&on| !on),
                "manifest {} has F_NOCACHE: {flags:?}",
                p.display()
            );
        }
        assert!(manifest_fds > 0, "no open manifest descriptor found");
        for p in &tables {
            let flags = nocache_of_fds_on(p);
            assert!(!flags.is_empty(), "table {} not open", p.display());
            assert!(
                flags.iter().all(|&on| on),
                "table {} lacks F_NOCACHE: {flags:?}",
                p.display()
            );
        }
        drop(db);
    }
}
