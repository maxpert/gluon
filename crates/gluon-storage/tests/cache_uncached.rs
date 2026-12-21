//! Slice 012 (block cache), acceptance 4: `StdFs::uncached()`.
//!
//! - Reads return the same bytes as `StdFs`, at aligned and unaligned
//!   offsets and lengths, for files written by either; a read past the end
//!   is `UnexpectedEof` on both.
//! - A store on `StdFs::uncached()` gives the same results as one on
//!   `StdFs`, across flushes, compactions and a reopen.
//! - macOS: table files opened or created through `StdFs::uncached()` have
//!   `F_NOCACHE` set on their descriptors, and `StdFs`'s do not. The flag is
//!   read back with `gluon_sys::nocache` (`F_GETFL` reports `FNOCACHE`); the
//!   descriptors are found by scanning `/dev/fd` with `gluon_sys::fd_path`.
//!   Linux (`O_DIRECT` or `posix_fadvise`) is checked for bytes only.
//!
//! Readings: "opens table files with `F_NOCACHE`" and "WAL and manifest
//! stay as they are". Which files count as table files is not specified to
//! the `Fs`; these tests use table names (`{n:016x}.gtb`) for the flag
//! checks and assert nothing about the flag on other names.
//!
//! Files live under `GLUON_CACHE_TMPDIR` if set, else `CARGO_TARGET_TMPDIR`.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use gluon_storage::fs::{Fs, SimRng, StdFs};
use gluon_storage::{Db, Options};

/// A fresh directory for one test; removed again when the test passes.
struct TempDir(PathBuf);

impl TempDir {
    fn new(name: &str) -> TempDir {
        let root = std::env::var_os("GLUON_CACHE_TMPDIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_TARGET_TMPDIR")));
        let p = root.join(format!(
            "gluon-cache_uncached-{name}-{}",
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

fn bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut rng = SimRng::new(seed);
    (0..n).map(|_| rng.next_u64() as u8).collect()
}

/// Writes `data` through `fs` in appends of the given sizes, then syncs.
fn write(fs: &dyn Fs, path: &Path, data: &[u8], chunks: &[usize]) {
    let mut f = fs.create(path).unwrap();
    let mut at = 0;
    let mut i = 0;
    while at < data.len() {
        let n = chunks[i % chunks.len()].min(data.len() - at);
        f.append(&data[at..at + n]).unwrap();
        at += n;
        i += 1;
    }
    f.sync().unwrap();
    assert_eq!(f.len(), data.len() as u64);
}

/// Reads at many offsets and lengths through `fs` and compares with `want`.
fn check_reads(fs: &dyn Fs, path: &Path, want: &[u8], ctx: &str) {
    let f = fs.open(path).unwrap();
    assert_eq!(f.len(), want.len() as u64, "{ctx}: len");
    let n = want.len();
    let mut cases: Vec<(usize, usize)> = vec![
        (0, 0),
        (0, 1),
        (0, n),
        (n, 0),
        (n - 1, 1),
        (1, 4095),
        (0, 4096),
        (4095, 2),
        (4096, 4096),
        (4097, 8191),
        (511, 513),
        (n - 4097, 4097),
    ];
    let mut rng = SimRng::new(n as u64);
    for _ in 0..200 {
        let off = rng.below(n as u64) as usize;
        let len = rng.below((n - off) as u64 + 1) as usize;
        cases.push((off, len));
    }
    for (off, len) in cases.into_iter().filter(|&(o, l)| o + l <= n) {
        let mut buf = vec![0xA5u8; len];
        f.read_exact_at(off as u64, &mut buf)
            .unwrap_or_else(|e| panic!("{ctx}: read {len} at {off}: {e}"));
        assert!(
            buf == want[off..off + len],
            "{ctx}: read {len} at {off} returned other bytes"
        );
    }
    for (off, len) in [(n, 1), (n - 1, 2), (n + 4096, 10), (0, n + 1)] {
        let mut buf = vec![0u8; len];
        let r = f.read_exact_at(off as u64, &mut buf);
        assert_eq!(
            r.map_err(|e| e.kind()).err(),
            Some(io::ErrorKind::UnexpectedEof),
            "{ctx}: read {len} at {off} past the end of {n} B"
        );
    }
    assert!(fs.read_all(path).unwrap() == want, "{ctx}: read_all");
}

/// Files of awkward sizes, written by `StdFs` and read through both, and
/// written by `StdFs::uncached()` and read through both.
#[test]
fn uncached_reads_return_the_same_bytes_as_std() {
    let dir = TempDir::new("bytes");
    let cached: Arc<dyn Fs> = Arc::new(StdFs);
    let uncached = StdFs::uncached();
    for (i, size) in [4097usize, 3 * 4096 + 123, 65536, 200_003]
        .into_iter()
        .enumerate()
    {
        let data = bytes(i as u64, size);
        for (writer, w) in [("std", &cached), ("uncached", &uncached)] {
            for name in [format!("{:016x}.gtb", 10 + i), format!("other-{i}.bin")] {
                let path = dir.0.join(format!("{writer}-{name}"));
                write(&**w, &path, &data, &[1, 4095, 4096, 4097, 10_000, 7]);
                for (reader, r) in [("std", &cached), ("uncached", &uncached)] {
                    let ctx = format!("{size} B {name} written by {writer}, read by {reader}");
                    check_reads(&**r, &path, &data, &ctx);
                }
            }
        }
    }
}

fn opts() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 64 << 10;
        o.wal_segment_bytes = 64 << 10;
        o.block_bytes = 4096;
        o.table_bytes = 128 << 10;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 512 << 10;
        o.level_multiplier = 4;
        o.sync_writes = false;
        o.block_cache_bytes = 256 << 10;
        o
    }
}

/// The same workload on `StdFs` and on `StdFs::uncached()`: identical
/// reads, before and after a reopen.
#[test]
fn store_on_uncached_fs_matches_std() {
    let dir = TempDir::new("store");
    let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    let mut rng = SimRng::new(5);
    let mut ops = Vec::new();
    for _ in 0..6000 {
        let k = format!("key{:05}", rng.below(3000)).into_bytes();
        if rng.chance(1, 8) {
            ops.push((k, None));
        } else {
            let v = bytes(rng.next_u64(), 1 + rng.below(200) as usize);
            ops.push((k, Some(v)));
        }
    }
    for (k, v) in &ops {
        match v {
            Some(v) => model.insert(k.clone(), v.clone()),
            None => model.remove(k),
        };
    }
    let want: Vec<(Vec<u8>, Vec<u8>)> = model.into_iter().collect();

    for (name, fs) in [
        ("std", Arc::new(StdFs) as Arc<dyn Fs>),
        ("uncached", StdFs::uncached()),
    ] {
        let path = dir.0.join(name);
        {
            let db = Db::open(Arc::clone(&fs), &path, opts()).unwrap();
            for (k, v) in &ops {
                match v {
                    Some(v) => db.put(k, v).unwrap(),
                    None => db.delete(k).unwrap(),
                };
            }
            db.flush().unwrap();
            db.compact().unwrap();
            let got = db.scan(b"", None, usize::MAX).unwrap();
            assert!(got == want, "{name}: scan differs from the model");
            for (k, v) in want.iter().step_by(7) {
                assert_eq!(db.get(k).unwrap().as_ref(), Some(v), "{name}: get");
            }
            db.sync_wal().unwrap();
        }
        let db = Db::open(fs, &path, opts()).unwrap();
        let got = db.scan(b"", None, usize::MAX).unwrap();
        assert!(
            got == want,
            "{name}: scan after reopen differs from the model"
        );
        for (k, v) in want.iter().step_by(5) {
            assert_eq!(
                db.get(k).unwrap().as_ref(),
                Some(v),
                "{name}: get after reopen"
            );
        }
    }
}

/// `gluon_sys` reads back what it sets: a fresh descriptor has no
/// `F_NOCACHE`; after `set_nocache(true)` it has; after `false` it has not.
#[cfg(target_os = "macos")]
#[test]
fn gluon_sys_sets_and_reads_back_f_nocache() {
    use std::os::fd::{AsFd, AsRawFd};
    let dir = TempDir::new("sys");
    let path = dir.0.join("probe");
    std::fs::write(&path, b"probe").unwrap();
    let f = std::fs::File::open(&path).unwrap();
    let fd = f.as_raw_fd();
    assert!(!gluon_sys::nocache(fd).unwrap(), "a fresh fd has F_NOCACHE");
    gluon_sys::set_nocache(f.as_fd(), true).unwrap();
    assert!(
        gluon_sys::nocache(fd).unwrap(),
        "set_nocache(true) did not stick"
    );
    gluon_sys::set_nocache(f.as_fd(), false).unwrap();
    assert!(
        !gluon_sys::nocache(fd).unwrap(),
        "set_nocache(false) did not clear"
    );
    assert_eq!(
        gluon_sys::fd_path(fd).unwrap(),
        std::fs::canonicalize(&path).unwrap()
    );
    assert!(gluon_sys::nocache(-1).is_err(), "an fd that is not open");
    assert!(gluon_sys::fd_path(-1).is_err(), "an fd that is not open");
}

/// The `F_NOCACHE` state of every descriptor this process has open on
/// `path`.
#[cfg(target_os = "macos")]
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

/// A table file read or written through `StdFs::uncached()` has
/// `F_NOCACHE` on its descriptor; through `StdFs` it has not.
#[cfg(target_os = "macos")]
#[test]
fn uncached_table_descriptors_have_f_nocache() {
    let dir = TempDir::new("flag");
    let data = bytes(3, 3 * 4096 + 5);

    // Written through `uncached`: the write descriptor has the flag.
    let wpath = dir.0.join("0000000000000021.gtb");
    let uncached = StdFs::uncached();
    let mut w = uncached.create(&wpath).unwrap();
    w.append(&data).unwrap();
    w.sync().unwrap();
    let flags = nocache_of_fds_on(&wpath);
    assert!(
        !flags.is_empty(),
        "no open descriptor found for the file being written"
    );
    assert!(
        flags.iter().all(|&on| on),
        "a table written through StdFs::uncached() lacks F_NOCACHE: {flags:?}"
    );
    drop(w);

    // Read through `uncached`: the read descriptor has the flag.
    let r = uncached.open(&wpath).unwrap();
    let mut buf = vec![0u8; 100];
    r.read_exact_at(4000, &mut buf).unwrap();
    assert!(buf == data[4000..4100]);
    let flags = nocache_of_fds_on(&wpath);
    assert!(
        !flags.is_empty(),
        "no open descriptor found for the file being read"
    );
    assert!(
        flags.iter().all(|&on| on),
        "a table opened through StdFs::uncached() lacks F_NOCACHE: {flags:?}"
    );
    drop(r);

    // `StdFs` keeps the page cache: neither descriptor has the flag.
    let cpath = dir.0.join("0000000000000022.gtb");
    let cached = StdFs;
    let mut w = cached.create(&cpath).unwrap();
    w.append(&data).unwrap();
    w.sync().unwrap();
    let flags = nocache_of_fds_on(&cpath);
    assert!(!flags.is_empty());
    assert!(
        flags.iter().all(|&on| !on),
        "StdFs set F_NOCACHE on a write: {flags:?}"
    );
    drop(w);
    let r = cached.open(&cpath).unwrap();
    let flags = nocache_of_fds_on(&cpath);
    assert!(!flags.is_empty());
    assert!(
        flags.iter().all(|&on| !on),
        "StdFs set F_NOCACHE on a read: {flags:?}"
    );
    drop(r);
}
