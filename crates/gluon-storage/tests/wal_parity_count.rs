//! Slice 014 (WAL parity), acceptance 2 and requirements 1, 3 and 4, with a
//! counting `Fs` over `SimFs`.
//!
//! The wrapper counts, per file, the **OS writes**: a `flush` or `sync`
//! called while bytes appended through it are not yet handed over. One OS
//! write is one `write(2)` of the buffered bytes in `StdFs`. It also counts
//! syncs and every directory operation, and can make the next flush of a
//! WAL segment fail.
//!
//! - Every unsynced `Db::put`, `Db::delete` and `Db::write` issues exactly
//!   one OS write, to the WAL segment, and leaves nothing in the process;
//!   no sync and no other file operation.
//! - A synced write issues one OS write and one sync.
//! - `WalWriter::append` hands its record to the OS before it returns
//!   (one OS write), so a process crash keeps it.
//! - A failed WAL flush fails the write, which is never published, and
//!   poisons the store.

use std::collections::BTreeMap;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use gluon_storage::fs::{CrashKind, Fs, ReadableFile, SimFs, SimRng, WritableFile};
use gluon_storage::wal::{self, WalWriter};
use gluon_storage::{Db, Error, Options, WriteBatch};

const DIR: &str = "/db";

// ---------------------------------------------------------------------------
// The counting file system

#[derive(Debug, Default, Clone, PartialEq, Eq)]
struct FileCounts {
    appends: u64,
    flushes: u64,
    syncs: u64,
    /// Flushes and syncs that found bytes not yet handed over.
    os_writes: u64,
    /// Bytes appended through the wrapper and not yet handed over.
    in_process: u64,
}

#[derive(Debug, Default)]
struct Counts {
    files: BTreeMap<PathBuf, FileCounts>,
    /// Creates, renames, removes and directory syncs, in order.
    dir_ops: Vec<String>,
    /// Fail the next flush of a WAL segment (`wal/*.log`).
    fail_next_wal_flush: bool,
    failed_flushes: u64,
}

#[derive(Debug, Clone)]
struct CountingFs {
    inner: SimFs,
    counts: Arc<Mutex<Counts>>,
}

impl CountingFs {
    fn new(inner: SimFs) -> CountingFs {
        CountingFs {
            inner,
            counts: Arc::default(),
        }
    }

    fn snapshot(&self) -> (BTreeMap<PathBuf, FileCounts>, usize) {
        let c = self.counts.lock().unwrap();
        (c.files.clone(), c.dir_ops.len())
    }

    fn dir_ops_since(&self, n: usize) -> Vec<String> {
        self.counts.lock().unwrap().dir_ops[n..].to_vec()
    }

    fn dyn_fs(&self) -> Arc<dyn Fs> {
        Arc::new(self.clone())
    }
}

fn is_wal_segment(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "log")
        && p.parent()
            .and_then(Path::file_name)
            .is_some_and(|d| d == "wal")
}

#[derive(Debug)]
struct CountingFile {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    counts: Arc<Mutex<Counts>>,
}

impl CountingFile {
    fn with<T>(&self, f: impl FnOnce(&mut FileCounts) -> T) -> T {
        let mut c = self.counts.lock().unwrap();
        f(c.files.entry(self.path.clone()).or_default())
    }
}

impl WritableFile for CountingFile {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.append(data)?;
        self.with(|c| {
            c.appends += 1;
            c.in_process += data.len() as u64;
        });
        Ok(())
    }

    fn flush(&mut self) -> io::Result<()> {
        {
            let mut c = self.counts.lock().unwrap();
            if c.fail_next_wal_flush && is_wal_segment(&self.path) {
                c.fail_next_wal_flush = false;
                c.failed_flushes += 1;
                return Err(io::Error::other("injected WAL flush failure"));
            }
        }
        self.inner.flush()?;
        self.with(|c| {
            c.flushes += 1;
            if c.in_process > 0 {
                c.os_writes += 1;
                c.in_process = 0;
            }
        });
        Ok(())
    }

    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()?;
        self.with(|c| {
            c.syncs += 1;
            if c.in_process > 0 {
                c.os_writes += 1;
                c.in_process = 0;
            }
        });
        Ok(())
    }

    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for CountingFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        let inner = self.inner.create(path)?;
        let mut c = self.counts.lock().unwrap();
        c.dir_ops.push(format!("create {}", path.display()));
        c.files.insert(path.to_path_buf(), FileCounts::default());
        Ok(Box::new(CountingFile {
            inner,
            path: path.to_path_buf(),
            counts: Arc::clone(&self.counts),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        self.inner.open(path)
    }
    fn rename(&self, from: &Path, to: &Path) -> io::Result<()> {
        self.inner.rename(from, to)?;
        self.counts.lock().unwrap().dir_ops.push(format!(
            "rename {} {}",
            from.display(),
            to.display()
        ));
        Ok(())
    }
    fn remove(&self, path: &Path) -> io::Result<()> {
        self.inner.remove(path)?;
        self.counts
            .lock()
            .unwrap()
            .dir_ops
            .push(format!("remove {}", path.display()));
        Ok(())
    }
    fn list(&self, dir: &Path) -> io::Result<Vec<String>> {
        self.inner.list(dir)
    }
    fn sync_dir(&self, dir: &Path) -> io::Result<()> {
        self.inner.sync_dir(dir)?;
        self.counts
            .lock()
            .unwrap()
            .dir_ops
            .push(format!("sync_dir {}", dir.display()));
        Ok(())
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)?;
        self.counts
            .lock()
            .unwrap()
            .dir_ops
            .push(format!("sync_file {}", path.display()));
        Ok(())
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
}

// ---------------------------------------------------------------------------
// Helpers

/// Large enough that no write flushes the memtable or rolls the WAL.
fn roomy() -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 256 << 20;
        o.wal_segment_bytes = 256 << 20;
        o.sync_writes = false;
        // Slice 028: these shares exceed the 256 MiB default budget.
        o.memory_budget = 1 << 40;
        o
    }
}

/// What one write did, from counts before and after it.
#[derive(Debug)]
struct Delta {
    /// Per file that changed: (path, os writes, syncs, appends, flushes).
    changed: Vec<(PathBuf, u64, u64, u64, u64)>,
    /// Files with bytes still in the process after the write.
    left_in_process: Vec<(PathBuf, u64)>,
    dir_ops: Vec<String>,
}

fn delta(fs: &CountingFs, before: &(BTreeMap<PathBuf, FileCounts>, usize)) -> Delta {
    let (after, _) = fs.snapshot();
    let zero = FileCounts::default();
    let mut changed = Vec::new();
    let mut left_in_process = Vec::new();
    for (p, a) in &after {
        let b = before.0.get(p).unwrap_or(&zero);
        if a != b {
            changed.push((
                p.clone(),
                a.os_writes - b.os_writes,
                a.syncs - b.syncs,
                a.appends - b.appends,
                a.flushes - b.flushes,
            ));
        }
        if a.in_process > 0 {
            left_in_process.push((p.clone(), a.in_process));
        }
    }
    Delta {
        changed,
        left_in_process,
        dir_ops: fs.dir_ops_since(before.1),
    }
}

/// The write described by `ctx` did exactly one OS write, to a WAL
/// segment, `syncs` syncs, left nothing in the process and touched no
/// directory.
fn assert_one_os_write(d: &Delta, syncs: u64, ctx: &str) {
    assert!(
        d.left_in_process.is_empty(),
        "{ctx}: bytes still in the process after the write returned (a process crash \
         would lose an acknowledged write): {:?}",
        d.left_in_process
    );
    assert!(
        d.dir_ops.is_empty(),
        "{ctx}: unexpected file system operations: {:?}",
        d.dir_ops
    );
    assert_eq!(
        d.changed.len(),
        1,
        "{ctx}: the write touched {} files, want only the WAL segment: {:?}",
        d.changed.len(),
        d.changed
    );
    let (path, os_writes, s, _, _) = &d.changed[0];
    assert!(
        is_wal_segment(path),
        "{ctx}: the write went to {}, not a WAL segment",
        path.display()
    );
    assert_eq!(
        *os_writes,
        1,
        "{ctx}: {os_writes} OS writes to {}, want exactly 1 (one write(2) per write): {:?}",
        path.display(),
        d.changed
    );
    assert_eq!(*s, syncs, "{ctx}: syncs of {}", path.display());
}

fn value(len: usize, tag: u8) -> Vec<u8> {
    (0..len).map(|i| tag ^ (i as u8)).collect()
}

/// Value sizes, from empty to above `StdFs`'s 1 MiB buffer.
const VALUE_SIZES: [usize; 9] = [
    0,
    1,
    7,
    100,
    511,
    4096,
    65_536,
    (1 << 20) - 64,
    (1 << 20) + 1,
];

// ---------------------------------------------------------------------------
// Acceptance 2

/// One OS write per unsynced `put` and `delete`, whatever the value size.
#[test]
fn one_os_write_per_unsynced_put_and_delete() {
    let fs = CountingFs::new(SimFs::new());
    let db = Db::open(fs.dyn_fs(), Path::new(DIR), roomy()).unwrap();
    for round in 0..3u8 {
        for (i, &len) in VALUE_SIZES.iter().enumerate() {
            let key = format!("key-{round}-{i}").into_bytes();
            let before = fs.snapshot();
            db.put(&key, &value(len, round)).unwrap();
            assert_one_os_write(
                &delta(&fs, &before),
                0,
                &format!("round {round}: put of a {len}-byte value"),
            );
        }
        for i in 0..4 {
            let key = format!("key-{round}-{i}").into_bytes();
            let before = fs.snapshot();
            db.delete(&key).unwrap();
            assert_one_os_write(&delta(&fs, &before), 0, &format!("round {round}: delete"));
        }
    }
    let got = db.get(b"key-2-8").unwrap();
    assert_eq!(got.map(|v| v.len()), Some((1 << 20) + 1));
}

/// One OS write per unsynced `Db::write`, however many ops the batch holds.
#[test]
fn one_os_write_per_unsynced_batch() {
    let fs = CountingFs::new(SimFs::new());
    let db = Db::open(fs.dyn_fs(), Path::new(DIR), roomy()).unwrap();
    let mut rng = SimRng::new(0x0140_BA7C);
    for (n_batch, ops) in [1u64, 2, 3, 8, 64, 500, 5000].into_iter().enumerate() {
        let mut b = WriteBatch::new();
        for j in 0..ops {
            let key = format!("b{n_batch}-{j:05}").into_bytes();
            if rng.chance(1, 5) {
                b.delete(&key);
            } else {
                // Small values in the large batches, to keep the test fast.
                let sizes = if ops > 64 { 5 } else { 7 };
                let len = VALUE_SIZES[rng.below(sizes) as usize];
                b.put(&key, &value(len, j as u8));
            }
        }
        let before = fs.snapshot();
        db.write(&b, false).unwrap();
        assert_one_os_write(
            &delta(&fs, &before),
            0,
            &format!("batch of {ops} ops ({} bytes)", b.encoded_len()),
        );
    }
    // A batch whose record is above `StdFs`'s 1 MiB buffer.
    let mut b = WriteBatch::new();
    b.put(b"big-1", &value(700 << 10, 1))
        .put(b"big-2", &value(700 << 10, 2))
        .delete(b"b0-00000");
    let before = fs.snapshot();
    db.write(&b, false).unwrap();
    assert_one_os_write(&delta(&fs, &before), 0, "batch of 1.4 MiB");
}

/// Requirement 3: a synced write hands its record to the OS and syncs it:
/// one OS write and one sync, and nothing left in the process.
#[test]
fn a_synced_write_is_one_os_write_and_one_sync() {
    let fs = CountingFs::new(SimFs::new());
    let opts = {
        let mut o = roomy();
        o.sync_writes = true;
        o
    };
    let db = Db::open(fs.dyn_fs(), Path::new(DIR), opts).unwrap();
    for (i, &len) in VALUE_SIZES.iter().enumerate() {
        let before = fs.snapshot();
        db.put(format!("s{i}").as_bytes(), &value(len, 3)).unwrap();
        assert_one_os_write(
            &delta(&fs, &before),
            1,
            &format!("synced put of {len} bytes"),
        );
    }
    let mut b = WriteBatch::new();
    b.put(b"x", b"1").put(b"y", b"2").delete(b"s0");
    let before = fs.snapshot();
    db.write(&b, true).unwrap();
    assert_one_os_write(&delta(&fs, &before), 1, "synced batch");
}

/// Unsynced writes interleaved with WAL rollovers and memtable flushes:
/// after every acknowledged write nothing is left in the process, in any
/// file.
#[test]
fn nothing_stays_in_the_process_across_rollovers_and_flushes() {
    let fs = CountingFs::new(SimFs::new());
    let opts = {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 4096;
        o.wal_segment_bytes = 2048;
        o.block_bytes = 256;
        o.table_bytes = 4096;
        o.l0_compaction_trigger = 2;
        o.level_base_bytes = 16 << 10;
        o.level_multiplier = 2;
        o.sync_writes = false;
        o
    };
    let db = Db::open(fs.dyn_fs(), Path::new(DIR), opts).unwrap();
    let mut rng = SimRng::new(0x0001_40F1);
    let mut segments_seen = std::collections::BTreeSet::new();
    for i in 0..600u32 {
        let len = rng.below(300) as usize;
        let key = format!("k{:04}", rng.below(200)).into_bytes();
        let before = fs.snapshot();
        db.put(&key, &value(len, i as u8)).unwrap();
        let d = delta(&fs, &before);
        assert!(
            d.left_in_process.is_empty(),
            "put {i}: bytes still in the process: {:?}",
            d.left_in_process
        );
        let wal_writes: u64 = d
            .changed
            .iter()
            .filter(|c| is_wal_segment(&c.0))
            .map(|c| c.1)
            .sum();
        assert!(wal_writes >= 1, "put {i}: no OS write to the WAL");
        for c in d.changed.iter().filter(|c| is_wal_segment(&c.0)) {
            segments_seen.insert(c.0.clone());
        }
    }
    assert!(
        segments_seen.len() >= 3,
        "the WAL never rolled over: {segments_seen:?}"
    );
}

// ---------------------------------------------------------------------------
// The WAL append path

fn wal_store(fs: &SimFs) {
    fs.create_dir_all(&Path::new(DIR).join("wal")).unwrap();
    fs.sync_dir(Path::new("/")).unwrap();
    fs.sync_dir(Path::new(DIR)).unwrap();
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push((v as u8) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

/// A `WriteBatch` body of puts (batch.rs): `u32 count`, then per op
/// `u8 op=1, varint keyspace=0, varint key_len, varint value_len, key, value`.
fn body(ops: &[(&[u8], &[u8])]) -> Vec<u8> {
    let mut b = (ops.len() as u32).to_le_bytes().to_vec();
    for (k, v) in ops {
        b.push(1);
        put_varint(&mut b, 0);
        put_varint(&mut b, k.len() as u64);
        put_varint(&mut b, v.len() as u64);
        b.extend_from_slice(k);
        b.extend_from_slice(v);
    }
    b
}

/// `WalWriter::append` hands the record to the OS before it returns: one
/// OS write and nothing left in the process, and a process crash keeps
/// every appended record, without any `sync`.
#[test]
fn wal_append_hands_the_record_to_the_os() {
    let sim = SimFs::new();
    wal_store(&sim);
    let fs = CountingFs::new(sim.clone());
    let dynfs = fs.dyn_fs();
    let mut w = WalWriter::create(&dynfs, Path::new(DIR), 1, 0, 0, 1).unwrap();
    let mut want = Vec::new();
    let mut seq = 1;
    for (i, &len) in VALUE_SIZES.iter().enumerate() {
        let k = format!("w{i}").into_bytes();
        let v = value(len, 9);
        let b = body(&[(&k, &v), (b"second", b"op")]);
        let before = fs.snapshot();
        w.append(seq, &b).unwrap();
        assert_one_os_write(
            &delta(&fs, &before),
            0,
            &format!("WAL append of {len} bytes"),
        );
        want.push((seq, b));
        seq += 2;
    }
    let img = sim.crash(CrashKind::Process, &mut SimRng::new(0x0140));
    let img: Arc<dyn Fs> = Arc::new(img);
    let r = wal::recover(&img, Path::new(DIR), 0).unwrap();
    assert!(
        r.records == want,
        "a process crash lost unsynced WAL records: recovered {} of {}",
        r.records.len(),
        want.len()
    );
}

// ---------------------------------------------------------------------------
// Requirement 4: a failed OS write poisons

/// A WAL flush that fails fails the unsynced write: it is never published,
/// and every later write, `sync_wal`, flush and compaction is `Poisoned`.
/// Reads keep working. A process crash then recovers every acknowledged
/// write.
#[test]
fn a_failed_wal_flush_poisons_the_store() {
    for kind in ["put", "delete", "batch"] {
        let sim = SimFs::new();
        let fs = CountingFs::new(sim.clone());
        let db = Db::open(fs.dyn_fs(), Path::new(DIR), roomy()).unwrap();
        let mut m: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
        for i in 0..20u32 {
            let k = format!("k{i:02}").into_bytes();
            let v = format!("v{i}").into_bytes();
            db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        fs.counts.lock().unwrap().fail_next_wal_flush = true;
        let mut m_failed = m.clone();
        let r = match kind {
            "put" => {
                m_failed.insert(b"k00".to_vec(), b"never".to_vec());
                db.put(b"k00", b"never")
            }
            "delete" => {
                m_failed.remove(b"k01".as_slice());
                db.delete(b"k01")
            }
            _ => {
                m_failed.insert(b"new".to_vec(), b"never".to_vec());
                m_failed.remove(b"k02".as_slice());
                let mut b = WriteBatch::new();
                b.put(b"new", b"never").delete(b"k02");
                db.write(&b, false)
            }
        };
        let failed = fs.counts.lock().unwrap().failed_flushes;
        assert_eq!(
            failed, 1,
            "{kind}: the unsynced write never flushed the WAL (no OS write)"
        );
        match r {
            Err(Error::Poisoned) => panic!("{kind}: the failing write itself returned Poisoned"),
            Err(_) => {}
            Ok(seq) => {
                panic!("{kind}: a write whose WAL flush failed was acknowledged (seq {seq})")
            }
        }
        let want: Vec<(Vec<u8>, Vec<u8>)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        assert_eq!(
            db.scan(b"", None, usize::MAX).unwrap(),
            want,
            "{kind}: the failed write was published"
        );
        assert!(
            matches!(db.put(b"a", b"b"), Err(Error::Poisoned)),
            "{kind}: put"
        );
        assert!(
            matches!(db.delete(b"a"), Err(Error::Poisoned)),
            "{kind}: delete"
        );
        let mut b = WriteBatch::new();
        b.put(b"a", b"b");
        assert!(
            matches!(db.write(&b, true), Err(Error::Poisoned)),
            "{kind}: synced write"
        );
        assert!(
            matches!(db.sync_wal(), Err(Error::Poisoned)),
            "{kind}: sync_wal"
        );
        assert!(matches!(db.flush(), Err(Error::Poisoned)), "{kind}: flush");
        assert!(
            matches!(db.compact(), Err(Error::Poisoned)),
            "{kind}: compact"
        );
        assert_eq!(
            db.get(b"k05").unwrap(),
            Some(b"v5".to_vec()),
            "{kind}: reads"
        );

        let img = sim.crash(CrashKind::Process, &mut SimRng::new(1));
        drop(db);
        let db = Db::open(Arc::new(img), Path::new(DIR), roomy()).unwrap();
        let got = db.scan(b"", None, usize::MAX).unwrap();
        let with_failed: Vec<(Vec<u8>, Vec<u8>)> = m_failed
            .iter()
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        // The failed write was never acknowledged, so it may or may not be
        // back; every acknowledged one must be.
        assert!(
            got == want || got == with_failed,
            "{kind}: after a process crash, the store is neither every acknowledged write \
             nor that plus the failed one: {} pairs",
            got.len()
        );
    }
}
