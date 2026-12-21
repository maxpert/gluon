//! Slice 028, review 1 regression tests.
//!
//! - F1: open holds a bounded number of WAL files open, whatever the
//!   number of segments.
//! - F2: a batch whose memtable charge passes the memtables share plus the
//!   metadata share is refused, and nothing reaches the WAL.
//! - F3: the background reserve covers a flush and a compaction at once in
//!   every mode; `Manual` runs both at once from two threads.
//! - F6: a compaction of tiny entries keeps `background.live` within its
//!   limit (outputs are cut by key count too).
//! - Wake on drop: a writer waiting for room in the memtables share goes
//!   on once a flush drops a memtable.

use std::fmt;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;
use std::time::{Duration, Instant};

use gluon_storage::budget::{background_reserve, reserve_terms};
use gluon_storage::db::Background;
use gluon_storage::fs::{BlockBuf, FileLock, Fs, ReadableFile, SimFs, StdFs, WritableFile};
use gluon_storage::{Db, Error, Options, WriteBatch};

// ---------------------------------------------------------------------------
// A file system wrapper: caps open readable handles, and calls a hook on
// every table file creation and append.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Op {
    Create,
    Append,
}

type Hook = Arc<dyn Fn(Op, &Path) + Send + Sync>;

#[derive(Clone)]
struct HookFs {
    inner: Arc<dyn Fs>,
    /// Readable handles open now, and the cap beyond which `open` fails.
    open_now: Arc<AtomicU64>,
    open_max: Arc<AtomicU64>,
    cap: u64,
    hook: Arc<Mutex<Option<Hook>>>,
}

impl fmt::Debug for HookFs {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HookFs").field("cap", &self.cap).finish()
    }
}

impl HookFs {
    fn new(inner: Arc<dyn Fs>, cap: u64) -> HookFs {
        HookFs {
            inner,
            open_now: Arc::new(AtomicU64::new(0)),
            open_max: Arc::new(AtomicU64::new(0)),
            cap,
            hook: Arc::new(Mutex::new(None)),
        }
    }

    fn set_hook(&self, h: impl Fn(Op, &Path) + Send + Sync + 'static) {
        *self.hook.lock().unwrap() = Some(Arc::new(h));
    }

    fn call(&self, op: Op, path: &Path) {
        let h = self.hook.lock().unwrap().clone();
        if let Some(h) = h
            && path.extension().is_some_and(|e| e == "gtb")
        {
            h(op, path);
        }
    }
}

#[derive(Debug)]
struct Counted {
    inner: Arc<dyn ReadableFile>,
    open_now: Arc<AtomicU64>,
}

impl Drop for Counted {
    fn drop(&mut self) {
        self.open_now.fetch_sub(1, Ordering::SeqCst);
    }
}

impl ReadableFile for Counted {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        self.inner.read_block(offset, len, spare)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

struct Hooked {
    inner: Box<dyn WritableFile>,
    path: PathBuf,
    fs: HookFs,
}

impl fmt::Debug for Hooked {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Hooked").field("path", &self.path).finish()
    }
}

impl WritableFile for Hooked {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.fs.call(Op::Append, &self.path);
        self.inner.append(data)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

impl Fs for HookFs {
    fn create_dir_all(&self, path: &Path) -> io::Result<()> {
        self.inner.create_dir_all(path)
    }
    fn create(&self, path: &Path) -> io::Result<Box<dyn WritableFile>> {
        self.call(Op::Create, path);
        Ok(Box::new(Hooked {
            inner: self.inner.create(path)?,
            path: path.to_path_buf(),
            fs: self.clone(),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        let now = self.open_now.fetch_add(1, Ordering::SeqCst) + 1;
        if now > self.cap {
            self.open_now.fetch_sub(1, Ordering::SeqCst);
            return Err(io::Error::other(format!(
                "too many open files: {now} above the cap {}",
                self.cap
            )));
        }
        self.open_max.fetch_max(now, Ordering::SeqCst);
        match self.inner.open(path) {
            Ok(inner) => Ok(Arc::new(Counted {
                inner,
                open_now: Arc::clone(&self.open_now),
            })),
            Err(e) => {
                self.open_now.fetch_sub(1, Ordering::SeqCst);
                Err(e)
            }
        }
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
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn FileLock>> {
        self.inner.lock(path)
    }
}

/// A gate the hook waits at: `arrive` counts arrivals and waits until the
/// gate opens (at most 30 s, so a broken test fails instead of hanging).
#[derive(Default)]
struct Gate {
    state: Mutex<(u32, bool)>,
    cv: Condvar,
}

impl Gate {
    fn arrive(&self) {
        let mut g = self.state.lock().unwrap();
        g.0 += 1;
        self.cv.notify_all();
        let until = Instant::now() + Duration::from_secs(30);
        while !g.1 && Instant::now() < until {
            g = self
                .cv
                .wait_timeout(g, Duration::from_millis(50))
                .unwrap()
                .0;
        }
    }
    /// Waits up to `limit` for `n` arrivals; returns the count.
    fn wait_for(&self, n: u32, limit: Duration) -> u32 {
        let until = Instant::now() + limit;
        let mut g = self.state.lock().unwrap();
        while g.0 < n && Instant::now() < until {
            g = self
                .cv
                .wait_timeout(g, Duration::from_millis(20))
                .unwrap()
                .0;
        }
        g.0
    }
    fn open(&self) {
        self.state.lock().unwrap().1 = true;
        self.cv.notify_all();
    }
}

/// A scratch directory on the real file system, removed on drop.
struct Scratch(PathBuf);

impl Scratch {
    fn new(name: &str) -> Scratch {
        let p = std::env::temp_dir().join(format!("gluon-028v-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        Scratch(p)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn wal_bytes(fs: &SimFs, dir: &Path) -> u64 {
    let wal = dir.join("wal");
    fs.list(&wal)
        .unwrap()
        .iter()
        .map(|n| fs.read_all(&wal.join(n)).unwrap().len() as u64)
        .sum()
}

// ---------------------------------------------------------------------------
// F1

/// Review F1: a store of 600 WAL segments opens through a file system that
/// allows only 64 open files: recovery holds no file per segment.
#[test]
fn open_holds_a_bounded_number_of_wal_files() {
    let scratch = Scratch::new("f1");
    let dir = scratch.0.join("db");
    let mut o = Options::legacy_runs();
    o.wal_segment_bytes = 0;
    o.background = Background::Inline;
    let db = Db::open(Arc::new(StdFs), &dir, o.clone()).unwrap();
    for i in 0..600u32 {
        db.put(format!("k{i:04}").as_bytes(), &i.to_le_bytes())
            .unwrap();
    }
    db.close().unwrap();
    let segments = std::fs::read_dir(dir.join("wal")).unwrap().count();
    assert!(segments >= 600, "fixture: {segments} WAL segments");

    let fs = HookFs::new(Arc::new(StdFs), 64);
    let db = Db::open(Arc::new(fs.clone()), &dir, o)
        .unwrap_or_else(|e| panic!("open with 64 files of {segments} segments: {e}"));
    for i in (0..600u32).step_by(7) {
        assert_eq!(
            db.get(format!("k{i:04}").as_bytes()).unwrap(),
            Some(i.to_le_bytes().to_vec())
        );
    }
    assert!(fs.open_max.load(Ordering::SeqCst) <= 64);
}

// ---------------------------------------------------------------------------
// F2

/// Review F2: 3.6 million deletes of the empty key encode to about 10.8 MB,
/// well within `max_batch_bytes`, but charge the memtables about 288 MB,
/// more than the memtables and metadata shares together: refused with
/// `InvalidArgument`, and the WAL is unchanged.
#[test]
fn a_batch_charging_more_than_the_shares_is_refused() {
    let fs = SimFs::new();
    let dir = Path::new("/db");
    let o = Options::legacy_runs();
    let db = Db::open(Arc::new(fs.clone()), dir, o.clone()).unwrap();
    db.put(b"a", b"1").unwrap();
    let before = wal_bytes(&fs, dir);
    let mut b = WriteBatch::new();
    for _ in 0..3_600_000 {
        b.delete(b"");
    }
    assert!(
        b.encoded_len() <= o.max_batch_bytes,
        "fixture: within max_batch_bytes"
    );
    match db.write(&b, true) {
        Err(Error::InvalidArgument(msg)) => assert!(msg.contains("memtable"), "{msg}"),
        other => panic!("a 288 MB charge was not refused: {other:?}"),
    }
    drop(b);
    assert_eq!(
        wal_bytes(&fs, dir),
        before,
        "the refused batch reached the WAL"
    );
    let u = db.memory_usage();
    assert!(u.memtables.live < 1 << 20, "{u:?}");
    // The store goes on.
    db.put(b"b", b"2").unwrap();
    assert_eq!(db.get(b"b").unwrap(), Some(b"2".to_vec()));
}

// ---------------------------------------------------------------------------
// F3

/// Review F3: the reserve is a flush's plus a compaction's in every mode.
#[test]
fn the_reserve_covers_a_flush_and_a_compaction_in_every_mode() {
    for mode in [Background::Inline, Background::Manual, Background::Threads] {
        let mut o = Options::legacy_runs();
        o.background = mode;
        let (flush, compaction) = reserve_terms(&o);
        assert_eq!(background_reserve(&o), flush + compaction, "{mode:?}");
        let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), o)
            .unwrap_or_else(|e| panic!("{mode:?}: defaults must open: {e}"));
        assert_eq!(db.memory_usage().background.limit, flush + compaction);
    }
}

/// Review F3: in `Manual` mode two threads calling `run_background_once`
/// run a flush and a compaction at once. Both are held while they write
/// their tables, and `background.live` is within its limit then.
#[test]
fn manual_runs_a_flush_and_a_compaction_at_once_within_the_reserve() {
    let fs = HookFs::new(Arc::new(SimFs::new()), u64::MAX);
    let mut o = Options::legacy_runs();
    o.background = Background::Manual;
    o.memtable_bytes = 256 << 10;
    o.l0_compaction_trigger = 2;
    let db = Arc::new(Db::open(Arc::new(fs.clone()), Path::new("/db"), o.clone()).unwrap());
    // Seals a memtable of new keys from `*i` on.
    let seal_one = |db: &Db, i: &mut u32| {
        while db.shape().imms == 0 {
            for _ in 0..50 {
                db.put(format!("key{:08}", *i % 3000).as_bytes(), &[7u8; 100])
                    .unwrap();
                *i += 1;
            }
        }
    };
    // Two L0 tables, flushed one step at a time (`flush` would compact
    // them): a compaction is due. Then a sealed memtable: a flush is due.
    let mut i = 0;
    for _ in 0..2 {
        seal_one(&db, &mut i);
        assert!(db.run_background_once().unwrap());
    }
    seal_one(&db, &mut i);
    assert_eq!(db.shape().tables[0], 2);

    let gate = Arc::new(Gate::default());
    let seen = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
    {
        let gate = Arc::clone(&gate);
        let seen = Arc::clone(&seen);
        fs.set_hook(move |op, path| {
            if op == Op::Append {
                let first = {
                    let mut s = seen.lock().unwrap();
                    let first = !s.iter().any(|p| p == path);
                    if first {
                        s.push(path.to_path_buf());
                    }
                    first
                };
                if first {
                    gate.arrive();
                }
            }
        });
    }
    let a = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.run_background_once())
    };
    assert_eq!(
        gate.wait_for(1, Duration::from_secs(10)),
        1,
        "the first job never wrote"
    );
    let b = {
        let db = Arc::clone(&db);
        thread::spawn(move || db.run_background_once())
    };
    let both = gate.wait_for(2, Duration::from_secs(10));
    let u = db.memory_usage();
    gate.open();
    assert!(a.join().unwrap().unwrap());
    assert!(b.join().unwrap().unwrap());
    assert_eq!(both, 2, "the flush and the compaction did not run at once");
    assert!(u.background.live > 0, "{u:?}");
    assert!(u.background.live <= u.background.limit, "{u:?}");
    let (flush, compaction) = reserve_terms(&o);
    assert!(u.background.limit >= flush + compaction, "{u:?}");
}

// ---------------------------------------------------------------------------
// F6

/// Review F6: a compaction of tiny entries (3-byte keys, empty values and
/// tombstones) keeps `background.live` within its limit, sampled at every
/// table append: an output is cut once its filter hashes would pass the
/// reserve's hash term.
#[test]
fn a_compaction_of_tiny_entries_stays_within_the_reserve() {
    let fs = HookFs::new(Arc::new(SimFs::new()), u64::MAX);
    let mut o = Options::legacy_runs();
    o.background = Background::Inline;
    o.table_bytes = 32 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    let n: u32 = 2_000_000;
    let db = Arc::new(Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap());
    let peak = Arc::new(AtomicU64::new(0));
    let limit = db.memory_usage().background.limit;
    let over = Arc::new(AtomicBool::new(false));
    {
        let weak: Weak<Db> = Arc::downgrade(&db);
        let peak = Arc::clone(&peak);
        let over = Arc::clone(&over);
        fs.set_hook(move |op, _| {
            if op != Op::Append {
                return;
            }
            if let Some(db) = weak.upgrade() {
                let live = db.memory_usage().background.live;
                peak.fetch_max(live, Ordering::SeqCst);
                if live > limit {
                    over.store(true, Ordering::SeqCst);
                }
            }
        });
    }
    let mut b = WriteBatch::new();
    for i in 0..n {
        let k = i.to_be_bytes();
        let k = &k[1..];
        if i % 5 == 0 {
            b.delete(k);
        } else {
            b.put(k, b"");
        }
        if b.len() == 4096 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    db.write(&b, false).unwrap();
    db.flush().unwrap();
    db.compact_all().unwrap();
    let outputs: usize = db.shape().tables.iter().sum();
    let peak = peak.load(Ordering::SeqCst);
    assert!(
        !over.load(Ordering::SeqCst),
        "background.live peaked at {peak} B, above its limit {limit} B ({outputs} outputs)"
    );
    assert!(peak > 0, "fixture: no background bytes sampled");
    assert_eq!(db.get(&6u32.to_be_bytes()[1..]).unwrap(), Some(Vec::new()));
    assert_eq!(db.get(&10u32.to_be_bytes()[1..]).unwrap(), None);
}

// ---------------------------------------------------------------------------
// Wake on drop

/// A writer waiting for room in the memtables share (`Threads`) goes on
/// within 5 s once the flush it waits for drops a memtable: the drop wakes
/// it. The flush is held at its table's creation until the writer waits.
#[test]
fn a_writer_waiting_for_the_share_wakes_when_a_flush_drops_a_memtable() {
    let fs = HookFs::new(Arc::new(SimFs::new()), u64::MAX);
    let mut o = Options::legacy_runs();
    o.background = Background::Threads;
    o.memtable_bytes = 1 << 20;
    o.max_imms = 3;
    let gate = Arc::new(Gate::default());
    {
        let gate = Arc::clone(&gate);
        fs.set_hook(move |op, _| {
            if op == Op::Create {
                gate.arrive();
            }
        });
    }
    let db = Arc::new(Db::open(Arc::new(fs.clone()), Path::new("/db"), o).unwrap());
    let value = vec![1u8; 900 << 10];
    // Four writes: two memtables of 1.8 MiB, the first sealed and held in
    // its flush; 3.6 MiB of a 4 MiB share live.
    for i in 0..4u8 {
        db.put(&[i], &value).unwrap();
    }
    assert_eq!(
        gate.wait_for(1, Duration::from_secs(10)),
        1,
        "no flush started"
    );
    let (tx, rx) = mpsc::channel();
    let writer = {
        let db = Arc::clone(&db);
        let value = value.clone();
        thread::spawn(move || {
            let r = db.put(&[4], &value);
            let _ = tx.send(r.map(|_| ()));
        })
    };
    assert!(
        rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "fixture: the fifth write did not wait for the share"
    );
    let u = db.memory_usage();
    assert!(u.memtables.live <= u.memtables.limit, "{u:?}");
    gate.open();
    match rx.recv_timeout(Duration::from_secs(5)) {
        Ok(r) => r.unwrap(),
        Err(_) => panic!("the waiting writer was not woken within 5 s of the flush"),
    }
    writer.join().unwrap();
    assert_eq!(db.get(&[4]).unwrap(), Some(value));
}
