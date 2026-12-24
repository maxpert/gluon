//! An `Fs` wrapper that counts I/O.
//!
//! Contract (pinned by `tests/harness.rs`):
//!
//! - Every call is forwarded to the inner `Fs`, including `sync_file` and
//!   `nonce`; behaviour and bytes are the inner file system's.
//! - One **read op** per successful `ReadableFile::read_exact_at` call,
//!   whatever its length (zero included); **read bytes** add `buf.len()`.
//!   Likewise one read op of `len` bytes per successful
//!   `ReadableFile::read_block`, which is forwarded as is, so the inner
//!   file's aligned block buffers reach the engine uncopied. `Fs::read_all` is
//!   one read op of the file's length.
//! - One **write op** per successful `WritableFile::append` call, whatever
//!   its length; **write bytes** add `data.len()`.
//! - **syncs** count successful `WritableFile::sync` and `Fs::sync_file`
//!   calls; **dir_syncs** count successful `Fs::sync_dir` calls.
//! - A call that returns `Err` counts nothing. Metadata calls (`create`,
//!   `open`, `rename`, `remove`, `list`, `exists`, `create_dir_all`) count
//!   nothing.
//! - Clones share one set of counters.
//! - Read and write ops and bytes go to per-thread stripes (one cache line
//!   each, a thread's slot fixed at its first count), and `counts` sums them:
//!   no read shares a counter's line with another thread's, and the counts
//!   stay exact.

use std::cell::Cell;
use std::io;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use gluon_storage::fs::{BlockBuf, Fs, IoClock, ReadableFile, WritableFile};

thread_local! {
    /// Read ops and bytes done by this thread through any [`CountingFs`].
    static THREAD_READS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
    /// This thread's stripe, `STRIPES` when not yet given one.
    static STRIPE: Cell<usize> = const { Cell::new(STRIPES) };
}

/// Stripes per counter set: threads past 16 share them, round robin.
const STRIPES: usize = 16;

/// The next stripe to hand a thread.
static NEXT_STRIPE: AtomicUsize = AtomicUsize::new(0);

/// This thread's stripe number, below [`STRIPES`].
#[inline]
fn stripe() -> usize {
    STRIPE
        .try_with(|c| {
            let i = c.get();
            if i < STRIPES {
                return i;
            }
            let i = NEXT_STRIPE.fetch_add(1, Ordering::Relaxed) % STRIPES;
            c.set(i);
            i
        })
        .unwrap_or(0)
}

/// One thread slot's read and write counts, alone on its cache lines.
#[derive(Debug, Default)]
#[repr(align(128))]
struct Stripe {
    read_ops: AtomicU64,
    read_bytes: AtomicU64,
    write_ops: AtomicU64,
    write_bytes: AtomicU64,
}

/// Read ops and read bytes this thread has done through any [`CountingFs`].
///
/// The engine reads synchronously on the calling thread, so the change
/// across one `get` or `scan` is exactly what that query read, and a flush
/// or compaction that runs inline in a `put` shows only on the writer's
/// thread. Diff two calls; the absolute value means nothing.
pub fn thread_read_counts() -> (u64, u64) {
    THREAD_READS.with(Cell::get)
}

/// A snapshot of a [`CountingFs`]'s counters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct IoCounts {
    /// `read_exact_at` calls.
    pub read_ops: u64,
    /// Bytes those calls read.
    pub read_bytes: u64,
    /// `append` calls.
    pub write_ops: u64,
    /// Bytes those calls appended.
    pub write_bytes: u64,
    /// File data syncs: `WritableFile::sync` and `Fs::sync_file`.
    pub syncs: u64,
    /// Directory syncs.
    pub dir_syncs: u64,
}

#[derive(Debug, Default)]
struct Counters {
    stripes: [Stripe; STRIPES],
    syncs: AtomicU64,
    dir_syncs: AtomicU64,
}

impl Counters {
    /// The calling thread's stripe.
    #[inline]
    fn mine(&self) -> &Stripe {
        &self.stripes[stripe()]
    }
}

/// Counts read and write ops and bytes of every file opened through it.
#[derive(Debug, Clone)]
pub struct CountingFs {
    inner: Arc<dyn Fs>,
    counters: Arc<Counters>,
}

impl CountingFs {
    /// Wraps `inner`, with every counter at zero.
    pub fn new(inner: Arc<dyn Fs>) -> Self {
        CountingFs {
            inner,
            counters: Arc::new(Counters::default()),
        }
    }

    /// The counters now.
    pub fn counts(&self) -> IoCounts {
        let c = &self.counters;
        let sum = |f: fn(&Stripe) -> &AtomicU64| {
            c.stripes
                .iter()
                .map(|s| f(s).load(Ordering::Relaxed))
                .fold(0u64, u64::wrapping_add)
        };
        IoCounts {
            read_ops: sum(|s| &s.read_ops),
            read_bytes: sum(|s| &s.read_bytes),
            write_ops: sum(|s| &s.write_ops),
            write_bytes: sum(|s| &s.write_bytes),
            syncs: c.syncs.load(Ordering::Relaxed),
            dir_syncs: c.dir_syncs.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug)]
struct CountingWriter {
    inner: Box<dyn WritableFile>,
    counters: Arc<Counters>,
}

impl WritableFile for CountingWriter {
    fn append(&mut self, data: &[u8]) -> io::Result<()> {
        self.inner.append(data)?;
        let s = self.counters.mine();
        s.write_ops.fetch_add(1, Ordering::Relaxed);
        s.write_bytes
            .fetch_add(data.len() as u64, Ordering::Relaxed);
        Ok(())
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
    fn sync(&mut self) -> io::Result<()> {
        self.inner.sync()?;
        self.counters.syncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    // Not counted: no bytes are written.
    fn preallocate(&mut self, len: u64) -> io::Result<()> {
        self.inner.preallocate(len)
    }
    fn len(&self) -> u64 {
        self.inner.len()
    }
}

#[derive(Debug)]
struct CountingReader {
    inner: Arc<dyn ReadableFile>,
    counters: Arc<Counters>,
}

impl CountingReader {
    /// Counts one successful read of `len` bytes.
    fn count(&self, len: usize) {
        THREAD_READS.with(|c| {
            let (o, b) = c.get();
            c.set((o + 1, b + len as u64));
        });
        let s = self.counters.mine();
        s.read_ops.fetch_add(1, Ordering::Relaxed);
        s.read_bytes.fetch_add(len as u64, Ordering::Relaxed);
    }
}

impl ReadableFile for CountingReader {
    fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact_at(offset, buf)?;
        self.count(buf.len());
        Ok(())
    }
    fn read_block(&self, offset: u64, len: usize, spare: Option<BlockBuf>) -> io::Result<BlockBuf> {
        let b = self.inner.read_block(offset, len, spare)?;
        self.count(len);
        Ok(b)
    }
    fn read_split(
        &self,
        offset: u64,
        head: &mut [u8],
        out: &mut Vec<u8>,
        len: usize,
    ) -> io::Result<()> {
        self.inner.read_split(offset, head, out, len)?;
        self.count(head.len() + len);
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
        Ok(Box::new(CountingWriter {
            inner: self.inner.create(path)?,
            counters: Arc::clone(&self.counters),
        }))
    }
    fn open(&self, path: &Path) -> io::Result<Arc<dyn ReadableFile>> {
        Ok(Arc::new(CountingReader {
            inner: self.inner.open(path)?,
            counters: Arc::clone(&self.counters),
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
        self.inner.sync_dir(dir)?;
        self.counters.dir_syncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn exists(&self, path: &Path) -> bool {
        self.inner.exists(path)
    }
    fn sync_file(&self, path: &Path) -> io::Result<()> {
        self.inner.sync_file(path)?;
        self.counters.syncs.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
    fn nonce(&self) -> u64 {
        self.inner.nonce()
    }
    fn lock(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock(path)
    }
    fn lock_existing(&self, path: &Path) -> io::Result<Box<dyn gluon_storage::fs::FileLock>> {
        self.inner.lock_existing(path)
    }
    /// The device clock of the file system underneath, so the engine's I/O
    /// controller runs adaptive under the harness too.
    fn io_clock(&self) -> Option<Arc<dyn IoClock>> {
        self.inner.io_clock()
    }
    // `read_all` is the trait's default: `open`, then one `read_exact_at`
    // of the file's length, so it counts as one read op.
}
