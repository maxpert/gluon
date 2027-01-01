//! [`ThreadedWriter`]. The caller's thread fills batches with content, puts the finished ones in order
//! and writes them. Threads compress them:
//!
//! ```text
//! write -> current -> queue -> threads -> done -> sending -> inner writer
//!             ^                                      |
//!             +---------------- free ----------------+
//! ```
//!
//! **Nothing hangs, because the caller only waits for a batch that a thread is compressing.** A batch
//! that no thread has taken is compressed by the caller. So threads that did not start, and a pool that
//! is busy or drops its jobs, only make it slower. A panic in a thread wakes the caller.

use core::{fmt, mem};
use std::collections::VecDeque;
use std::io::{self, ErrorKind, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::thread::{self, JoinHandle};

use super::index::{IndexWriter, Place, Table};
use super::io::uninterrupted;
use super::own::Outbox;
use super::pack::{self, End, OnPanic, Settings};
use super::{Chain, FrameOptions, Header, HEADER_MAX};
use crate::{Compressor, EncoderDict, Error};

/// What a thread takes at a time, with the memory for it.
struct Batch {
    /// The place in the order of the stream.
    number: u64,
    /// The content, behind the `start` bytes of its first block that come before it.
    content: Vec<u8>,
    /// How much of its first block was in the batch before. Not 0 only after a flush.
    start: usize,
    end: End,
    /// The length of the trailers with data of the caller, if the frame ends.
    own: usize,
    /// Room for a header, and then the records.
    out: Vec<u8>,
    /// The length of the records.
    packed: Result<usize, Error>,
}

struct State {
    /// Batches that nobody has taken, the oldest first.
    queue: VecDeque<Batch>,
    /// The batches from number `front` on, once they are compressed.
    done: VecDeque<Option<Batch>>,
    front: u64,
    /// Those that no thread has. In all there is one for each thread, with the caller.
    compressors: Vec<Compressor>,
    /// The one that has compressed the start of a block that goes on behind a flush. The next batch needs it.
    open: Option<Compressor>,
    /// How many threads sleep.
    idle: usize,
    /// How many jobs the pool of the caller has.
    jobs: usize,
    /// The caller sleeps. Who clears this has to wake it.
    caller_waits: bool,
    /// The writer is gone.
    stop: bool,
}

impl State {
    /// Gives a thread the compressor for the oldest batch in the queue. If that goes on with a block, it is
    /// the one that has compressed the block so far, and the thread leaves its own for the others.
    ///
    /// There is always one for the caller: a flush waits for all batches, so the block that goes on is in
    /// the next batch, and nobody has a second compressor.
    fn equip(&mut self, own: &mut Option<Compressor>) {
        if self.queue.front().is_some_and(|b| b.start > 0) && self.open.is_some() {
            self.compressors.extend(mem::replace(own, self.open.take()));
        }
        if own.is_none() {
            *own = self.compressors.pop();
        }
    }
}

/// What the threads and the writer share. The lock is held only to move a batch, never to compress,
/// copy or write.
struct Shared {
    settings: Settings,
    state: Mutex<State>,
    /// There is a batch in the queue.
    work: Condvar,
    /// The oldest batch is done.
    done: Condvar,
    /// Compressing a batch has panicked. It is set under the lock, so who holds the lock and finds it
    /// not set can go to sleep. The caller also looks at it without the lock, in every call.
    broken: AtomicBool,
    #[cfg(test)]
    test: tests::Hooks,
}

impl Shared {
    fn lock(&self) -> MutexGuard<'_, State> {
        // Nothing that can panic runs under the lock.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    fn is_broken(&self) -> bool {
        self.broken.load(Ordering::Relaxed)
    }
    fn check(&self) -> io::Result<()> {
        if self.is_broken() {
            return Err(io::Error::other("a thread panicked while compressing"));
        }
        Ok(())
    }
    fn pack(&self, c: &mut Compressor, b: &mut Batch) {
        let guard = OnPanic(|| {
            let mut g = self.lock();
            self.broken.store(true, Ordering::Relaxed);
            g.caller_waits = false;
            drop(g);
            self.done.notify_one();
        });
        #[cfg(test)]
        pack::maybe_panic(&b.content);
        let to = &mut b.out[HEADER_MAX..];
        let packed = self.settings.pack(c, &b.content, b.start, b.end, to);
        b.packed = packed.map(|p| p.len);
        guard.disarm();
    }
    /// Takes back a batch that is compressed, and the compressor if the last block goes on.
    fn put(&self, g: &mut State, b: Batch, c: &mut Option<Compressor>) {
        let len = b.content.len() - b.start;
        if b.end == End::Open && self.settings.after_flush(b.start, len) > 0 {
            g.open = c.take();
        }
        let at = (b.number - g.front) as usize;
        if g.done.len() <= at {
            g.done.resize_with(at + 1, || None);
        }
        g.done[at] = Some(b);
        if at == 0 && mem::take(&mut g.caller_waits) {
            self.done.notify_one();
        }
    }
    /// The caller sleeps until the oldest batch is done.
    fn wait<'a>(&'a self, mut g: MutexGuard<'a, State>) -> MutexGuard<'a, State> {
        g.caller_waits = true;
        #[cfg(test)]
        if self.test.has_schedule() {
            drop(g);
            self.test.schedule(true);
            return self.lock();
        }
        g = self.done.wait(g).unwrap_or_else(PoisonError::into_inner);
        g.caller_waits = false;
        g
    }
}

/// A thread of the crate, or a job in a pool of the caller.
struct Worker {
    shared: Arc<Shared>,
    /// Sleeps if there is nothing to do, until the writer is gone.
    stay: bool,
    compressor: Option<Compressor>,
    batch: Option<Batch>,
}

impl Worker {
    fn new(shared: Arc<Shared>, stay: bool) -> Worker {
        Worker {
            shared,
            stay,
            compressor: None,
            batch: None,
        }
    }
    /// Compresses the batch that it has, and takes the next one. Returns false if this was all.
    fn step(&mut self) -> bool {
        if let (Some(c), Some(b)) = (&mut self.compressor, &mut self.batch) {
            self.shared.pack(c, b);
            #[cfg(test)]
            self.shared.test.by_workers.fetch_add(1, Ordering::Relaxed);
        }
        let mut g = self.shared.lock();
        if g.stop || self.shared.is_broken() {
            return false;
        }
        if let Some(b) = self.batch.take() {
            self.shared.put(&mut g, b, &mut self.compressor);
        }
        while !g.stop && !self.shared.is_broken() {
            g.equip(&mut self.compressor);
            // Without a compressor, there are enough threads already.
            if self.compressor.is_some() {
                self.batch = g.queue.pop_front();
            }
            if self.batch.is_some() {
                return true;
            }
            if !self.stay {
                // Under the same lock that found the queue empty, so a batch that comes now gets a new
                // job.
                g.compressors.extend(self.compressor.take());
                g.jobs -= 1;
                return false;
            }
            g.idle += 1;
            let r = self.shared.work.wait(g);
            g = r.unwrap_or_else(PoisonError::into_inner);
            g.idle -= 1;
        }
        false
    }
}

/// Work of a [`ThreadedWriter`] for a thread of your own: see [`ThreadedWriter::set_spawner`].
///
/// It can move to any thread, and can run late, after the writer is gone, or not at all.
pub struct Job(Weak<Shared>);

impl Job {
    /// Compresses content of the writer until none waits, and returns. If the writer is gone or needs
    /// no help, it returns at once.
    ///
    /// It never waits for the writer or for another job, so it cannot block a pool.
    pub fn run(mut self) {
        if let Some(shared) = mem::take(&mut self.0).upgrade() {
            let mut worker = Worker::new(shared, false);
            while worker.step() {}
        }
    }
}

impl Drop for Job {
    /// The writer can start another job instead of one that did not run.
    fn drop(&mut self) {
        if let Some(shared) = self.0.upgrade() {
            shared.lock().jobs -= 1;
        }
    }
}

impl fmt::Debug for Job {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Job").finish_non_exhaustive()
    }
}

type Spawn = Box<dyn FnMut(Job) + Send>;

/// The writer's side of [`Shared`].
struct Team {
    shared: Arc<Shared>,
    /// For the batches that the caller compresses.
    compressor: Option<Compressor>,
    threads: Vec<JoinHandle<()>>,
    /// How many threads or jobs there can be, without the caller.
    most: usize,
    /// The system gave no more threads.
    refused: bool,
    spawn: Option<Spawn>,
}

impl Team {
    fn new(settings: Settings, threads: usize) -> Team {
        let batches = pack::batches(threads);
        let state = State {
            queue: VecDeque::with_capacity(batches),
            done: VecDeque::with_capacity(batches),
            front: 0,
            compressors: (1..threads).map(|_| Compressor::new()).collect(),
            open: None,
            idle: 0,
            jobs: 0,
            caller_waits: false,
            stop: false,
        };
        Team {
            shared: Arc::new(Shared {
                settings,
                state: Mutex::new(state),
                work: Condvar::new(),
                done: Condvar::new(),
                broken: AtomicBool::new(false),
                #[cfg(test)]
                test: Default::default(),
            }),
            compressor: Some(Compressor::new()),
            threads: Vec::with_capacity(threads - 1),
            most: threads - 1,
            refused: false,
            spawn: None,
        }
    }
    /// Queues a batch. With `alone`, no thread is woken or started for it: the caller is about to wait
    /// for it, and then takes it.
    fn push(&mut self, b: Batch, alone: bool) {
        let mut g = self.shared.lock();
        g.queue.push_back(b);
        let job = !alone && self.spawn.is_some() && g.jobs < self.most;
        g.jobs += job as usize;
        let (idle, waiting) = (g.idle, g.queue.len());
        drop(g);
        if !alone {
            if let Some(spawn) = &mut self.spawn {
                if job {
                    spawn(Job(Arc::downgrade(&self.shared)));
                }
            } else {
                if idle > 0 {
                    self.shared.work.notify_one();
                }
                if waiting > idle && self.threads.len() < self.most && !self.refused {
                    self.start_thread();
                }
            }
        }
        #[cfg(test)]
        self.shared.test.schedule(false);
    }
    #[cold]
    fn start_thread(&mut self) {
        let mut worker = Worker::new(self.shared.clone(), true);
        let run = move || while worker.step() {};
        #[cfg(test)]
        if self.shared.test.no_threads() {
            self.refused = true;
            return;
        }
        match thread::Builder::new().spawn(run) {
            Ok(t) => self.threads.push(t),
            // The threads that there are, and the caller, do its work.
            Err(_) => self.refused = true,
        }
    }
    /// The oldest batch, compressed. If it is not ready, returns None, or with `wait` helps with the
    /// others and then waits. There must be a batch that was pushed and not returned yet.
    fn next(&mut self, wait: bool) -> io::Result<Option<Batch>> {
        let shared = &*self.shared;
        #[cfg(test)]
        shared.test.schedule(false);
        let mut g = shared.lock();
        loop {
            shared.check()?;
            if let Some(Some(_)) = g.done.front() {
                g.front += 1;
                return Ok(g.done.pop_front().flatten());
            }
            if !wait {
                return Ok(None);
            }
            g.equip(&mut self.compressor);
            if let Some(mut b) = g.queue.pop_front() {
                drop(g);
                // There is one (`State::equip`).
                let c = self.compressor.get_or_insert_with(Compressor::new);
                shared.pack(c, &mut b);
                g = shared.lock();
                shared.put(&mut g, b, &mut self.compressor);
            } else {
                g = shared.wait(g);
            }
        }
    }
}

impl Drop for Team {
    fn drop(&mut self) {
        let mut g = self.shared.lock();
        g.stop = true;
        // Freed here, even if a job of a pool still holds on to the rest.
        let memory = (
            mem::take(&mut g.queue),
            mem::take(&mut g.done),
            mem::take(&mut g.compressors),
            g.open.take(),
        );
        drop(g);
        drop(memory);
        self.shared.work.notify_all();
        for t in self.threads.drain(..) {
            // A panic of the thread was reported by `next`, or nobody has asked.
            let _ = t.join();
        }
    }
}

/// What makes a frame of the records: the header, the checks and the trailers. Only the caller's thread
/// uses it, with one batch after the other.
struct Frame {
    opts: FrameOptions,
    block_log2: u8,
    dict_id: Option<u32>,
    /// The header is in front of a batch already.
    begun: bool,
    h: u32,
    /// The length of the header.
    first: u64,
    /// Behind the last record.
    place: Place,
    chain: Option<Chain>,
    table: Option<Table>,
    index: Option<IndexWriter>,
    /// Data of the caller, of this frame and of later ones.
    own: Outbox,
}

impl Frame {
    fn new(opts: &FrameOptions, s: &Settings) -> Frame {
        Frame {
            opts: opts.clone(),
            block_log2: s.block_log2,
            dict_id: s.dict_id(),
            begun: false,
            h: 0,
            first: 0,
            place: Place::default(),
            chain: None,
            table: opts.index.then(Table::new),
            index: None,
            own: Outbox::new(opts.user_data),
        }
    }
    /// Completes the records in `out[HEADER_MAX..]`, and writes the header in front of the first ones.
    /// Returns where the bytes start.
    fn add(&mut self, s: &Settings, size: Option<u64>, out: &mut [u8]) -> Result<usize, Error> {
        let (before, records) = out.split_at_mut(HEADER_MAX);
        let mut n = 0;
        if !self.begun {
            let fields = Header {
                block_log2: self.block_log2,
                checks: self.opts.checksum,
                trailer: self.opts.trailer(),
                content_size: size,
                dict_id: self.dict_id,
            };
            let mut header = [0; HEADER_MAX];
            (n, self.h) = fields.write(&mut header);
            before[HEADER_MAX - n..].copy_from_slice(&header[..n]);
            self.begun = true;
            self.first = n as u64;
            self.place = Place {
                content: 0,
                stored: self.first,
            };
            self.chain = self.opts.checksum.then(|| Chain::new(self.h));
            if let Some(table) = &mut self.table {
                table.clear();
            }
        }
        if self.chain.is_some() || self.table.is_some() {
            let (chain, table) = (self.chain.as_mut(), self.table.as_mut());
            s.walk(records, &mut self.place, chain, table)?;
        }
        Ok(HEADER_MAX - n)
    }
    /// Writes the next part of what follows the last record to `out`, and returns its length. If there
    /// is no more, returns 0, and the next batch begins a frame. `own` is that of the last batch.
    fn end(&mut self, own: usize, out: &mut [u8]) -> usize {
        if self.opts.user_data > 0 {
            let left = self.own.left(own, self.h, self.opts.index);
            let n = left.len().min(out.len());
            if n > 0 {
                out[..n].copy_from_slice(&left[..n]);
                self.own.pass(n);
                return n;
            }
        }
        if let Some(table) = &self.table {
            let last_check = self.chain.map_or(0, |c| c.before);
            let index = self.index.get_or_insert_with(|| {
                let others = own as u64;
                IndexWriter::new(table, self.first, self.place, others, self.h, last_check)
            });
            let n = index.write(table, out);
            if n > 0 {
                return n;
            }
        }
        self.own.drop_front(own);
        self.index = None;
        self.begun = false;
        0
    }
}

/// A batch on its way to the inner writer: `out[at..end]` is left.
struct Sending {
    batch: Batch,
    at: usize,
    end: usize,
}

/// Like [`Writer`](super::Writer), on several threads. **It writes the same bytes**, for any number of
/// threads, if the [block size](FrameOptions::block_size) is the same. The defaults differ: 256 KiB here,
/// because each thread holds whole blocks, and 1 MiB there.
///
/// **Call [`ThreadedWriter::finish`] at the end.** A writer that is only dropped leaves a frame that is
/// not complete, which readers report as [`Error::Truncated`].
///
/// ```
/// use std::io::Write;
/// use simdlz::frame::{self, FrameOptions, ThreadedWriter};
///
/// let data = b"content of any length ".repeat(50_000);
/// // 4 threads, one of which is this one.
/// let mut writer = ThreadedWriter::new(Vec::new(), &FrameOptions::new(), 4);
/// writer.write_all(&data)?;
/// let packed = writer.finish()?;
/// assert_eq!(frame::decompress(&packed, None, data.len())?, data);
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// # When to use it
///
/// - **For long content**, of several pieces. A piece is a block, or 64 KiB of content if that is more.
/// - **Not for many small frames.** Compress each on one thread, and several of them at a time.
///   Content of one piece starts no thread. If the frames are large enough for threads, use
///   [`ThreadedWriter::end_frame`], which keeps the threads.
/// - **Not with frequent flushes.** A flush waits until everything is written, so content between two
///   flushes of one piece or less is compressed by the calling thread alone.
///
/// For content in memory, [`compress_into`](super::compress_into) copies less.
///
/// # Threads
///
/// `threads` counts the calling one, so 4 starts up to 3. 0 is the same as 1, and more than 256 the same
/// as 256. The crate does not choose a number: [`std::thread::available_parallelism`] gives one. With 1,
/// a [`Writer`](super::Writer) does the same with less memory and one copy less.
///
/// The threads start when there is work for them, sleep when there is none, and end when the writer is
/// finished or dropped. To use threads that you have, see [`ThreadedWriter::set_spawner`]. `inner` is
/// only used by the calling thread, so it need not be [`Send`].
///
/// # Memory
///
/// It has a limit, for any length of content: [`ThreadedWriter::max_memory`] computes it. Each thread takes
/// one block at a time, or 64 KiB of content if that is more, and there is memory for two such pieces for each
/// thread, with their compressed form. So with 4 threads that is 4.2 MiB for the default blocks of 256 KiB,
/// 1.2 MiB for blocks of 64 KiB, and 16.2 MiB for blocks of 1 MiB. When all of it is in use, `write` waits, so
/// a slow `inner` slows the caller down and nothing piles up.
///
/// It is allocated when it is first needed, and kept for all frames: the memory for a piece when there is
/// content for it, and what a thread needs to compress when it gets its first blocks. With a dictionary,
/// a thread allocates 20 KiB more for its first block of up to 1 KiB, such as the end of a frame.
///
/// Dropping the writer frees all of it, unless a job on a thread of your own is still running: see
/// [`ThreadedWriter::set_spawner`].
///
/// # What is the same as with a `Writer`
///
/// - `inner` gets one write for each piece, so it needs no buffer, unless you flush often.
/// - If `inner` fails, the writer keeps what was not written. Repeat the call to go on: no byte is lost
///   or written twice. If `write` returns an error, it has taken nothing. It passes on
///   [`ErrorKind::Interrupted`]; the other calls repeat what was interrupted.
/// - Dropping the writer writes nothing. It waits until each thread has compressed what it has.
///
/// Compressed content can leave later than with a `Writer`: up to two pieces for each thread can wait.
/// If a reader needs it, call [`flush`](Write::flush).
///
/// # Panics
///
/// After a panic in `inner` nobody knows what was written, and after one in a thread that compresses, a
/// piece is missing. So every later call is an error, also if you catch the panic.
#[must_use = "a frame is not complete without `finish`"]
pub struct ThreadedWriter<W: Write> {
    inner: W,
    team: Team,
    frame: Frame,
    /// The batch that `write` fills.
    current: Option<Batch>,
    free: Vec<Batch>,
    /// How many batches there are, and can be.
    made: usize,
    most: usize,
    sending: Option<Sending>,
    /// Batches that were pushed and are not free yet, with `sending`.
    in_flight: usize,
    /// The number of the next batch.
    next: u64,
    /// Where it starts in a block. If that is not 0, it begins with the end of the batch before it.
    start: usize,
    /// The declared length of the content.
    size: Option<u64>,
    /// The content of each frame, if there are several.
    split: Option<u64>,
    /// The content of this frame so far.
    taken: u64,
    /// The content has begun.
    started: bool,
    /// The last batch that was pushed ends a frame, and no content came after it.
    ended: bool,
    /// The caller has ended the content.
    finishing: bool,
    /// A call of `inner` is running. If this stays, it has panicked.
    in_inner: bool,
    error: Option<Error>,
}

// For one type only, so that nobody has to say which: `ThreadedWriter::max_memory(..)` is enough.
impl ThreadedWriter<Vec<u8>> {
    /// The most heap memory, in bytes, that a writer uses at any time, whatever `inner` is, for this
    /// [block size](FrameOptions::block_size), with a dictionary of `dict_len` bytes, or 0 for none, and
    /// this many threads.
    ///
    /// The stacks of the threads are not part of it. The [`EncoderDict`] comes on top, and so does
    /// [`Encoder::INDEX_MEMORY`](super::Encoder::INDEX_MEMORY) with an [index](FrameOptions::index), and
    /// the limit in [`FrameOptions::user_data`] with the first entry.
    ///
    /// ```
    /// use simdlz::frame::ThreadedWriter;
    ///
    /// const LIMIT: usize = 5 << 18;
    /// const { assert!(ThreadedWriter::max_memory(65_536, 0, 4) <= LIMIT) };
    /// ```
    pub const fn max_memory(block_size: usize, dict_len: usize, threads: usize) -> usize {
        // Each batch can also be in the lists.
        let more = HEADER_MAX + 3 * size_of::<Option<Batch>>();
        pack::most_memory(block_size, dict_len, threads, true, more)
    }
}

impl<W: Write> ThreadedWriter<W> {
    /// Creates a writer for a frame with these options, on up to `threads` threads, of which the
    /// calling one is the first.
    pub fn new(inner: W, opts: &FrameOptions, threads: usize) -> ThreadedWriter<W> {
        ThreadedWriter::create(inner, opts, Settings::without_dict(opts), threads)
    }
    /// Creates a writer that compresses with `dict`. It shares the dictionary and does not copy it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if the options set a block size of more than 64 KiB.
    pub fn with_dict(
        inner: W,
        opts: &FrameOptions,
        dict: &EncoderDict,
        threads: usize,
    ) -> Result<ThreadedWriter<W>, Error> {
        let settings = Settings::new(opts, Some(dict))?;
        Ok(ThreadedWriter::create(inner, opts, settings, threads))
    }
    fn create(
        inner: W,
        opts: &FrameOptions,
        settings: Settings,
        threads: usize,
    ) -> ThreadedWriter<W> {
        let threads = pack::threads(threads);
        let most = pack::batches(threads);
        ThreadedWriter {
            inner,
            frame: Frame::new(opts, &settings),
            team: Team::new(settings, threads),
            current: None,
            free: Vec::with_capacity(most),
            made: 0,
            most,
            sending: None,
            in_flight: 0,
            next: 0,
            start: 0,
            size: None,
            split: None,
            taken: 0,
            started: false,
            ended: false,
            finishing: false,
            in_inner: false,
            error: None,
        }
    }
    /// Uses threads of the caller, such as those of a pool, for this frame and all later ones, and
    /// starts none.
    ///
    /// `spawn` gets a [`Job`] when there is work, and has to call [`Job::run`] on another thread. There
    /// are never more jobs at a time than `threads` - 1. `spawn` is called by the calls of this writer.
    ///
    /// **It cannot hang because of the pool.** What no job has started, the calling thread does. So the
    /// pool may be busy, run the jobs late, or drop them. This only takes longer.
    ///
    /// ```
    /// use std::io::Write;
    /// use std::sync::mpsc;
    /// use std::thread;
    /// use simdlz::frame::{self, FrameOptions, Job, ThreadedWriter};
    ///
    /// // The smallest pool: one thread. With rayon, `spawn` is
    /// // `|job| rayon::spawn(move || job.run())`.
    /// let (sender, jobs) = mpsc::channel::<Job>();
    /// let pool = thread::spawn(move || jobs.into_iter().for_each(Job::run));
    ///
    /// let mut writer = ThreadedWriter::new(Vec::new(), &FrameOptions::new(), 2);
    /// writer.set_spawner(move |job| drop(sender.send(job)))?;
    /// writer.write_all(&[7; 1_000_000])?;
    /// let packed = writer.finish()?;
    /// assert_eq!(frame::decompress(&packed, None, 1_000_000)?, [7; 1_000_000]);
    /// # pool.join().unwrap();
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Dropping the writer
    ///
    /// This does not wait for jobs. One that is running then ends after at most one piece. Until
    /// then it keeps the memory for that piece, a compressor and the dictionary. All such jobs together
    /// keep less than [`ThreadedWriter::max_memory`], but it comes on top of the memory of a writer that
    /// you create in the meantime. To avoid that, use one writer for all frames, with
    /// [`ThreadedWriter::end_frame`]. A job that has not started keeps next to nothing.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] if the writer had content already or has finished a frame: it may have
    /// started threads.
    pub fn set_spawner(&mut self, spawn: impl FnMut(Job) + Send + 'static) -> Result<(), Error> {
        if self.made > 0 {
            return Err(Error::InvalidState);
        }
        self.team.spawn = Some(Box::new(spawn));
        Ok(())
    }
    /// Starts a new frame after every `bytes` of content, as [`Writer::split_frames`] does. The threads
    /// go on over the end of a frame, so this does not make it slower.
    ///
    /// [`Writer::split_frames`]: super::Writer::split_frames
    pub fn split_frames(mut self, bytes: u64) -> ThreadedWriter<W> {
        self.split = Some(bytes.max(self.settings().block as u64));
        self
    }
    /// Declares the length of the content, which is then stored in the frame. The default is `None`:
    /// not known.
    ///
    /// More or less content is [`Error::ContentSizeMismatch`]. The same goes for a size that is larger
    /// than that of [`ThreadedWriter::split_frames`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] if the frame has content already, if [`ThreadedWriter::try_finish`] was
    /// called, or after an error that stays.
    pub fn set_content_size(&mut self, size: Option<u64>) -> Result<(), Error> {
        if self.started || self.finishing || self.check().is_err() {
            return Err(Error::InvalidState);
        }
        self.size = size;
        Ok(())
    }
    /// Adds data of your own, which is stored at the end of the current frame, as
    /// [`Writer::add_user_data`] does.
    ///
    /// The limit in [`FrameOptions::user_data`] is for each frame. The entries of all frames that are not
    /// written yet share the memory for it. So with [`ThreadedWriter::split_frames`], this can have to wait
    /// until earlier frames are written. A limit of a few times what a frame needs avoids that.
    ///
    /// ```
    /// use std::io::Write;
    /// use simdlz::frame::{FrameOptions, SeekOptions, Seekable, ThreadedWriter};
    ///
    /// const ROWS: u32 = 0x5A17_D00D;
    /// let options = FrameOptions::new().index(true).user_data(100);
    /// let mut writer = ThreadedWriter::new(Vec::new(), &options, 4);
    /// writer.write_all(&b"row\n".repeat(100_000))?;
    /// writer.add_user_data(ROWS, &100_000u64.to_le_bytes())?;
    /// let file = Seekable::open(writer.finish()?, &SeekOptions::new())?;
    /// assert_eq!(file.user_data(ROWS, 1000)?[0].bytes, 100_000u64.to_le_bytes());
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// - Those of [`Encoder::add_user_data`](super::Encoder::add_user_data). They change nothing.
    /// - The error of `inner`, if this has to wait. The entry was not added. Repeat the call to go on.
    ///
    /// If [`write`](Write::write) has failed while it began a new frame, the entry can belong to that one.
    ///
    /// [`Writer::add_user_data`]: super::Writer::add_user_data
    pub fn add_user_data(&mut self, tag: u32, data: &[u8]) -> io::Result<()> {
        self.check()?;
        if self.finishing {
            return Err(Error::InvalidState.into());
        }
        self.frame.own.check(tag, data)?;
        while self.in_flight > 0 && !self.frame.own.has_room(data) {
            uninterrupted(|| self.send(true).map(drop))?;
        }
        self.frame.own.add(tag, data)?;
        // Also a frame without content is one, if it has data.
        self.ended = false;
        Ok(())
    }
    /// Ends the frame like [`ThreadedWriter::finish`], but can be repeated after an error of `inner`,
    /// and does nothing once it was successful. From the first call on, writing more is an error, also
    /// if that call failed.
    ///
    /// # Errors
    ///
    /// As [`ThreadedWriter::finish`].
    pub fn try_finish(&mut self) -> io::Result<()> {
        self.check()?;
        self.finishing = true;
        if !self.ended {
            if self.size.is_some_and(|n| n != self.taken) {
                return Err(self.fail(Error::ContentSizeMismatch).into());
            }
            uninterrupted(|| self.push_last(true))?;
        }
        self.drain()
    }
    /// Ends the frame: writes all that is left, and returns `inner`. Does not flush `inner`.
    ///
    /// # Errors
    ///
    /// - The error of `inner`. This drops `inner`; [`ThreadedWriter::try_finish`] keeps it.
    /// - [`Error::ContentSizeMismatch`] if the content is shorter than the declared size.
    /// - An error of the kind [`ErrorKind::Other`] if a thread has panicked while compressing, or if
    ///   `inner` has.
    pub fn finish(mut self) -> io::Result<W> {
        self.try_finish()?;
        Ok(self.inner)
    }
    /// Ends the frame like [`ThreadedWriter::try_finish`]. If that was successful, the next content starts
    /// a new frame, with the same options, dictionary, threads and memory, but no declared size.
    ///
    /// The new frame goes to the same `inner`, behind the last one. To write it somewhere else, replace
    /// `inner` now:
    ///
    /// ```
    /// use std::io::Write;
    /// use std::mem;
    /// use simdlz::frame::{self, FrameOptions, ThreadedWriter};
    ///
    /// let mut writer = ThreadedWriter::new(Vec::new(), &FrameOptions::new(), 4);
    /// for i in 0..3 {
    ///     writer.write_all(&[i; 500_000])?;
    ///     writer.end_frame()?;
    ///     let packed = mem::replace(writer.get_mut(), Vec::new());
    ///     assert_eq!(frame::decompress(&packed, None, 500_000)?, [i; 500_000]);
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// After the last frame, drop the writer. [`ThreadedWriter::finish`] would add an empty frame, and so
    /// would another call of this.
    ///
    /// # Errors
    ///
    /// As [`ThreadedWriter::finish`], but `inner` stays in the writer. After an error of `inner`, repeat
    /// the call to go on.
    pub fn end_frame(&mut self) -> io::Result<()> {
        self.try_finish()?;
        self.size = None;
        self.taken = 0;
        self.started = false;
        self.ended = false;
        self.finishing = false;
        self.team.refused = false;
        Ok(())
    }
    /// Returns the inner writer.
    pub fn get_ref(&self) -> &W {
        &self.inner
    }
    /// Returns the inner writer. Writing to it or replacing it damages the frame, unless this is right
    /// after [`ThreadedWriter::end_frame`].
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.inner
    }

    fn settings(&self) -> &Settings {
        &self.team.shared.settings
    }
    fn check(&self) -> io::Result<()> {
        if self.in_inner {
            return Err(io::Error::other("the inner writer panicked"));
        }
        self.team.shared.check()?;
        self.error.map_or(Ok(()), |e| Err(e.into()))
    }
    fn fail(&mut self, e: Error) -> Error {
        self.error = Some(e);
        e
    }
    /// Writes the oldest batch to `inner`. Returns false if it is not compressed yet and `wait` is not
    /// set. There must be one in flight. After an error, this goes on where it was.
    fn send(&mut self, wait: bool) -> io::Result<bool> {
        if self.sending.is_none() {
            let Some(mut batch) = self.team.next(wait)? else {
                return Ok(false);
            };
            let sealed = batch.packed.and_then(|n| {
                let end = HEADER_MAX + n;
                let s = &self.team.shared.settings;
                let at = self.frame.add(s, self.size, &mut batch.out[..end])?;
                Ok((at, end))
            });
            // No error is possible here. If there were one, it would have to stay: the batch is lost.
            let (at, end) = sealed.map_err(|e| self.fail(e))?;
            self.sending = Some(Sending { batch, at, end });
        }
        while let Some(s) = &mut self.sending {
            while s.at < s.end {
                self.in_inner = true;
                let r = self.inner.write(&s.batch.out[s.at..s.end]);
                self.in_inner = false;
                match r? {
                    0 => return Err(ErrorKind::WriteZero.into()),
                    // A writer that claims more than it got is broken; no reason to panic.
                    n => s.at += n.min(s.end - s.at),
                }
            }
            let more = match s.batch.end {
                End::Open => 0,
                End::Frame | End::Sized => self.frame.end(s.batch.own, &mut s.batch.out),
            };
            if more > 0 {
                (s.at, s.end) = (0, more);
            } else {
                self.free.extend(self.sending.take().map(|s| s.batch));
                self.in_flight -= 1;
            }
        }
        Ok(true)
    }
    /// Writes everything that is in flight.
    fn drain(&mut self) -> io::Result<()> {
        while self.in_flight > 0 {
            uninterrupted(|| self.send(true).map(drop))?;
        }
        Ok(())
    }
    /// Makes sure that there is a batch to fill. On the way, it writes what is ready.
    fn make_current(&mut self) -> io::Result<()> {
        if self.current.is_some() {
            return Ok(());
        }
        while self.in_flight > 0 && self.send(false)? {}
        while self.free.is_empty() && self.made == self.most {
            self.send(true)?;
        }
        if self.start > 0 {
            // The start of the block is needed. It is in the last batch, which is in flight or free.
            let last = self.next - 1;
            let i = loop {
                match self.free.iter().position(|b| b.number == last) {
                    Some(i) => break i,
                    None if self.in_flight == 0 => {
                        return Err(self.fail(Error::InvalidState).into());
                    }
                    None => {
                        self.send(true)?;
                    }
                }
            };
            let mut batch = self.free.swap_remove(i);
            // Of a long block, all of it is there already.
            let from = batch.content.len() - self.start;
            if from > 0 {
                batch.content.copy_within(from.., 0);
                batch.content.truncate(self.start);
            }
            batch.start = self.start;
            self.current = Some(batch);
            return Ok(());
        }
        let mut batch = self.free.pop().unwrap_or_else(|| {
            self.made += 1;
            let s = &self.team.shared.settings;
            Batch {
                number: 0,
                content: Vec::with_capacity(s.batch),
                start: 0,
                end: End::Open,
                own: 0,
                out: vec![0; HEADER_MAX + s.room()],
                packed: Ok(0),
            }
        });
        batch.content.clear();
        batch.start = 0;
        self.current = Some(batch);
        Ok(())
    }
    /// Hands over the current batch, if there is one. For `alone`, see [`Team::push`].
    fn push(&mut self, end: End, alone: bool) {
        let len = self.waiting();
        if let Some(mut b) = self.current.take() {
            self.start = match end {
                End::Open => self.settings().after_flush(b.start, len),
                End::Frame | End::Sized => 0,
            };
            b.number = self.next;
            b.end = end;
            b.own = match end {
                End::Open => 0,
                End::Frame | End::Sized => self.frame.own.end_frame(),
            };
            self.next += 1;
            self.in_flight += 1;
            self.team.push(b, alone);
        }
    }
    /// Hands over the last batch of the frame, which may be empty. If this fails, nothing has changed.
    fn push_last(&mut self, alone: bool) -> io::Result<()> {
        self.make_current()?;
        // First, because `push` calls code of the caller, which can panic.
        self.ended = true;
        self.taken = 0;
        let end = if self.size.is_some() {
            End::Sized
        } else {
            End::Frame
        };
        self.push(end, alone);
        Ok(())
    }
    /// How much content the current batch has.
    fn waiting(&self) -> usize {
        let b = self.current.as_ref();
        b.map_or(0, |b| b.content.len() - b.start)
    }
    /// How much more fits in the current batch. It ends where a block does.
    fn room(&self) -> usize {
        let b = self.current.as_ref();
        b.map_or(0, |b| self.settings().batch - b.start - self.waiting())
    }
}

impl<W: Write> Write for ThreadedWriter<W> {
    /// Takes content, at most up to the end of a piece. If this returns an error, it has taken nothing.
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.check()?;
        if self.finishing {
            return Err(Error::InvalidState.into());
        }
        if buf.is_empty() {
            return Ok(0);
        }
        let split = self.split.unwrap_or(u64::MAX);
        if self.size.is_some_and(|n| {
            // The size is that of the first frame, so there can be no second one.
            buf.len() as u64 > n - self.taken || self.taken >= split
        }) {
            return Err(self.fail(Error::ContentSizeMismatch).into());
        }
        // A full batch waits for the content behind it. So a frame of one batch needs no thread, and
        // `try_finish` finds the last block, which can be special.
        if self.taken >= split {
            self.push_last(false)?;
        } else if self.current.is_some() && self.room() == 0 {
            self.push(End::Open, false);
        }
        self.make_current()?;
        let room = self.room();
        let left = usize::try_from(split - self.taken).unwrap_or(usize::MAX);
        let Some(b) = &mut self.current else {
            return Ok(0);
        };
        let n = buf.len().min(room).min(left);
        b.content.extend_from_slice(&buf[..n]);
        self.taken += n as u64;
        self.started = true;
        self.ended = false;
        Ok(n)
    }
    /// Sends all content so far and flushes the inner writer. The frame goes on, unless
    /// [`ThreadedWriter::try_finish`] was called: then this sends the rest of the frame.
    fn flush(&mut self) -> io::Result<()> {
        if self.finishing {
            self.try_finish()?;
        } else {
            self.check()?;
            if self.waiting() > 0 {
                self.push(End::Open, true);
            }
            self.drain()?;
        }
        self.in_inner = true;
        let r = uninterrupted(|| self.inner.flush());
        self.in_inner = false;
        r
    }
}

impl<W: Write> fmt::Debug for ThreadedWriter<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ThreadedWriter")
            .field("options", &self.frame.opts)
            .field("threads", &(self.team.most + 1))
            .field("content", &self.taken)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::AtomicUsize;

    use super::super::pack::PANIC;
    use super::super::Writer;
    use super::*;

    type Schedule = Box<dyn FnMut(bool) + Send>;

    /// What a test can see and change in the writer.
    #[derive(Default)]
    pub(super) struct Hooks {
        schedule: Mutex<Option<Schedule>>,
        no_threads: AtomicBool,
        /// How many batches the threads and jobs have compressed, so without those of the caller.
        pub(super) by_workers: AtomicUsize,
    }
    impl Hooks {
        pub(super) fn has_schedule(&self) -> bool {
            self.schedule.lock().unwrap().is_some()
        }
        /// Lets the threads go on, if a test runs them by hand. `waits` is whether the caller sleeps:
        /// then this returns when it was woken.
        pub(super) fn schedule(&self, waits: bool) {
            let hook = self.schedule.lock().unwrap().take();
            if let Some(mut hook) = hook {
                hook(waits);
                *self.schedule.lock().unwrap() = Some(hook);
            }
        }
        pub(super) fn no_threads(&self) -> bool {
            self.no_threads.load(Ordering::Relaxed)
        }
    }

    const BLOCK: usize = 256;

    fn opts() -> FrameOptions {
        FrameOptions::new().block_size(BLOCK).unwrap().index(true)
    }
    fn content(n: usize) -> Vec<u8> {
        (0..n as u32)
            .map(|i| (i.wrapping_mul(i) >> 9) as u8)
            .collect()
    }
    /// A writer whose batches are one block, and of which there are `batches`.
    fn small(threads: usize, batches: usize) -> ThreadedWriter<Vec<u8>> {
        let mut w = ThreadedWriter::new(Vec::new(), &opts(), threads);
        let shared = Arc::get_mut(&mut w.team.shared).unwrap();
        shared.settings.batch = BLOCK;
        w.most = batches;
        w
    }

    fn by_workers<W: Write>(w: &ThreadedWriter<W>) -> usize {
        w.team.shared.test.by_workers.load(Ordering::Relaxed)
    }
    type Jobs = Arc<Mutex<Vec<Job>>>;
    /// A writer whose jobs wait until the test runs them.
    fn with_jobs(threads: usize, batches: usize) -> (ThreadedWriter<Vec<u8>>, Jobs) {
        let jobs = Jobs::default();
        let to = jobs.clone();
        let mut w = small(threads, batches);
        w.set_spawner(move |job| to.lock().unwrap().push(job))
            .unwrap();
        (w, jobs)
    }
    /// Waits for what other threads do. A test does not depend on how long that takes: the end is only
    /// for what never comes.
    fn until(what: &str, ready: impl Fn() -> bool) {
        for _ in 0..20_000 {
            if ready() {
                return;
            }
            thread::sleep(core::time::Duration::from_millis(1));
        }
        panic!("never: {what}");
    }

    /// Goes through all sequences of choices, one after the other.
    #[derive(Default)]
    struct Choices {
        /// What was chosen, and of how many.
        path: Vec<(usize, usize)>,
        at: usize,
    }
    impl Choices {
        fn pick(&mut self, of: usize) -> usize {
            if self.at == self.path.len() {
                self.path.push((0, of));
            }
            let (chosen, n) = self.path[self.at];
            assert_eq!(n, of, "the same choices lead to the same place");
            self.at += 1;
            chosen
        }
        /// The next sequence. Returns false if there is none.
        fn advance(&mut self) -> bool {
            self.at = 0;
            while let Some((chosen, of)) = self.path.pop() {
                if chosen + 1 < of {
                    self.path.push((chosen + 1, of));
                    return true;
                }
            }
            false
        }
    }

    /// A pool without threads. Its jobs go on one step at a time, when and in the order that `choices`
    /// says: before the caller goes on, or while it sleeps.
    #[derive(Default)]
    struct HandPool {
        jobs: Vec<Job>,
        workers: Vec<Worker>,
        choices: Choices,
        drop_jobs: bool,
        /// The most jobs there were at a time.
        most: usize,
    }
    impl HandPool {
        fn schedule(&mut self, shared: &Shared, waits: bool) {
            self.most = self.most.max(self.jobs.len() + self.workers.len());
            loop {
                if waits && !shared.lock().caller_waits {
                    return;
                }
                let start = !self.jobs.is_empty() as usize;
                let drop_one = (start == 1 && self.drop_jobs) as usize;
                let go_on = !waits as usize;
                let of = go_on + self.workers.len() + start + drop_one;
                assert!(of > 0, "the caller sleeps, and nobody will wake it");
                let mut k = self.choices.pick(of);
                if k < go_on {
                    return;
                }
                k -= go_on;
                if k < self.workers.len() {
                    if !self.workers[k].step() {
                        self.workers.remove(k);
                    }
                    continue;
                }
                let mut job = self.jobs.pop().unwrap();
                if k == self.workers.len() {
                    let shared = mem::take(&mut job.0).upgrade().unwrap();
                    self.workers.push(Worker::new(shared, false));
                }
            }
        }
    }

    /// Runs `write` with every order in which the caller and the jobs can take turns. Returns how many
    /// orders there are.
    fn every_order(
        threads: usize,
        batches: usize,
        drop_jobs: bool,
        want: &[u8],
        write: impl Fn(&mut ThreadedWriter<Vec<u8>>) -> io::Result<()>,
    ) -> usize {
        let pool = Arc::new(Mutex::new(HandPool {
            drop_jobs,
            ..HandPool::default()
        }));
        for n in 1.. {
            let to = pool.clone();
            let mut w = small(threads, batches);
            w.set_spawner(move |job| to.lock().unwrap().jobs.push(job))
                .unwrap();
            let (hand, shared) = (pool.clone(), Arc::downgrade(&w.team.shared));
            let hook = move |waits| {
                let shared = shared.upgrade().unwrap();
                hand.lock().unwrap().schedule(&shared, waits)
            };
            *w.team.shared.test.schedule.lock().unwrap() = Some(Box::new(hook));
            write(&mut w).unwrap();
            let out = w.finish().unwrap();
            let mut pool = pool.lock().unwrap();
            assert!(out == want, "order {:?}", pool.choices.path);
            assert!(pool.most < threads, "{} jobs at a time", pool.most);
            // What runs late finds nothing to do.
            pool.workers.drain(..).for_each(|mut w| assert!(!w.step()));
            pool.jobs.drain(..).for_each(Job::run);
            if !pool.choices.advance() {
                return n;
            }
        }
        unreachable!()
    }

    /// The caller never sleeps when nobody would wake it, and the bytes are the same: with 1 and 2 jobs,
    /// with as many batches as threads or more, and with jobs that the pool drops.
    #[test]
    fn every_order_of_the_threads_gives_the_same_bytes() {
        let src = content(6 * BLOCK);
        for (threads, batches, blocks, drop_jobs) in [
            (2, 1, 4, true),
            (2, 2, 4, true),
            (2, 3, 5, false),
            (3, 2, 3, false),
            (3, 3, 3, false),
        ] {
            let src = &src[..blocks * BLOCK - 1];
            let mut one = Writer::new(Vec::new(), &opts());
            one.write_all(src).unwrap();
            let want = one.finish().unwrap();
            let write = |w: &mut ThreadedWriter<_>| w.write_all(src);
            let n = every_order(threads, batches, drop_jobs, &want, write);
            assert!(n > 50, "only {n} orders");
        }
    }

    /// The same with a flush in the middle and with a second frame.
    #[test]
    fn every_order_with_a_flush_and_a_split() {
        let src = content(4 * BLOCK);
        let (a, b) = src.split_at(BLOCK * 3 / 2);
        let mut one = Writer::new(Vec::new(), &opts()).split_frames(2 * BLOCK as u64);
        one.write_all(a).unwrap();
        one.flush().unwrap();
        one.write_all(b).unwrap();
        let want = one.finish().unwrap();
        let n = every_order(2, 2, false, &want, |w| {
            w.split = Some(2 * BLOCK as u64);
            w.write_all(a)?;
            w.flush()?;
            w.write_all(b)
        });
        assert!(n > 50, "only {n} orders");
    }

    /// Blocks that go on behind flushes, with content for several batches in between. Whichever thread writes
    /// the next record of the block, it has the compressor of the ones before. No
    /// compressor gets lost, and none is added.
    #[test]
    fn every_order_with_open_blocks() {
        let src = [&content(BLOCK / 2)[..]; 6].concat();
        // Between the flushes there are up to three batches.
        for (threads, cuts) in [
            (2, &[BLOCK / 2, BLOCK * 2 + 9, BLOCK * 3 - 5][..]),
            (3, &[BLOCK / 2, BLOCK * 2 + 9]),
        ] {
            let write = |w: &mut dyn Write| -> io::Result<()> {
                let mut at = 0;
                for &end in cuts {
                    w.flush()?;
                    w.write_all(&src[at..end])?;
                    at = end;
                }
                Ok(())
            };
            let mut one = Writer::new(Vec::new(), &opts());
            write(&mut one).unwrap();
            let want = one.finish().unwrap();
            // The second half of a block is one long match.
            assert!(want.len() < src.len() / 2 + 300, "{}", want.len());
            let n = every_order(threads, 2, false, &want, |w| {
                write(w)?;
                w.drain()?;
                let g = w.team.shared.lock();
                let caller = w.team.compressor.is_some() as usize;
                // The last content still waits, so its block can be open. Each job has at most one.
                let known = g.compressors.len() + g.open.is_some() as usize + caller;
                assert!((threads - g.jobs..=threads).contains(&known));
                Ok(())
            });
            assert!(n > 20, "only {n} orders");
        }
    }

    /// The same with data of the caller. There is room for two entries, so the third one waits until the
    /// first frame is written.
    #[test]
    fn every_order_with_own_data() {
        let src = content(3 * BLOCK);
        for index in [false, true] {
            let opts = opts().index(index).user_data(2 * 20);
            let mut one = Writer::new(Vec::new(), &opts).split_frames(BLOCK as u64);
            for part in src.chunks(BLOCK) {
                one.write_all(part).unwrap();
                one.add_user_data(0, &part[..4]).unwrap();
            }
            let want = one.finish().unwrap();
            let n = every_order(2, 3, false, &want, |w| {
                w.frame = Frame::new(&opts, &Settings::without_dict(&opts));
                w.split = Some(BLOCK as u64);
                for part in src.chunks(BLOCK) {
                    w.write_all(part)?;
                    w.add_user_data(0, &part[..4])?;
                    assert!(w.frame.own.capacity() == 2 * 20);
                }
                Ok(())
            });
            assert!(n > 20, "only {n} orders");
        }
    }

    /// A caller that really sleeps, until the oldest batch is done or its thread has panicked. All other
    /// batches are done before.
    #[test]
    fn a_sleeping_caller_is_woken() {
        for panics in [false, true] {
            let mut src = content(20 * BLOCK);
            if panics {
                src[..PANIC.len()].copy_from_slice(PANIC);
            }
            // The first job takes the oldest batch, and then a slow thread has it.
            let (sender, workers) = std::sync::mpsc::channel();
            let mut slow = Some(sender);
            let mut w = small(2, 4);
            let spawn = move |mut job: Job| {
                let Some(slow) = slow.take() else {
                    return job.run();
                };
                let mut worker = Worker::new(mem::take(&mut job.0).upgrade().unwrap(), false);
                assert!(worker.step());
                slow.send(worker).unwrap();
            };
            w.set_spawner(spawn).unwrap();
            let shared = w.team.shared.clone();
            let caller = thread::Builder::new().spawn(move || {
                w.write_all(&src)?;
                w.finish().map(|out| (out, src))
            });
            let mut worker = workers.recv().unwrap();
            assert_eq!(worker.batch.as_ref().unwrap().number, 0);
            while !shared.lock().caller_waits {
                thread::yield_now();
            }
            assert!(shared.lock().queue.is_empty());
            let step = catch_unwind(AssertUnwindSafe(|| worker.step()));
            assert_eq!(step.is_err(), panics);
            // Goes on only if the step was not its last.
            if let Ok(true) = step {
                while worker.step() {}
            }
            let r = caller.unwrap().join().unwrap();
            if panics {
                assert_eq!(r.unwrap_err().kind(), ErrorKind::Other);
            } else {
                let (out, src) = r.unwrap();
                let back = super::super::decompress(&out, None, src.len()).unwrap();
                assert_eq!(back, src);
            }
        }
    }

    /// A panic while compressing any batch, in a thread or in the caller: then every call is an error,
    /// and what was written is not a whole frame.
    #[test]
    fn a_panic_in_a_batch_breaks_the_writer() {
        for threads in [1, 2, 4] {
            for bad in 0..12 {
                let mut src = content(12 * BLOCK);
                src[bad * BLOCK..][..PANIC.len()].copy_from_slice(PANIC);
                let mut w = small(threads, pack::batches(threads));
                let r = catch_unwind(AssertUnwindSafe(|| {
                    w.write_all(&src)?;
                    w.try_finish()
                }));
                assert!(!matches!(r, Ok(Ok(()))));
                for _ in 0..2 {
                    assert_eq!(w.try_finish().unwrap_err().kind(), ErrorKind::Other);
                    assert_eq!(w.flush().unwrap_err().kind(), ErrorKind::Other);
                    assert_eq!(w.end_frame().unwrap_err().kind(), ErrorKind::Other);
                    assert_eq!(w.write(b"x").unwrap_err().kind(), ErrorKind::Other);
                    let own = w.add_user_data(0, b"");
                    assert_eq!(own.unwrap_err().kind(), ErrorKind::Other);
                }
                assert_eq!(w.set_content_size(None), Err(Error::InvalidState));
                assert!(super::super::decompress(w.get_ref(), None, src.len()).is_err());
            }
        }
    }

    /// The caller hears of a panic with the next call, also if that has no need of the threads.
    #[test]
    fn a_panic_in_a_thread_is_reported_at_once() {
        let mut src = content(2 * BLOCK);
        src[..PANIC.len()].copy_from_slice(PANIC);
        type Call = fn(&mut ThreadedWriter<Vec<u8>>) -> io::Result<()>;
        let calls: [Call; 6] = [
            |w| w.write(b"x").map(drop),
            |w| w.write(b"").map(drop),
            |w| w.flush(),
            |w| w.try_finish(),
            |w| w.end_frame(),
            |w| w.add_user_data(0, b""),
        ];
        for call in calls {
            let (mut w, jobs) = with_jobs(2, 4);
            w.write_all(&src[..BLOCK + 1]).unwrap();
            let job = jobs.lock().unwrap().pop().unwrap();
            assert!(catch_unwind(AssertUnwindSafe(|| job.run())).is_err());
            for _ in 0..2 {
                assert_eq!(call(&mut w).unwrap_err().kind(), ErrorKind::Other);
            }
        }
    }

    // A batch that no thread takes is compressed by the caller. So if the threads do nothing, the bytes
    // are right and only the speed is gone. The next tests count who has compressed.

    /// The crate's own threads sleep after a frame, and work on the next one.
    #[test]
    fn threads_that_sleep_are_woken() {
        let src = content(20 * BLOCK);
        for threads in [2, 4] {
            let mut w = small(threads, 8);
            w.write_all(&src).unwrap();
            for _ in 0..4 {
                w.end_frame().unwrap();
                let (shared, started) = (w.team.shared.clone(), w.team.threads.len());
                assert!(started > 0);
                until("all threads sleep", || shared.lock().idle == started);
                // One full batch, for which there is no need to start a thread. The caller does not wait
                // for it, so it does not compress it either.
                let before = by_workers(&w);
                w.write_all(&src[..BLOCK + 1]).unwrap();
                assert_eq!(w.team.threads.len(), started);
                until("a thread compresses", || by_workers(&w) > before);
            }
            w.finish().unwrap();
        }
    }

    /// Any number of jobs, one after the other, and each of them does its work.
    #[test]
    fn jobs_that_have_ended_leave_room_for_others() {
        let src = content(12 * BLOCK);
        let (mut w, jobs) = with_jobs(3, 4);
        w.write_all(&src[..BLOCK]).unwrap();
        for (i, block) in src[BLOCK..].chunks(BLOCK).enumerate() {
            w.write_all(block).unwrap();
            let job = jobs.lock().unwrap().pop().expect("a job for each batch");
            assert_eq!(by_workers(&w), i);
            job.run();
            assert_eq!(by_workers(&w), i + 1);
        }
        w.finish().unwrap();
    }

    /// A pool that drops jobs gets new ones, and the first that it runs does all the work.
    #[test]
    fn jobs_that_were_dropped_are_replaced() {
        let src = content(12 * BLOCK);
        // With so many batches, the caller compresses none before the end.
        let (mut w, jobs) = with_jobs(3, 32);
        w.write_all(&src[..BLOCK]).unwrap();
        for block in src[BLOCK..].chunks(BLOCK) {
            jobs.lock().unwrap().clear();
            w.write_all(block).unwrap();
            assert_eq!(jobs.lock().unwrap().len(), 1);
        }
        let job = jobs.lock().unwrap().pop().unwrap();
        job.run();
        assert_eq!(by_workers(&w), 11);
        w.finish().unwrap();
    }

    /// `write` sends all batches that are compressed, and does not wait until the memory is used up.
    #[test]
    fn what_is_compressed_leaves_with_the_next_write() {
        let src = content(6 * BLOCK);
        let (mut w, jobs) = with_jobs(2, 16);
        w.write_all(&src[..5 * BLOCK]).unwrap();
        let job = jobs.lock().unwrap().pop().unwrap();
        job.run();
        assert_eq!((by_workers(&w), w.in_flight), (4, 4));
        assert!(w.get_ref().is_empty());
        w.write_all(&src[5 * BLOCK..]).unwrap();
        assert_eq!(w.in_flight, 1);
        let mut back = [0; 4 * BLOCK];
        let mut r = super::super::Reader::new(&w.get_ref()[..]);
        io::Read::read_exact(&mut r, &mut back).unwrap();
        assert_eq!(back, src[..4 * BLOCK]);
        w.finish().unwrap();
    }

    /// Without any thread, the caller does everything.
    #[test]
    fn threads_that_cannot_start_are_not_needed() {
        let src = content(30 * BLOCK);
        let mut w = small(4, 8);
        let hooks = &w.team.shared.test;
        hooks.no_threads.store(true, Ordering::Relaxed);
        w.write_all(&src).unwrap();
        w.try_finish().unwrap();
        assert!(w.team.refused && w.team.threads.is_empty());
        assert_eq!(by_workers(&w), 0);
        // The next frame tries again.
        w.team
            .shared
            .test
            .no_threads
            .store(false, Ordering::Relaxed);
        w.end_frame().unwrap();
        let one = mem::take(w.get_mut());
        w.write_all(&src).unwrap();
        w.try_finish().unwrap();
        assert!(!w.team.threads.is_empty());
        assert_eq!(w.finish().unwrap(), one);
    }

    /// Content of one batch, and content between flushes of one batch, starts no thread. More does, but
    /// never more than asked for, and none is started twice.
    #[test]
    fn threads_start_only_for_enough_work() {
        let src = content(40 * BLOCK);
        let mut w = small(3, 6);
        for _ in 0..3 {
            w.write_all(&src[..BLOCK]).unwrap();
            w.flush().unwrap();
        }
        w.try_finish().unwrap();
        assert_eq!(w.team.threads.len(), 0);
        for _ in 0..3 {
            w.end_frame().unwrap();
            w.write_all(&src).unwrap();
            assert!((1..=2).contains(&w.team.threads.len()));
            w.try_finish().unwrap();
        }
    }
}
