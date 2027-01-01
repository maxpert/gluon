//! Compression of content in memory on several threads: [`compress_into`] and [`ParCompress`].
//!
//! The threads read the content where it is and compress batches of it to buffers. The place of a batch
//! in the output is known once all batches before it are compressed. Whoever compresses the last one
//! that was missing gives a place to all that wait for it. Then the threads copy them, all at the same
//! time, and turn the hashes into checks.

use core::{fmt, mem};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};
use std::thread;

use super::index::{most_len, IndexWriter, Place, Table};
use super::pack::{self, End, OnPanic, Packed, Settings};
use super::{
    record_size, Chain, FrameOptions, Header, CHECK, HEADER_MAX, HEAD_MAX, THREADS_LOG2, WORD,
};
use crate::{Compressor, EncoderDict, Error};

/// The most bytes that [`compress`](super::compress) and [`compress_into`] write for `len` bytes of
/// content. It is a little more than `len`.
///
/// ```
/// use simdlz::frame::{self, FrameOptions};
///
/// let options = FrameOptions::new().index(true);
/// let frame = frame::compress(&[7; 1000], None, &options)?;
/// assert!(frame.len() <= frame::max_frame_len(1000, &options));
/// # Ok::<(), simdlz::Error>(())
/// ```
///
/// Saturates at `usize::MAX`.
pub fn max_frame_len(len: usize, opts: &FrameOptions) -> usize {
    // All defaults have records of the same size.
    let each = record_size(1 << opts.block_log2.unwrap_or(THREADS_LOG2));
    let records = len.div_ceil(each).max(1);
    let index = if opts.index { most_len(records) } else { 0 };
    let heads = records.saturating_mul(WORD + CHECK) + HEAD_MAX - WORD;
    len.saturating_add(HEADER_MAX + index).saturating_add(heads)
}

/// Compresses `src` into one frame at the start of `out`, on up to `threads` threads, of which the
/// calling one is the first. Returns the length of the frame.
///
/// The frame does not depend on the number of threads, **byte for byte.** With the same
/// [block size](FrameOptions::block_size) it is that of [`compress`](super::compress). The defaults differ:
/// 256 KiB here, because each thread holds whole blocks, and 1 MiB there. `src` may be empty.
///
/// ```
/// use simdlz::frame::{self, FrameOptions};
///
/// let data = b"content of any length ".repeat(50_000);
/// let options = FrameOptions::new().block_size(64 * 1024)?;
/// let mut out = vec![0; frame::max_frame_len(data.len(), &options)];
/// let n = frame::compress_into(&data, None, &options, &mut out, 4)?;
/// assert_eq!(out[..n], frame::compress(&data, None, &options)?);
/// # Ok::<(), simdlz::Error>(())
/// ```
///
/// - `out` needs room for the frame and no more. [`max_frame_len`] is always enough. What `out` holds
///   behind the frame, or after an error, is unspecified.
/// - Each thread takes one block at a time, or 64 KiB of content if that is more. So there are never more
///   threads than such pieces, and less content than two of them gains nothing from threads.
/// - The threads are started for each call. To use threads that you have, see [`ParCompress`]. If the
///   system starts fewer threads, the others do all of it.
/// - [`ParCompress::max_memory`] gives the memory. With 0 or 1 threads it is only that of a
///   [`Compressor`]: 40 KiB for blocks of 64 KiB and more, and 64 KiB more if `out` is hardly longer than the
///   frame.
/// - **Use the same `out` again if you can.** The system has to provide new memory while the threads
///   write to it.
///
/// # Errors
///
/// - [`Error::OutputTooSmall`] if the frame does not fit in `out`.
/// - [`Error::InvalidParams`] if there is a `dict` and the options set a block size of more than 64 KiB.
pub fn compress_into(
    src: &[u8],
    dict: Option<&EncoderDict>,
    opts: &FrameOptions,
    out: &mut [u8],
    threads: usize,
) -> Result<usize, Error> {
    let settings = Settings::new(opts, dict)?;
    let threads = pack::threads(threads).min(src.len().div_ceil(settings.batch));
    if threads <= 1 {
        return one_thread(src, &settings, opts, out);
    }
    let job = ParCompress::with_settings(src, settings, opts, out, threads)?;
    thread::scope(|scope| {
        for _ in 1..threads {
            let t = thread::Builder::new().spawn_scoped(scope, || job.work());
            // The threads that there are do all of it.
            if t.is_err() {
                break;
            }
        }
        job.work();
    });
    job.finish()
}

/// Writes the header for `src` to the start of `out`. Returns its length and H.
fn header(
    src: &[u8],
    s: &Settings,
    opts: &FrameOptions,
    out: &mut [u8],
) -> Result<(usize, u32), Error> {
    let fields = Header {
        block_log2: s.block_log2,
        checks: opts.checksum,
        trailer: opts.index,
        content_size: (src.len() > record_size(s.block)).then_some(src.len() as u64),
        dict_id: s.dict_id(),
    };
    let mut b = [0; HEADER_MAX];
    let (n, h) = fields.write(&mut b);
    let to = out.get_mut(..n).ok_or(Error::OutputTooSmall)?;
    to.copy_from_slice(&b[..n]);
    Ok((n, h))
}

/// Writes the index to the start of `out`, and returns its length. For the other arguments, see
/// [`IndexWriter::new`].
fn write_index(
    table: &Table,
    first: usize,
    end: Place,
    h: u32,
    chain: Option<Chain>,
    out: &mut [u8],
) -> Result<usize, Error> {
    let last_check = chain.map_or(0, |c| c.before);
    let mut index = IndexWriter::new(table, first as u64, end, 0, h, last_check);
    if out.len() < index.left() {
        return Err(Error::OutputTooSmall);
    }
    Ok(index.write(table, out))
}

/// Compresses straight to `out`.
fn one_thread(
    src: &[u8],
    s: &Settings,
    opts: &FrameOptions,
    out: &mut [u8],
) -> Result<usize, Error> {
    let (first, h) = header(src, s, opts, out)?;
    let mut chain = opts.checksum.then(|| Chain::new(h));
    let mut table = opts.index.then(Table::new);
    let mut place = Place {
        content: 0,
        stored: first as u64,
    };
    let mut c = Compressor::new();
    let (mut at, mut rest) = (first, src);
    loop {
        let (content, behind) = rest.split_at(rest.len().min(s.batch));
        let end = if behind.is_empty() {
            End::Sized
        } else {
            End::Open
        };
        let len = s.pack(&mut c, content, 0, end, &mut out[at..])?.len;
        let records = &mut out[at..at + len];
        s.walk(records, &mut place, chain.as_mut(), table.as_mut())?;
        at += len;
        rest = behind;
        if rest.is_empty() {
            break;
        }
    }
    if let Some(table) = &table {
        at += write_index(table, first, place, h, chain, &mut out[at..])?;
    }
    Ok(at)
}

/// A batch that has its place in the output.
struct Placed<'a> {
    from: Vec<u8>,
    to: &'a mut [u8],
    /// Where its content starts, and the checks before it.
    content: u64,
    chain: Option<Chain>,
}

/// What a thread does next.
enum Task<'a> {
    Copy(Placed<'a>),
    /// Compress the batch of this number to this memory, which may have to be allocated.
    Pack(usize, Vec<u8>),
    /// Everything is in use by other threads. One of them will wake this one.
    Wait,
    /// Nothing is left to take.
    Leave,
}

/// What a thread brings back.
enum Done {
    Copied(Vec<u8>),
    Packed(usize, Vec<u8>, Result<Packed, Error>),
}

struct State<'a> {
    /// The next batch to compress, and the next one to get a place.
    next: usize,
    placed: usize,
    /// Compressed batches that wait for the ones before them, at their number modulo the length.
    ring: Vec<Option<(Vec<u8>, Packed)>>,
    copies: Vec<Placed<'a>>,
    free: Vec<Vec<u8>>,
    /// How many buffers there are.
    made: usize,
    /// How many threads sleep.
    waiting: usize,
    /// How many calls of [`ParCompress::work`] have a compressor.
    active: usize,
    /// The output behind the batches that have a place.
    rest: &'a mut [u8],
    /// Where `rest` starts, in the content and in the frame.
    place: Place,
    chain: Option<Chain>,
    table: Option<Table>,
    error: Option<Error>,
    /// A thread has panicked.
    broken: bool,
}

/// The compression of content in memory on threads of your own, such as those of a pool.
/// [`compress_into`] does the same on threads that it starts.
///
/// Several threads call [`ParCompress::work`], at the same time. When all calls have returned, one thread
/// calls [`ParCompress::finish`]. **The output is not complete without it.**
///
/// ```
/// use std::thread;
/// use simdlz::frame::{self, FrameOptions, ParCompress};
///
/// let data = b"content of any length ".repeat(50_000);
/// let options = FrameOptions::new().block_size(64 * 1024)?;
/// let mut out = vec![0; frame::max_frame_len(data.len(), &options)];
///
/// let job = ParCompress::new(&data, None, &options, &mut out, 3)?;
/// // With rayon, this is `rayon::scope`.
/// thread::scope(|scope| {
///     for _ in 0..3 {
///         scope.spawn(|| job.work());
///     }
/// });
/// let n = job.finish()?;
/// assert_eq!(out[..n], frame::compress(&data, None, &options)?);
/// # Ok::<(), simdlz::Error>(())
/// ```
#[must_use = "the output is not complete without `finish`"]
pub struct ParCompress<'a> {
    src: &'a [u8],
    settings: Settings,
    /// The length of the header, and its hash.
    first: usize,
    h: u32,
    batches: usize,
    /// The most calls of [`ParCompress::work`] at a time.
    threads: usize,
    state: Mutex<State<'a>>,
    /// A thread that sleeps can go on.
    change: Condvar,
}

impl<'a> ParCompress<'a> {
    /// Prepares the compression of `src` into one frame at the start of `out`, on up to `threads` threads
    /// at a time. The arguments are those of [`compress_into`].
    ///
    /// # Errors
    ///
    /// - [`Error::OutputTooSmall`] if not even the header fits in `out`.
    /// - [`Error::InvalidParams`] if there is a `dict` and the options set a block size of more than 64 KiB.
    pub fn new(
        src: &'a [u8],
        dict: Option<&EncoderDict>,
        opts: &FrameOptions,
        out: &'a mut [u8],
        threads: usize,
    ) -> Result<ParCompress<'a>, Error> {
        let threads = pack::threads(threads);
        ParCompress::with_settings(src, Settings::new(opts, dict)?, opts, out, threads)
    }
    fn with_settings(
        src: &'a [u8],
        settings: Settings,
        opts: &FrameOptions,
        out: &'a mut [u8],
        threads: usize,
    ) -> Result<ParCompress<'a>, Error> {
        let (first, h) = header(src, &settings, opts, out)?;
        let batches = src.len().div_ceil(settings.batch).max(1);
        let buffers = pack::batches(threads).min(batches);
        Ok(ParCompress {
            src,
            settings,
            first,
            h,
            batches,
            threads,
            state: Mutex::new(State {
                next: 0,
                placed: 0,
                ring: (0..buffers).map(|_| None).collect(),
                copies: Vec::with_capacity(buffers),
                free: Vec::with_capacity(buffers),
                made: 0,
                waiting: 0,
                active: 0,
                rest: &mut out[first..],
                place: Place {
                    content: 0,
                    stored: first as u64,
                },
                chain: opts.checksum.then(|| Chain::new(h)),
                // At most one point for each batch but the first. The memory is allocated here, and not by
                // a thread that holds the lock.
                table: opts.index.then(|| Table::with_room(batches - 1)),
                error: None,
                broken: false,
            }),
            change: Condvar::new(),
        })
    }
    /// The most heap memory, in bytes, that a compression on `threads` threads uses at any time for this
    /// [block size](FrameOptions::block_size), with a dictionary of `dict_len` bytes, or 0 for none. It
    /// holds for any number of calls of [`ParCompress::work`].
    ///
    /// The content, the output, the stacks of the threads and the [`EncoderDict`] come on top, and
    /// [`Encoder::INDEX_MEMORY`](super::Encoder::INDEX_MEMORY) with an [index](FrameOptions::index).
    ///
    /// ```
    /// use simdlz::frame::ParCompress;
    ///
    /// const LIMIT: usize = 3 << 18;
    /// const { assert!(ParCompress::max_memory(65_536, 0, 4) <= LIMIT) };
    /// ```
    pub const fn max_memory(block_size: usize, dict_len: usize, threads: usize) -> usize {
        // Each buffer can also be in the lists.
        let more = size_of::<Option<(Vec<u8>, Packed)>>()
            + size_of::<Placed<'static>>()
            + size_of::<Vec<u8>>();
        pack::most_memory(block_size, dict_len, threads, false, more)
    }
    /// Takes part in the compression, and returns when there is nothing left to take. Call it on each
    /// thread that is to help, once.
    ///
    /// It can be called late, and any number of times. While as many calls are at work as
    /// [`ParCompress::new`] was told, a further one returns at once, because there is no memory for it.
    /// Nothing is lost by that: the others go on until all is done.
    ///
    /// It can wait, but only for a thread that is in this function too and is compressing or copying at
    /// that time, so for no longer than one piece takes. It never waits for a call that has not started,
    /// so it cannot block a pool for ever.
    pub fn work(&self) {
        let mut g = self.lock();
        if g.active == self.threads {
            return;
        }
        g.active += 1;
        drop(g);
        self.help();
        // Only now, because the memory of the compressor is free.
        self.lock().active -= 1;
    }
    /// Does tasks until there is none left to take.
    fn help(&self) {
        let guard = OnPanic(|| {
            self.lock().broken = true;
            self.change.notify_all();
        });
        let mut c = Compressor::new();
        let mut g = self.lock();
        loop {
            match self.take(&mut g) {
                Task::Leave => break,
                Task::Wait => {
                    g.waiting += 1;
                    g = self.change.wait(g).unwrap_or_else(PoisonError::into_inner);
                    g.waiting -= 1;
                }
                task => {
                    drop(g);
                    let done = self.run(task, &mut c);
                    g = self.lock();
                    if self.put(&mut g, done) {
                        self.change.notify_all();
                    }
                }
            }
        }
        drop(g);
        guard.disarm();
    }
    /// Does what no thread has taken, and returns the length of the frame.
    ///
    /// # Errors
    ///
    /// - [`Error::OutputTooSmall`] if the frame does not fit in the output.
    /// - [`Error::InvalidState`] if a call of [`ParCompress::work`] has panicked.
    pub fn finish(self) -> Result<usize, Error> {
        // Nobody else is at work any more, so this does not wait.
        self.work();
        let g = self.state.into_inner();
        let g = g.unwrap_or_else(PoisonError::into_inner);
        if let Some(e) = g.error {
            return Err(e);
        }
        if g.broken || g.placed < self.batches || !g.copies.is_empty() {
            return Err(Error::InvalidState);
        }
        let mut len = g.place.stored as usize;
        if let Some(table) = &g.table {
            len += write_index(table, self.first, g.place, self.h, g.chain, g.rest)?;
        }
        Ok(len)
    }

    fn lock(&self) -> MutexGuard<'_, State<'a>> {
        // Nothing that can panic runs under the lock.
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }
    /// The next task. Copies come first, because they make buffers free.
    ///
    /// If this is [`Task::Wait`], another thread has a task: no buffer is free, and the ones that wait
    /// for a place wait for a batch that a thread is compressing.
    fn take(&self, g: &mut State<'a>) -> Task<'a> {
        if g.error.is_some() || g.broken {
            return Task::Leave;
        }
        if let Some(copy) = g.copies.pop() {
            return Task::Copy(copy);
        }
        if g.next == self.batches {
            return Task::Leave;
        }
        let buffer = match g.free.pop() {
            Some(buffer) => buffer,
            None if g.made < g.ring.len() => {
                g.made += 1;
                Vec::new()
            }
            None => return Task::Wait,
        };
        g.next += 1;
        Task::Pack(g.next - 1, buffer)
    }
    /// Does a task, without the lock.
    fn run(&self, task: Task<'a>, c: &mut Compressor) -> Done {
        match task {
            Task::Copy(p) => {
                p.to.copy_from_slice(&p.from[..p.to.len()]);
                if let Some(mut chain) = p.chain {
                    let mut place = Place {
                        content: p.content,
                        stored: 0,
                    };
                    let r = self.settings.walk(p.to, &mut place, Some(&mut chain), None);
                    debug_assert!(r.is_ok(), "`pack` wrote these records");
                }
                Done::Copied(p.from)
            }
            Task::Pack(i, mut buffer) => {
                if buffer.is_empty() {
                    buffer = vec![0; self.settings.room()];
                }
                let from = i * self.settings.batch;
                let rest = &self.src[from..];
                let content = &rest[..rest.len().min(self.settings.batch)];
                let end = if content.len() == rest.len() {
                    End::Sized
                } else {
                    End::Open
                };
                #[cfg(test)]
                pack::maybe_panic(content);
                let packed = self.settings.pack(c, content, 0, end, &mut buffer);
                Done::Packed(i, buffer, packed)
            }
            Task::Wait | Task::Leave => unreachable!("not a task"),
        }
    }
    /// Takes back what a thread has done. Returns whether threads have to be woken.
    fn put(&self, g: &mut State<'a>, done: Done) -> bool {
        match done {
            Done::Copied(buffer) => g.free.push(buffer),
            Done::Packed(_, _, Err(e)) => g.error = Some(e),
            Done::Packed(i, buffer, Ok(packed)) => {
                let n = g.ring.len();
                g.ring[i % n] = Some((buffer, packed));
                self.place(g);
            }
        }
        g.waiting > 0
    }
    /// Gives a place to each batch that has all batches before it.
    fn place(&self, g: &mut State<'a>) {
        let n = g.ring.len();
        while let Some((from, packed)) = g.ring[g.placed % n].take() {
            let rest = mem::take(&mut g.rest);
            let Some((to, rest)) = rest.split_at_mut_checked(packed.len) else {
                g.error = Some(Error::OutputTooSmall);
                return;
            };
            g.rest = rest;
            let content = g.place.content;
            if let Some(table) = &mut g.table {
                // The table keeps places that are a multiple of the content of a batch apart, so it would
                // refuse the other blocks of the batch.
                if g.placed > 0 {
                    table.offer(g.place);
                }
            }
            g.copies.push(Placed {
                from,
                to,
                content,
                chain: g.chain,
            });
            if let Some(chain) = &mut g.chain {
                packed.skip(chain, content);
            }
            g.placed += 1;
            g.place.content = self.src.len().min(g.placed * self.settings.batch) as u64;
            g.place.stored += packed.len as u64;
        }
    }
}

impl fmt::Debug for ParCompress<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ParCompress")
            .field("content", &self.src.len())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    use super::super::compress;
    use super::super::pack::PANIC;
    use super::*;

    const BLOCK: usize = 256;

    fn opts() -> FrameOptions {
        FrameOptions::new().block_size(BLOCK).unwrap()
    }
    fn content(n: usize) -> Vec<u8> {
        (0..n as u32)
            .map(|i| (i.wrapping_mul(i) >> 9) as u8)
            .collect()
    }
    /// A compression whose batches are one block, with this many buffers.
    fn small<'a>(src: &'a [u8], out: &'a mut [u8], buffers: usize) -> ParCompress<'a> {
        let mut s = Settings::without_dict(&opts());
        s.batch = BLOCK;
        let mut job = ParCompress::with_settings(src, s, &opts(), out, 1).unwrap();
        job.threads = 3;
        job.lock().ring.resize_with(buffers, || None);
        job
    }

    /// Goes through all orders in which the threads can take turns, by going back to each choice. A
    /// thread that waits goes on only after it was woken.
    struct Orders {
        path: Vec<(usize, usize)>,
        at: usize,
    }
    impl Orders {
        fn pick(&mut self, of: usize) -> usize {
            if self.at == self.path.len() {
                self.path.push((0, of));
            }
            self.at += 1;
            self.path[self.at - 1].0
        }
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

    /// No thread ever sleeps when nobody would wake it, and the bytes are always the same.
    #[test]
    fn every_order_of_the_threads_gives_the_same_bytes() {
        for (threads, buffers, blocks) in [(2, 1, 4), (2, 2, 4), (2, 3, 5), (3, 2, 3), (3, 3, 3)] {
            let src = content(blocks * BLOCK - 5);
            let want = compress(&src, None, &opts()).unwrap();
            let mut orders = Orders {
                path: Vec::new(),
                at: 0,
            };
            let mut slept = 0;
            loop {
                let mut out = vec![0; want.len()];
                let job = small(&src, &mut out, buffers);
                let mut c = Compressor::new();
                // What each thread has. None is a thread that sleeps.
                let mut threads: Vec<Option<Task>> =
                    (0..threads).map(|_| Some(Task::Wait)).collect();
                while !threads.is_empty() {
                    let awake: Vec<usize> = (0..threads.len())
                        .filter(|&i| threads[i].is_some())
                        .collect();
                    assert!(!awake.is_empty(), "all sleep: {:?}", orders.path);
                    let i = awake[orders.pick(awake.len())];
                    let mut g = job.lock();
                    match threads[i].take().unwrap() {
                        Task::Wait => {}
                        task => {
                            drop(g);
                            let done = job.run(task, &mut c);
                            g = job.lock();
                            if job.put(&mut g, done) {
                                g.waiting = 0;
                                for t in &mut threads {
                                    t.get_or_insert(Task::Wait);
                                }
                            }
                        }
                    }
                    threads[i] = match job.take(&mut g) {
                        Task::Leave => {
                            threads.remove(i);
                            continue;
                        }
                        Task::Wait => {
                            g.waiting += 1;
                            slept += 1;
                            None
                        }
                        task => Some(task),
                    };
                }
                assert_eq!(job.finish(), Ok(want.len()), "{:?}", orders.path);
                assert!(out == want, "{:?}", orders.path);
                if !orders.advance() {
                    break;
                }
            }
            assert!(slept > 0 || buffers >= threads);
        }
    }

    /// More calls than threads need no memory: they return at once, and nothing is missing.
    #[test]
    fn a_call_too_many_does_nothing() {
        let src = content(8 * BLOCK);
        let want = compress(&src, None, &opts()).unwrap();
        let mut out = vec![0; want.len()];
        let job = small(&src, &mut out, 3);
        let next_and_active = || {
            let g = job.lock();
            (g.next, g.active)
        };
        job.lock().active = job.threads;
        job.work();
        assert_eq!(next_and_active(), (0, job.threads));
        job.lock().active -= 1;
        job.work();
        assert_eq!(next_and_active(), (8, job.threads - 1));
        job.lock().active = 0;
        assert_eq!(job.finish(), Ok(want.len()));
        assert!(out == want);
    }

    /// After a panic in any batch, no thread waits for ever.
    #[test]
    fn a_panic_in_a_batch_ends_all_threads() {
        for bad in 0..8 {
            let mut src = content(8 * BLOCK);
            src[bad * BLOCK..][..PANIC.len()].copy_from_slice(PANIC);
            let mut out = vec![0; max_frame_len(src.len(), &opts())];
            let job = small(&src, &mut out, 3);
            thread::scope(|scope| {
                for _ in 0..3 {
                    scope.spawn(|| catch_unwind(AssertUnwindSafe(|| job.work())));
                }
            });
            assert_eq!(job.finish(), Err(Error::InvalidState));

            let mut src = content(3 << 16);
            src[(bad % 3) << 16..][..PANIC.len()].copy_from_slice(PANIC);
            let mut out = vec![0; max_frame_len(src.len(), &opts())];
            let r = catch_unwind(AssertUnwindSafe(|| {
                compress_into(&src, None, &opts(), &mut out, 3)
            }));
            assert!(r.is_err());
        }
    }
}
