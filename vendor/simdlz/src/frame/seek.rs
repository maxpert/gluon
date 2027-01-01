use core::fmt;
use core::marker::PhantomData;
use core::ops::Range;
use std::io;
use std::panic::resume_unwind;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use super::cursor::Cursor;
use super::index::{self, least_record, Footer, Place, FOOTER};
use super::own::{is_own, memory, verified, Room, UserData};
use super::source::{ReadAt, Window};
use super::{
    head_len, header_len, int, low32, split, Header, Kind, Records, Trailer, CHECK, HEADER_FIXED,
    HEADER_MAX, HEAD_MAX, TRAILER_HEAD, WORD,
};
use crate::{Dict, Error, MAX_BLOCK_SIZE};

/// Options for [`Seekable`]: the dictionary, and limits for input that you do not trust.
///
/// ```
/// use simdlz::frame::SeekOptions;
///
/// let options = SeekOptions::new()
///     .max_content(1 << 30) // 1 GiB
///     .max_block_size(16 * 1024);
/// ```
#[derive(Debug, Clone)]
pub struct SeekOptions {
    dict: Option<(Dict, u32)>,
    max_content: u64,
    max_block_size: usize,
    max_points: usize,
}

impl SeekOptions {
    /// The default options: no dictionary, no limit for the content, all block sizes, and at most
    /// 262,144 points.
    pub fn new() -> SeekOptions {
        SeekOptions {
            dict: None,
            max_content: u64::MAX,
            max_block_size: MAX_BLOCK_SIZE,
            max_points: 1 << 18,
        }
    }
    /// Sets the dictionary for frames that need one. It is shared, not copied. Other frames ignore it.
    pub fn dict(mut self, dict: &Dict) -> SeekOptions {
        self.dict = Some((dict.clone(), low32(dict.as_bytes())));
        self
    }
    /// Sets the largest content to accept, in bytes, for all frames together. The default is no limit.
    ///
    /// Set it before you allocate [`Seekable::content_len`] bytes for input that you do not trust: a
    /// short frame can have a very large content, or claim it.
    pub fn max_content(mut self, max: u64) -> SeekOptions {
        self.max_content = max;
        self
    }
    /// Sets the largest block size to accept, in bytes. The default is 1 MiB, which accepts every frame.
    /// The memory of a [`Cursor`] depends on it, up to 128 KiB: larger blocks need no more.
    pub fn max_block_size(mut self, max: usize) -> SeekOptions {
        self.max_block_size = max;
        self
    }
    /// Sets how many points a [`Seekable`] keeps at most: places in the content where reading can
    /// start. The default is 262,144; less than 16 counts as 16.
    ///
    /// A point takes 24 bytes. If there are more, about every second one is dropped, and reading at a
    /// position takes longer. Each joined frame needs one point and 64 bytes. If there are too many
    /// frames for the limit, that is [`Error::LimitExceeded`]. So is more than `max` frames with
    /// [user data](Seekable::user_data), each of which takes 24 bytes.
    pub fn max_points(mut self, max: usize) -> SeekOptions {
        self.max_points = max.max(16);
        self
    }
}

impl Default for SeekOptions {
    fn default() -> SeekOptions {
        SeekOptions::new()
    }
}

// ------------------------------------------------------------------ the shared value

/// The start of a block. Positions count over all frames.
#[derive(Debug, Clone, Copy)]
pub(super) struct Point {
    pub(super) content: u64,
    pub(super) stored: u64,
    pub(super) frame: u32,
    /// The record is the first one of its frame. These points are never dropped.
    first: bool,
}

/// A frame with content.
pub(super) struct Frame {
    pub(super) header: Header,
    pub(super) h: u32,
    /// Where its content starts.
    pub(super) content: u64,
    /// The end of its content and of its last record.
    pub(super) end: Place,
}

/// Where a frame with data of an application has its trailers.
#[derive(Debug, Clone, Copy)]
struct Own {
    /// The content before the end of the frame.
    content: u64,
    /// Where the first trailer starts.
    stored: u64,
    h: u32,
}

pub(super) struct Shared<S> {
    pub(super) source: S,
    pub(super) dict: Option<Dict>,
    pub(super) frames: Vec<Frame>,
    /// In order. The first one is at the start of the content, unless there is none.
    pub(super) points: Vec<Point>,
    own: Vec<Own>,
    pub(super) content: u64,
    /// The points come from the index of each frame.
    pub(super) indexed: bool,
}

/// Compressed frames that are open for reading at any position, by any number of threads.
///
/// ```
/// use std::fs::File;
/// use std::io::{self, Read, Seek, SeekFrom, Write};
/// use simdlz::frame::{FrameOptions, SeekOptions, Seekable, Writer};
///
/// # let path = std::env::temp_dir().join(format!("simdlz-doc-{}", std::process::id()));
/// // Compress, with an index at the end of the file.
/// let options = FrameOptions::new().index(true);
/// let mut writer = Writer::new(File::create(&path)?, &options);
/// for i in 0..100_000 {
///     writeln!(writer, "line {i:06}")?;
/// }
/// writer.finish()?;
///
/// // Read 12 bytes from the middle.
/// let file = Seekable::open(File::open(&path)?, &SeekOptions::new())?;
/// let mut line = [0; 12];
/// file.cursor().read_at(&mut line, 50_000 * 12)?;
/// assert_eq!(&line, b"line 050000\n");
/// # drop(file);
/// # std::fs::remove_file(&path)?;
/// # Ok::<(), io::Error>(())
/// ```
///
/// - **[`Seekable::open`]** needs the [index](super::FrameOptions::index), and reads little more than
///   that. **[`Seekable::scan`]** works for every frame, but has to visit all blocks.
/// - **Threads:** a `Seekable` does not change once it is open, so threads can share it without a
///   lock. Each thread needs a [`Cursor`] of its own, which has the memory to work in. A clone is cheap:
///   it shares everything.
/// - **All of the content:** [`Seekable::decompress_into`] uses several threads. For threads of your
///   own, there are [`Seekable::pieces`].
/// - Joined frames are one content.
///
/// # What a read costs
///
/// A block can only be decompressed from its start. It stops behind the wanted byte, or up to 64 KiB later.
/// So a read of 100 bytes from blocks of 64 KiB decompresses 64 KiB, and from blocks of 1 MiB half of a block
/// on average, and at most all of it. No other block is read. For small reads at random positions, choose
/// smaller blocks. If there is no point for each block, the cursor also goes over the blocks from the last
/// point on, without decompressing them. In a file, each of them can take a read.
///
/// Reading on behind a read costs only what is new, and so does going forwards in the same block. The cursor
/// keeps the end of what it has decompressed of a block, at least 64 KiB of it, and going back in that costs a
/// copy. But if the last part of a block went straight to your buffer, the cursor does not have it. Going back
/// to anything that it does not have decompresses the block from its start again, even for one byte.
///
/// # What is checked
///
/// Opening checks the index, the headers and all sizes, but no block. A read checks the blocks that it
/// uses, and that they belong at this position in the content. An error of the position by a multiple of
/// 4 GiB is not noticed. The [module documentation](super#what-the-checks-find) lists what else is not.
/// A read says nothing about the other blocks: to know that all of a file is right, read all of it. When
/// all was read, the result is the one of [`decompress`](super::decompress).
///
/// The source must not change while it is open: see [`ReadAt`].
///
/// In frames [without checks](super::FrameOptions::checksum), damage may go unnoticed, and a wrong index
/// too. The checks are no protection against an attacker, who can make an index that leads
/// to other content than the one that [`decompress`](super::decompress) returns.
/// [`Seekable::scan`] does not use the index.
///
/// # Memory
///
/// - 24 bytes for each point. There is at most one for every 64 KiB of content.
/// - 64 bytes for each joined frame, and 24 more for each with [user data](Seekable::user_data).
///
/// [`SeekOptions::max_points`] limits all of them. Opening can need three times as much for a moment, and
/// up to 2.4 MiB for the index of one frame. What a frame claims is checked before memory is allocated
/// for it.
pub struct Seekable<S>(Arc<Shared<S>>);

const _: () = {
    const fn shared<T: Send + Sync>() {}
    shared::<Seekable<&[u8]>>();
    shared::<Seekable<std::fs::File>>();
    shared::<Cursor<std::fs::File>>();
};

impl<S> Clone for Seekable<S> {
    fn clone(&self) -> Seekable<S> {
        Seekable(self.0.clone())
    }
}

/// What `open` and `scan` collect.
struct Builder<'a> {
    options: &'a SeekOptions,
    frames: Vec<Frame>,
    points: Vec<Point>,
    own: Vec<Own>,
    /// The least content between two points. The first one of a frame does not count.
    gap: u64,
    /// The content so far.
    content: u64,
}

/// What a frame starts with, after the checks.
struct Start {
    header: Header,
    h: u32,
    /// The length of the header.
    len: usize,
}

impl Builder<'_> {
    fn new(options: &SeekOptions) -> Builder<'_> {
        Builder {
            options,
            frames: Vec::new(),
            points: Vec::new(),
            own: Vec::new(),
            gap: 0,
            content: 0,
        }
    }
    /// Reads the header that `b` starts with. Checks everything but the size of the content.
    fn start(&self, b: &[u8]) -> Result<Start, Error> {
        let len = header_len(b)?;
        let (header, h) = Header::parse(split(b, len)?.0)?;
        if header.block_size() > self.options.max_block_size {
            return Err(Error::LimitExceeded);
        }
        if let Some(id) = header.dict_id {
            match &self.options.dict {
                None => return Err(Error::DictRequired),
                Some(d) if d.1 != id => return Err(Error::DictMismatch),
                _ => {}
            }
        }
        if header.content_size > Some(self.room()) {
            return Err(Error::LimitExceeded);
        }
        Ok(Start { header, h, len })
    }
    /// How much more content the limit allows.
    fn room(&self) -> u64 {
        self.options.max_content - self.content
    }
    /// Adds a point. They come in order, or all in reverse.
    fn point(&mut self, p: Point) -> Result<(), Error> {
        let near = |points: &[Point], gap| {
            let last = points.last();
            !p.first && last.is_some_and(|l| l.content.abs_diff(p.content) < gap)
        };
        if near(&self.points, self.gap) {
            return Ok(());
        }
        let most = self.options.max_points;
        if self.points.len() == most {
            // Those that are not the first ones will be at most half of the limit.
            let span = self.points[0].content.abs_diff(p.content);
            self.gap = (2 * self.gap).max(span / (most as u64 / 2) + 1);
            let (gap, mut last) = (self.gap, None);
            self.points.retain(|q| {
                let keep = q.first || last.is_none_or(|l: u64| l.abs_diff(q.content) >= gap);
                if keep {
                    last = Some(q.content);
                }
                keep
            });
            // Otherwise every few points would do this again.
            if self.points.len() > most / 4 * 3 {
                return Err(Error::LimitExceeded);
            }
            if near(&self.points, gap) {
                return Ok(());
            }
        }
        if self.points.len() == self.points.capacity() {
            let more = self.points.len().max(16).min(most - self.points.len());
            self.points.reserve_exact(more);
        }
        self.points.push(p);
        Ok(())
    }
    /// Adds the trailers of a frame, if one of them has data of an application. They come in order, or all
    /// in reverse.
    fn own(&mut self, own: Option<Own>) -> Result<(), Error> {
        if self.own.len() + own.iter().len() > self.options.max_points {
            return Err(Error::LimitExceeded);
        }
        self.own.extend(own);
        Ok(())
    }
    /// Checks the only record of a frame without content: `b` is all of it.
    fn check_empty(start: &Start, b: &[u8]) -> Result<(), Error> {
        let mut records = Records::new(&start.header, start.h);
        let (head, check) = split(b, WORD)?;
        let r = records.read(split(b, head_len(head)?)?.0, 0)?;
        if r.kind != Kind::Last || check.len() != records.check_len() {
            return Err(Error::Corrupt);
        }
        records.verify(head, check)
    }

    /// Reads the index of the frame that ends at `end`, and returns where the frame starts. The
    /// content positions of its points count from the end of everything.
    fn read_index<S: ReadAt>(
        &mut self,
        source: &S,
        window: &mut Window,
        end: u64,
    ) -> io::Result<u64> {
        if end < (HEADER_FIXED + 1 + WORD + TRAILER_HEAD + FOOTER) as u64 {
            return Err(Error::NoIndex.into());
        }
        let footer = Footer::parse(window.before(source, end, FOOTER)?)?.ok_or(Error::NoIndex)?;
        let len = TRAILER_HEAD + footer.len;
        let trailer = end.checked_sub(len as u64).ok_or(Error::Corrupt)?;
        let records_end = trailer.checked_sub(footer.others).ok_or(Error::Corrupt)?;
        let start = records_end.checked_sub(footer.end.stored);
        let start = start.ok_or(Error::Corrupt)?;

        let mut b = [0; HEADER_MAX];
        let b = &mut b[..footer.end.stored.min(HEADER_MAX as u64) as usize];
        window.copy(source, start, b)?;
        let s = self.start(b)?;
        let check = if s.header.checks { CHECK } else { 0 };
        let records = footer.end.stored.checked_sub(s.len as u64);
        let records = records.ok_or(Error::Corrupt)?;
        let size = footer.end.content;
        if !s.header.trailer
            || s.header.content_size.is_some_and(|n| n != size)
            || records < (WORD + check) as u64
        {
            return Err(Error::Corrupt.into());
        }
        if size > self.room() {
            return Err(Error::LimitExceeded.into());
        }

        // Other trailers, each of which has to say that another one follows.
        let mut at = records_end;
        let mut own = None;
        while at < trailer {
            let mut b = [0; TRAILER_HEAD];
            if trailer - at < b.len() as u64 {
                return Err(Error::Corrupt.into());
            }
            window.copy(source, at, &mut b)?;
            let t = Trailer::parse(&b, s.h)?;
            at += b.len() as u64;
            if !t.more || t.len as u64 > trailer - at {
                return Err(Error::Corrupt.into());
            }
            at += t.len as u64;
            if is_own(t.tag) {
                own = Some(Own {
                    content: self.content,
                    stored: records_end,
                    h: s.h,
                });
            }
        }
        self.own(own)?;

        let mut last_check = [0; CHECK];
        let last_check = &mut last_check[..check];
        window.copy(source, records_end - check as u64, last_check)?;
        let last_check = int(last_check) as u32;
        let (head, opaque) = window.before(source, end, len)?.split_at(TRAILER_HEAD);
        let t = Trailer::parse(head, s.h)?;
        if t.tag != index::TAG || t.len as usize != footer.len || t.more {
            return Err(Error::Corrupt.into());
        }
        let points = footer.points(opaque, s.h, last_check, s.len as u64, least_record(check))?;

        if size == 0 {
            let mut b = [0; WORD + CHECK];
            if points.len() > 1 || records != (WORD + check) as u64 {
                return Err(Error::Corrupt.into());
            }
            let b = &mut b[..WORD + check];
            window.copy(source, start + s.len as u64, b)?;
            Builder::check_empty(&s, b)?;
            return Ok(start);
        }
        let behind = self.content;
        self.content += size;
        for (i, p) in points.iter().enumerate().rev() {
            self.point(Point {
                content: behind + (size - p.content),
                stored: start + p.stored,
                frame: self.frames.len() as u32,
                first: i == 0,
            })?;
        }
        self.frames.push(Frame {
            header: s.header,
            h: s.h,
            content: behind + size,
            end: Place {
                content: behind,
                stored: records_end,
            },
        });
        Ok(start)
    }
    /// Turns everything around that `read_index` has added.
    fn reverse(&mut self) {
        let (all, frames) = (self.content, self.frames.len() as u32);
        self.points.reverse();
        for p in &mut self.points {
            p.content = all - p.content;
            p.frame = frames - 1 - p.frame;
        }
        self.frames.reverse();
        for f in &mut self.frames {
            f.content = all - f.content;
            f.end.content = all - f.end.content;
        }
        self.own.reverse();
        for o in &mut self.own {
            o.content = all - o.content;
        }
    }

    /// Goes over the records of the frame that starts at `start`, without reading the blocks. Returns
    /// where the frame ends.
    fn read_heads<S: ReadAt>(
        &mut self,
        source: &S,
        window: &mut Window,
        start: u64,
        size: u64,
    ) -> io::Result<u64> {
        // Small blocks are read as a whole, because the next heads come with them.
        let far = Window::LEAST;
        let n = (size - start).min(HEADER_MAX as u64) as usize;
        let s = self.start(window.get(source, start, n, size, far)?)?;
        let ahead = skim(&s.header, 16 * 1024);
        let mut records = Records::new(&s.header, s.h);
        let check = records.check_len();
        let truncated = |at: u64, n: usize| match n as u64 > size - at {
            true => Err(Error::Truncated),
            false => Ok(()),
        };
        let frame = self.frames.len() as u32;
        let mut at = start + s.len as u64;
        let mut first = true;
        loop {
            truncated(at, WORD)?;
            let n = head_len(window.get(source, at, WORD, size, ahead)?)?;
            truncated(at, n)?;
            let room = usize::try_from(self.room()).unwrap_or(usize::MAX);
            let r = records.read(window.get(source, at, n, size, ahead)?, room)?;
            let len = n + r.total + check;
            truncated(at, len)?;
            if r.raw_len > 0 {
                if r.start == 0 {
                    self.point(Point {
                        content: self.content,
                        stored: at,
                        frame,
                        first,
                    })?;
                }
                first = false;
            } else if first {
                Builder::check_empty(&s, window.get(source, at, len, size, ahead)?)?;
            }
            records.pass(&r);
            self.content += r.raw_len as u64;
            at += len as u64;
            if r.kind == Kind::Last {
                break;
            }
        }
        if records.content > 0 {
            self.frames.push(Frame {
                header: s.header,
                h: s.h,
                content: self.content - records.content,
                end: Place {
                    content: self.content,
                    stored: at,
                },
            });
        }
        let (stored, mut own) = (at, None);
        let mut more = s.header.trailer;
        while more {
            truncated(at, TRAILER_HEAD)?;
            let head = window.get(source, at, TRAILER_HEAD, size, TRAILER_HEAD)?;
            let t = Trailer::parse(head, s.h)?;
            at += TRAILER_HEAD as u64;
            truncated(at, t.len as usize)?;
            at += t.len as u64;
            more = t.more;
            if is_own(t.tag) {
                own = Some(Own {
                    content: self.content,
                    stored,
                    h: s.h,
                });
            }
        }
        self.own(own)?;
        Ok(at)
    }

    fn build<S>(self, source: S, indexed: bool) -> Seekable<S> {
        Seekable(Arc::new(Shared {
            source,
            dict: self.options.dict.as_ref().map(|d| d.0.clone()),
            frames: self.frames,
            points: self.points,
            own: self.own,
            content: self.content,
            indexed,
        }))
    }
}

/// How much to read of a record that is probably skipped: only its head, if the blocks have at least
/// `large` bytes. One read for several small records takes less time than one for each.
pub(super) fn skim(header: &Header, large: usize) -> usize {
    if header.block_size() >= large {
        HEAD_MAX + CHECK
    } else {
        Window::LEAST
    }
}

impl<S: ReadAt> Seekable<S> {
    /// Opens one or more joined frames that all have an [index](super::FrameOptions::index).
    ///
    /// It starts at the end. For a file, it takes two or three reads for each frame, and less if the
    /// frames are small.
    ///
    /// # Errors
    ///
    /// - [`Error::NoIndex`] if a frame has no index, if `source` is not a frame, or if its end is
    ///   missing. [`Seekable::scan`] tells which it is, and does not need an index.
    /// - The errors of [`decompress`](super::decompress) for headers, limits and damage.
    /// - Those of `source`.
    ///
    /// They are [`io::Error`]s, with the [`Error`] inside:
    ///
    /// ```
    /// use std::io;
    /// use simdlz::frame::{self, FrameOptions, ReadAt, SeekOptions, Seekable};
    /// use simdlz::Error;
    ///
    /// fn open<S: ReadAt + Clone>(source: S) -> io::Result<Seekable<S>> {
    ///     let options = SeekOptions::new();
    ///     match Seekable::open(source.clone(), &options) {
    ///         Err(e) if e.get_ref().and_then(|e| e.downcast_ref()) == Some(&Error::NoIndex) => {
    ///             Seekable::scan(source, &options)
    ///         }
    ///         result => result,
    ///     }
    /// }
    ///
    /// let packed = frame::compress(b"content", None, &FrameOptions::new())?; // No index.
    /// assert_eq!(open(&packed[..])?.content_len(), 7);
    /// # Ok::<(), io::Error>(())
    /// ```
    pub fn open(source: S, options: &SeekOptions) -> io::Result<Seekable<S>> {
        let mut end = source.size()?;
        if end == 0 {
            return Err(Error::Truncated.into());
        }
        let (mut b, mut window) = (Builder::new(options), Window::default());
        while end > 0 {
            end = b.read_index(&source, &mut window, end)?;
        }
        b.reverse();
        Ok(b.build(source, true))
    }
    /// Opens one or more joined frames of any kind. An index is not needed and not used.
    ///
    /// It goes from block to block and reads only their lengths. In memory that takes far less time than
    /// decompression. In a file, it can take a read for each block.
    ///
    /// # Errors
    ///
    /// The errors of [`decompress`](super::decompress) for headers, lengths and limits, and those of
    /// `source`.
    pub fn scan(source: S, options: &SeekOptions) -> io::Result<Seekable<S>> {
        let size = source.size()?;
        if size == 0 {
            return Err(Error::Truncated.into());
        }
        let (mut b, mut window) = (Builder::new(options), Window::default());
        let mut at = 0;
        while at < size {
            at = b.read_heads(&source, &mut window, at, size)?;
        }
        Ok(b.build(source, false))
    }
    /// Returns the [data of an application](super::Encoder::add_user_data) that has this tag, from all
    /// frames, in order. No content is read or decompressed for it.
    ///
    /// `max` is the most memory for it, in bytes. Each entry counts 132 bytes more than its data.
    ///
    /// ```
    /// use std::io::Write;
    /// use simdlz::frame::{FrameOptions, SeekOptions, Seekable, Writer};
    ///
    /// const SCHEMA: u32 = 0x1C2E_77B0;
    /// let options = FrameOptions::new().index(true).user_data(1000);
    /// let mut writer = Writer::new(Vec::new(), &options);
    /// writer.write_all(b"1;one")?;
    /// writer.add_user_data(SCHEMA, b"id;name")?;
    /// let file = Seekable::open(writer.finish()?, &SeekOptions::new())?;
    ///
    /// let schema = file.user_data(SCHEMA, 10_000)?;
    /// assert_eq!(schema[0].bytes, b"id;name");
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// - [`Error::InvalidParams`] if no application can use `tag`.
    /// - [`Error::LimitExceeded`] if there is more than `max` allows.
    /// - [`Error::ChecksumMismatch`] or [`Error::Corrupt`] if the data is damaged.
    /// - Those of the source.
    pub fn user_data(&self, tag: u32, max: usize) -> io::Result<Vec<UserData>> {
        if !is_own(tag) {
            return Err(Error::InvalidParams.into());
        }
        let s = &*self.0;
        let mut room = Room { most: max, used: 0 };
        let (mut found, window) = (Vec::new(), Window::default());
        for own in &s.own {
            let mut at = own.stored;
            loop {
                let mut head = [0; TRAILER_HEAD];
                window.copy(&s.source, at, &mut head)?;
                let t = Trailer::parse(&head, own.h)?;
                at += TRAILER_HEAD as u64;
                if t.tag == tag {
                    let n = room.take(t.len)?;
                    // The source had this many when it was opened.
                    let mut bytes = memory(n)?;
                    bytes.resize(n, 0);
                    window.copy(&s.source, at, &mut bytes)?;
                    let n = verified(&bytes, own.h)?.len();
                    bytes.truncate(n);
                    found.push(UserData {
                        tag,
                        at: own.content,
                        bytes,
                    });
                }
                at = at.saturating_add(t.len as u64);
                if !t.more {
                    break;
                }
            }
        }
        Ok(found)
    }
    /// Returns a reader of the content, which starts at position 0. Each thread needs its own.
    pub fn cursor(&self) -> Cursor<S> {
        Cursor::new(self.0.clone())
    }
    /// Decompresses the content to the start of `out`, on up to `threads` threads, of which the calling
    /// one is the first. With 0 or 1, it starts no threads.
    ///
    /// ```
    /// use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
    ///
    /// let data = b"abcdefgh".repeat(1_000_000);
    /// let packed = frame::compress(&data, None, &FrameOptions::new().index(true))?;
    ///
    /// let content = Seekable::open(&packed[..], &SeekOptions::new().max_content(1 << 30))?;
    /// let mut out = vec![0; content.content_len() as usize];
    /// content.decompress_into(&mut out, 4)?;
    /// assert_eq!(out, data);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// - The threads take pieces of about 1 MiB, always whole blocks, so there are never more threads than
    ///   such pieces.
    /// - **Use the same `out` again if you can.** The system has to provide new memory while the threads
    ///   write to it, and with several threads that takes a large part of the time.
    /// - The threads are started for each call. To use threads that you have, see
    ///   [`Seekable::pieces`].
    ///
    /// # Errors
    ///
    /// - [`Error::OutputTooSmall`] if `out` is shorter than [`Seekable::content_len`].
    /// - The errors of [`decompress`](super::decompress), and those of the source. If there are
    ///   several, this is the first one in the order of the content.
    ///
    /// After an error, what `out` holds is unspecified.
    ///
    /// # Panics
    ///
    /// Only if a method of the source panics, in any thread.
    pub fn decompress_into(&self, out: &mut [u8], threads: usize) -> io::Result<()>
    where
        S: Send + Sync,
    {
        const LEAST: u64 = 1 << 20;
        let n = usize::try_from(self.0.content).ok();
        let out = n.and_then(|n| out.get_mut(..n));
        let out = out.ok_or(Error::OutputTooSmall)?;
        let pieces: Vec<Piece> = self.pieces(LEAST).collect();
        let work = Work::new(&pieces, out);
        let run = || work.run(&mut self.cursor());
        let mut errors = Vec::new();
        thread::scope(|scope| {
            let mut started = Vec::new();
            for _ in 1..threads.min(pieces.len()) {
                match thread::Builder::new().spawn_scoped(scope, run) {
                    Ok(t) => started.push(t),
                    // The threads that there are do all of it.
                    Err(_) => break,
                }
            }
            errors.extend(run().err());
            for t in started {
                match t.join() {
                    Ok(r) => errors.extend(r.err()),
                    Err(panic) => resume_unwind(panic),
                }
            }
        });
        match errors.into_iter().min_by_key(|e| e.0) {
            Some((_, e)) => Err(e),
            None => Ok(()),
        }
    }
    /// Returns the content in pieces that can be decompressed one by one, in any order and by any
    /// thread, with [`Cursor::decompress_piece`].
    ///
    /// They come in the order of the content and cover all of it. Each has at least `least` bytes, but
    /// the last one can have less. About 1 MiB is a good size: it takes much longer than it takes to
    /// hand out a piece.
    ///
    /// ```
    /// use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
    ///
    /// # let data = b"abcdefgh".repeat(400_000);
    /// # let packed = frame::compress(&data, None, &FrameOptions::new().index(true))?;
    /// let content = Seekable::open(&packed[..], &SeekOptions::new())?;
    /// let mut out = vec![0; content.content_len() as usize];
    ///
    /// std::thread::scope(|scope| {
    ///     // Here with a thread for each piece. A thread pool can do the same.
    ///     let mut rest = &mut out[..];
    ///     let mut threads = Vec::new();
    ///     for piece in content.pieces(1 << 20) {
    ///         let part = rest.split_off_mut(..piece.content_len()).unwrap();
    ///         let mut cursor = content.cursor();
    ///         threads.push(scope.spawn(move || cursor.decompress_piece(part, &piece)));
    ///     }
    ///     threads.into_iter().try_for_each(|t| t.join().unwrap())
    /// })?;
    /// assert_eq!(out, data);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn pieces(&self, least: u64) -> impl Iterator<Item = Piece> + '_ {
        let mut from = 0;
        core::iter::from_fn(move || {
            let points = &self.0.points[from..];
            let start = points.first()?.content;
            let end = start.saturating_add(least.max(1));
            // At least one: the first is before `end`.
            let n = points.partition_point(|p| p.content < end);
            let piece = Piece {
                content: start..points.get(n).map_or(self.0.content, |p| p.content),
                points: from..from + n,
            };
            from += n;
            Some(piece)
        })
    }
}

impl<S> Seekable<S> {
    /// Returns the length of the content, of all frames together. Until all of it was read, this is
    /// only what the frames say.
    pub fn content_len(&self) -> u64 {
        self.0.content
    }
    /// Returns the heap memory in use, in bytes. The dictionary, which is shared, and the source are not
    /// part of it.
    pub fn memory_bytes(&self) -> usize {
        self.0.points.capacity() * size_of::<Point>()
            + self.0.frames.capacity() * size_of::<Frame>()
            + self.0.own.capacity() * size_of::<Own>()
    }
}

impl<S> fmt::Debug for Seekable<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Seekable")
            .field("content", &self.0.content)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

/// A part of the content that can be decompressed without the others: see [`Seekable::pieces`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Piece {
    pub(super) content: Range<u64>,
    pub(super) points: Range<usize>,
}

impl Piece {
    /// Returns the positions in the content that this piece has.
    pub fn content(&self) -> Range<u64> {
        self.content.clone()
    }
    /// Returns the length of the piece when it is decompressed, or `usize::MAX` if that is more than a
    /// `usize` can hold.
    pub fn content_len(&self) -> usize {
        usize::try_from(self.content.end - self.content.start).unwrap_or(usize::MAX)
    }
}

/// The pieces of one output, which several threads take one by one.
struct Work<'a> {
    pieces: &'a [Piece],
    /// The next piece that no thread has.
    next: AtomicUsize,
    out: *mut u8,
    /// The output is borrowed for as long as this is there.
    _out: PhantomData<&'a mut [u8]>,
}

// SAFETY: `pieces` is `Sync`. `out` is only used in `take`, which gives each part of it to one thread.
unsafe impl Sync for Work<'_> {}

impl<'a> Work<'a> {
    fn new(pieces: &'a [Piece], out: &'a mut [u8]) -> Work<'a> {
        // `take` relies on this.
        let mut at = 0;
        for p in pieces {
            assert!(p.content.start == at && p.content.end >= at);
            at = p.content.end;
        }
        assert!(at == out.len() as u64);
        Work {
            pieces,
            next: AtomicUsize::new(0),
            out: out.as_mut_ptr(),
            _out: PhantomData,
        }
    }
    /// A piece that no thread has, its number, and its part of the output.
    fn take(&self) -> Option<(usize, &'a Piece, &'a mut [u8])> {
        let i = self.next.fetch_add(1, Ordering::Relaxed);
        let p = self.pieces.get(i)?;
        // SAFETY: `new` has checked that the pieces lie in the output one behind the other, so the
        // position and the length are inside it, and no two pieces overlap. The counter only grows, so
        // each piece is given out once. It cannot start again: each thread stops at the first number
        // that is no piece.
        let out = unsafe {
            let at = self.out.add(p.content.start as usize);
            core::slice::from_raw_parts_mut(at, (p.content.end - p.content.start) as usize)
        };
        Some((i, p, out))
    }
    /// Takes pieces until there are none. An error comes with the number of its piece. The other
    /// threads then finish the pieces that they have. All pieces before this one were taken, so the
    /// first error of all threads is the first one in the content.
    fn run<S: ReadAt>(&self, cursor: &mut Cursor<S>) -> Result<(), (usize, io::Error)> {
        while let Some((i, piece, out)) = self.take() {
            if let Err(e) = cursor.decompress_piece(out, piece) {
                self.next.fetch_max(self.pieces.len(), Ordering::Relaxed);
                return Err((i, e));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each piece goes to one thread, with its part of the output.
    #[test]
    fn work_gives_out_each_piece_once() {
        let lens = [3u64, 1, 0, 7, 20, 2, 2, 5];
        let mut at = 0;
        let pieces: Vec<Piece> = (0..)
            .zip(lens)
            .map(|(i, n)| {
                at += n;
                Piece {
                    content: at - n..at,
                    points: i..i + 1,
                }
            })
            .collect();
        let mut out = vec![0; at as usize];
        let work = Work::new(&pieces, &mut out);
        thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while let Some((i, p, part)) = work.take() {
                        assert_eq!(part.len(), p.content_len());
                        part.iter_mut().for_each(|b| *b += i as u8 + 1);
                    }
                    assert!(work.take().is_none());
                });
            }
        });
        let want = (1..).zip(lens).flat_map(|(i, n)| vec![i; n as usize]);
        assert!(out.into_iter().eq(want));
    }

    /// Points stay within the limit, whichever way they come, and the first one of a frame stays.
    #[test]
    fn points_are_dropped_evenly() {
        for reverse in [false, true] {
            let options = SeekOptions::new().max_points(100);
            let mut b = Builder::new(&options);
            let mut all: Vec<Point> = (0..100_000u64)
                .map(|i| Point {
                    content: i * 1000,
                    stored: i * 500,
                    frame: (i / 5000) as u32,
                    first: i % 5000 == 0,
                })
                .collect();
            if reverse {
                all.reverse();
            }
            for p in all {
                b.point(p).unwrap();
                assert!(b.points.len() <= 100);
            }
            assert!(b.points.len() >= 40, "{}", b.points.len());
            assert_eq!(b.points.iter().filter(|p| p.first).count(), 20);
            let far = b
                .points
                .windows(2)
                .map(|w| w[0].content.abs_diff(w[1].content));
            assert!(far.max().unwrap() <= 5_000_000);
        }
    }
}
