use core::fmt;

use super::buffer::Buffer;
use super::index::{IndexWriter, Place, Table};
use super::own::Outbox;
use super::{
    compress_record, compress_record_append, head_bytes, history, low32, record_room, record_size,
    write_head, Chain, FrameOptions, Header, Kind, Progress, Status, CHECK, HEADER_MAX, HEAD_MAX,
    MOST_LOG2,
};
use crate::enc::EncScratch;
use crate::format::PART;
use crate::{compressed_buffer_len, Compressor, EncoderDict, Error, MAX_BLOCK_SIZE, MAX_DICT_SIZE};

/// Compresses one frame piece by piece. It does no input or output of its own: the caller passes
/// slices, of any size.
///
/// Use a [`Writer`](super::Writer) to write to a file or a socket. An `Encoder` is for everything
/// else, such as asynchronous code: it never waits, has no lifetime, and can move between threads.
///
/// ```
/// use simdlz::frame::{self, Encoder, FrameOptions, Status};
///
/// let parts = [&b"one, "[..], b"two, ", b"three"];
/// let mut encoder = Encoder::new(&FrameOptions::new());
/// let mut out = vec![0; Encoder::recommended_output_size(64 * 1024)];
/// let mut packed = Vec::new(); // This could be a socket.
///
/// for mut part in parts {
///     loop {
///         let p = encoder.encode(part, &mut out)?;
///         packed.extend_from_slice(&out[..p.written]);
///         part = &part[p.read..];
///         if p.status == Status::NeedInput {
///             break;
///         }
///     }
/// }
/// loop {
///     let p = encoder.finish(&mut out)?;
///     packed.extend_from_slice(&out[..p.written]);
///     if p.status == Status::Done {
///         break;
///     }
/// }
///
/// assert_eq!(frame::decompress(&packed, None, 1000)?, b"one, two, three");
/// # Ok::<(), simdlz::Error>(())
/// ```
///
/// # How it works
///
/// The encoder collects a *part* of the content, compresses it and passes it on. A part is a block, or
/// 64 KiB of it if it is longer. So nothing comes out until a part is full, or until [`Encoder::flush`] or
/// [`Encoder::finish`]. The parts do not depend on how the input is cut.
///
/// A part is compressed straight from `input`, without a copy, if it lies there whole, and with it the
/// 64 KiB of its block before it. It goes straight to `output` if there is enough room for it: see
/// [`Encoder::recommended_output_size`]. Otherwise the encoder keeps it and copies it out in pieces.
///
/// # Memory
///
/// You choose it with the [block size](FrameOptions::block_size), and it does not depend on the
/// length of the content: 18 KiB with blocks of 4 KiB, 169 KiB with blocks of 64 KiB, and 233 KiB with
/// longer ones, such as the default. [`Encoder::max_memory`] gives it for any block size. It is one block
/// of content, but at most 128 KiB, one compressed part and the working memory of a [`Compressor`],
/// allocated when first needed, and kept. For content of unknown length, the first 4 KiB take only 4 KiB of
/// memory until more comes. The compressed part needs none if each call has room for
/// [`Encoder::recommended_output_size`]. With an [index](FrameOptions::index), it is up to 64 KiB more:
/// [`Encoder::INDEX_MEMORY`]. For [data of your own](FrameOptions::user_data) it is as much more as you allow.
///
/// # Errors
///
/// An error stays until [`Encoder::reset`]: every call returns it again. After an error, `input` was not
/// used, and nothing in `output` counts. Two errors do not stay, and the frame can go on:
/// [`Error::InvalidState`], which only means that this call came at the wrong time, and those of
/// [`Encoder::add_user_data`].
pub struct Encoder {
    records: RecordWriter,
    /// The start of a part that is not complete, or a last one that waits for `finish`.
    part: Part,
    /// How much content was taken.
    taken: u64,
    /// The most content that this frame can take: the declared size, or where a
    /// [`Writer`](super::Writer) ends the frame.
    most: u64,
    /// `finish` was called: no more content.
    finishing: bool,
    /// The last record was written, perhaps not yet passed on.
    ended: bool,
    /// The trailers were written too, or there are none.
    complete: bool,
    error: Option<Error>,
}

/// What turns blocks of content into the bytes of a frame.
struct RecordWriter {
    compressor: Compressor,
    /// The dictionary and its identifier.
    dict: Option<(EncoderDict, u32)>,
    opts: FrameOptions,
    block_log2: u8,
    /// How much content of the current block was written. 0 if the next record starts one.
    start: usize,
    content_size: Option<u64>,
    /// The header was written, in front of the first record.
    begun: bool,
    /// The hash of the header.
    h: u32,
    /// The next record needs more than a record in the middle of a frame without an index.
    special: bool,
    index: Option<Index>,
    /// Data of the caller for the end of the frame.
    own: Outbox,
    chain: Option<Chain>,
    /// The content of the records so far.
    content: u64,
    /// Bytes of the frame that did not fit in the caller's output.
    out: Buffer,
}

/// Content of unknown length starts with room for this much. All of it is copied when more comes.
const FIRST: usize = 4096;

/// The content of a record that is collected, behind what it can refer to: the last bytes before it in its
/// block. The place of each byte follows from its place in the block: the current part is behind the one
/// before, and there is room for these two.
struct Part {
    /// All of its capacity is in use. Its length is how much was written so far: nothing is initialised first.
    mem: Vec<u8>,
    /// What waits is `mem[from..end]`.
    from: usize,
    end: usize,
    /// The bytes before `from` are not those of the block, because the last record came straight from the
    /// input.
    stale: bool,
}

impl Part {
    fn new() -> Part {
        Part {
            mem: Vec::new(),
            from: 0,
            end: 0,
            stale: false,
        }
    }
    /// The most memory for blocks of this size.
    const fn most(block_size: usize) -> usize {
        if block_size < 2 * PART {
            block_size
        } else {
            2 * PART
        }
    }
    /// Makes room for blocks of up to `block_size` bytes. If the memory grows, there is nothing in it.
    fn reserve(&mut self, block_size: usize) {
        let n = Part::most(block_size);
        if self.mem.capacity() < n {
            debug_assert!(self.end == 0);
            // The old memory is freed first.
            self.mem = Vec::new();
            self.mem = Vec::with_capacity(n);
        }
    }
    /// Copies `b` to `mem[at..]`, for which there is room.
    fn put(&mut self, at: usize, b: &[u8]) {
        debug_assert!(at + b.len() <= self.mem.capacity());
        if self.mem.len() < at {
            self.mem.resize(at, 0);
        }
        let (over, behind) = b.split_at(b.len().min(self.mem.len() - at));
        self.mem[at..at + over.len()].copy_from_slice(over);
        self.mem.extend_from_slice(behind);
    }
    /// Makes room for the first `n` bytes of a block of unknown length, of up to `block_size` bytes.
    fn reserve_first(&mut self, n: usize, block_size: usize) {
        // More than FIRST bytes of memory must not have to grow later.
        let few = n <= FIRST && self.mem.capacity() <= FIRST;
        self.reserve(if few {
            block_size.min(FIRST)
        } else {
            block_size
        });
    }
    /// [`Part::push`] where there is no room so far: makes room for all of a block. What is there, at most
    /// [`FIRST`] bytes, stays.
    #[cold]
    #[inline(never)]
    fn grow(&mut self, b: &[u8], block_size: usize) {
        let (mut there, n) = ([0; FIRST], self.end);
        there[..n].copy_from_slice(&self.mem[..n]);
        // The old memory is freed first, as always.
        self.end = 0;
        self.reserve(block_size);
        self.put(0, &there[..n]);
        self.put(n, b);
    }
    fn waits(&self) -> usize {
        self.end - self.from
    }
    fn push(&mut self, b: &[u8], block_size: usize) {
        let end = self.end + b.len();
        if end <= self.mem.capacity() {
            self.put(self.end, b);
        } else {
            self.grow(b, block_size);
        }
        self.end = end;
    }
    /// The next record starts behind `start` bytes of its block. The one that waited was written.
    fn next(&mut self, start: usize) {
        if start > PART && start.is_multiple_of(PART) {
            // Both parts are full.
            self.mem.copy_within(PART..2 * PART, 0);
        }
        (self.from, self.stale) = (Part::place(start), false);
        self.end = self.from;
    }
    /// The next record starts behind `start` bytes of its block, whose last ones are at the end of `content`:
    /// all that it can refer to.
    fn follow(&mut self, content: &[u8], start: usize) {
        self.next_stale(start);
        let n = history(start);
        self.put(self.from - n, &content[content.len() - n..]);
        self.stale = false;
    }
    /// The same without that content.
    fn next_stale(&mut self, start: usize) {
        self.from = Part::place(start);
        self.end = self.from;
        self.stale = start > 0;
    }
    /// Where the byte behind `start` bytes of a block is.
    fn place(start: usize) -> usize {
        match start {
            0..PART => start,
            _ => PART + start % PART,
        }
    }
}

/// What is collected for the index of a frame.
struct Index {
    table: Table,
    /// The length of the header, and of the header and the records so far.
    first: u64,
    stored: u64,
    h: u32,
    /// Writes the index, once the last record was written.
    writer: Option<IndexWriter>,
}

/// What the first record of a frame needs, and the header. No record needs more, and what follows the
/// last one can be written in pieces of any length.
const fn most_out(block_size: usize) -> usize {
    HEADER_MAX + HEAD_MAX + compressed_buffer_len(record_size(block_size)) + CHECK
}

impl RecordWriter {
    fn block_size(&self) -> usize {
        1 << self.block_log2
    }
    /// Writes a record, and before the first one the header, to `output` if there is room to work in
    /// it, and returns the length; or to `self.out`, which must be empty, and returns 0. The record is
    /// `content[from..]`, and before that there is its [`history`].
    #[inline]
    fn write(
        &mut self,
        content: &[u8],
        from: usize,
        kind: Kind,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        if self.special {
            return self.write_special(content, from, kind, output);
        }
        let (len, direct) = self.write_record(&[], content, from, kind, output)?;
        Ok(if direct { len } else { 0 })
    }
    /// The kind of a record of `len` bytes that is not the last one.
    fn kind(&self, len: usize) -> Kind {
        if len == record_size(self.block_size()) {
            Kind::Full
        } else {
            Kind::Short
        }
    }
    /// [`RecordWriter::write`] for the first record of a frame, and for all if there is an index.
    #[inline(never)]
    fn write_special(
        &mut self,
        content: &[u8],
        from: usize,
        kind: Kind,
        output: &mut [u8],
    ) -> Result<usize, Error> {
        let mut header = [0; HEADER_MAX];
        let mut n = 0;
        if !self.begun {
            let fields = Header {
                block_log2: self.block_log2,
                checks: self.opts.checksum,
                trailer: self.opts.trailer(),
                content_size: self.content_size,
                dict_id: self.dict.as_ref().map(|d| d.1),
            };
            let h;
            (n, h) = fields.write(&mut header);
            self.chain = self.opts.checksum.then(|| Chain::new(h));
            self.begun = true;
            self.h = h;
            self.special = self.opts.index;
            if self.opts.index {
                let index = self.index.get_or_insert_with(|| Index {
                    table: Table::new(),
                    first: 0,
                    stored: 0,
                    h: 0,
                    writer: None,
                });
                index.table.clear();
                (index.first, index.stored) = (n as u64, 0);
                (index.h, index.writer) = (h, None);
            }
        }
        let start = self.content;
        let begins = self.start == 0 && !content.is_empty();
        let (len, direct) = self.write_record(&header[..n], content, from, kind, output)?;
        if let Some(index) = &mut self.index {
            if start > 0 && begins {
                index.table.offer(Place {
                    content: start,
                    stored: index.stored,
                });
            }
            index.stored += len as u64;
        }
        Ok(if direct { len } else { 0 })
    }
    /// Writes `header` and a record. Returns their length, and whether they are in `output`.
    #[inline(always)]
    fn write_record(
        &mut self,
        header: &[u8],
        content: &[u8],
        from: usize,
        kind: Kind,
        output: &mut [u8],
    ) -> Result<(usize, bool), Error> {
        let bs = self.block_size();
        let len = content.len() - from;
        let at = header.len();
        let block = at + head_bytes(len, kind);
        let room = block + compressed_buffer_len(len);
        let direct = output.len() >= room + CHECK;
        let dict = self.dict.as_ref().map(|d| &d.0);
        let c = &mut self.compressor;
        let joined = from > 0 && len > 0;
        let end = if direct {
            output[..at].copy_from_slice(header);
            let to = &mut output[block..room];
            let total = match len {
                0 => 0,
                _ => compress_record(c, content, from, kind, bs, dict, to)?,
            };
            write_head(&mut output[at..block], total, len, kind, joined);
            let mut end = block + total;
            if let Some(chain) = &mut self.chain {
                let check = chain.next(&output[at..end], self.content);
                output[end..end + CHECK].copy_from_slice(&check.to_le_bytes());
                end += CHECK;
            }
            end
        } else {
            let out = self.out.append(room + CHECK, most_out(bs));
            out.extend_from_slice(header);
            out.resize(block, 0);
            let total = match len {
                0 => 0,
                _ => compress_record_append(c, content, from, kind, bs, dict, out)?,
            };
            write_head(&mut out[at..block], total, len, kind, joined);
            if let Some(chain) = &mut self.chain {
                let check = chain.next(&out[at..], self.content);
                out.extend_from_slice(&check.to_le_bytes());
            }
            out.len()
        };
        self.content += len as u64;
        self.start += len;
        if self.start == bs || self.dict.is_some() {
            // With a dictionary, a flush ends the block.
            self.start = 0;
        }
        if !direct {
            self.out.appended();
        }
        Ok((end, direct))
    }
    /// Writes the next part of the trailers to `output`; or if that is empty, to `self.out`, which must
    /// be empty too. Returns how much is in `output`, and whether that was all of them.
    fn write_trailers(&mut self, output: &mut [u8]) -> (usize, bool) {
        if self.opts.user_data > 0 {
            let most = most_out(self.block_size());
            let left = self.own.left(self.own.len(), self.h, self.opts.index);
            if !left.is_empty() {
                let direct = !output.is_empty();
                let n = left.len().min(if direct { output.len() } else { most });
                if direct {
                    output[..n].copy_from_slice(&left[..n]);
                } else {
                    self.out.push(&left[..n], n, most);
                }
                let all = n == left.len() && !self.opts.index;
                self.own.pass(n);
                return (if direct { n } else { 0 }, all);
            }
        }
        if self.opts.index {
            self.write_index(output)
        } else {
            (0, true)
        }
    }
    /// [`RecordWriter::write_trailers`] for the index.
    fn write_index(&mut self, output: &mut [u8]) -> (usize, bool) {
        let most = most_out(self.block_size());
        let Some(index) = &mut self.index else {
            return (0, true);
        };
        let (table, content) = (&index.table, self.content);
        let last_check = self.chain.map_or(0, |c| c.before);
        let writer = index.writer.get_or_insert_with(|| {
            let end = Place {
                content,
                stored: index.stored,
            };
            let others = self.own.len() as u64;
            IndexWriter::new(table, index.first, end, others, index.h, last_check)
        });
        let mut n = 0;
        if output.is_empty() {
            let dst = self.out.room(writer.left().min(most), most);
            let kept = writer.write(table, dst);
            self.out.add(kept);
        } else {
            n = writer.write(table, output);
        }
        (n, writer.left() == 0)
    }
}

impl Encoder {
    /// Creates an encoder for a frame with these options. Allocates nothing until the first input.
    pub fn new(opts: &FrameOptions) -> Encoder {
        Encoder::with_log2(opts, opts.block_log2.unwrap_or(MOST_LOG2))
    }
    fn with_log2(opts: &FrameOptions, block_log2: u8) -> Encoder {
        Encoder {
            records: RecordWriter {
                compressor: Compressor::new(),
                dict: None,
                opts: opts.clone(),
                block_log2,
                start: 0,
                content_size: None,
                begun: false,
                h: 0,
                special: true,
                index: None,
                own: Outbox::new(opts.user_data),
                chain: None,
                content: 0,
                out: Buffer::new(),
            },
            part: Part::new(),
            taken: 0,
            most: u64::MAX,
            finishing: false,
            ended: false,
            complete: false,
            error: None,
        }
    }
    /// Creates an encoder that compresses with `dict`. It shares the dictionary and does not copy it.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if the options set a block size of more than 64 KiB.
    pub fn with_dict(opts: &FrameOptions, dict: &EncoderDict) -> Result<Encoder, Error> {
        let mut e = Encoder::with_log2(opts, opts.log2(MOST_LOG2, true)?);
        e.records.dict = Some((dict.clone(), low32(dict.as_bytes())));
        Ok(e)
    }
    /// The most heap memory, in bytes, that an encoder uses at any time for this
    /// [block size](FrameOptions::block_size), with a dictionary of `dict_len` bytes, or 0 for none. It
    /// can be computed before there is an encoder, also at compile time.
    ///
    /// The [`EncoderDict`] comes on top: see [`EncoderDict::memory_bytes`]. All encoders that use it
    /// share it. With an [index](FrameOptions::index), [`Encoder::INDEX_MEMORY`] comes on top too, and with
    /// [`FrameOptions::user_data`] the number given there.
    ///
    /// ```
    /// use simdlz::frame::Encoder;
    ///
    /// const LIMIT: usize = 32 * 1024;
    /// const { assert!(Encoder::max_memory(4096, 0) <= LIMIT) };
    /// ```
    pub const fn max_memory(block_size: usize, dict_len: usize) -> usize {
        let bs = if block_size < MAX_BLOCK_SIZE {
            block_size
        } else {
            MAX_BLOCK_SIZE
        };
        let dict = if dict_len < MAX_DICT_SIZE {
            dict_len
        } else {
            MAX_DICT_SIZE
        };
        Part::most(bs) + most_out(bs) + EncScratch::most_bytes(record_size(bs), dict)
    }
    /// The size of `output`, in bytes, with which everything goes straight there, for this
    /// [block size](FrameOptions::block_size). The encoder then allocates no memory for output.
    ///
    /// This is enough for each call of [`Encoder::flush`] and [`Encoder::finish`], and for each call of
    /// [`Encoder::encode`] with at most one block of input, or 64 KiB if that is less. For more input in one
    /// call, multiply it by the number of such parts, rounded up. A smaller `output` works too, but then the
    /// encoder may have to keep a compressed part and copy it.
    ///
    /// It has room for the longest part, for the header of the frame, and for the encoder to work in. An
    /// index and [data of your own](FrameOptions::user_data) need no more, because [`Encoder::finish`]
    /// writes them in pieces.
    ///
    /// ```
    /// use simdlz::frame::Encoder;
    ///
    /// let mut out = [0; Encoder::recommended_output_size(4096)];
    /// # let p = Encoder::new(&Default::default()).finish(&mut out)?;
    /// # assert_eq!(p.status, simdlz::frame::Status::Done);
    /// # Ok::<(), simdlz::Error>(())
    /// ```
    pub const fn recommended_output_size(block_size: usize) -> usize {
        most_out(block_size)
    }
    /// The most heap memory, in bytes, that an [index](FrameOptions::index) adds to
    /// [`Encoder::max_memory`]: 64 KiB, for any length of content. It is allocated as the content comes:
    /// 1 KiB is enough for 4 MiB, and all of it is in use from 128 MiB on.
    ///
    /// ```
    /// use simdlz::frame::Encoder;
    ///
    /// const LIMIT: usize = 96 * 1024;
    /// const { assert!(Encoder::max_memory(4096, 0) + Encoder::INDEX_MEMORY <= LIMIT) };
    /// ```
    pub const INDEX_MEMORY: usize = Table::MEMORY;
    /// Declares the length of the content, which is then stored in the frame. The default is `None`:
    /// not known.
    ///
    /// A reader can compare a declared size with its limit before it reads any content. The encoder
    /// holds it against the content: more or less is [`Error::ContentSizeMismatch`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] if the frame has input already, if [`Encoder::finish`] was called, or after
    /// an error that stays.
    pub fn set_content_size(&mut self, size: Option<u64>) -> Result<(), Error> {
        if self.records.begun || self.taken > 0 || self.error.is_some() {
            return Err(Error::InvalidState);
        }
        self.records.content_size = size;
        self.most = size.unwrap_or(u64::MAX);
        Ok(())
    }
    /// Takes content from `input` and writes the frame to `output`, as far as both allow.
    ///
    /// - [`Status::NeedInput`]: all of `input` was taken. Go on with more, or with
    ///   [`Encoder::finish`].
    /// - [`Status::NeedOutput`]: `output` is full. Call again with the input that is left, also if
    ///   that is nothing.
    ///
    /// # Errors
    ///
    /// - [`Error::ContentSizeMismatch`] if the content is longer than the declared size.
    /// - [`Error::InvalidState`] after the first call of [`Encoder::finish`], until
    ///   [`Encoder::reset`].
    pub fn encode(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress, Error> {
        let mut read = 0;
        let (written, status) = self.encode_from(input, &mut read, output)?;
        self.keep(&input[..read]);
        Ok(Progress::new(read, written, status))
    }
    /// [`Encoder::encode`] of `input[*read..]`, which counts in `read`. The next call can go on with the same
    /// `input`, and then a part can still refer to the ones before it there. After the last such call,
    /// [`Encoder::keep`] has to have what was read.
    pub(super) fn encode_from(
        &mut self,
        input: &[u8],
        read: &mut usize,
        output: &mut [u8],
    ) -> Result<(usize, Status), Error> {
        self.check_open()?;
        let left = input.len() - *read;
        if left as u64 > self.most - self.taken {
            return Err(self.too_much(left));
        }
        let bs = self.records.block_size();
        let mut written = 0;
        loop {
            written += self.records.out.give(&mut output[written..]);
            if !self.records.out.is_empty() {
                return Ok((written, Status::NeedOutput));
            }
            let rest = &input[*read..];
            if rest.is_empty() {
                return Ok((written, Status::NeedInput));
            }
            let (start, waits) = (self.records.start, self.waits());
            let room = record_room(bs, start) - waits;
            let n = rest.len().min(room);
            self.taken += n as u64;
            // The last part of a known size waits for `finish`.
            let whole = n == room && self.records.content_size != Some(self.taken);
            let output = &mut output[written..];
            let from = history(start);
            if whole && waits == 0 && *read >= from {
                // What it can refer to is in `input` too.
                let content = &input[*read - from..*read + n];
                *read += n;
                let kind = self.records.kind(n);
                let wrote = self.records.write(content, from, kind, output);
                written += wrote.map_err(|e| self.fail(e))?;
                self.part.next_stale(self.records.start);
            } else {
                self.keep(&input[..*read]);
                if start + waits == 0 {
                    match self.records.content_size {
                        Some(size) => {
                            // All of it at once.
                            let size = size - (self.taken - n as u64).min(size);
                            self.part.reserve(size.min(bs as u64) as usize);
                        }
                        None => self.part.reserve_first(n, bs),
                    }
                }
                self.part.push(&rest[..n], bs);
                *read += n;
                if whole {
                    let kind = self.records.kind(waits + n);
                    written += self.write_waiting(kind, output)?;
                }
            }
        }
    }
    /// Copies what the next part can refer to, if the last one came straight from the input. `read` is what
    /// was read of that, at least as much.
    #[inline]
    pub(super) fn keep(&mut self, read: &[u8]) {
        if self.part.stale {
            self.part.end = 0;
            self.part.reserve(self.records.block_size());
            self.part.follow(read, self.records.start);
        }
    }
    /// Writes all content so far to `output`, so that a reader can have it. The frame goes on.
    ///
    /// Repeat it until the status is [`Status::NeedInput`]. Without content that waits, it writes
    /// nothing.
    ///
    /// The block goes on, and so does the search for matches: what follows can still refer to the content
    /// before the flush. Each flush takes up to 9 bytes, and no match goes over it, so short messages compress
    /// less than the same content without flushes.
    ///
    /// With a dictionary, a flush ends the block. What follows can refer to the dictionary only.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] after the first call of [`Encoder::finish`], until
    /// [`Encoder::reset`].
    pub fn flush(&mut self, output: &mut [u8]) -> Result<Progress, Error> {
        self.check_open()?;
        let mut written = 0;
        loop {
            written += self.records.out.give(&mut output[written..]);
            if !self.records.out.is_empty() {
                return Ok(Progress::new(0, written, Status::NeedOutput));
            }
            if self.waits() == 0 {
                return Ok(Progress::new(0, written, Status::NeedInput));
            }
            let kind = self.records.kind(self.waits());
            written += self.write_waiting(kind, &mut output[written..])?;
        }
    }
    /// Ends the frame: writes what is left to `output`.
    ///
    /// Repeat it until the status is [`Status::Done`]. Without that, the frame is not complete, and a
    /// reader reports it as [`Error::Truncated`]. From the first call on, the frame takes no more
    /// content.
    ///
    /// # Errors
    ///
    /// [`Error::ContentSizeMismatch`] if the content is shorter than the declared size.
    pub fn finish(&mut self, output: &mut [u8]) -> Result<Progress, Error> {
        if let Some(e) = self.error {
            return Err(e);
        }
        self.finishing = true;
        if self.records.content_size.is_some_and(|n| n != self.taken) {
            return Err(self.fail(Error::ContentSizeMismatch));
        }
        let mut written = 0;
        loop {
            written += self.records.out.give(&mut output[written..]);
            if !self.records.out.is_empty() {
                return Ok(Progress::new(0, written, Status::NeedOutput));
            }
            if self.complete {
                return Ok(Progress::new(0, written, Status::Done));
            }
            if self.ended {
                if written > 0 && written == output.len() {
                    return Ok(Progress::new(0, written, Status::NeedOutput));
                }
                let n;
                (n, self.complete) = self.records.write_trailers(&mut output[written..]);
                written += n;
            } else {
                written += self.write_waiting(Kind::Last, &mut output[written..])?;
                self.ended = true;
                self.complete = !self.records.opts.trailer();
            }
        }
    }
    /// Adds data of your own, which is stored at the end of the frame, behind the content. This is for
    /// what belongs to the content but is not part of it: a name, a schema, a count of rows.
    ///
    /// [`FrameOptions::user_data`] has to allow it, because the header says that something follows. Call
    /// this at any time before [`Encoder::finish`]. A frame can have any number of entries, and they
    /// keep their order.
    ///
    /// `tag` says what the data is. Choose a random number from `0x10000` to `0x7FFF_FFFF`, so that no
    /// other application has the same. 0 is for files that only your own programs read.
    ///
    /// The data is stored as it is, with a check of its own. Whoever does not ask for it skips it:
    /// see [`Decoder::keep_user_data`](super::Decoder::keep_user_data) and
    /// [`Seekable::user_data`](super::Seekable::user_data).
    ///
    /// ```
    /// use std::io::{Read, Write};
    /// use simdlz::frame::{FrameOptions, Reader, Writer};
    ///
    /// const ROWS: u32 = 0x5A17_D00D;
    /// let mut writer = Writer::new(Vec::new(), &FrameOptions::new().user_data(100));
    /// writer.write_all(b"one\ntwo\n")?;
    /// writer.add_user_data(ROWS, &2u64.to_le_bytes())?;
    /// let packed = writer.finish()?;
    ///
    /// let mut reader = Reader::new(&packed[..]);
    /// reader.decoder_mut().keep_user_data(&[ROWS], 1000);
    /// let mut text = String::new();
    /// reader.read_to_string(&mut text)?;
    /// let rows = reader.decoder_mut().take_user_data().unwrap();
    /// assert_eq!((text.as_str(), rows.bytes), ("one\ntwo\n", 2u64.to_le_bytes().to_vec()));
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// They change nothing, and the frame can go on:
    ///
    /// - [`Error::InvalidParams`] for any other `tag`.
    /// - [`Error::InputTooLarge`] if `data` is longer than 4,294,967,291 bytes, which is almost 4 GiB.
    /// - [`Error::LimitExceeded`] if the entries of this frame are more than
    ///   [`FrameOptions::user_data`] allows, or cannot be allocated.
    /// - [`Error::InvalidState`] after the first call of [`Encoder::finish`], until [`Encoder::reset`].
    pub fn add_user_data(&mut self, tag: u32, data: &[u8]) -> Result<(), Error> {
        self.check_open()?;
        self.records.own.add(tag, data)
    }
    /// The error that [`Encoder::add_user_data`] would return in the next frame, or the one of this
    /// frame, which stays. If there is none, the call cannot fail after [`Encoder::reset`].
    pub(super) fn check_next_user_data(&mut self, tag: u32, data: &[u8]) -> Result<(), Error> {
        self.error.map_or(Ok(()), Err)?;
        self.records.own.check_next(tag, data)
    }
    /// Starts a new frame. Keeps the options, the dictionary and the memory, but not the declared
    /// size. A frame that is not finished is dropped, with its [user data](Encoder::add_user_data).
    pub fn reset(&mut self) {
        self.records.content_size = None;
        self.records.begun = false;
        self.records.special = true;
        self.records.content = 0;
        self.records.start = 0;
        self.records.out.clear();
        self.records.own.clear();
        self.part.next_stale(0);
        self.taken = 0;
        self.most = u64::MAX;
        self.finishing = false;
        self.ended = false;
        self.complete = false;
        self.error = None;
    }
    /// Returns the heap memory in use, in bytes. The dictionary, which is shared, is not part of it.
    pub fn memory_bytes(&self) -> usize {
        self.records.compressor.memory_bytes()
            + self.records.out.capacity()
            + self.records.own.capacity()
            + self.part.mem.capacity()
            + self
                .records
                .index
                .as_ref()
                .map_or(0, |i| i.table.capacity())
    }

    fn check_open(&self) -> Result<(), Error> {
        match self.error {
            Some(e) => Err(e),
            None if self.finishing => Err(Error::InvalidState),
            None => Ok(()),
        }
    }
    /// The error for an input of `n` bytes, which is more than `self.most` allows.
    #[cold]
    fn too_much(&mut self, n: usize) -> Error {
        match self.records.content_size {
            Some(size) if n as u64 > size - self.taken => self.fail(Error::ContentSizeMismatch),
            _ => Error::InvalidState,
        }
    }
    fn fail(&mut self, e: Error) -> Error {
        self.error = Some(e);
        e
    }
    /// How much content waits.
    fn waits(&self) -> usize {
        self.part.waits()
    }
    /// Writes the content that waits, which may be none, as a record.
    fn write_waiting(&mut self, kind: Kind, output: &mut [u8]) -> Result<usize, Error> {
        let p = &self.part;
        // Nothing in it is stale, unless it is empty.
        let from = if p.waits() > 0 {
            history(self.records.start)
        } else {
            0
        };
        let content = &p.mem[p.from - from..p.end];
        let wrote = self.records.write(content, from, kind, output);
        if self.records.start > 0 && kind != Kind::Last {
            self.part.next(self.records.start);
        } else {
            self.part.next_stale(0);
        }
        wrote.map_err(|e| self.fail(e))
    }
    /// The bytes of the frame that wait for the caller to take them.
    pub(super) fn waiting(&mut self) -> &mut Buffer {
        &mut self.records.out
    }
    pub(super) fn block_size(&self) -> usize {
        self.records.block_size()
    }
    pub(super) fn finishing(&self) -> bool {
        self.finishing
    }
    /// Limits the content of this frame to `n` bytes, or to what it has already. An input with more is
    /// [`Error::InvalidState`], unless the content is longer than its declared size.
    pub(super) fn limit(&mut self, n: u64) {
        self.most = self.most.min(n.max(self.taken));
    }
    /// How much more content this frame can take.
    pub(super) fn allowed(&self) -> u64 {
        self.most - self.taken
    }
}

impl fmt::Debug for Encoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Encoder")
            .field("options", &self.records.opts)
            .field("content", &self.taken)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The frame of `src`, given in pieces of these lengths, one after another and again.
    fn frame(
        e: &mut Encoder,
        src: &[u8],
        pieces: &[usize],
        declared: bool,
        flush: bool,
    ) -> Vec<u8> {
        let mut packed = Vec::new();
        let mut out = [0; 700];
        e.reset();
        e.set_content_size(declared.then_some(src.len() as u64))
            .unwrap();
        let (mut rest, mut i) = (src, 0);
        while !rest.is_empty() {
            let (part, behind) = rest.split_at(rest.len().min(pieces[i % pieces.len()]));
            let mut part = part;
            loop {
                let p = e.encode(part, &mut out).unwrap();
                packed.extend_from_slice(&out[..p.written]);
                part = &part[p.read..];
                if p.status == Status::NeedInput {
                    break;
                }
            }
            let mut more = flush && i % 3 == 2;
            while more {
                let p = e.flush(&mut out).unwrap();
                packed.extend_from_slice(&out[..p.written]);
                more = p.status != Status::NeedInput;
            }
            rest = behind;
            i += 1;
        }
        loop {
            let p = e.finish(&mut out).unwrap();
            packed.extend_from_slice(&out[..p.written]);
            if p.status == Status::Done {
                return packed;
            }
        }
    }

    #[test]
    fn content_of_one_part_initialises_no_more_than_that() {
        let src: Vec<u8> = (0..2 * PART).map(|i| ((i * i) >> 7) as u8).collect();
        for n in [PART, PART + 10, 2 * PART] {
            let mut e = Encoder::new(&FrameOptions::new());
            // In pieces of one part: the first is compressed where it is, and then kept for the next one.
            for piece in src[..n].chunks(PART) {
                let mut at = 0;
                while e.encode(&piece[at..], &mut []).unwrap().status != Status::NeedInput {
                    at = piece.len();
                    let n = e.waiting().len();
                    e.waiting().take(n);
                }
                assert!(at == 0 || at == piece.len());
            }
            assert_eq!((e.part.mem.len(), e.part.mem.capacity()), (n, 2 * PART));
        }
    }

    /// Where a block is collected makes no difference, whatever the encoder did before: blocks of all
    /// lengths, whole ones that are not collected in between, and frames that are dropped halfway.
    #[test]
    fn blocks_collected_behind_a_dictionary() {
        let text: Vec<u8> = (0..30_000u32)
            .flat_map(|i| (i * i % 977).to_string().into_bytes())
            .collect();
        let (dict, src) = text.split_at(20_000);
        for dict in [&dict[..0], &dict[..100], dict] {
            let ed = EncoderDict::new(dict).unwrap();
            let decoder_dict = crate::Dict::new(dict).unwrap();
            let opts = FrameOptions::new().block_size(4096).unwrap();
            let mut e = Encoder::with_dict(&opts, &ed).unwrap();
            for (n, pieces, declared) in [
                (700, &[100][..], true),
                (3000, &[1000], true),
                (0, &[1], true),
                (20_000, &[4096, 5000, 1, 4095], false),
                (20_000, &[9000, 300], true),
                (4096, &[4096], true),
                (8192, &[1000, 4096], false),
            ] {
                let src = &src[..n];
                for flush in [false, true] {
                    let ctx = format!("{n} bytes, {} in the dictionary", dict.len());
                    let packed = frame(&mut e, src, pieces, declared, flush);
                    let other = &mut Encoder::with_dict(&opts, &ed).unwrap();
                    let same = frame(other, src, pieces, declared, flush);
                    assert!(packed == same, "{ctx}");
                    let got = super::super::decompress(&packed, Some(&decoder_dict), n).unwrap();
                    assert!(got == src, "{ctx}");
                    if !flush && !declared {
                        // In one piece, as many blocks as can be are not collected.
                        assert!(packed == frame(other, src, &[usize::MAX], false, false));
                    }
                }
                e.encode(&src[..n.min(50)], &mut [0; 9]).unwrap_err();
                e.reset();
                e.encode(&src[..n.min(50)], &mut [0; 9]).unwrap();
            }
        }
    }
}
