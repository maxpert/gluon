use core::fmt;

use super::buffer::Buffer;
use super::own::{Inbox, UserData};
use super::{
    head_bytes, head_len, header_len, low32, read_word, record_size, Header, Kind, Progress,
    Record, Records, Status, Trailer, CHECK, HEADER_FIXED, HEAD_MAX, TRAILER_HEAD, WORD,
};
use crate::dec::PartRing;
use crate::{Decompressor, Dict, Error, MAX_BLOCK_SIZE, MAX_DICT_SIZE};

/// Decompresses one frame piece by piece. It does no input or output of its own: the caller passes
/// slices, of any size.
///
/// Use a [`Reader`](super::Reader) to read from a file or a socket. A `Decoder` is for everything
/// else, such as asynchronous code: it never waits, has no lifetime, and can move between threads.
/// The [module documentation](super#asynchronous-code) has an example.
///
/// ```
/// use simdlz::frame::{self, Decoder, FrameOptions, Status};
///
/// let data = b"abcdefgh".repeat(50_000);
/// let packed = frame::compress(&data, None, &FrameOptions::new())?;
/// let mut parts = packed.chunks(1000); // This could be a socket.
///
/// let mut decoder = Decoder::new();
/// let mut out = vec![0; simdlz::decompressed_buffer_len(64 * 1024)];
/// let mut content = Vec::new();
/// let mut part: &[u8] = &[];
/// loop {
///     let p = decoder.decode(part, &mut out)?;
///     content.extend_from_slice(&out[..p.written]);
///     part = &part[p.read..];
///     match p.status {
///         Status::Done => break, // `part` is what follows the frame.
///         Status::NeedInput => match parts.next() {
///             Some(next) => part = next,
///             None => decoder.finish()?, // Here always an error: the frame is cut short.
///         },
///         _ => {}
///     }
/// }
/// assert_eq!(content, data);
/// # Ok::<(), simdlz::Error>(())
/// ```
///
/// # What to rely on
///
/// - Content counts as soon as [`Progress::written`] covers it: its check was right. The rest of
///   `output` is unspecified, because the decompressor works in it. But a frame can still turn out
///   to be damaged or cut short further on. **Only [`Status::Done`] means that the content is
///   complete.**
/// - If a call has taken input or written content before it finds an error, it returns that
///   progress, and the next call returns the error. So a call that returns an error took no input
///   and wrote no content.
/// - An error stays until [`Decoder::reset`]: every call returns it again. The exceptions are
///   [`Error::DictRequired`] and [`Error::DictMismatch`], which end with the right
///   [`Decoder::set_dict`].
///
/// # Copies
///
/// A block of up to 64 KiB is decompressed straight from `input` to `output` if `input` has the whole block
/// and `output` has room for it. An `output` of
/// [`decompressed_buffer_len`](crate::decompressed_buffer_len) of the block size is always enough.
/// Otherwise the block is copied once on that side.
///
/// A longer block comes in parts of 64 KiB, which refer to the one before. So a part is decompressed straight
/// to `output` only if the same call has written the 64 KiB before it there too, or if it is the first one
/// of its block. The end of what was written straight to `output` is copied, for the next call, unless
/// `input` shows that a new block or the end of the frame is next.
///
/// # Memory
///
/// It depends on the block size, and not on the length of the content or on what a frame claims:
/// 9 KiB with blocks of 4 KiB, 129 KiB with blocks of 64 KiB, and 193 KiB with longer ones.
/// [`Decoder::max_memory`] gives it for any block size. It is one compressed part and one decompressed
/// block, but at most 128 KiB of that, allocated when first needed, and kept. If each `input` has whole
/// parts, there is no memory for the compressed one. A [`Dict`] is shared, and not copied.
///
/// The block size is the choice of who wrote the frame. To use less memory than the largest blocks
/// need, refuse them: see [`Decoder::set_max_block_size`].
pub struct Decoder {
    blocks: Decompressor,
    /// The dictionary and its identifier.
    dict: Option<(Dict, u32)>,
    max_content: u64,
    max_block_size: usize,
    /// The content of earlier frames that counts for `max_content`.
    before: u64,
    state: State,
    /// The header of this frame, its hash, and where its records are. They mean something behind
    /// `State::Header` only.
    header: Header,
    h: u32,
    records: Records,
    /// Another trailer follows the one that is skipped.
    another: bool,
    /// Data of the application that the caller wants.
    inbox: Inbox,
    /// The start of a header, a record or the head of a trailer that was not complete so far.
    input: Buffer,
    /// Content that did not fit in the caller's output, and what the next record can refer to.
    content: PartRing,
    /// The last record went straight to the caller's output, and the next one can go on in its block. So
    /// what it can refer to is only there.
    stale: bool,
    /// The last call returned `NeedOutput`.
    more: bool,
    error: Option<Error>,
}

/// What comes next in the input.
#[derive(Debug, Clone, Copy, PartialEq)]
enum State {
    Header,
    /// The header was read. Before the first record: is the dictionary there, and are the sizes within
    /// the limits?
    Begin,
    Record,
    TrailerHead,
    /// The opaque bytes of the trailer that are left.
    Skip(u32),
    Done,
}

/// What a header says, from [`Decoder::info`] and [`Reader::info`](super::Reader::info).
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    /// The length of the content, if the frame stores it. A damaged or hostile frame can claim any
    /// size; if the content has another length, decompression fails.
    pub content_size: Option<u64>,
    /// The largest number of content bytes in a block.
    pub block_size: usize,
    /// The identifier of the dictionary that the frame needs: the low 32 bits of the XXH3-64 of its
    /// bytes.
    pub dict_id: Option<u32>,
    /// Whether each block has a check.
    pub checksum: bool,
}

/// The largest record, and the word of the next one. It is more than the head of a trailer.
const fn most_input(block_size: usize) -> usize {
    HEAD_MAX + record_size(block_size) + CHECK + WORD
}

impl Decoder {
    /// Creates a decoder without a dictionary. Allocates nothing until the first input.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Decoder {
        let header = Header {
            block_log2: 0,
            checks: false,
            trailer: false,
            content_size: None,
            dict_id: None,
        };
        Decoder {
            blocks: Decompressor::new(),
            dict: None,
            max_content: u64::MAX,
            max_block_size: MAX_BLOCK_SIZE,
            before: 0,
            state: State::Header,
            header,
            h: 0,
            records: Records::new(&header, 0),
            another: false,
            inbox: Inbox::new(),
            input: Buffer::new(),
            content: PartRing::new(),
            stale: false,
            more: false,
            error: None,
        }
    }
    /// Sets the dictionary for frames that need one. It is shared, not copied. Other frames ignore
    /// it.
    ///
    /// This is possible before a frame, and also when [`Decoder::decode`] has returned
    /// [`Error::DictRequired`] or [`Error::DictMismatch`]. Then [`Decoder::info`] tells which
    /// dictionary to look up. Afterwards call [`Decoder::decode`] again with the same input.
    ///
    /// # Errors
    ///
    /// - [`Error::DictMismatch`] if a frame waits for another dictionary. It goes on waiting.
    /// - [`Error::InvalidState`] in the middle of a frame.
    ///
    /// ```
    /// use simdlz::frame::{self, Decoder, FrameOptions};
    /// use simdlz::{Dict, EncoderDict, Error};
    ///
    /// let dictionary = b"the quick brown fox";
    /// let options = FrameOptions::new();
    /// let packed = frame::compress(b"a quick brown fox", Some(&EncoderDict::new(dictionary)?), &options)?;
    ///
    /// let mut decoder = Decoder::new();
    /// let mut out = [0; 1000];
    /// let header = decoder.decode(&packed, &mut out)?;
    /// let rest = &packed[header.read..];
    /// assert_eq!(decoder.decode(rest, &mut out), Err(Error::DictRequired));
    /// assert!(decoder.info().unwrap().dict_id.is_some());
    ///
    /// decoder.set_dict(&Dict::new(dictionary)?)?;
    /// let p = decoder.decode(rest, &mut out)?;
    /// assert_eq!(&out[..p.written], b"a quick brown fox");
    /// # Ok::<(), Error>(())
    /// ```
    pub fn set_dict(&mut self, dict: &Dict) -> Result<(), Error> {
        let id = low32(dict.as_bytes());
        match self.state {
            State::Header | State::Done => {}
            State::Begin if self.header.dict_id == Some(id) => {}
            State::Begin => return Err(Error::DictMismatch),
            _ => return Err(Error::InvalidState),
        }
        self.dict = Some((dict.clone(), id));
        Ok(())
    }
    /// Sets the largest content of a frame to accept, in bytes. The default is no limit.
    ///
    /// This does not change the memory of the decoder. Set it for input that you do not trust: a short
    /// frame can decompress to a very large content.
    ///
    /// Content over the limit is [`Error::LimitExceeded`]. If the frame declares a size over the limit,
    /// the error comes before any content. Otherwise it comes at the first block that would pass the
    /// limit.
    pub fn set_max_content(&mut self, max: u64) {
        self.max_content = max;
    }
    /// Sets the largest block size to accept, in bytes, and with it the most memory that the decoder
    /// uses: [`Decoder::max_memory`] of this size. The default is 1 MiB, which accepts every frame. From
    /// 128 KiB on, the memory is the same for all sizes.
    ///
    /// A frame with larger blocks is [`Error::LimitExceeded`] at its header, before any memory for
    /// blocks is allocated. [`Decoder::info`] tells its block size. The size of a frame's blocks is
    /// the one from [`FrameOptions::block_size`](super::FrameOptions::block_size), also if its content
    /// is shorter than one block.
    ///
    /// ```
    /// use simdlz::frame::{self, Decoder, FrameOptions, Reader};
    /// use std::io::Read;
    ///
    /// let mut decoder = Decoder::new();
    /// decoder.set_max_block_size(16 * 1024); // 33 KiB of memory at most.
    /// assert!(Decoder::max_memory(16 * 1024) <= 33 * 1024);
    ///
    /// let options = FrameOptions::new().block_size(64 * 1024)?;
    /// let packed = frame::compress(b"content", None, &options)?;
    /// let mut reader = Reader::with_decoder(&packed[..], decoder);
    /// assert!(reader.read(&mut [0; 100]).is_err());
    /// # Ok::<(), simdlz::Error>(())
    /// ```
    pub fn set_max_block_size(&mut self, max: usize) {
        self.max_block_size = max;
    }
    /// The most heap memory, in bytes, that a decoder uses at any time for frames of up to this block
    /// size. It can be computed before there is a decoder, also at compile time.
    ///
    /// It is the same with a dictionary, but the [`Dict`] comes on top: see [`Dict::memory_bytes`].
    /// All decoders that use it share it. The limit of [`Decoder::keep_user_data`] comes on top too.
    pub const fn max_memory(block_size: usize) -> usize {
        most_input(block_size) + PartRing::most_bytes(block_size)
    }
    /// Keeps [data of an application](super::Encoder::add_user_data) with one of these tags, for
    /// [`Decoder::take_user_data`]. The default is to keep nothing, and to skip all of it.
    ///
    /// `max` is the most memory for data that waits, in bytes. Each entry counts 132 bytes more than its
    /// data. If there is more, that is [`Error::LimitExceeded`], so take entries early or allow enough.
    /// Data with other tags is skipped, whatever its length is.
    ///
    /// The check of the data that is kept is compared: a wrong one is [`Error::ChecksumMismatch`]. Damage in
    /// data that is skipped is not noticed.
    ///
    /// The memory for an entry is allocated when its trailer begins, before its data is there. So for input
    /// that you do not trust, `max` is also what a few bytes can make the decoder allocate.
    pub fn keep_user_data(&mut self, tags: &[u32], max: usize) {
        self.inbox.keep(tags, max);
    }
    /// Takes the oldest entry that waits, or returns `None` if there is none so far.
    ///
    /// The data is at the end of a frame. So it is there when the content of the frame was read:
    /// with a [`Reader`](super::Reader), when `read` returns 0, or content of a later frame. To have it
    /// before the content, write it to a frame of its own, without content, in front of the others:
    ///
    /// ```
    /// use std::io::{BufRead, Read, Write};
    /// use simdlz::frame::{FrameOptions, Reader, Writer};
    ///
    /// const NAME: u32 = 0x4F3B_90A2;
    /// let mut name = Writer::new(Vec::new(), &FrameOptions::new().user_data(1000));
    /// name.add_user_data(NAME, b"hello.txt")?;
    /// let file = name.finish()?;
    /// let mut writer = Writer::new(file, &FrameOptions::new());
    /// writer.write_all(b"hello")?;
    /// let file = writer.finish()?;
    ///
    /// let mut reader = Reader::new(&file[..]);
    /// reader.decoder_mut().keep_user_data(&[NAME], 10_000);
    /// reader.fill_buf()?; // Reads up to the first content, and takes none of it.
    /// let name = reader.decoder_mut().take_user_data().unwrap();
    /// assert_eq!((name.at, &name.bytes[..]), (0, &b"hello.txt"[..]));
    /// let mut text = String::new();
    /// reader.read_to_string(&mut text)?;
    /// assert_eq!(text, "hello");
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn take_user_data(&mut self) -> Option<UserData> {
        self.inbox.take()
    }
    /// Takes a part of the frame from `input` and writes content to `output`, as far as both allow.
    ///
    /// - [`Status::NeedInput`]: all of `input` was taken. Go on with more. At the end of the input,
    ///   call [`Decoder::finish`].
    /// - [`Status::NeedOutput`]: there is more to do. Call again with the input that is left, also
    ///   if that is nothing, and with room for content. This does not mean that `output` is full: a
    ///   block that does not fit behind others is left for the next call, which can write it to the
    ///   start of an empty `output`.
    /// - [`Status::Done`]: the frame is complete. What follows it in `input` was not taken. For
    ///   another frame, call [`Decoder::reset`].
    ///
    /// # Errors
    ///
    /// The ones of [`decompress`](super::decompress), but not [`Error::Truncated`], which comes from
    /// [`Decoder::finish`].
    pub fn decode(&mut self, input: &[u8], output: &mut [u8]) -> Result<Progress, Error> {
        let (mut read, mut written) = (0, 0);
        let status = self.decode_to(input, &mut read, output, &mut written)?;
        self.keep(&output[..written], &input[read..]);
        Ok(Progress::new(read, written, status))
    }
    /// [`Decoder::decode`] to `output[*written..]`. Counts in `read` and `written`. What is before that has
    /// to be what the calls right before this one have written there: so records are decoded straight behind
    /// it. After the last such call, [`Decoder::keep`] has to have what was written.
    #[inline]
    pub(super) fn decode_to(
        &mut self,
        input: &[u8],
        read: &mut usize,
        output: &mut [u8],
        written: &mut usize,
    ) -> Result<Status, Error> {
        let before = (*read, *written);
        let status = match self.run(input, read, output, written) {
            Ok(status) => status,
            Err(e) => {
                if !matches!(e, Error::DictRequired | Error::DictMismatch) {
                    self.error = Some(e);
                }
                if (*read, *written) == before {
                    return Err(e);
                }
                // The next call returns the error.
                Status::NeedOutput
            }
        };
        self.more = status == Status::NeedOutput;
        Ok(status)
    }
    /// Copies what the next record can refer to, if the last one went straight to the caller's output.
    /// `written` is what was written to that, and `rest` is the input that was not taken.
    ///
    /// Nothing is copied if the word of the next record is there and says that a block begins or that the
    /// frame ends. So content of just one part costs neither the copy nor the memory for it.
    #[inline]
    pub(super) fn keep(&mut self, written: &[u8], rest: &[u8]) {
        if self.stale {
            self.stale = false;
            let r = &mut self.records;
            let next = if self.input.is_empty() {
                rest
            } else {
                self.input.bytes()
            };
            let word = next.first_chunk::<WORD>().map(|w| read_word(w));
            let ends =
                self.state != State::Record || word.is_some_and(|w| !matches!(w, Ok((_, _, true))));
            if ends {
                r.end_block();
            } else {
                self.content.resume(written, r.block, r.block_size);
            }
        }
    }
    /// Checks that the frame is complete. Call it when the input has ended.
    ///
    /// # Errors
    ///
    /// - [`Error::Truncated`] if the frame is not complete, or there was no input at all.
    /// - The error that [`Decoder::decode`] returned, or would return next.
    /// - [`Error::InvalidState`] if the last [`Decoder::decode`] returned [`Status::NeedOutput`], so
    ///   there may be more content. Call that first.
    pub fn finish(&self) -> Result<(), Error> {
        match (self.error, self.state) {
            (Some(e), _) => Err(e),
            (None, State::Begin) => self.check_header().and(Err(Error::Truncated)),
            _ if self.more => Err(Error::InvalidState),
            (None, State::Done) => Ok(()),
            _ => Err(Error::Truncated),
        }
    }
    /// Returns what the header says, once it was read. It is there before the dictionary is needed.
    pub fn info(&self) -> Option<FrameInfo> {
        (self.state != State::Header).then(|| FrameInfo {
            content_size: self.header.content_size,
            block_size: self.header.block_size(),
            dict_id: self.header.dict_id,
            checksum: self.header.checks,
        })
    }
    /// Prepares for a new frame. Keeps the dictionary, the limits and the memory. What is left of the
    /// current frame is dropped, also [user data](Decoder::take_user_data) that waits.
    pub fn reset(&mut self) {
        self.next_frame();
        self.inbox.clear();
        self.before = 0;
    }
    /// Returns the heap memory in use, in bytes. The dictionary, which is shared, is not part of it.
    pub fn memory_bytes(&self) -> usize {
        self.blocks.memory_bytes()
            + self.input.capacity()
            + self.content.capacity()
            + self.inbox.capacity()
    }

    /// Like `reset`, but the content so far still counts for the limit, and user data that waits stays.
    pub(super) fn next_frame(&mut self) {
        self.before = self.before.saturating_add(self.records.content);
        self.records.content = 0;
        self.state = State::Header;
        self.input.clear();
        self.content.start();
        self.stale = false;
        self.more = false;
        self.error = None;
    }
    /// How much more content the limit allows.
    fn allowed(&self) -> u64 {
        let so_far = self.before.saturating_add(self.records.content);
        self.max_content.saturating_sub(so_far)
    }
    /// Whether the frame can begin: the block size, the dictionary, then the size of the content.
    fn check_header(&self) -> Result<(), Error> {
        if self.header.block_size() > self.max_block_size {
            return Err(Error::LimitExceeded);
        }
        if let Some(id) = self.header.dict_id {
            match &self.dict {
                None => return Err(Error::DictRequired),
                Some(d) if d.1 != id => return Err(Error::DictMismatch),
                _ => {}
            }
        }
        if self.header.content_size > Some(self.allowed()) {
            return Err(Error::LimitExceeded);
        }
        Ok(())
    }
    /// [`Decoder::decode`]. Counts in `read` and `written`, which are right after an error too.
    #[inline]
    fn run(
        &mut self,
        input: &[u8],
        read: &mut usize,
        output: &mut [u8],
        written: &mut usize,
    ) -> Result<Status, Error> {
        loop {
            if !self.content.is_empty() {
                *written += self.content.give(&mut output[*written..]);
                if !self.content.is_empty() {
                    return Ok(Status::NeedOutput);
                }
            }
            if let Some(e) = self.error {
                return Err(e);
            }
            // The parts of a frame in the order in which they come. So a short frame goes straight through,
            // and does not come back to the start of the loop for each of them.
            //
            // Each part is used where it is: in `input`, or if its start came with an earlier call,
            // in `self.input`. `need` is its length, as far as the bytes that are there tell.
            if self.state == State::Header {
                let rest = &input[*read..];
                let kept = !self.input.is_empty();
                let there = if kept { self.input.bytes() } else { rest };
                let need = header_len(there)?;
                if there.len() < need {
                    if self.wait_for(need, rest, read) {
                        continue;
                    }
                    return Ok(Status::NeedInput);
                }
                (self.header, self.h) = Header::parse(&there[..need])?;
                self.records = Records::new(&self.header, self.h);
                self.state = State::Begin;
                self.taken(kept, need, read);
            }
            if self.state == State::Begin {
                self.check_header()?;
                self.state = State::Record;
            }
            let rest = &input[*read..];
            if self.state == State::Record {
                let kept = !self.input.is_empty();
                let there = if kept { self.input.bytes() } else { rest };
                let word = match there.first_chunk::<WORD>() {
                    Some(word) => Some(read_word(word)?),
                    None => None,
                };
                let head = word.map_or(WORD, |(total, kind, _)| head_bytes(total, kind));
                let Some(word) = word.filter(|_| there.len() >= head) else {
                    if self.wait_for(head, rest, read) {
                        continue;
                    }
                    return Ok(Status::NeedInput);
                };
                let allowed = usize::try_from(self.allowed()).unwrap_or(usize::MAX);
                let r = self.records.read_behind(word, &there[..head], allowed)?;
                let end = r.head + r.total;
                let need = end + self.records.check_len();
                if there.len() < need {
                    if self.wait_for(need, rest, read) {
                        continue;
                    }
                    return Ok(Status::NeedInput);
                }
                if r.raw_len > output.len() - *written && *written > 0 {
                    // It fits in an empty output, perhaps.
                    return Ok(Status::NeedOutput);
                }
                self.records.verify(&there[..end], &there[end..need])?;
                if r.total > 0 {
                    let block = &there[r.head..end];
                    let dict = self.dict.as_ref().map(|d| &d.0);
                    let dict = dict.filter(|_| self.header.dict_id.is_some());
                    let direct = decode_record(
                        &self.blocks,
                        block,
                        &r,
                        self.records.goes_on(&r),
                        self.records.block_size,
                        dict,
                        (output, *written),
                        self.stale,
                        &mut self.content,
                    )?;
                    if direct {
                        *written += r.raw_len;
                    }
                    self.stale = direct && self.records.goes_on(&r);
                }
                self.records.pass(&r);
                if r.kind == Kind::Last {
                    self.state = if self.header.trailer {
                        State::TrailerHead
                    } else {
                        State::Done
                    };
                }
                self.taken(kept, need, read);
            } else if self.state == State::Done {
                return Ok(Status::Done);
            } else if !self.trailer(rest, read)? {
                return Ok(Status::NeedInput);
            }
        }
    }
    /// The first `need` bytes of what is there were used: `kept` is whether that is `self.input`.
    #[inline(always)]
    fn taken(&mut self, kept: bool, need: usize, read: &mut usize) {
        if kept {
            self.input.take(need);
        } else {
            *read += need;
        }
    }
    /// Keeps as much of `rest`, the input that is left, as a part of `need` bytes takes that is not complete.
    /// Returns false if there is no input left. A call of its own, which keeps the code of `run` short.
    #[inline(never)]
    fn wait_for(&mut self, need: usize, rest: &[u8], read: &mut usize) -> bool {
        let n = rest.len().min(need - self.input.len());
        if n > 0 {
            let most = most_input(self.records.block_size);
            self.input.push(&rest[..n], need, most);
            *read += n;
        }
        n > 0
    }
    /// The part of `run` for trailers. It is on its own to keep that loop short. `rest` is the input that
    /// is left. Returns whether there is more to do before more input is needed.
    #[inline(never)]
    fn trailer(&mut self, rest: &[u8], read: &mut usize) -> Result<bool, Error> {
        if let State::Skip(left) = self.state {
            if left == 0 {
                let at = self.before.saturating_add(self.records.content);
                self.inbox.end(self.h, at)?;
                self.state = if self.another {
                    State::TrailerHead
                } else {
                    State::Done
                };
                return Ok(true);
            }
            // Whatever is there is enough: what waits in `self.input` first.
            let kept = !self.input.is_empty();
            let there = if kept { self.input.len() } else { rest.len() };
            let n = there.min(left as usize);
            if kept {
                self.inbox.add(&self.input.bytes()[..n]);
                self.input.take(n);
            } else {
                self.inbox.add(&rest[..n]);
                *read += n;
            }
            self.state = State::Skip(left - n as u32);
            return Ok(n > 0);
        }
        // The head: where it is, if all of it is there.
        let trailer = if self.input.is_empty() && rest.len() >= TRAILER_HEAD {
            let trailer = Trailer::parse(&rest[..TRAILER_HEAD], self.h)?;
            *read += TRAILER_HEAD;
            trailer
        } else {
            let n = rest
                .len()
                .min(TRAILER_HEAD.saturating_sub(self.input.len()));
            if n > 0 {
                let most = most_input(self.records.block_size);
                self.input.push(&rest[..n], TRAILER_HEAD, most);
                *read += n;
            }
            let Some(head) = self.input.bytes().get(..TRAILER_HEAD) else {
                return Ok(false);
            };
            let trailer = Trailer::parse(head, self.h)?;
            self.input.take(TRAILER_HEAD);
            trailer
        };
        self.another = trailer.more;
        self.state = State::Skip(trailer.len);
        self.inbox.begin(&trailer)?;
        Ok(true)
    }

    // ---------------------------------------------------------------- for Reader

    /// Memory for the next bytes of the input: no more than are sure to belong to this frame or than
    /// [`most_input`], and at least one if `decode` asked for input. [`Decoder::add_input`] adds what was read.
    pub(super) fn input_room(&mut self) -> &mut [u8] {
        let there = self.input.bytes();
        let most = most_input(self.records.block_size);
        let check = self.records.check_len();
        let need = match self.state {
            State::Header if there.len() < HEADER_FIXED => HEADER_FIXED + 1 + WORD,
            State::Header => {
                let header = header_len(there).unwrap_or(0).max(HEADER_FIXED + 1);
                header + WORD
            }
            State::Record => match there.first_chunk::<WORD>().map(|w| read_word(w)) {
                Some(Ok((total, kind, _))) => {
                    let behind = match kind {
                        Kind::Last if self.header.trailer => TRAILER_HEAD,
                        Kind::Last => 0,
                        _ => WORD,
                    };
                    let total = total.min(record_size(self.records.block_size));
                    // All of the record fits, but behind the longest one not the head of a trailer.
                    (head_bytes(total, kind) + total + check + behind).min(most)
                }
                _ => WORD + check,
            },
            State::TrailerHead => TRAILER_HEAD,
            State::Skip(left) => most.min(left as usize),
            State::Begin | State::Done => 0,
        };
        let n = need.saturating_sub(there.len()).max(1);
        self.input.room(n, most)
    }
    /// Takes the header of a frame from the bytes that wait, if it is there and right. Returns whether more
    /// input is needed then, before anything else can be said. If not, [`Decoder::decode_to`] goes on, and
    /// it also returns the errors.
    #[inline]
    pub(super) fn begin(&mut self) -> bool {
        let there = self.input.bytes();
        let Some(need) = header_len(there).ok().filter(|&n| n <= there.len()) else {
            return false;
        };
        let more = head_len(&there[need..]).is_ok_and(|n| there.len() - need < n);
        let Ok((header, h)) = Header::parse(&there[..need]) else {
            return false;
        };
        (self.header, self.h) = (header, h);
        self.records = Records::new(&header, h);
        self.state = State::Begin;
        self.input.take(need);
        if self.check_header().is_err() {
            return false;
        }
        self.state = State::Record;
        more
    }
    pub(super) fn add_input(&mut self, n: usize) {
        self.input.add(n);
    }
    /// Whether no byte of a frame was read since the last one.
    pub(super) fn between_frames(&self) -> bool {
        self.state == State::Header && self.input.is_empty()
    }
    /// Whether the frame is complete and all of its content was taken.
    pub(super) fn is_done(&self) -> bool {
        self.state == State::Done && self.content.is_empty()
    }
    /// Content that was decompressed and waits.
    pub(super) fn waiting(&mut self) -> &mut PartRing {
        &mut self.content
    }
}

/// Decodes the block of the record `r` to `out.0[out.1..]` if it fits and what it can refer to is before
/// it, which may be only if it was written there without a break. Returns whether it was. If not, it is in
/// `ring`. `follows`: another record can go on in the same block. `stale`: `ring` does not have what `r` can
/// refer to, but `out` does.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub(super) fn decode_record(
    d: &Decompressor,
    block: &[u8],
    r: &Record,
    follows: bool,
    block_size: usize,
    dict: Option<&Dict>,
    out: (&mut [u8], usize),
    stale: bool,
    ring: &mut PartRing,
) -> Result<bool, Error> {
    let ((out, at), n) = (out, r.raw_len);
    let before = r.start.min(MAX_DICT_SIZE);
    if at >= before && Decompressor::fits(block, n, out.len() - at) {
        if before == 0 {
            d.decompress_to(block, n, dict, &mut out[at..])?;
        } else {
            d.decompress_behind(block, n, before, out, at)?;
        }
        return Ok(true);
    }
    if r.start == 0 {
        ring.start();
    } else if stale {
        ring.resume(&out[..at], r.start, block_size);
    }
    if dict.is_some() {
        let room = ring.room(n, block_size);
        d.decompress_to(block, n, dict, room)?;
        ring.whole(n);
    } else {
        ring.decode(d.kernels(), block, n, block_size, follows)?;
    }
    Ok(false)
}

impl fmt::Debug for Decoder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decoder")
            .field("info", &self.info())
            .field("content", &self.records.content)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}
