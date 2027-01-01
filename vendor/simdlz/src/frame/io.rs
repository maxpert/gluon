use core::fmt;
use std::io::{self, BufRead, ErrorKind, Read, Write};

use super::{Decoder, Encoder, FrameInfo, FrameOptions, Status};
use crate::{EncoderDict, Error};

impl From<Error> for io::Error {
    /// The [`Error`] is the inner error: get it with `e.get_ref()` and
    /// `downcast_ref::<simdlz::Error>()`. The kind is:
    ///
    /// - `UnexpectedEof` for [`Error::Truncated`];
    /// - `InvalidInput` for errors that only a wrong call can cause: [`Error::InvalidParams`],
    ///   [`Error::InvalidState`], [`Error::ContentSizeMismatch`], [`Error::EmptyInput`],
    ///   [`Error::OutputTooSmall`] and [`Error::IsaUnavailable`];
    /// - `InvalidInput` also for [`Error::DictRequired`] and [`Error::DictMismatch`];
    /// - `InvalidData` for all others. Damaged data can cause each of them.
    fn from(e: Error) -> io::Error {
        let kind = match e {
            Error::Truncated => ErrorKind::UnexpectedEof,
            Error::InvalidParams
            | Error::InvalidState
            | Error::EmptyInput
            | Error::OutputTooSmall
            | Error::IsaUnavailable(_)
            | Error::ContentSizeMismatch
            | Error::DictRequired
            | Error::DictMismatch => ErrorKind::InvalidInput,
            _ => ErrorKind::InvalidData,
        };
        io::Error::new(kind, e)
    }
}

/// Compresses what is written to it into one frame, and writes that to `inner`.
///
/// **Call [`Writer::finish`] at the end.** A writer that is only dropped leaves a frame that is not
/// complete, which readers report as [`Error::Truncated`].
///
/// ```
/// use std::io::{Read, Write};
/// use simdlz::frame::{FrameOptions, Reader, Writer};
///
/// let mut file = Vec::new(); // Or a `File`, a `TcpStream`, ...
/// let mut writer = Writer::new(&mut file, &FrameOptions::new());
/// for i in 0..1000 {
///     writeln!(writer, "line {i}")?;
/// }
/// writer.finish()?;
///
/// let mut text = String::new();
/// Reader::new(&file[..]).read_to_string(&mut text)?;
/// assert_eq!(text.lines().count(), 1000);
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// - The memory is that of the [`Encoder`], for any length of content. The block size decides it.
/// - Readers can limit the block size: see [`Decoder::set_max_block_size`]. Then they refuse a frame with a
///   larger one, also if its content is short. The default is 1 MiB. So if your readers have a limit, set
///   [`FrameOptions::block_size`] to that or less.
/// - Content is collected until a block is full, or 64 KiB of it, so many small writes are fine. `inner`
///   gets one write for each such part and needs no buffer, unless the blocks are small.
/// - [`flush`](Write::flush) sends all content so far, and flushes `inner`. The block goes on, but each flush
///   takes up to 9 bytes: see [`Encoder::flush`]. So flush only where a reader waits. The
///   reader gets the bytes, but not where a message ends: send its length too, or make each message a
///   frame of its own, as [`Reader`](Reader#messages) shows.
/// - If `inner` fails, the writer keeps what was not written. Repeat the call to go on: no byte is
///   lost or written twice. `write` passes on [`ErrorKind::Interrupted`], as usual, and then has
///   taken nothing. The other calls repeat what was interrupted. If `write` has taken content before
///   `inner` fails, the next `write`, `flush` or `finish` returns the error.
/// - With an [index](FrameOptions::index), a [`Seekable`](super::Seekable) can read the frame at any
///   position. For more than 4 GiB of content, or 256 MiB in blocks of up to 64 KiB, see
///   [`Writer::split_frames`].
/// - Dropping the writer writes nothing. To finish there could hide an error, or make incomplete
///   content look complete.
#[must_use = "a frame is not complete without `finish`"]
pub struct Writer<W: Write> {
    inner: W,
    encoder: Encoder,
    /// An error of `inner` that the caller has not got yet, because the call had taken content. Then something
    /// waits in the encoder.
    failed: Option<io::Error>,
    /// The content of each frame, if there are several.
    split: Option<u64>,
    /// The current frame is not the first one: [`Writer::split_frames`] began it.
    later: bool,
    /// The caller has ended the content.
    finished: bool,
}

impl<W: Write> Writer<W> {
    /// Creates a writer for a frame with these options.
    pub fn new(inner: W, opts: &FrameOptions) -> Writer<W> {
        Writer::with_encoder(inner, Encoder::new(opts))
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
    ) -> Result<Writer<W>, Error> {
        Ok(Writer::with_encoder(inner, Encoder::with_dict(opts, dict)?))
    }
    /// Creates a writer with an encoder that was set up before, such as one that was used for another
    /// frame. It must be at the start of a frame: new, or after [`Encoder::reset`].
    pub fn with_encoder(inner: W, encoder: Encoder) -> Writer<W> {
        Writer {
            inner,
            encoder,
            failed: None,
            split: None,
            later: false,
            finished: false,
        }
    }
    /// Starts a new frame after every `bytes` of content, so that the output is several frames, joined.
    /// The default is one frame.
    ///
    /// This is for long content with an [index](FrameOptions::index). The index of one frame has at
    /// most 4,096 points. For more than 4 GiB in blocks of 1 MiB, or 256 MiB in blocks of 64 KiB, they are
    /// further apart, and reading at a position takes longer. With `split_frames(256 << 20)`, each block of
    /// 64 KiB or more has its point, for any length of content, and the memory stays the same.
    ///
    /// [`decompress`](super::decompress), [`Reader`] and [`Seekable`](super::Seekable) read joined
    /// frames as one content. A single [`Decoder`] and [`Reader::single_frame`] stop at the end of the
    /// first one.
    ///
    /// `bytes` is at least one block; less counts as one block.
    ///
    /// Do not [declare a size](Writer::set_content_size) as well. The size belongs to the first frame, so
    /// it allows only that one: any content that needs a second frame is
    /// [`Error::ContentSizeMismatch`], also if the declared size is that of all of the content.
    ///
    /// ```
    /// use std::io::Write;
    /// use simdlz::frame::{self, FrameOptions, Writer};
    ///
    /// let options = FrameOptions::new().index(true);
    /// let mut writer = Writer::new(Vec::new(), &options).split_frames(100_000);
    /// writer.write_all(&[7; 250_000])?;
    /// let packed = writer.finish()?; // 3 frames.
    /// assert_eq!(frame::decompress(&packed, None, 250_000)?, [7; 250_000]);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn split_frames(mut self, bytes: u64) -> Writer<W> {
        let bytes = bytes.max(self.encoder.block_size() as u64);
        self.split = Some(bytes);
        self.encoder.limit(bytes);
        self
    }
    /// Declares the length of the content, which is then stored in the frame. The default is `None`:
    /// not known.
    ///
    /// More or less content is [`Error::ContentSizeMismatch`]. The same goes for a size that is larger
    /// than that of [`Writer::split_frames`].
    ///
    /// # Errors
    ///
    /// [`Error::InvalidState`] if the frame has content already, if [`Writer::try_finish`] was called, or
    /// after an error that stays.
    pub fn set_content_size(&mut self, size: Option<u64>) -> Result<(), Error> {
        if self.later {
            return Err(Error::InvalidState);
        }
        self.encoder.set_content_size(size)?;
        if let Some(split) = self.split {
            self.encoder.limit(split);
        }
        Ok(())
    }
    /// Adds data of your own, which is stored at the end of the current frame. See
    /// [`Encoder::add_user_data`]. With [`Writer::split_frames`], that is the frame that the content
    /// written last belongs to.
    ///
    /// # Errors
    ///
    /// Those of [`Encoder::add_user_data`]. They change nothing. If [`Writer::write`](Write::write)
    /// has failed before, while it ended a frame, this goes on with that, and can return the error of
    /// `inner`.
    pub fn add_user_data(&mut self, tag: u32, data: &[u8]) -> io::Result<()> {
        if self.encoder.finishing() && !self.finished {
            // First: an entry that is refused must not begin a frame.
            self.encoder.check_next_user_data(tag, data)?;
            self.begin_next()?;
            self.later = true;
        }
        Ok(self.encoder.add_user_data(tag, data)?)
    }
    /// Ends the frame like [`Writer::finish`], but can be repeated after an error of `inner`, and
    /// does nothing once it was successful. From the first call on, writing more is an error, also if
    /// that call failed.
    ///
    /// # Errors
    ///
    /// As [`Writer::finish`].
    pub fn try_finish(&mut self) -> io::Result<()> {
        self.finished = true;
        self.complete_frame()
    }
    /// Ends the frame: writes the content that is left and the end mark, and returns `inner`. Does
    /// not flush `inner`.
    ///
    /// # Errors
    ///
    /// - The error of `inner`. This drops `inner`; [`Writer::try_finish`] keeps it.
    /// - [`Error::ContentSizeMismatch`] if the content is shorter than the declared size.
    pub fn finish(mut self) -> io::Result<W> {
        self.try_finish()?;
        Ok(self.inner)
    }
    /// Ends the frame like [`Writer::try_finish`]. If that was successful, the next content starts a new
    /// frame, with the same options, dictionary and memory, but no declared size.
    ///
    /// The new frame goes to the same `inner`, behind the last one. To write it somewhere else, replace
    /// `inner` now:
    ///
    /// ```
    /// use std::io::Write;
    /// use std::mem;
    /// use simdlz::frame::{self, FrameOptions, Writer};
    ///
    /// let mut writer = Writer::new(Vec::new(), &FrameOptions::new());
    /// for text in ["one", "two", "three"] {
    ///     writer.write_all(text.as_bytes())?;
    ///     writer.end_frame()?;
    ///     let packed = mem::take(writer.get_mut());
    ///     assert_eq!(frame::decompress(&packed, None, 100)?, text.as_bytes());
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// After the last frame, drop the writer. [`Writer::finish`] would add an empty frame, and so would
    /// another call of this.
    ///
    /// # Errors
    ///
    /// As [`Writer::finish`], but `inner` stays in the writer. After an error of `inner`, repeat the call
    /// to go on.
    pub fn end_frame(&mut self) -> io::Result<()> {
        self.finished = true;
        self.begin_next()?;
        self.later = false;
        self.finished = false;
        Ok(())
    }
    /// Returns the inner writer.
    pub fn get_ref(&self) -> &W {
        &self.inner
    }
    /// Returns the inner writer. Writing to it or replacing it damages the frame, unless this is right
    /// after [`Writer::end_frame`].
    pub fn get_mut(&mut self) -> &mut W {
        &mut self.inner
    }
    /// Writes the rest of the current frame. This can be repeated after an error of `inner`.
    fn complete_frame(&mut self) -> io::Result<()> {
        // First, so that the encoder knows of the end whatever `inner` does.
        while self.encoder.finish(&mut [])?.status != Status::Done {
            uninterrupted(|| self.send())?;
        }
        Ok(())
    }
    /// Ends the current frame, and begins the next one.
    fn begin_next(&mut self) -> io::Result<()> {
        self.complete_frame()?;
        self.encoder.reset();
        if let Some(split) = self.split {
            self.encoder.limit(split);
        }
        Ok(())
    }
    /// Goes on when the encoder has refused `buf` with `e`: perhaps the next frame has to begin.
    #[cold]
    fn write_split(&mut self, buf: &[u8], e: Error) -> io::Result<usize> {
        if self.split.is_none() || e != Error::InvalidState || self.finished {
            return Err(e.into());
        }
        if buf.is_empty() {
            // Only content begins a frame.
            return Ok(0);
        }
        if self.encoder.finishing() || self.encoder.allowed() == 0 {
            self.begin_next()?;
            self.later = true;
        }
        let n = usize::try_from(self.encoder.allowed()).unwrap_or(usize::MAX);
        Ok(self.encode(&buf[..buf.len().min(n)])?)
    }
    /// Gives `buf` to the encoder, and writes all records but the last to `inner`. The parts can refer to each
    /// other in `buf`, so none is copied. If `inner` fails, this returns how much was taken before that, and
    /// the next [`Writer::send`] returns the error.
    fn encode(&mut self, buf: &[u8]) -> Result<usize, Error> {
        let mut read = 0;
        loop {
            // Without output, the encoder keeps the record that this call completes.
            let (_, status) = self.encoder.encode_from(buf, &mut read, &mut [])?;
            if status != Status::NeedInput && read < buf.len() {
                match self.send() {
                    Ok(()) => continue,
                    Err(e) => self.failed = Some(e),
                }
            }
            self.encoder.keep(&buf[..read]);
            return Ok(read);
        }
    }
    /// Writes what waits in the encoder to `inner`. If the last error of `inner` is still to be told, returns
    /// that and writes nothing.
    fn send(&mut self) -> io::Result<()> {
        let waiting = self.encoder.waiting();
        while !waiting.is_empty() {
            if let Some(e) = self.failed.take() {
                return Err(e);
            }
            match self.inner.write(waiting.bytes())? {
                0 => return Err(ErrorKind::WriteZero.into()),
                // A writer that claims more than it got is broken; no reason to panic.
                n => waiting.take(n.min(waiting.len())),
            }
        }
        Ok(())
    }
}

impl<W: Write> Write for Writer<W> {
    /// Takes content. If `inner` fails after some of it, this returns how much it was, and the next call
    /// returns the error before it writes anything. If this returns an error, it has taken nothing.
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.send()?;
        match self.encode(buf) {
            Ok(n) => Ok(n),
            Err(e) => self.write_split(buf, e),
        }
    }
    /// Sends all content so far and flushes the inner writer. The frame goes on, unless
    /// [`Writer::try_finish`] was called: then this sends the rest of the frame.
    fn flush(&mut self) -> io::Result<()> {
        if self.encoder.finishing() {
            self.complete_frame()?;
        } else {
            while self.encoder.flush(&mut [])?.status == Status::NeedOutput {
                uninterrupted(|| self.send())?;
            }
        }
        uninterrupted(|| self.inner.flush())
    }
}

/// Repeats `call` for as long as it is interrupted.
pub(super) fn uninterrupted(mut call: impl FnMut() -> io::Result<()>) -> io::Result<()> {
    loop {
        match call() {
            Err(e) if e.kind() == ErrorKind::Interrupted => {}
            r => return r,
        }
    }
}

impl<W: Write> fmt::Debug for Writer<W> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Writer")
            .field("encoder", &self.encoder)
            .finish_non_exhaustive()
    }
}

/// Reads frames from `inner` and returns their content.
///
/// ```
/// use std::io::{BufRead, Read};
/// use simdlz::frame::{self, FrameOptions, Reader};
///
/// let mut file = frame::compress(b"one\ntwo\n", None, &FrameOptions::new())?;
/// file.extend(frame::compress(b"three\n", None, &FrameOptions::new())?);
///
/// let lines: Vec<String> = Reader::new(&file[..]).lines().collect::<Result<_, _>>()?;
/// assert_eq!(lines, ["one", "two", "three"]);
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// - **The content is complete only when `read` returns 0.** A frame that is damaged or cut short
///   gives its good blocks first, and then an error. It does not go on
///   behind the damage: for that, write an [index](FrameOptions::index) and use a
///   [`Cursor`](super::Cursor::skip_damage).
/// - Joined frames are read as one, up to the end of `inner`; other bytes behind a frame are an
///   error. After each frame, `read` waits for `inner`, because another frame may follow. If `inner`
///   stays open, such as a socket, use [`Reader::single_frame`].
/// - It never asks `inner` for bytes behind the end of a frame, except to see whether another
///   follows. It asks once for each block, or for each 64 KiB of a longer one, and up to four times for a
///   small frame. If the frames or
///   blocks are small, put a [`BufReader`](std::io::BufReader) around a file.
/// - Errors of `inner` are passed on, [`ErrorKind::Interrupted`] and [`ErrorKind::WouldBlock`] too.
///   Repeat the call to go on.
/// - The memory is that of the [`Decoder`]: 193 KiB at most, or less with
///   [`Decoder::set_max_block_size`]. To limit the content, for all frames together, use
///   [`Decoder::set_max_content`].
///
/// The reader also implements [`BufRead`], which gives access to the content without a copy. `read` returns
/// at most 64 KiB, and for blocks of more than that it copies it once. `read_exact` decompresses straight to
/// its buffer if that is longer.
///
/// # Messages
///
/// To send messages on a connection, make each one a frame:
///
/// ```
/// use std::io::{self, Read, Write};
/// use simdlz::frame::{Decoder, FrameOptions, Reader, Writer};
///
/// fn send(socket: &mut impl Write, message: &[u8]) -> io::Result<()> {
///     let mut writer = Writer::new(socket, &FrameOptions::new());
///     writer.write_all(message)?;
///     writer.finish()?.flush()
/// }
/// fn receive(socket: &mut impl Read) -> io::Result<Vec<u8>> {
///     let mut decoder = Decoder::new();
///     decoder.set_max_content(1 << 20); // The largest message to accept.
///     let mut message = Vec::new();
///     // Reads exactly this frame, and does not wait for more.
///     Reader::with_decoder(socket, decoder).single_frame().read_to_end(&mut message)?;
///     Ok(message)
/// }
/// # let mut wire = Vec::new();
/// # send(&mut wire, b"question")?;
/// # send(&mut wire, b"answer")?;
/// # let mut wire = &wire[..];
/// # assert_eq!(receive(&mut wire)?, b"question");
/// # assert_eq!(receive(&mut wire)?, b"answer");
/// # Ok::<(), io::Error>(())
/// ```
pub struct Reader<R> {
    inner: R,
    decoder: Decoder,
    single: bool,
    /// A frame was complete, so the input may end where the next one would start.
    had_frame: bool,
    ended: bool,
}

impl<R: Read> Reader<R> {
    /// Creates a reader.
    pub fn new(inner: R) -> Reader<R> {
        Reader::with_decoder(inner, Decoder::new())
    }
    /// Creates a reader with a decoder that was set up before, for a dictionary or a limit. It must
    /// be at the start of a frame: new, or after [`Decoder::reset`].
    pub fn with_decoder(inner: R, decoder: Decoder) -> Reader<R> {
        Reader {
            inner,
            decoder,
            single: false,
            had_frame: false,
            ended: false,
        }
    }
    /// Stops at the end of the first frame. Then `inner` is exactly behind it, once `read` has
    /// returned 0.
    pub fn single_frame(mut self) -> Reader<R> {
        self.single = true;
        self
    }
    /// Returns what the header of the current frame says. Reads the header first, if necessary.
    ///
    /// If the frame needs a dictionary, this is the place to find out which:
    ///
    /// ```
    /// # use std::io::Read;
    /// # use simdlz::frame::{self, FrameOptions, Reader};
    /// # use simdlz::{Dict, EncoderDict};
    /// # let encoder_dict = EncoderDict::new(b"the quick brown fox")?;
    /// # let file = frame::compress(b"a quick brown fox", Some(&encoder_dict), &FrameOptions::new())?;
    /// # let look_up = |_: u32| Dict::new(b"the quick brown fox");
    /// let mut reader = Reader::new(&file[..]);
    /// if let Some(id) = reader.info()?.dict_id {
    ///     reader.decoder_mut().set_dict(&look_up(id)?)?;
    /// }
    /// let mut content = Vec::new();
    /// reader.read_to_end(&mut content)?;
    /// # assert_eq!(content, b"a quick brown fox");
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Those of `inner`, and those of [`decompress`](super::decompress) for a header. At the end of
    /// the input the error is [`Error::Truncated`].
    pub fn info(&mut self) -> io::Result<FrameInfo> {
        loop {
            if let Some(info) = self.decoder.info() {
                return Ok(info);
            }
            if !self.read_input()? {
                return Err(Error::Truncated.into());
            }
            if let Err(e) = self.decoder.decode(&[], &mut []) {
                // What comes behind the header, such as a missing dictionary, is for `read` to say.
                if self.decoder.info().is_none() {
                    return Err(e.into());
                }
            }
        }
    }
    /// Returns the decoder, to set a dictionary or a limit. Do not reset it or give it input here:
    /// the reader would lose its place.
    pub fn decoder_mut(&mut self) -> &mut Decoder {
        &mut self.decoder
    }
    /// Returns the inner reader.
    pub fn get_ref(&self) -> &R {
        &self.inner
    }
    /// Returns the inner reader. In the middle of a frame, reading from it or replacing it damages the
    /// content that follows. At the end of a [single frame](Reader::single_frame) it is exactly behind the
    /// frame.
    pub fn get_mut(&mut self) -> &mut R {
        &mut self.inner
    }
    /// Returns the inner reader.
    ///
    /// Once `read` has returned 0, `inner` is at its end, or exactly behind a
    /// [single frame](Reader::single_frame). Before that, everything that was read but not returned is
    /// lost:
    ///
    /// - content that you have not taken yet, and what was read of the current block;
    /// - the first bytes of what follows that block, which are read together with it: up to 3 bytes of the
    ///   next one or, behind the last one, up to 12 bytes of an index or of
    ///   [user data](FrameOptions::user_data);
    /// - if this is not a single frame, the first bytes behind a frame, also when they are not those of
    ///   another one.
    ///
    /// [User data](Decoder::keep_user_data) that the decoder keeps is always lost, also at the end. Take it
    /// before, or use [`Reader::into_parts`].
    pub fn into_inner(self) -> R {
        self.inner
    }
    /// Returns the inner reader, as [`Reader::into_inner`] does, and the decoder. After
    /// [`Decoder::reset`], the decoder can be used for another frame.
    pub fn into_parts(self) -> (R, Decoder) {
        (self.inner, self.decoder)
    }

    /// Goes on with `inner`, as a new reader with the same decoder would, and returns the inner reader so
    /// far. So one reader can read many short inputs, and nothing but `inner` is moved for that.
    ///
    /// The dictionary, the limits, the memory and [`Reader::single_frame`] stay. What was not read of the
    /// content so far is dropped, as [`Reader::into_inner`] describes, and also after an error the reader
    /// starts afresh.
    ///
    /// ```
    /// use std::io::Read;
    /// use simdlz::frame::{self, FrameOptions, Reader};
    ///
    /// let messages = [&b"one"[..], b"two"].map(|m| frame::compress(m, None, &FrameOptions::new()).unwrap());
    /// let mut reader = Reader::new(&[][..]);
    /// let mut text = String::new();
    /// for message in &messages {
    ///     reader.restart(message);
    ///     reader.read_to_string(&mut text)?;
    /// }
    /// assert_eq!(text, "onetwo");
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn restart(&mut self, inner: R) -> R {
        self.decoder.reset();
        self.had_frame = false;
        self.ended = false;
        std::mem::replace(&mut self.inner, inner)
    }

    /// Reads once from `inner`. Returns false if the input has ended where it may.
    fn read_input(&mut self) -> io::Result<bool> {
        let room = self.decoder.input_room();
        let most = room.len();
        match self.inner.read(room)? {
            0 if self.had_frame && self.decoder.between_frames() => {
                self.ended = true;
                Ok(false)
            }
            0 => Err(Error::Truncated.into()),
            // A reader that claims more than it was asked for is broken; no reason to panic.
            n => {
                self.decoder.add_input(n.min(most));
                Ok(true)
            }
        }
    }
    /// Reads content to `buf[*done..]`, which may be empty: then until content waits in the decoder. Counts
    /// it in `done`, and stops after each record with content. Returns false if there is no more.
    ///
    /// If `done` was not 0, all before it comes from calls right before this one, and the content is decoded
    /// behind it. After the last of these calls, [`Decoder::keep`] has to have it.
    fn fill(&mut self, buf: &mut [u8], done: &mut usize) -> io::Result<bool> {
        let before = *done;
        while !self.ended {
            // What the decoder is sure to say is not asked: that a frame is complete, and that a new one
            // needs input.
            if !self.single && self.decoder.is_done() {
                self.had_frame = true;
                self.decoder.next_frame();
            }
            if self.decoder.between_frames() {
                if !self.read_input()? {
                    break;
                }
                if self.decoder.begin() {
                    self.read_input()?;
                }
            }
            let status = self.decoder.decode_to(&[], &mut 0, buf, done)?;
            if *done > before {
                return Ok(true);
            }
            match status {
                Status::NeedOutput => return Ok(true),
                Status::NeedInput => {
                    self.read_input()?;
                }
                Status::Done => self.ended = self.single,
            }
        }
        Ok(false)
    }
}

impl<R: Read> Read for Reader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if buf.is_empty() {
            return Ok(0);
        }
        let mut done = 0;
        self.fill(buf, &mut done)?;
        self.decoder.keep(&buf[..done], &[]);
        Ok(done)
    }
    /// Fills `buf`. Records go straight there, as long as they fit.
    fn read_exact(&mut self, buf: &mut [u8]) -> io::Result<()> {
        let mut at = 0;
        while at < buf.len() {
            // What was decoded since the last `keep`.
            let (rest, mut done) = (&mut buf[at..], 0);
            let r = loop {
                let before = done;
                match self.fill(rest, &mut done) {
                    Err(e) if e.kind() == ErrorKind::Interrupted => {}
                    Ok(true) if done > before && done < rest.len() => {}
                    r => break r,
                }
            };
            self.decoder.keep(&rest[..done], &[]);
            at += done;
            if !r? {
                return Err(ErrorKind::UnexpectedEof.into());
            }
        }
        Ok(())
    }
}

impl<R: Read> BufRead for Reader<R> {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        if self.decoder.waiting().bytes().is_empty() {
            self.fill(&mut [], &mut 0)?;
        }
        Ok(self.decoder.waiting().bytes())
    }
    fn consume(&mut self, n: usize) {
        let waiting = self.decoder.waiting();
        waiting.take(n.min(waiting.bytes().len()));
    }
}

impl<R> fmt::Debug for Reader<R> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Reader")
            .field("decoder", &self.decoder)
            .field("single_frame", &self.single)
            .finish_non_exhaustive()
    }
}
