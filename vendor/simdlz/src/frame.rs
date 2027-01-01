//! Frames: a container for data of any length (feature `frame`).
//!
//! A frame splits its content into blocks of up to 1 MiB, which do not depend on each other. It stores
//! them in *parts* of up to 64 KiB, with their lengths, an identifier of the dictionary if there is one,
//! and by default a check of each part, which is a checksum.
//!
//! - [`compress`] and [`decompress`] work in memory, on the whole content at once.
//! - [`Writer`] and [`Reader`] work on streams, such as files, pipes and sockets.
//! - [`Seekable`] reads from any position, and decompresses on several threads.
//! - [`ThreadedWriter`] and [`compress_into`] compress on several threads.
//! - [`Encoder`] and [`Decoder`] are the core of the streams. They take and give slices of any size, and
//!   do no input or output. Use them where [`std::io`] does not fit, as in asynchronous code.
//!
//! All of them write and read the same format.
//!
//! ```
//! use simdlz::frame::{self, FrameOptions};
//!
//! let data = b"abcdefgh".repeat(50_000);
//! let packed = frame::compress(&data, None, &FrameOptions::new())?;
//!
//! // The last argument is the largest content to accept.
//! let back = frame::decompress(&packed, None, 1 << 20)?;
//! assert_eq!(back, data);
//! # Ok::<(), simdlz::Error>(())
//! ```
//!
//! # Streams
//!
//! ```
//! use std::io::{Read, Write};
//! use simdlz::frame::{FrameOptions, Reader, Writer};
//!
//! let mut writer = Writer::new(Vec::new(), &FrameOptions::new());
//! writer.write_all(b"content of ")?;
//! writer.write_all(b"any length")?;
//! let packed = writer.finish()?;
//!
//! let mut back = String::new();
//! Reader::new(&packed[..]).read_to_string(&mut back)?;
//! assert_eq!(back, "content of any length");
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! Streams work with limited memory. They are for:
//!
//! - **data that is larger than memory**, or whose length is not known in advance;
//! - **systems with little memory, or many connections at once.** A stream needs a small, fixed
//!   amount, for any length of content. You choose it with the block size:
//!
//!   | Block size | [`Encoder`], [`Writer`] | [`Decoder`], [`Reader`] |
//!   |---:|---:|---:|
//!   | 256 bytes | 3 KiB | 1 KiB |
//!   | 4 KiB | 18 KiB | 9 KiB |
//!   | 16 KiB | 55 KiB | 33 KiB |
//!   | 64 KiB (default with a dictionary) | 169 KiB | 129 KiB |
//!   | 256 KiB | 233 KiB | 193 KiB |
//!   | 1 MiB (default) | 233 KiB | 193 KiB |
//!
//!   With a dictionary, an encoder needs 20 to 36 KiB more, and a decoder no more. The dictionary
//!   itself comes on top, and streams can share it. [`Encoder::max_memory`] and
//!   [`Decoder::max_memory`] compute the memory without it;
//! - **pipes and networks.** Content comes out as soon as its part of up to 64 KiB is there, and a
//!   [flush](std::io::Write::flush) sends what there is so far. The block goes on behind a flush, so later
//!   content can still refer to it. [`Encoder::flush`] says what that costs.
//!
//! Each part is checked before a stream returns it, unless the frame has no checks. But the content
//! is complete only at the end of the frame: when [`Reader`] returns 0, or [`Decoder`] says
//! [`Status::Done`].
//!
//! For input that you do not trust, set two limits: [`Decoder::set_max_block_size`] for the memory,
//! and [`Decoder::set_max_content`] for the length of the content, which has no limit by default.
//! [`Reader::with_decoder`] takes a decoder with these limits.
//!
//! # Dictionaries
//!
//! [`compress`] and [`decompress`] take a dictionary as their second argument. For a [`Seekable`], it
//! is in the [`SeekOptions`]. For a stream, give it to the [`Writer`] and to the [`Decoder`]:
//!
//! ```
//! use std::io::{Read, Write};
//! use simdlz::frame::{Decoder, FrameOptions, Reader, Writer};
//! use simdlz::{Dict, EncoderDict};
//!
//! let encoder_dict = EncoderDict::new(b"the quick brown fox")?;
//! let mut writer = Writer::with_dict(Vec::new(), &FrameOptions::new(), &encoder_dict)?;
//! writer.write_all(b"a quick brown fox")?;
//! let packed = writer.finish()?;
//!
//! let mut decoder = Decoder::new();
//! decoder.set_dict(&Dict::new(b"the quick brown fox")?)?;
//! let mut back = String::new();
//! Reader::with_decoder(&packed[..], decoder).read_to_string(&mut back)?;
//! assert_eq!(back, "a quick brown fox");
//! # Ok::<(), std::io::Error>(())
//! ```
//!
//! The frame stores an identifier of the dictionary, not the dictionary. Without the dictionary, or
//! with another one, reading is an error. [`Reader::info`] tells which one a frame needs. Streams
//! that use the same dictionary share its memory. With a dictionary, blocks have at most 64 KiB, which is
//! then also the default. A larger [block size](FrameOptions::block_size) is an error.
//!
//! # Reading at any position
//!
//! Write an [index](FrameOptions::index). Then open the frame once, and give each thread a
//! [`Cursor`]:
//!
//! ```
//! use std::io;
//! use std::thread;
//! use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
//!
//! let data: Vec<u8> = (0..100_000u32).flat_map(|i| i.to_le_bytes()).collect();
//! let packed = frame::compress(&data, None, &FrameOptions::new().index(true))?;
//!
//! let content = Seekable::open(&packed[..], &SeekOptions::new())?;
//! thread::scope(|scope| {
//!     for i in [5, 70_000, 99_999u32] {
//!         let mut cursor = content.cursor();
//!         scope.spawn(move || {
//!             let mut number = [0; 4];
//!             cursor.read_at(&mut number, i as u64 * 4).unwrap();
//!             assert_eq!(u32::from_le_bytes(number), i);
//!         });
//!     }
//! });
//!
//! // All of it, on 4 threads.
//! let mut back = vec![0; content.content_len() as usize];
//! content.decompress_into(&mut back, 4)?;
//! assert_eq!(back, data);
//! # Ok::<(), io::Error>(())
//! ```
//!
//! A block can only be read from its start, so small reads are faster from small blocks. [`Seekable`] says
//! what a read costs and what is checked.
//!
//! # Compressing on several threads
//!
//! [`ThreadedWriter`] writes the same bytes as a [`Writer`] with the same
//! [block size](FrameOptions::block_size), and [`compress_into`] the same as [`compress`]. The number of
//! threads makes no difference. They take more processor time in all. A thread works on one block at a
//! time, or on 64 KiB of content if that is more. So use them for content of several such pieces, and not
//! for many small frames, or if you flush often.
//!
//! Each thread holds whole blocks, so the default is 256 KiB here, and not 1 MiB. The memory for 4 threads:
//!
//! | Block size | [`ThreadedWriter`] | [`compress_into`] |
//! |---:|---:|---:|
//! | 64 KiB | 1.2 MiB | 0.7 MiB |
//! | 256 KiB (default) | 4.2 MiB | 2.2 MiB |
//! | 1 MiB | 16.2 MiB | 8.2 MiB |
//!
//! This is the most that they use: [`ThreadedWriter::max_memory`] and [`ParCompress::max_memory`] compute
//! it. You say how many threads there are, or give the work to a pool: see
//! [`ThreadedWriter::set_spawner`] and [`ParCompress`].
//!
//! # What the checks find
//!
//! With checks (the default), a part that is damaged, missing, repeated or in the wrong place is an
//! error, except once in 2^32 times. These things are not found:
//!
//! - a mistake made while compressing or decompressing: the checks cover the stored bytes;
//! - whole frames that are missing or in the wrong place where several are joined, so also a cut
//!   exactly between two frames;
//! - the first part of another frame with the same options, in the place of the first part of this one.
//!   The error comes behind it;
//! - with a [`Seekable`], any block of such a frame where a read starts, if it was at exactly the same
//!   position in that frame;
//! - an entry of [user data](FrameOptions::user_data) that was overwritten with the data of another one of
//!   the same length. The check does not cover the tag or the place;
//! - damage in [user data](FrameOptions::user_data) that nobody asked for. A reader skips it. If you ask
//!   for it, it is checked, also in a frame without checks. [`Seekable::open`] checks the index.
//!
//! **Without checks, damage may go unnoticed.** Parts that do not compress are stored as they are,
//! and no damage in them is noticed.
//!
//! **The checks are no protection against an attacker.** They are XXH3 hashes without a key: anyone
//! can change a frame and make the checks fit.
//!
//! # After damage
//!
//! A reader stops at the first error. To read the good content behind it as well, write an
//! [index](FrameOptions::index), and call [`Cursor::skip_damage`] after the error. It says how much is
//! missing: at least the rest of the damaged block. Without an index there is no way to go on: nothing proves where the content behind the
//! damage belongs.
//!
//! # User data
//!
//! A frame can hold data of the application, such as a name or a time, behind its content. Readers that do
//! not know it skip it. It is not compressed. [`FrameOptions::user_data`] allows it, and then
//! `add_user_data` of an [`Encoder`], a [`Writer`] or a [`ThreadedWriter`] adds it.
//! [`Decoder::keep_user_data`] and [`Seekable::user_data`] read it.
//!
//! # Asynchronous code
//!
//! The crate does not depend on an asynchronous runtime. An [`Encoder`] or a [`Decoder`] never
//! waits: the caller does that, between two calls. `Socket` stands for the type of your runtime:
//!
//! ```
//! use simdlz::frame::{Decoder, Status};
//! # use std::{future::Future, io, pin::pin, task::{Context, Poll, Waker}};
//! # struct Socket(Vec<u8>);
//! # impl Socket {
//! #     async fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
//! #         let n = buf.len().min(self.0.len());
//! #         buf[..n].copy_from_slice(&self.0[..n]);
//! #         self.0.drain(..n);
//! #         Ok(n)
//! #     }
//! # }
//!
//! async fn receive(socket: &mut Socket) -> io::Result<Vec<u8>> {
//!     let mut decoder = Decoder::new();
//!     decoder.set_max_content(1 << 20);
//!     let mut input = vec![0; 16 * 1024];
//!     let mut output = vec![0; simdlz::decompressed_buffer_len(64 * 1024)];
//!     let (mut at, mut end) = (0, 0);
//!     let mut content = Vec::new();
//!     loop {
//!         let p = decoder.decode(&input[at..end], &mut output)?;
//!         at += p.read;
//!         content.extend_from_slice(&output[..p.written]);
//!         match p.status {
//!             Status::Done => return Ok(content), // `input[at..end]` is what follows the frame.
//!             Status::NeedInput => {
//!                 (at, end) = (0, socket.read(&mut input).await?);
//!                 if end == 0 {
//!                     decoder.finish()?; // Here always an error: the frame is cut short.
//!                 }
//!             }
//!             _ => {}
//!         }
//!     }
//! }
//! # let packed = simdlz::frame::compress(&[7; 100_000], None, &Default::default())?;
//! # let mut socket = Socket(packed);
//! # let mut future = pin!(receive(&mut socket));
//! # let Poll::Ready(content) = future.as_mut().poll(&mut Context::from_waker(Waker::noop())) else { unreachable!() };
//! # assert_eq!(content?, [7; 100_000]);
//! # Ok::<(), io::Error>(())
//! ```

// The layout is in FORMAT.md, section 2. This file has the parts of it and the functions that work in
// memory; the encoder and the decoder for streams are in files of their own. Each part has functions
// that take the bytes that are there and say how many the part needs, so they work for input that
// arrives in pieces: `header_len` and `Header::parse`, `head_len` and `Records::read`,
// `Records::verify`, `Trailer::parse`. None of them needs more than one record in memory.

use xxhash_rust::xxh3::xxh3_64;

mod buffer;
mod cursor;
mod decoder;
mod encoder;
mod index;
mod io;
mod own;
mod pack;
mod parallel;
mod seek;
mod skip;
mod source;
mod threaded;

pub use cursor::Cursor;
pub use decoder::{Decoder, FrameInfo};
pub use encoder::Encoder;
pub use io::{Reader, Writer};
pub use own::UserData;
pub use parallel::{compress_into, max_frame_len, ParCompress};
pub use seek::{Piece, SeekOptions, Seekable};
pub use skip::Gap;
pub use source::ReadAt;
pub use threaded::{Job, ThreadedWriter};

use crate::enc::DIRECT_ROOM;
use crate::format::PART;
use crate::{
    Compressor, Decompressor, Dict, EncoderDict, Error, MultiDictDecompressor, APPEND_ROOM,
    MAX_BLOCK_SIZE, MAX_BLOCK_SIZE_WITH_DICT, MAX_DICT_SIZE,
};

const MAGIC: [u8; 4] = *b"SDLZ";
const VERSION: u8 = 3;

// The flags of the header. The other bits are reserved.
const DICT: u8 = 1;
const CHECKS: u8 = 2;
const SIZE: u8 = 4;
const TRAILER: u8 = 8;

// Log2 of the block sizes. With a dictionary, blocks have at most 64 KiB.
const LEAST_LOG2: u8 = 8;
const MOST_LOG2: u8 = MAX_BLOCK_SIZE.trailing_zeros() as u8;
const MOST_LOG2_WITH_DICT: u8 = MAX_BLOCK_SIZE_WITH_DICT.trailing_zeros() as u8;
/// The default for whatever compresses on several threads: each of them holds a block or two.
const THREADS_LOG2: u8 = 18;

/// Magic, version, flags and block_log2: what every header starts with.
const HEADER_FIXED: usize = 7;
const HEADER_MAX: usize = HEADER_FIXED + 8 + 4 + 1;

/// Bytes of a record's word, and of the word with `raw_len` behind it.
const WORD: usize = 3;
const HEAD_MAX: usize = WORD + 2;
/// Bits 0..17 of the word: the length of the block.
const TOTAL: u32 = (1 << 17) - 1;
/// Bit 17 of the word: the record is the last one.
const LAST: u32 = 1 << 17;
/// Bit 18 of the word: the record is not the last one, and its block need not be full.
const SHORT: u32 = 1 << 18;
/// Bit 19 of the word: the record goes on in the block of the record before.
const JOINED: u32 = 1 << 19;
const CHECK: usize = 4;

/// The bytes of a trailer before the opaque ones: tag, length and check.
const TRAILER_HEAD: usize = 12;
/// Bit 31 of the tag: another trailer follows.
const MORE: u32 = 1 << 31;

/// How much memory is reserved for a content size that a frame claims: at first, at most this many times the length
/// of the input. This is no limit of the format. Content with long matches can be longer, up to 65,536 bytes for
/// a record of a few bytes. Then the output grows as the records come.
const FIRST_ROOM: usize = 32;

/// Options for everything that writes frames: the checks, the block size, the index and data of your
/// own. Only [`FrameOptions::user_data`] is not for all of them.
///
/// ```
/// use simdlz::frame::FrameOptions;
///
/// let options = FrameOptions::new().checksum(false).block_size(4096)?;
/// # let packed = simdlz::frame::compress(&[1; 10_000], None, &options)?;
/// # assert_eq!(simdlz::frame::decompress(&packed, None, 10_000)?, [1; 10_000]);
/// # Ok::<(), simdlz::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct FrameOptions {
    checksum: bool,
    /// None: the default, which depends on who writes and on whether there is a dictionary.
    block_log2: Option<u8>,
    index: bool,
    /// The most bytes of trailers with data of the application.
    user_data: usize,
}

impl FrameOptions {
    /// The default options: checks, the default [block size](FrameOptions::block_size), and no index.
    pub fn new() -> FrameOptions {
        FrameOptions {
            checksum: true,
            block_log2: None,
            index: false,
            user_data: 0,
        }
    }
    /// Sets whether the frame stores a check of each part of up to 64 KiB. The default is `true`.
    ///
    /// A check takes 4 bytes and covers the bytes as they are stored, so damage is found before a
    /// block is decompressed. Without checks, damage may go unnoticed; in a block that is stored
    /// uncompressed, it always does.
    pub fn checksum(mut self, on: bool) -> FrameOptions {
        self.checksum = on;
        self
    }
    /// Sets the number of content bytes per block: a power of two from 256 to 1,048,576, or with a
    /// dictionary to 65,536.
    ///
    /// A block refers to nothing outside of it, so reading can start at each. Larger blocks give a smaller
    /// frame. Smaller ones take less memory, and less time to read at a random position. A reader with a
    /// [limit](Decoder::set_max_block_size) refuses a frame with a larger block size, also if its content is shorter
    /// than that. So with a limit under 1 MiB it refuses every frame of a [`Writer`] with the default. The defaults
    /// are:
    ///
    /// | | Default |
    /// |---|---:|
    /// | [`compress`], [`Encoder`], [`Writer`] | 1 MiB |
    /// | [`compress_into`], [`ParCompress`], [`ThreadedWriter`]: each thread holds whole blocks | 256 KiB |
    /// | With a dictionary, everywhere | 64 KiB |
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] for any other number. More than 65,536 bytes together with a dictionary are
    /// the same error, from the function that gets both.
    pub fn block_size(mut self, bytes: usize) -> Result<FrameOptions, Error> {
        if !bytes.is_power_of_two() || !(1 << LEAST_LOG2..=MAX_BLOCK_SIZE).contains(&bytes) {
            return Err(Error::InvalidParams);
        }
        self.block_log2 = Some(bytes.trailing_zeros() as u8);
        Ok(self)
    }
    /// Log2 of the block size, with `default` if none was set and there is no dictionary.
    fn log2(&self, default: u8, dict: bool) -> Result<u8, Error> {
        match self.block_log2 {
            Some(n) if dict && n > MOST_LOG2_WITH_DICT => Err(Error::InvalidParams),
            Some(n) => Ok(n),
            None if dict => Ok(MOST_LOG2_WITH_DICT),
            None => Ok(default),
        }
    }
    /// Sets whether the frame ends with an index of its blocks, for [`Seekable::open`]. The default is
    /// `false`.
    ///
    /// The index has points: starts of blocks, where reading can start. Each block has one, or if they are
    /// smaller than 64 KiB, there is one for every 64 KiB of content. A point takes about 6 bytes. There are
    /// at most 4,096 points. That is enough for 4 GiB of content in blocks of 1 MiB, or for 256 MiB in blocks
    /// of up to 64 KiB. In longer frames they are further apart: see [`Writer::split_frames`]. All other ways
    /// to decompress a frame skip the index.
    ///
    /// ```
    /// use simdlz::frame::{self, FrameOptions, SeekOptions, Seekable};
    ///
    /// let packed = frame::compress(&[7; 300_000], None, &FrameOptions::new().index(true))?;
    /// let content = Seekable::open(&packed[..], &SeekOptions::new())?;
    /// assert_eq!(content.content_len(), 300_000);
    /// # Ok::<(), std::io::Error>(())
    /// ```
    pub fn index(mut self, on: bool) -> FrameOptions {
        self.index = on;
        self
    }
    /// Sets how much [data of your own](Encoder::add_user_data) the frame can take, in bytes. Each entry
    /// counts 16 bytes more than its data. The default is 0: none.
    ///
    /// An [`Encoder`], a [`Writer`] or a [`ThreadedWriter`] allocates this much memory when the first
    /// entry is added. A frame that then gets no entry is 12 bytes longer than without this option, or
    /// as long if it has an [index](FrameOptions::index).
    ///
    /// [`compress`], [`compress_into`] and [`ParCompress`] ignore this, because they cannot be given any
    /// data. Their frames are the same with it. Use a writer, which can write to a `Vec`.
    pub fn user_data(mut self, max: usize) -> FrameOptions {
        self.user_data = max;
        self
    }
    /// Whether an [`Encoder`] or a [`ThreadedWriter`] writes trailers.
    fn trailer(&self) -> bool {
        self.index || self.user_data > 0
    }
}

impl Default for FrameOptions {
    fn default() -> FrameOptions {
        FrameOptions::new()
    }
}

/// What a call of an [`Encoder`] or a [`Decoder`] did.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Progress {
    /// How many bytes of the input it took, from the start.
    pub read: usize,
    /// How many bytes it wrote to the start of the output. The rest of the output is unspecified.
    pub written: usize,
    /// What to do next.
    pub status: Status,
}

impl Progress {
    fn new(read: usize, written: usize, status: Status) -> Progress {
        Progress {
            read,
            written,
            status,
        }
    }
}

/// What an [`Encoder`] or a [`Decoder`] needs next. A loop that does what it says
/// always makes progress.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Status {
    /// All of the input was taken, and nothing waits to be written. Pass more input, or finish.
    NeedInput,
    /// Call again with room in the output, and with the input that is left.
    NeedOutput,
    /// The frame is complete, and all of it was delivered.
    Done,
}

fn low32(b: &[u8]) -> u32 {
    xxh3_64(b) as u32
}

/// The little-endian integer in `b`, of at most 8 bytes.
fn int(b: &[u8]) -> u64 {
    b.iter().rev().fold(0, |v, &x| v << 8 | x as u64)
}

/// The first `n` bytes of `b`, and the rest.
fn split(b: &[u8], n: usize) -> Result<(&[u8], &[u8]), Error> {
    b.split_at_checked(n).ok_or(Error::Truncated)
}

// ------------------------------------------------------------------ header

/// The fields of a header.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Header {
    block_log2: u8,
    checks: bool,
    trailer: bool,
    content_size: Option<u64>,
    dict_id: Option<u32>,
}

/// The length of the header that starts with `b`, as far as `b` tells: if it is more than there is,
/// more may be needed once that many bytes are there. Checks the magic and the version.
#[inline(always)]
fn header_len(b: &[u8]) -> Result<usize, Error> {
    // All four bytes at once, if they are there: that is one comparison, and no call.
    let magic = match b.first_chunk() {
        Some(first) => *first == MAGIC,
        None => MAGIC.starts_with(b),
    };
    if !magic {
        return Err(Error::BadMagic);
    }
    match b.get(4) {
        Some(&v) if v != VERSION => return Err(Error::UnsupportedVersion(v)),
        _ => {}
    }
    if b.len() < HEADER_FIXED {
        return Ok(HEADER_FIXED);
    }
    let size = if b[5] & SIZE != 0 { 8 } else { 0 };
    let dict = if b[5] & DICT != 0 { 4 } else { 0 };
    Ok(HEADER_FIXED + size + dict + 1)
}

impl Header {
    /// Reads the header `b`, of [`header_len`] bytes. Also returns H, the hash that the checks use.
    #[inline(always)]
    fn parse(b: &[u8]) -> Result<(Header, u32), Error> {
        let (hashed, header_check) = b.split_at(b.len() - 1);
        let h = low32(hashed);
        let (flags, block_log2) = (b[5], b[6]);
        if header_check[0] != h as u8 {
            return Err(Error::BadHeader);
        }
        // Before the fields: with a flag of a later version they may mean something else.
        if flags & !(DICT | CHECKS | SIZE | TRAILER) != 0 {
            return Err(Error::Unsupported);
        }
        let most = match flags & DICT {
            0 => MOST_LOG2,
            _ => MOST_LOG2_WITH_DICT,
        };
        if !(LEAST_LOG2..=most).contains(&block_log2) {
            return Err(Error::BadHeader);
        }
        let fields = &hashed[HEADER_FIXED..];
        let (size, id) = fields.split_at(if flags & SIZE != 0 { 8 } else { 0 });
        let header = Header {
            block_log2,
            checks: flags & CHECKS != 0,
            trailer: flags & TRAILER != 0,
            content_size: (flags & SIZE != 0).then(|| int(size)),
            dict_id: (flags & DICT != 0).then(|| int(id) as u32),
        };
        Ok((header, h))
    }
    /// Writes the header to `dst`. Returns its length and H.
    fn write(&self, dst: &mut [u8; HEADER_MAX]) -> (usize, u32) {
        let flag = |on: bool, bit: u8| if on { bit } else { 0 };
        dst[..4].copy_from_slice(&MAGIC);
        dst[4] = VERSION;
        dst[5] = flag(self.dict_id.is_some(), DICT)
            | flag(self.checks, CHECKS)
            | flag(self.content_size.is_some(), SIZE)
            | flag(self.trailer, TRAILER);
        dst[6] = self.block_log2;
        let mut n = HEADER_FIXED;
        if let Some(size) = self.content_size {
            dst[n..n + 8].copy_from_slice(&size.to_le_bytes());
            n += 8;
        }
        if let Some(id) = self.dict_id {
            dst[n..n + 4].copy_from_slice(&id.to_le_bytes());
            n += 4;
        }
        let h = low32(&dst[..n]);
        dst[n] = h as u8;
        (n + 1, h)
    }
    fn block_size(&self) -> usize {
        1 << self.block_log2
    }
}

// ------------------------------------------------------------------ records

/// The most content of a record: a block, or a part of it if it is longer. Everything that holds one record
/// at a time depends on this.
const fn record_size(block_size: usize) -> usize {
    if block_size < PART {
        block_size
    } else {
        PART
    }
}

/// How much content the next record can have if `start` bytes of its block are before it. Records end at
/// each multiple of [`PART`] in the block, so a reader needs no more than two parts in memory.
const fn record_room(block_size: usize, start: usize) -> usize {
    let part = PART - start % PART;
    if block_size - start < part {
        block_size - start
    } else {
        part
    }
}

/// The last bytes before `start` in a block that a record can refer to.
const fn history(start: usize) -> usize {
    if start < PART {
        start
    } else {
        PART
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    /// The record has the most content that one can have.
    Full,
    /// Any content before the last record. A flush ends a record early.
    Short,
    /// The last content, or the end behind it.
    Last,
}

/// Compresses `src[from..]` to a record's block at the start of `dst`, and returns the length. If it is the
/// first record of a block, `from` is 0. If not, `src[..from]` is the [`history`], and the last thing that `c`
/// compressed was the record before. `block_size` is that of the frame.
///
/// So whoever compresses a record needs the compressor that has written the one before it in the block. Then
/// the bytes depend on the content, the block size and the flushes only.
fn compress_record(
    c: &mut Compressor,
    src: &[u8],
    from: usize,
    kind: Kind,
    block_size: usize,
    dict: Option<&EncoderDict>,
    dst: &mut [u8],
) -> Result<usize, Error> {
    if alone(src, from, kind, block_size) || dict.is_some() {
        c.compress_block_into(src, dict, dst)
    } else {
        c.compress_part(src, from, block_size, dst)
    }
}

/// The same to the end of `out`, which grows only if it has less than [`compressed_buffer_len`] bytes of
/// spare capacity. That need not be initialised.
fn compress_record_append(
    c: &mut Compressor,
    src: &[u8],
    from: usize,
    kind: Kind,
    block_size: usize,
    dict: Option<&EncoderDict>,
    out: &mut Vec<u8>,
) -> Result<usize, Error> {
    if alone(src, from, kind, block_size) || dict.is_some() {
        c.compress_block_append(src, dict, out)
    } else {
        c.compress_part_append(src, from, block_size, out)
    }
}

/// Whether nothing follows the record in its block, or nothing that can refer to it.
fn alone(src: &[u8], from: usize, kind: Kind, block_size: usize) -> bool {
    from == 0 && (src.len() == block_size || kind == Kind::Last && src.len() < PART)
}

/// The lengths in the head of a record: its word and, unless the block is full, `raw_len`.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Record {
    /// The length of the head.
    head: usize,
    /// The length of the block, or 0 if there is none.
    total: usize,
    raw_len: usize,
    kind: Kind,
    /// How much of its block is before it. Not 0 if it goes on in the block of the record before.
    start: usize,
}

/// The length of the head of a record whose block has `total` bytes.
fn head_bytes(total: usize, kind: Kind) -> usize {
    if kind != Kind::Full && total > 0 {
        HEAD_MAX
    } else {
        WORD
    }
}

/// The length of the block and the kind of the record whose head starts with `word`, and whether it goes on
/// in the block of the record before.
fn read_word(word: &[u8]) -> Result<(usize, Kind, bool), Error> {
    let word = int(&word[..WORD]) as u32;
    let total = (word & TOTAL) as usize;
    let joined = word & JOINED != 0;
    let kind = match word & !(TOTAL | JOINED) {
        0 => Kind::Full,
        SHORT => Kind::Short,
        LAST => Kind::Last,
        // A reserved bit, or both.
        _ => return Err(Error::Corrupt),
    };
    if total == 0 && (kind != Kind::Last || joined) {
        return Err(Error::Corrupt);
    }
    Ok((total, kind, joined))
}

/// The length of the record head that starts with `b`, as far as `b` tells, like [`header_len`].
/// Checks the word.
#[inline(always)]
fn head_len(b: &[u8]) -> Result<usize, Error> {
    if b.len() < WORD {
        return Ok(WORD);
    }
    let (total, kind, _) = read_word(b)?;
    Ok(head_bytes(total, kind))
}

/// Writes the head of a record to `dst`, which has [`head_bytes`] bytes.
fn write_head(dst: &mut [u8], total: usize, raw_len: usize, kind: Kind, joined: bool) {
    let flag = match kind {
        Kind::Full => 0,
        Kind::Short => SHORT,
        Kind::Last => LAST,
    };
    let word = total as u32 | flag | if joined { JOINED } else { 0 };
    dst[..WORD].copy_from_slice(&word.to_le_bytes()[..WORD]);
    if dst.len() == HEAD_MAX {
        // 1 <= raw_len <= 65,536.
        dst[WORD..].copy_from_slice(&((raw_len - 1) as u16).to_le_bytes());
    }
}

/// The checks of a frame's records. Each depends on the ones before it, and on its place in the
/// content.
#[derive(Debug, Clone, Copy)]
struct Chain {
    h: u32,
    /// The check of the record before.
    before: u32,
}

impl Chain {
    fn new(h: u32) -> Chain {
        Chain { h, before: 0 }
    }
    /// The check of the next record. `record` is all of it but the check, and `content` is how much
    /// content the records before it have.
    fn next(&mut self, record: &[u8], content: u64) -> u32 {
        self.add(low32(record), content)
    }
    /// [`Chain::next`] for a record whose hash is known.
    fn add(&mut self, hash: u32, content: u64) -> u32 {
        self.before = hash
            .wrapping_add(self.h)
            .wrapping_add(content as u32)
            .wrapping_add(self.before);
        self.before
    }
}

/// What a reader keeps between the records of one frame.
#[derive(Clone)]
struct Records {
    block_size: usize,
    /// No record goes on in a block.
    dict: bool,
    content_size: Option<u64>,
    /// The content of the records so far.
    content: u64,
    /// How much of it is in the last block. Where nothing can go on, it is as if that were full: at the
    /// start of a frame, at a point of an index, and with a dictionary. So one comparison finds every
    /// record that goes on where it must not.
    block: usize,
    /// None if the records have no checks.
    chain: Option<Chain>,
}

impl Records {
    #[inline(always)]
    fn new(header: &Header, h: u32) -> Records {
        Records {
            block_size: header.block_size(),
            dict: header.dict_id.is_some(),
            content_size: header.content_size,
            content: 0,
            block: header.block_size(),
            chain: header.checks.then(|| Chain::new(h)),
        }
    }
    /// Reads `head`, of [`head_len`] bytes, and checks its lengths. `room` is how much content the
    /// caller's limit still allows.
    #[inline(always)]
    fn read(&self, head: &[u8], room: usize) -> Result<Record, Error> {
        self.read_behind(read_word(head)?, head, room)
    }
    /// [`Records::read`] for a head whose word was read.
    #[inline(always)]
    fn read_behind(
        &self,
        (total, kind, joined): (usize, Kind, bool),
        head: &[u8],
        room: usize,
    ) -> Result<Record, Error> {
        let raw_len = &head[WORD..];
        let raw_len = match (kind, total) {
            (Kind::Full, _) => record_size(self.block_size),
            (_, 0) => 0,
            _ => int(raw_len) as usize + 1,
        };
        let start = if joined { self.block } else { 0 };
        if raw_len > record_room(self.block_size, start) || total > raw_len {
            return Err(Error::Corrupt);
        }
        let content = self.content.saturating_add(raw_len as u64);
        if let Some(n) = self.content_size {
            if content > n || (kind == Kind::Last && content != n) {
                return Err(Error::Corrupt);
            }
        }
        if raw_len > room {
            return Err(Error::LimitExceeded);
        }
        Ok(Record {
            head: head.len(),
            total,
            raw_len,
            kind,
            start,
        })
    }
    /// Counts the content of `r`, the next record.
    fn pass(&mut self, r: &Record) {
        self.content += r.raw_len as u64;
        self.block = match self.dict {
            true => self.block_size,
            false => r.start + r.raw_len,
        };
    }
    /// No record can go on in the last block any more: what it would refer to is gone.
    fn end_block(&mut self) {
        self.block = self.block_size;
    }
    /// Whether another record can go on in the block behind `r`, the next one.
    fn goes_on(&self, r: &Record) -> bool {
        !self.dict && r.kind != Kind::Last && r.start + r.raw_len < self.block_size
    }
    /// The length of the check behind each record.
    fn check_len(&self) -> usize {
        if self.chain.is_some() {
            CHECK
        } else {
            0
        }
    }
    /// Compares `check`, of [`Records::check_len`] bytes, with the bytes of the record before it. The
    /// content of this record does not count in `self.content` yet.
    #[inline(always)]
    fn verify(&mut self, record: &[u8], check: &[u8]) -> Result<(), Error> {
        if let Some(chain) = &mut self.chain {
            if chain.next(record, self.content).to_le_bytes() != *check {
                return Err(Error::ChecksumMismatch);
            }
        }
        Ok(())
    }
}

// ------------------------------------------------------------------ trailer

/// The fields in the head of a trailer.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Trailer {
    /// What the opaque bytes are, without [`MORE`].
    tag: u32,
    /// The number of opaque bytes behind the head.
    len: u32,
    /// Another trailer follows.
    more: bool,
}

impl Trailer {
    /// Reads `head`, of [`TRAILER_HEAD`] bytes.
    fn parse(head: &[u8], h: u32) -> Result<Trailer, Error> {
        let (hashed, n_check) = head.split_at(TRAILER_HEAD - CHECK);
        if low32(hashed).wrapping_add(h).to_le_bytes() != *n_check {
            return Err(Error::ChecksumMismatch);
        }
        let tag = int(&hashed[..4]) as u32;
        Ok(Trailer {
            tag: tag & !MORE,
            len: int(&hashed[4..]) as u32,
            more: tag & MORE != 0,
        })
    }
}

// ------------------------------------------------------------------ compression

/// Compresses `src` into one frame, with `dict` if one is given. `src` may be empty.
///
/// # Errors
///
/// [`Error::InvalidParams`] if there is a `dict` and the options set a block size of more than 64 KiB.
pub fn compress(
    src: &[u8],
    dict: Option<&EncoderDict>,
    opts: &FrameOptions,
) -> Result<Vec<u8>, Error> {
    let block_log2 = opts.log2(MOST_LOG2, dict.is_some())?;
    let bs = 1usize << block_log2;
    let each = record_size(bs);
    let header = Header {
        block_log2,
        checks: opts.checksum,
        trailer: opts.index,
        content_size: (src.len() > each).then_some(src.len() as u64),
        dict_id: dict.map(|d| low32(d.as_bytes())),
    };
    let records = src.len().div_ceil(each).max(1);
    let index = if opts.index {
        index::most_len(records)
    } else {
        0
    };
    let most = HEADER_MAX + records * (WORD + CHECK) + HEAD_MAX - WORD + src.len() + DIRECT_ROOM;
    let mut out = Vec::with_capacity(most + index);
    let mut head = [0; HEADER_MAX];
    let (n, h) = header.write(&mut head);
    out.extend_from_slice(&head[..n]);

    let mut chain = opts.checksum.then(|| Chain::new(h));
    let mut table = opts.index.then(index::Table::new);
    let mut c = Compressor::new();
    let mut done = 0;
    loop {
        // All records but the last are full, so the next one starts at a multiple of `each`.
        let start = done % bs;
        let end = src.len().min(done + each);
        let last = end == src.len();
        let at = out.len();
        if let Some(table) = table
            .as_mut()
            .filter(|_| start == 0 && 0 < done && done < end)
        {
            table.offer(index::Place {
                content: done as u64,
                stored: at as u64,
            });
        }
        let kind = if last { Kind::Last } else { Kind::Full };
        let head = head_bytes(end - done, kind);
        out.resize(at + head, 0);
        let total = if done == end {
            0
        } else if start == 0 && (bs <= PART || end - done < PART) {
            // The cases are those of `compress_record`, without a flush.
            c.compress_block_append(&src[done..end], dict, &mut out)?
        } else {
            let from = history(start);
            c.compress_part_append(&src[done - from..end], from, bs, &mut out)?
        };
        write_head(&mut out[at..at + head], total, end - done, kind, start > 0);
        if let Some(chain) = &mut chain {
            let check = chain.next(&out[at..], done as u64);
            out.extend_from_slice(&check.to_le_bytes());
        }
        done = end;
        if last {
            break;
        }
    }
    if let Some(table) = &table {
        let end = index::Place {
            content: done as u64,
            stored: out.len() as u64,
        };
        let last_check = chain.map_or(0, |c| c.before);
        let mut index = index::IndexWriter::new(table, n as u64, end, 0, h, last_check);
        let at = out.len();
        out.resize(at + index.left(), 0);
        index.write(table, &mut out[at..]);
    }
    Ok(out)
}

// ------------------------------------------------------------------ decompression

/// The block decoders of joined frames. Neither has memory of its own here: both write straight into
/// the output, and the dictionary is read where it is.
struct Blocks<'a> {
    dict: Option<&'a Dict>,
    dict_id: Option<u32>,
    plain: Decompressor,
    with_dict: MultiDictDecompressor,
}

impl<'a> Blocks<'a> {
    fn new(dict: Option<&'a Dict>) -> Blocks<'a> {
        Blocks {
            dict,
            dict_id: None,
            plain: Decompressor::new(),
            with_dict: MultiDictDecompressor::new(),
        }
    }
    /// The dictionary for a frame with this header, or None if it does not use one.
    fn dict_for(&mut self, header: &Header) -> Result<Option<&'a Dict>, Error> {
        let Some(id) = header.dict_id else {
            return Ok(None);
        };
        let d = self.dict.ok_or(Error::DictRequired)?;
        if *self.dict_id.get_or_insert_with(|| low32(d.as_bytes())) != id {
            return Err(Error::DictMismatch);
        }
        Ok(Some(d))
    }
    /// Decodes `block`, of the record `r`, to the end of `out`, behind the rest of its block.
    fn append(
        &mut self,
        dict: Option<&Dict>,
        block: &[u8],
        r: &Record,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let raw_len = r.raw_len;
        if r.start > 0 {
            let before = r.start.min(MAX_DICT_SIZE);
            return self
                .plain
                .decompress_behind_append(block, raw_len, before, out);
        }
        match dict {
            None => self.plain.decompress_block_append(block, raw_len, out),
            Some(d) => self
                .with_dict
                .decompress_block_append(block, raw_len, d, out),
        }
    }
}

/// Makes room for `more` bytes in `out` and the working room of the decoder. If `out`
/// has to grow, its capacity at least doubles, so that many small steps cost little, but not past
/// what `limit` bytes of content need. `out.len() + more` must be at most `limit`.
fn make_room(out: &mut Vec<u8>, more: usize, limit: usize) -> Result<(), Error> {
    let need = out.len() + more + APPEND_ROOM;
    if need > out.capacity() {
        let twice = out.capacity().saturating_mul(2);
        let to = twice.min(limit + APPEND_ROOM).max(need);
        out.try_reserve_exact(to - out.len())
            .map_err(|_| Error::LimitExceeded)?;
    }
    Ok(())
}

/// Decompresses the frame that `src` starts with to the end of `out`, which will hold at most
/// `limit` bytes. Returns what is behind the frame.
fn decompress_one<'s>(
    src: &'s [u8],
    blocks: &mut Blocks<'_>,
    limit: usize,
    out: &mut Vec<u8>,
) -> Result<&'s [u8], Error> {
    let (header, mut rest) = split(src, header_len(src)?)?;
    let (header, h) = Header::parse(header)?;
    let dict = blocks.dict_for(&header)?;
    if let Some(n) = header.content_size {
        let room = limit - out.len();
        if n > room as u64 {
            return Err(Error::LimitExceeded);
        }
        // The size is only a claim: reserve no more than the input can hold.
        let first = (n as usize).min(rest.len().saturating_mul(FIRST_ROOM));
        if first > 0 {
            make_room(out, first, limit)?;
        }
    }
    let mut records = Records::new(&header, h);
    loop {
        let (head, _) = split(rest, head_len(rest)?)?;
        let r = records.read(head, limit - out.len())?;
        let (record, behind) = split(rest, r.head + r.total)?;
        let (check, behind) = split(behind, records.check_len())?;
        records.verify(record, check)?;
        records.pass(&r);
        rest = behind;
        if r.total > 0 {
            make_room(out, r.raw_len, limit)?;
            blocks.append(dict, &record[r.head..], &r, out)?;
        }
        if r.kind == Kind::Last {
            break;
        }
    }
    let mut more = header.trailer;
    while more {
        // Whatever the tag is, the opaque bytes are skipped.
        let (head, behind) = split(rest, TRAILER_HEAD)?;
        let trailer = Trailer::parse(head, h)?;
        rest = split(behind, trailer.len as usize)?.1;
        more = trailer.more;
    }
    Ok(rest)
}

/// Decompresses one frame, or several that are joined, and returns the content.
///
/// `src` must be one or more whole frames and nothing else. The contents of joined frames are
/// returned one after another. If a frame was compressed with a dictionary, `dict` must be the same
/// one; for other frames `dict` is ignored.
///
/// `max_size` is the largest content to accept, in bytes, **for all frames in `src` together**. A
/// short frame can decompress to a large content, so set a limit that suits your data if the frame
/// comes from an untrusted source. The content size that a frame claims is compared with the limit
/// before memory is allocated. A claim within the limit is not trusted either: at first, at most
/// 32 times the length of the input is reserved.
///
/// See the [module documentation](self) for what the checks find.
///
/// ```
/// use simdlz::frame::{self, FrameOptions};
///
/// let mut packed = frame::compress(b"one, ", None, &FrameOptions::new())?;
/// packed.extend(frame::compress(b"two", None, &FrameOptions::new())?);
///
/// assert_eq!(frame::decompress(&packed, None, 8)?, b"one, two");
/// assert_eq!(frame::decompress(&packed, None, 7), Err(simdlz::Error::LimitExceeded));
/// # Ok::<(), simdlz::Error>(())
/// ```
///
/// # Errors
///
/// The first problem in the order of the input decides:
///
/// - [`Error::Truncated`] if `src` ends before a frame does, or is empty.
/// - [`Error::BadMagic`] if `src`, or what follows a frame in it, is not a frame.
/// - [`Error::UnsupportedVersion`] or [`Error::Unsupported`] if this release cannot read the frame.
/// - [`Error::DictRequired`] or [`Error::DictMismatch`] if the dictionary is missing or is not the
///   right one.
/// - [`Error::LimitExceeded`] if the content is larger than `max_size`, or cannot be allocated.
/// - [`Error::ChecksumMismatch`] if a block or a trailer does not match its check.
/// - Another [`Error`] if the frame is damaged.
pub fn decompress(src: &[u8], dict: Option<&Dict>, max_size: usize) -> Result<Vec<u8>, Error> {
    // The content and the working room of the decoder have to fit in one allocation.
    let limit = max_size.min(isize::MAX as usize - APPEND_ROOM);
    let mut blocks = Blocks::new(dict);
    let mut out = Vec::new();
    let mut rest = src;
    loop {
        rest = decompress_one(rest, &mut blocks, limit, &mut out)?;
        if rest.is_empty() {
            return Ok(out);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(content_size: Option<u64>, dict_id: Option<u32>) -> Header {
        Header {
            block_log2: 8,
            checks: true,
            trailer: content_size.is_none(),
            content_size,
            dict_id,
        }
    }

    /// What is written is read back, and a reader that has the first bytes only is told a length
    /// that is right or too short, but never too long.
    #[test]
    fn headers_say_how_long_they_are() {
        for size in [None, Some(0), Some(u64::MAX - 1)] {
            for id in [None, Some(0x89AB_CDEF)] {
                let want = header(size, id);
                let mut b = [0; HEADER_MAX];
                let (n, h) = want.write(&mut b);
                for k in 0..=HEADER_MAX {
                    let need = header_len(&b[..k]).unwrap();
                    assert_eq!(need, if k < HEADER_FIXED { HEADER_FIXED } else { n });
                }
                assert_eq!(Header::parse(&b[..n]), Ok((want, h)));
            }
        }
    }

    #[test]
    fn record_heads_say_how_long_they_are() {
        for (total, raw_len, kind, len) in [
            (1, 256, Kind::Full, 3),
            (256, 256, Kind::Full, 3),
            (1, 1, Kind::Short, 5),
            (200, 256, Kind::Short, 5),
            (1, 1, Kind::Last, 5),
            (200, 256, Kind::Last, 5),
            (0, 0, Kind::Last, 3),
        ] {
            let mut b = [0; HEAD_MAX];
            assert_eq!(head_bytes(total, kind), len);
            write_head(&mut b[..len], total, raw_len, kind, false);
            for k in 0..=HEAD_MAX {
                assert_eq!(head_len(&b[..k]), Ok(if k < WORD { WORD } else { len }));
            }
            let records = Records::new(&header(None, None), 0);
            let want = Record {
                head: len,
                total,
                raw_len,
                kind,
                start: 0,
            };
            assert_eq!(records.read(&b[..len], raw_len), Ok(want));
            if raw_len > 0 {
                let r = records.read(&b[..len], raw_len - 1);
                assert_eq!(r, Err(Error::LimitExceeded));
            }
        }
    }

    /// The check has the position in the content modulo 2^32, also above 4 GiB.
    #[test]
    fn checks_of_positions_above_4_gib() {
        let (h, before, record) = (0x89AB_CDEF_u32, 0xFFFF_0001_u32, b"a record");
        for content in [0, 256, u32::MAX as u64, 1 << 32, (9 << 32) + 0x1234_5600] {
            let sum = low32(record) as u64 + h as u64 + content % (1 << 32) + before as u64;
            let check = ((sum % (1 << 32)) as u32).to_le_bytes();
            let mut records = Records::new(&header(None, None), h);
            let mut verify = |at: u64| {
                records.content = at;
                records.chain = Some(Chain { h, before });
                records.verify(record, &check)
            };
            assert_eq!(verify(content), Ok(()), "{content}");
            assert_eq!(verify(content + 256), Err(Error::ChecksumMismatch));
            // What the check cannot tell apart.
            assert_eq!(verify(content + (1 << 32)), Ok(()), "{content}");
        }
    }

    /// A buffer grows to twice its size, but never past the limit and the working room.
    #[test]
    fn room_grows_up_to_the_limit() {
        let mut out = Vec::new();
        make_room(&mut out, 1000, 5000).unwrap();
        assert_eq!(out.capacity(), 1000 + APPEND_ROOM);
        out.resize(1000, 0);
        make_room(&mut out, 1, 5000).unwrap();
        assert_eq!(out.capacity(), 2 * (1000 + APPEND_ROOM));
        out.resize(out.capacity(), 0);
        make_room(&mut out, 1, 3000).unwrap();
        assert_eq!(out.capacity(), 3000 + APPEND_ROOM);
    }

    /// A content that no allocation can hold is refused, whatever limit the caller gives.
    #[test]
    fn content_sizes_past_the_largest_allocation() {
        let most = (isize::MAX as usize - APPEND_ROOM) as u64;
        for (size, want) in [
            (most, Error::Truncated),
            (most + 1, Error::LimitExceeded),
            (usize::MAX as u64, Error::LimitExceeded),
            (u64::MAX, Error::LimitExceeded),
        ] {
            let mut b = [0; HEADER_MAX];
            let (n, _) = header(Some(size), None).write(&mut b);
            assert_eq!(decompress(&b[..n], None, usize::MAX), Err(want), "{size}");
        }
    }
}
