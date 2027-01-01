//! Compression for blocks of up to 1 MiB, with optional shared dictionaries for small ones.
//!
//! Each block holds 1 byte to 1 MiB of input, or up to 65,536 bytes with a dictionary, and can be
//! decompressed on its own. The block format is specified in [FORMAT.md](https://github.com/maxpert/simdlz/blob/main/FORMAT.md). It
//! is not compatible with LZ4 or any other format.
//!
//! ```
//! let data = b"hello hello hello hello hello hello hello hello hello hello";
//!
//! let block = simdlz::block::compress(data)?;
//! // A block does not store its decompressed length, so keep it alongside.
//! let back = simdlz::block::decompress(&block, data.len())?;
//!
//! assert_eq!(back, data);
//! # Ok::<(), simdlz::Error>(())
//! ```
//!
//! # Which API to use
//!
//! - [`block`]: one-call functions, for a few blocks.
//! - [`Compressor`] and [`Decompressor`]: for many blocks. They keep their working memory between
//!   calls. Use one of each per thread.
//! - [`EncoderDict`] and [`DictDecompressor`]: for blocks that share a dictionary.
//! - [`MultiDictDecompressor`]: to decompress blocks when the dictionary changes often.
//! - `simdlz::frame` (feature `frame`): for data of any length, in memory or as a stream. A frame
//!   stores the lengths and, by default, a check of each part of up to 64 KiB. It can be read from any position.
//!   Several threads can compress and decompress it.
//!
//! # Dictionaries
//!
//! A small block has little earlier data to refer back to. A dictionary holds content that is
//! common to many blocks, and usually makes them smaller. Train it on samples of your data, and
//! keep its bytes: blocks compressed with a dictionary cannot be decompressed without it.
//!
//! ```
//! use simdlz::{Compressor, Dict, DictDecompressor};
//!
//! let records: Vec<String> = (0..2000)
//!     .map(|i| format!(r#"{{"id":{i},"status":"active","country":"NL","visits":{}}}"#, i % 97))
//!     .collect();
//! let samples: Vec<&[u8]> = records.iter().map(|r| r.as_bytes()).collect();
//!
//! let encoder_dict = simdlz::train_encoder_dictionary(&samples, 16 * 1024)?;
//! let mut compressor = Compressor::new();
//! let mut block = Vec::new();
//! compressor.compress_block_append(samples[42], Some(&encoder_dict), &mut block)?;
//! assert!(block.len() < samples[42].len());
//!
//! // The decompressing side needs only the bytes of the dictionary.
//! let dict = Dict::new(encoder_dict.as_bytes())?;
//! let mut decompressor = DictDecompressor::new(&dict);
//! let back = decompressor.decompress_block_ref(&block, samples[42].len())?;
//! assert_eq!(back, samples[42]);
//! # Ok::<(), simdlz::Error>(())
//! ```
//!
//! # What the caller keeps
//!
//! A block does not store its compressed length, its decompressed length or its dictionary. Pass
//! the decompressor exactly the bytes of the block and the exact decompressed length. A wrong
//! length is not always an error: it can change how the block is read, and then give wrong bytes.
//! If you use a checksum, let it cover the two lengths as well as the block.
//!
//! Blocks have no checksum of their content. A damaged block, or one that is decompressed with
//! the wrong dictionary, can give wrong bytes without an error. Use a checksum of your own, or a
//! frame. Invalid input never causes a panic.
//!
//! # Instruction sets
//!
//! The best of AVX2, SSE4.2, NEON and portable code is selected at run time; see [`Isa`]. The
//! compressed bytes are the same with all of them.
//!
//! # Features
//!
//! - `std` (default): required. The crate does not build without it.
//! - `frame`: the `simdlz::frame` module.
#![deny(missing_docs)]
#![deny(unreachable_pub)]

#[cfg(not(feature = "std"))]
compile_error!("simdlz 0.1 requires the `std` feature (CPU feature detection and std::error::Error); a no_std build is not supported yet");

use core::fmt;

mod dec;
mod dict;
mod enc;
mod format;
mod simd;
mod train;

#[cfg(feature = "frame")]
pub mod frame;

pub use dict::{Dict, EncoderDict};
pub use train::TrainParams;

use dec::{APART, BEHIND_SEAM, BTAIL, COPY_MAX, SEAM, ZPAD};
#[cfg(any(feature = "frame", test))]
use enc::table_bits;
use enc::{Before, EncScratch, DIRECT_ROOM};
use format::{check_raw_len, check_raw_len_with_dict, PART, PART_HEAD};

/// Spare capacity [`Decompressor::decompress_block_append`] reserves past `raw_len`.
#[cfg(feature = "frame")]
pub(crate) const APPEND_ROOM: usize = ZPAD;
use simd::Kernels;

// ------------------------------------------------------------------ limits

/// The largest input of one block, in bytes: 1 MiB. With a dictionary, it is
/// [`MAX_BLOCK_SIZE_WITH_DICT`].
pub const MAX_BLOCK_SIZE: usize = 1 << 20;

/// The largest input of one block that is compressed with a dictionary, in bytes.
///
/// A longer block has enough earlier data of its own to refer back to. Compress it without a
/// dictionary.
pub const MAX_BLOCK_SIZE_WITH_DICT: usize = 65_536;

/// The largest dictionary, in bytes.
pub const MAX_DICT_SIZE: usize = 65_535;

/// The length of the longest block that `raw_len` bytes of input can compress to.
///
/// Input that hardly gets smaller is stored as it is. So this is `raw_len` for up to 65,536 bytes. A
/// longer block has parts of 65,536 bytes with a length of 3 bytes in front of each: they come on top.
/// A destination of this size is always large enough for [`Compressor::compress_block_into`].
///
/// Saturates at `usize::MAX`.
///
/// ```
/// let data = [7u8; 1000];
/// let mut dst = vec![0; simdlz::max_compressed_len(data.len())];
/// let n = simdlz::block::compress_into(&data, &mut dst)?;
/// let block = &dst[..n];
/// # assert!(block.len() < 1000);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub const fn max_compressed_len(raw_len: usize) -> usize {
    if raw_len <= PART {
        raw_len
    } else {
        raw_len.saturating_add(PART_HEAD * raw_len.div_ceil(PART))
    }
}

/// The destination size at which [`Compressor::compress_block_into`] is fastest for `src_len`
/// bytes of input.
///
/// With at least this many bytes the compressor works directly in the destination. With fewer it
/// works in its own memory and then copies the block. This is a little more than
/// [`max_compressed_len`], which is enough for the block to fit.
///
/// Saturates at `usize::MAX`.
pub const fn compressed_buffer_len(src_len: usize) -> usize {
    max_compressed_len(src_len).saturating_add(DIRECT_ROOM)
}

/// The destination size at which [`Decompressor::decompress_block_into`] is fastest for a block of
/// `raw_len` decompressed bytes.
///
/// It is `raw_len` plus some room that the decompressor may overwrite. A destination of `raw_len`
/// bytes also works, but takes a slower path. The extra room makes no difference to a
/// [`DictDecompressor`] with a non-empty dictionary.
///
/// Saturates at `usize::MAX`.
///
/// ```
/// use simdlz::{decompressed_buffer_len, Decompressor};
///
/// let data = [7u8; 1000];
/// let block = simdlz::block::compress(&data)?;
///
/// let mut dst = vec![0; decompressed_buffer_len(data.len())];
/// let n = Decompressor::new().decompress_block_into(&block, data.len(), &mut dst)?;
/// assert_eq!(&dst[..n], data);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub const fn decompressed_buffer_len(raw_len: usize) -> usize {
    raw_len.saturating_add(ZPAD)
}

/// The examples of the README, as tests.
#[cfg(all(doctest, feature = "frame"))]
#[doc = include_str!("../README.md")]
struct Readme;

// ------------------------------------------------------------------ errors

/// The errors of this crate.
///
/// For damaged data, the variant says which check failed first. Do not rely on getting a
/// particular one.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// The input to compress is empty, or `raw_len` is 0. A block holds at least one byte.
    EmptyInput,
    /// The input, `raw_len` or the length to reserve is more than [`MAX_BLOCK_SIZE`], or more than
    /// [`MAX_BLOCK_SIZE_WITH_DICT`] with a dictionary. Or a block is longer than its content allows.
    InputTooLarge,
    /// A dictionary, or the size requested for one, is more than [`MAX_DICT_SIZE`].
    DictTooLarge,
    /// The destination is too small: for the block when compressing, or for `raw_len` bytes when
    /// decompressing.
    OutputTooSmall,
    /// A training parameter or a frame option is out of range. Or the block size of a frame is more than
    /// [`MAX_BLOCK_SIZE_WITH_DICT`], and there is a dictionary.
    InvalidParams,
    /// This CPU, or this build, does not support the requested instruction set.
    IsaUnavailable(Isa),
    /// The header of a block, a frame or a saved [`EncoderDict`] is damaged, or that of a block or a
    /// saved [`EncoderDict`] is cut short.
    BadHeader,
    /// The block is of a kind, or the frame has an option, that this version cannot read; or the
    /// block is damaged.
    Unsupported,
    /// The data is damaged in a way that no other variant describes.
    Corrupt,
    /// The block refers to data before the start of the dictionary, or before the start of the
    /// block if there is no dictionary. The block is damaged, or it was compressed with another
    /// dictionary.
    BadOffset,
    /// The block does not decompress to exactly `raw_len` bytes.
    LengthMismatch,
    /// The data is not a frame: it does not start with the magic bytes.
    #[cfg(feature = "frame")]
    BadMagic,
    /// A frame or a saved [`EncoderDict`] uses a format that this release cannot read. Holds the
    /// version number that was found.
    UnsupportedVersion(u8),
    /// The frame was compressed with a dictionary, and none was given.
    #[cfg(feature = "frame")]
    DictRequired,
    /// The frame was compressed with a dictionary other than the one given.
    #[cfg(feature = "frame")]
    DictMismatch,
    /// A part of the frame does not match its check: it is damaged, or in the wrong place.
    #[cfg(feature = "frame")]
    ChecksumMismatch,
    /// The content or the block size of a frame is larger than the caller's limit, or the content is
    /// larger than can be allocated.
    #[cfg(feature = "frame")]
    LimitExceeded,
    /// The input ends before the frame does.
    #[cfg(feature = "frame")]
    Truncated,
    /// The content of a frame is longer or shorter than the size that was declared for it.
    #[cfg(feature = "frame")]
    ContentSizeMismatch,
    /// The call is not possible at this point of a stream. It changed nothing.
    #[cfg(feature = "frame")]
    InvalidState,
    /// The data does not end with the index of a frame, so [`frame::Seekable::open`] cannot open it.
    #[cfg(feature = "frame")]
    NoIndex,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyInput => f.write_str("empty input or raw_len 0"),
            Error::InputTooLarge => f.write_str("input or block larger than the format allows"),
            Error::DictTooLarge => f.write_str("dictionary longer than 65,535 bytes"),
            Error::OutputTooSmall => f.write_str("destination too small for the block"),
            Error::InvalidParams => f.write_str("invalid parameters"),
            Error::IsaUnavailable(i) => {
                write!(f, "instruction set {} not available on this CPU", i.name())
            }
            Error::BadHeader => f.write_str("bad header"),
            Error::Unsupported => f.write_str("unsupported block type or encoding"),
            Error::Corrupt => f.write_str("corrupt input"),
            Error::BadOffset => f.write_str("match offset before the start of the dictionary"),
            Error::LengthMismatch => f.write_str("block does not decode to raw_len bytes"),
            #[cfg(feature = "frame")]
            Error::BadMagic => f.write_str("not a simdlz frame (bad magic)"),
            Error::UnsupportedVersion(v) => write!(f, "unsupported format version {v}"),
            #[cfg(feature = "frame")]
            Error::DictRequired => f.write_str("frame needs a dictionary"),
            #[cfg(feature = "frame")]
            Error::DictMismatch => f.write_str("frame was written with another dictionary"),
            #[cfg(feature = "frame")]
            Error::ChecksumMismatch => f.write_str("frame does not match its checksum"),
            #[cfg(feature = "frame")]
            Error::LimitExceeded => f.write_str("frame larger than the limit"),
            #[cfg(feature = "frame")]
            Error::Truncated => f.write_str("frame is cut short"),
            #[cfg(feature = "frame")]
            Error::ContentSizeMismatch => f.write_str("content does not have the declared size"),
            #[cfg(feature = "frame")]
            Error::InvalidState => f.write_str("call not possible at this point of the stream"),
            #[cfg(feature = "frame")]
            Error::NoIndex => f.write_str("frame has no index"),
        }
    }
}

impl std::error::Error for Error {}

// ------------------------------------------------------------------ instruction sets

/// An instruction set.
///
/// `new` selects the best one that the CPU supports, so most programs do not need this type. Use it
/// with the `with_isa` constructors, for example to test or measure one instruction set. The
/// compressed bytes do not depend on the choice.
///
/// ```
/// use simdlz::{Compressor, Isa};
///
/// let compressor = Compressor::with_isa(Isa::Scalar)?;
/// assert_eq!(compressor.isa().name(), "scalar");
/// # Ok::<(), simdlz::Error>(())
/// ```
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// Portable code without SIMD instructions. Always available.
    Scalar,
    /// NEON, on 64-bit ARM.
    Neon,
    /// SSE4.2 and POPCNT, on x86-64.
    Sse42,
    /// AVX2, BMI1, BMI2 and LZCNT, on x86-64.
    Avx2,
}

impl Isa {
    /// Returns the best instruction set that this CPU supports.
    pub fn detect() -> Isa {
        [Isa::Avx2, Isa::Sse42, Isa::Neon]
            .into_iter()
            .find(|i| i.is_available())
            .unwrap_or(Isa::Scalar)
    }
    /// Returns whether this CPU, and this build of the crate, support the instruction set.
    pub fn is_available(self) -> bool {
        simd::is_available(self)
    }
    /// Returns the name: `"scalar"`, `"neon"`, `"sse4.2"` or `"avx2"`.
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Neon => "neon",
            Isa::Sse42 => "sse4.2",
            Isa::Avx2 => "avx2",
        }
    }
}

/// The compression level, set with [`Compressor::with_level`]. There is only one so far.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Level {
    /// The default level.
    #[default]
    Default,
}

// ------------------------------------------------------------------ dictionaries

/// Trains a dictionary of at most `max_size` bytes on `samples`.
///
/// The samples should look like the data to compress: typical blocks, records or messages. They are
/// copied into one buffer in the order given. The dictionary is made of pieces of them, and can be
/// shorter than `max_size`. If the samples are not much longer than one segment
/// ([`TrainParams::segment`]) in total, the dictionary is simply the start of them. As a guide, the
/// published benchmarks train a dictionary of 64 KiB on 4 MiB of samples.
///
/// To compress, pass the result to [`EncoderDict::new`]. [`train_encoder_dictionary`] does both
/// steps and usually gives slightly smaller blocks.
///
/// # Errors
///
/// [`Error::InvalidParams`] if `max_size` is 0, and [`Error::DictTooLarge`] if it is more than
/// [`MAX_DICT_SIZE`].
///
/// ```
/// let samples: Vec<Vec<u8>> = (0..500)
///     .map(|i| format!("user={i} action=login result=ok\n").into_bytes())
///     .collect();
/// let samples: Vec<&[u8]> = samples.iter().map(|s| &s[..]).collect();
///
/// let dictionary = simdlz::train_dictionary(&samples, 4096)?;
/// assert!(!dictionary.is_empty() && dictionary.len() <= 4096);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub fn train_dictionary(samples: &[&[u8]], max_size: usize) -> Result<Vec<u8>, Error> {
    train_dictionary_with(samples, &TrainParams::new(max_size)?)
}

/// Like [`train_dictionary`], with the given parameters.
///
/// # Errors
///
/// None at present: [`TrainParams`] checks the parameters when they are set.
pub fn train_dictionary_with(samples: &[&[u8]], params: &TrainParams) -> Result<Vec<u8>, Error> {
    Ok(train::train(&train::concat(samples), params))
}

/// Trains a dictionary on `samples`, as [`train_dictionary`] does, and prepares it for compression.
///
/// The samples are also used to choose which parts of the dictionary the compressor will find. For
/// data like the samples, this usually gives slightly smaller blocks than [`EncoderDict::new`] with
/// the same bytes.
///
/// Store the bytes from [`EncoderDict::as_bytes`]: they are needed to decompress. To use the
/// result again without the samples, save it with [`EncoderDict::to_bytes`].
///
/// # Errors
///
/// [`Error::InvalidParams`] if `max_size` is 0, and [`Error::DictTooLarge`] if it is more than
/// [`MAX_DICT_SIZE`].
pub fn train_encoder_dictionary(samples: &[&[u8]], max_size: usize) -> Result<EncoderDict, Error> {
    train_encoder_dictionary_with(samples, &TrainParams::new(max_size)?)
}

/// Like [`train_encoder_dictionary`], with the given parameters.
///
/// # Errors
///
/// None at present: [`TrainParams`] checks the parameters when they are set.
pub fn train_encoder_dictionary_with(
    samples: &[&[u8]],
    params: &TrainParams,
) -> Result<EncoderDict, Error> {
    let prefix = train::concat(samples);
    let bytes = train::train(&prefix, params);
    EncoderDict::with_replay(&bytes, &prefix)
}

// ------------------------------------------------------------------ contexts

/// Compresses blocks, with or without a dictionary.
///
/// It keeps its working memory between calls, so reuse one for many blocks. The memory grows to fit
/// the largest block so far, up to 65,536 bytes: a longer one needs no more. A block does not depend on
/// the blocks before it.
///
/// A dictionary is read where it is. But for blocks of up to 1,024 bytes, a new dictionary has its
/// index of 16 KiB copied. So with several dictionaries and such blocks, use a compressor for each or
/// group the blocks by dictionary.
///
/// ```
/// use simdlz::Compressor;
///
/// let blocks = [vec![1u8; 4096], vec![2u8; 4096]];
///
/// let mut compressor = Compressor::new();
/// let mut out = Vec::new();
/// let mut lengths = Vec::new();
/// for block in &blocks {
///     lengths.push(compressor.compress_block_append(block, None, &mut out)?);
/// }
/// assert_eq!(out.len(), lengths.iter().sum::<usize>());
/// # Ok::<(), simdlz::Error>(())
/// ```
pub struct Compressor {
    k: &'static Kernels,
    s: EncScratch,
    level: Level,
}

impl Compressor {
    /// Creates a compressor that uses the best instruction set of this CPU. Allocates nothing until
    /// the first block, or [`Compressor::reserve`].
    #[allow(clippy::new_without_default)]
    pub fn new() -> Compressor {
        Compressor::on(Kernels::detect())
    }
    /// Creates a compressor that uses `isa`.
    ///
    /// # Errors
    ///
    /// [`Error::IsaUnavailable`] if `isa` is not available.
    pub fn with_isa(isa: Isa) -> Result<Compressor, Error> {
        Ok(Compressor::on(Kernels::for_isa(isa)?))
    }
    /// Sets the compression level.
    pub fn with_level(mut self, level: Level) -> Compressor {
        self.level = level;
        self
    }
    fn on(k: &'static Kernels) -> Compressor {
        Compressor {
            k,
            s: EncScratch::new(),
            level: Level::Default,
        }
    }
    /// Allocates the working memory for blocks of up to `max_raw_len` bytes of input. Later calls for
    /// such blocks allocate nothing, except to grow the output of
    /// [`Compressor::compress_block_append`], and for a dictionary: the first block that uses one
    /// allocates a larger table, and the first of up to 1,024 bytes allocates 20 KiB.
    ///
    /// Without it, the memory for a destination of less than [`compressed_buffer_len`] bytes, which is
    /// as large as a block, but at most 65,552 bytes, is allocated for the first one.
    ///
    /// # Errors
    ///
    /// [`Error::InputTooLarge`] if `max_raw_len` is more than [`MAX_BLOCK_SIZE`].
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE {
            return Err(Error::InputTooLarge);
        }
        // A longer block is compressed in parts.
        let max = max_raw_len.min(PART);
        self.s.reserve(max);
        self.s.reserve_buf(max);
        Ok(())
    }
    /// Compresses `src` into one block at the start of `dst`, and returns the length of the block.
    ///
    /// [`max_compressed_len`]`(src.len())` bytes are always enough for `dst`. A smaller `dst` works
    /// if the block fits. [`compressed_buffer_len`]`(src.len())` bytes avoid an internal copy. The
    /// bytes of `dst` after the block, and all of `dst` after an error, are unspecified.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `src` is empty.
    /// - [`Error::InputTooLarge`] if `src` is longer than [`MAX_BLOCK_SIZE`], or than
    ///   [`MAX_BLOCK_SIZE_WITH_DICT`] with a `dict`.
    /// - [`Error::OutputTooSmall`] if the block does not fit in `dst`.
    ///
    /// ```
    /// use simdlz::{compressed_buffer_len, Compressor};
    ///
    /// let data = b"abcdefgh".repeat(100);
    /// let mut dst = vec![0; compressed_buffer_len(data.len())];
    /// let n = Compressor::new().compress_block_into(&data, None, &mut dst)?;
    ///
    /// assert_eq!(simdlz::block::decompress(&dst[..n], data.len())?, data);
    /// # Ok::<(), simdlz::Error>(())
    /// ```
    pub fn compress_block_into(
        &mut self,
        src: &[u8],
        dict: Option<&EncoderDict>,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        self.prepare(src.len(), dict)?;
        if dst.len() < compressed_buffer_len(src.len()) {
            self.s.reserve_buf(src.len().min(PART));
        }
        // SAFETY: the scratch holds blocks of src.len(); dst has dst.len() writable, initialised
        // bytes.
        unsafe { self.encode(src, dict, dst.as_mut_ptr(), dst.len()) }
    }
    /// Checks the length of a block and reserves the scratch for it, but for
    /// [`EncScratch::reserve_buf`].
    #[inline(always)]
    fn prepare(&mut self, len: usize, dict: Option<&EncoderDict>) -> Result<(), Error> {
        match dict {
            None => check_raw_len(len)?,
            Some(_) => check_raw_len_with_dict(len)?,
        }
        self.s.reserve(len.min(PART));
        Ok(())
    }
    /// Encodes `src` (its length checked) into the `cap` bytes at `dst`.
    ///
    /// # Safety
    /// The scratch is reserved ([`Compressor::prepare`]); `cap` writable bytes at `dst`. If `cap` is less
    /// than [`compressed_buffer_len`]`(src.len())`, they are initialised, and
    /// [`EncScratch::reserve_buf`] has been called.
    #[inline(always)]
    unsafe fn encode(
        &mut self,
        src: &[u8],
        dict: Option<&EncoderDict>,
        dst: *mut u8,
        cap: usize,
    ) -> Result<usize, Error> {
        // The table is no longer that of the parts of a block.
        self.s.before = Before::default();
        // SAFETY: the table's level is available (Kernels::for_isa); forwarded caller contract.
        unsafe {
            match dict {
                // An empty dictionary has no matches: the loop without one is the faster way.
                Some(d) if !d.as_bytes().is_empty() => {
                    let ix = d.index();
                    self.s.load_dict(&ix, src.len());
                    (self.k.encode_dict)(&mut self.s, src, &ix, dst, cap)
                }
                _ if src.len() > PART => self.encode_parts(src, dst, cap),
                _ => (self.k.encode_plain)(&mut self.s, src, dst, cap),
            }
        }
    }
    /// [`Compressor::encode`] for a block of more than [`PART`] bytes, without a dictionary.
    ///
    /// # Safety
    /// As [`Compressor::encode`].
    #[inline(never)]
    unsafe fn encode_parts(
        &mut self,
        src: &[u8],
        dst: *mut u8,
        cap: usize,
    ) -> Result<usize, Error> {
        let mut at = 0;
        for from in (0..src.len()).step_by(PART) {
            let room = cap
                .checked_sub(at + PART_HEAD)
                .ok_or(Error::OutputTooSmall)?;
            // SAFETY: the table's level is available. There are PART_HEAD + room bytes at `at`. With
            // compressed_buffer_len bytes in all, each part has DIRECT_ROOM bytes more than its content:
            // no part before took more than its share. Otherwise `buf` is reserved. The scratch is used
            // for these parts only, in order.
            unsafe {
                let head = dst.add(at);
                let k = (self.k.encode_part)(&mut self.s, src, from, head.add(PART_HEAD), room)?;
                let len = (k as u32).to_le_bytes();
                core::ptr::copy_nonoverlapping(len.as_ptr(), head, PART_HEAD);
                at += PART_HEAD + k;
            }
        }
        Ok(at)
    }
    /// Compresses the next part of a block to the start of `dst`, without the length in front of it,
    /// and returns the length of the part. It is `src[from..]`, 1 to [`PART`] bytes, and it does not go over
    /// a multiple of [`PART`] in the block. For the first part of a block, `from` is 0. For the others,
    /// `src[..from]` is the last [`PART`] bytes of the block before it, or all if there are fewer. The block
    /// has at most `block` bytes, the same number for all its parts.
    ///
    /// The search goes on where the part before has left it, whatever the lengths are. If all parts but the
    /// last have [`PART`] bytes, they are those of [`Compressor::compress_block_into`]. If this compressor
    /// has compressed something else in between, a part refers to nothing before it.
    #[cfg(any(feature = "frame", test))]
    pub(crate) fn compress_part(
        &mut self,
        src: &[u8],
        from: usize,
        block: usize,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        let len = self.prepare_part(src, from, block);
        if dst.len() < len + DIRECT_ROOM {
            self.s.reserve_buf(len);
        }
        // SAFETY: the table's level is available; the scratch holds a part; dst has dst.len() writable,
        // initialised bytes; `before` is what the last part left, with the table of the same size, or says
        // that there was none.
        unsafe { (self.k.encode_part)(&mut self.s, src, from, dst.as_mut_ptr(), dst.len()) }
    }
    /// The checks of [`Compressor::compress_part`], and the scratch for it but for
    /// [`EncScratch::reserve_buf`]. Returns the length of the part.
    #[cfg(any(feature = "frame", test))]
    fn prepare_part(&mut self, src: &[u8], from: usize, block: usize) -> usize {
        let len = src.len() - from;
        assert!((1..=PART.min(block)).contains(&len));
        // The size of the table is that of the block, because it stays for the parts to come.
        let bits = table_bits(block);
        self.s.reserve_table(bits);
        self.s.reserve(len.next_power_of_two());
        if from == 0 || self.s.before.bits != bits {
            self.s.before = Before::default();
            self.s.before.bits = bits;
        }
        len
    }
    /// [`Compressor::compress_part`] to the end of `out`. After an error `out` is unchanged.
    #[cfg(feature = "frame")]
    pub(crate) fn compress_part_append(
        &mut self,
        src: &[u8],
        from: usize,
        block: usize,
        out: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        let need = self.prepare_part(src, from, block) + DIRECT_ROOM;
        out.reserve(need);
        let len = out.len();
        // SAFETY: as in compress_part, but into the spare capacity, which has at least `need` bytes: with
        // so many, the encoder only writes. On Ok the first k <= need of them are initialised.
        unsafe {
            let dst = out.as_mut_ptr().add(len);
            let k = (self.k.encode_part)(&mut self.s, src, from, dst, need)?;
            out.set_len(len + k);
            Ok(k)
        }
    }
    /// Compresses `src` into one block, appends it to `out` and returns the length of the block.
    ///
    /// The existing contents of `out` are kept. After an error they are unchanged.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `src` is empty.
    /// - [`Error::InputTooLarge`] if `src` is longer than [`MAX_BLOCK_SIZE`], or than
    ///   [`MAX_BLOCK_SIZE_WITH_DICT`] with a `dict`.
    pub fn compress_block_append(
        &mut self,
        src: &[u8],
        dict: Option<&EncoderDict>,
        out: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        self.prepare(src.len(), dict)?;
        out.reserve(compressed_buffer_len(src.len()));
        let len = out.len();
        let spare = out.capacity() - len;
        // SAFETY: as compress_block_into, into the spare capacity (>= compressed_buffer_len, so
        // the direct path, which only writes); on Ok the first k bytes are initialised.
        let k = unsafe { self.encode(src, dict, out.as_mut_ptr().add(len), spare) }?;
        // SAFETY: the encoder wrote k <= spare bytes at len.
        unsafe { out.set_len(len + k) };
        Ok(k)
    }
    /// Returns the instruction set in use.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Returns the heap memory in use, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.s.bytes()
    }
}

/// The argument checks of the slice decode entries: `raw_len` in range, then `dst` at least
/// `raw_len` bytes. `dict`: the entry is for blocks with a dictionary.
#[inline(always)]
fn check_dst(raw_len: usize, dst: &[u8], dict: bool) -> Result<(), Error> {
    if dict {
        check_raw_len_with_dict(raw_len)?;
    } else {
        check_raw_len(raw_len)?;
    }
    if dst.len() < raw_len {
        return Err(Error::OutputTooSmall);
    }
    Ok(())
}

/// Observer of the path a slice decode takes. The public entries pass `()`, whose hooks are
/// empty and inline away; the hidden probe (`__internal::*_traced`, `--cfg simdlz_internal`)
/// passes a recorder. One dispatch function serves both, so the probe sees the public choice.
trait PathSink {
    /// Straight into `dst` with the padded loop.
    #[inline(always)]
    fn padded_direct(&mut self) {}
    /// Exactly into `dst[..n]`, straight or by way of the context's own buffer.
    #[inline(always)]
    fn exact(&mut self) {}
    /// Behind the dictionary in the context's buffer, then copied.
    #[inline(always)]
    fn dict_copy(&mut self) {}
}
impl PathSink for () {}

/// The memory that [`dec_slice`] needs to decode a block of `n` bytes, if `dst` has no working room.
#[inline(always)]
const fn exact_room(n: usize) -> usize {
    if n <= COPY_MAX {
        n + ZPAD
    } else {
        0
    }
}

/// Decodes a block without a dictionary of `n` bytes (checked by [`check_dst`]) into `dst[..n]`:
/// straight, if `dst` has [`decompressed_buffer_len`]`(n)` bytes or the block is long, otherwise into
/// `buf`, which has [`exact_room`]`(n)` bytes, and then copied. Writes nothing past
/// `dst[..n + ZPAD]`.
#[inline(always)]
fn dec_slice<P: PathSink>(
    k: &'static Kernels,
    buf: &mut [u8],
    src: &[u8],
    n: usize,
    dst: &mut [u8],
    path: &mut P,
) -> Result<(), Error> {
    // n <= dst.len() (check_dst): no underflow.
    let cap = if dst.len() - n >= ZPAD {
        path.padded_direct();
        n + ZPAD
    } else {
        path.exact();
        // A raw block needs no working room.
        if n <= COPY_MAX && src.len() != n {
            let buf = &mut buf[..n + ZPAD];
            // SAFETY: the table's level is available; buf has n + ZPAD bytes; no dictionary.
            unsafe { dec::decode(k, src, buf.as_mut_ptr(), 0, n, n + ZPAD) }?;
            dst[..n].copy_from_slice(&buf[..n]);
            return Ok(());
        }
        n
    };
    // SAFETY: the table's level is available; dst has cap >= n bytes; no dictionary.
    unsafe { dec::decode_plain(k, src, dst.as_mut_ptr(), n, cap) }
}

/// Decompresses blocks that were compressed without a dictionary.
///
/// Reuse one for many blocks: it keeps its working memory between calls. For blocks compressed with
/// a dictionary, use [`DictDecompressor`].
///
/// ```
/// use simdlz::Decompressor;
///
/// let data = b"abcdefgh".repeat(100);
/// let block = simdlz::block::compress(&data)?;
///
/// let mut decompressor = Decompressor::new();
/// let mut out = Vec::new();
/// decompressor.decompress_block_append(&block, data.len(), &mut out)?;
/// assert_eq!(out, data);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub struct Decompressor {
    k: &'static Kernels,
    /// Where a block is decoded if its destination has no working room ([`exact_room`]). Only grows.
    buf: Vec<u8>,
}

impl Decompressor {
    /// Creates a decompressor that uses the best instruction set of this CPU.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Decompressor {
        Decompressor::on(Kernels::detect())
    }
    /// Creates a decompressor that uses `isa`.
    ///
    /// # Errors
    ///
    /// [`Error::IsaUnavailable`] if `isa` is not available.
    pub fn with_isa(isa: Isa) -> Result<Decompressor, Error> {
        Ok(Decompressor::on(Kernels::for_isa(isa)?))
    }
    fn on(k: &'static Kernels) -> Decompressor {
        Decompressor { k, buf: Vec::new() }
    }
    /// Makes `buf` large enough for blocks of up to `n` bytes.
    #[inline(always)]
    fn ensure(&mut self, n: usize) {
        let need = exact_room(n.min(COPY_MAX));
        if self.buf.len() < need {
            self.buf = vec![0; need];
        }
    }
    /// Allocates the working memory for blocks of up to `max_raw_len` decompressed bytes. Later
    /// calls for such blocks allocate nothing, except to grow the output of
    /// [`Decompressor::decompress_block_append`].
    ///
    /// # Errors
    ///
    /// [`Error::InputTooLarge`] if `max_raw_len` is more than [`MAX_BLOCK_SIZE`].
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE {
            return Err(Error::InputTooLarge);
        }
        self.ensure(max_raw_len);
        Ok(())
    }
    /// Decompresses the block `src` into `dst[..raw_len]` and returns `raw_len`.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length. `dst` needs at
    /// least `raw_len` bytes; with [`decompressed_buffer_len`]`(raw_len)` bytes, decompression is
    /// fastest. The bytes of `dst` after `raw_len`, and all of `dst` after an error, are
    /// unspecified.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `raw_len` is 0, and [`Error::InputTooLarge`] if it is more than
    ///   [`MAX_BLOCK_SIZE`].
    /// - [`Error::OutputTooSmall`] if `dst` is shorter than `raw_len`.
    /// - Another [`Error`] if `src` is not a valid block of `raw_len` bytes.
    #[inline]
    pub fn decompress_block_into(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        self.dispatch_into(src, raw_len, dst, &mut ())
    }
    /// [`Decompressor::decompress_block_into`], reporting its path to `path`.
    #[inline(always)]
    fn dispatch_into<P: PathSink>(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
        path: &mut P,
    ) -> Result<usize, Error> {
        check_dst(raw_len, dst, false)?;
        if exact_room(raw_len) > 0 && dst.len() - raw_len < ZPAD {
            self.ensure(raw_len);
        }
        dec_slice(self.k, &mut self.buf, src, raw_len, dst, path)?;
        Ok(raw_len)
    }
    /// Decompresses the block `src` and appends its `raw_len` bytes to `out`.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length. The existing
    /// contents of `out` are kept. After an error they are unchanged, but the capacity may have
    /// grown.
    ///
    /// It reserves [`decompressed_buffer_len`]`(raw_len)` bytes of spare capacity, except for a
    /// block stored uncompressed.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `raw_len` is 0, and [`Error::InputTooLarge`] if it is more than
    ///   [`MAX_BLOCK_SIZE`].
    /// - Another [`Error`] if `src` is not a valid block of `raw_len` bytes.
    pub fn decompress_block_append(
        &mut self,
        src: &[u8],
        raw_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        check_raw_len(raw_len)?;
        let len = out.len();
        // A longer block has parts, also if it is as long as its content.
        if src.len() == raw_len && raw_len <= PART {
            // A raw block needs no working room.
            out.extend_from_slice(src);
            return Ok(());
        }
        out.reserve(raw_len + ZPAD);
        // SAFETY: the table's level is available; the spare capacity has raw_len + ZPAD bytes, which
        // may be uninitialised; no dictionary. After an error the length stays. On Ok, the decoder
        // has written the first raw_len bytes, with initialised ones.
        unsafe {
            let dst = out.as_mut_ptr().add(len);
            dec::decode_plain(self.k, src, dst, raw_len, raw_len + ZPAD)?;
            out.set_len(len + raw_len);
        }
        Ok(())
    }
    #[cfg(feature = "frame")]
    pub(crate) fn kernels(&self) -> &'static Kernels {
        self.k
    }
    /// Whether [`Decompressor::decompress_to`] can write `block`, of `n` decompressed bytes, to `room`
    /// bytes at full speed. If not, it needs `n` + [`APPEND_ROOM`] bytes.
    #[cfg(feature = "frame")]
    #[inline(always)]
    pub(crate) fn fits(block: &[u8], n: usize, room: usize) -> bool {
        room >= n && (room - n >= ZPAD || n > COPY_MAX || block.len() == n)
    }
    /// Decompresses the block `src` into `dst[..raw_len]`, always without a copy. It reads `dict` where
    /// it is. What `dst` holds behind, and all of it after an error, is unspecified.
    #[cfg(feature = "frame")]
    #[inline]
    pub(crate) fn decompress_to(
        &self,
        src: &[u8],
        raw_len: usize,
        dict: Option<&Dict>,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        check_dst(raw_len, dst, dict.is_some())?;
        let cap = if dst.len() - raw_len >= ZPAD {
            raw_len + ZPAD
        } else {
            raw_len
        };
        let dst = dst.as_mut_ptr();
        // SAFETY: the table's level is available; dst has cap >= raw_len initialised bytes; APART asks
        // for nothing before them, and `with_seam` has the bytes behind the dictionary that it asks for.
        unsafe {
            match dict {
                None => dec::decode_plain(self.k, src, dst, raw_len, cap),
                Some(d) => {
                    dec::decode_in_place::<APART>(self.k, src, dst, d.with_seam(), raw_len, cap)
                }
            }
        }
    }
    /// Decompresses `src`, of up to [`PART`] bytes of content, to `out[at..at + raw_len]`. It can refer to
    /// the `before` bytes in front of that, at most 65,535. What `out` holds behind, and all from `at` on
    /// after an error, is unspecified.
    #[cfg(feature = "frame")]
    #[inline]
    pub(crate) fn decompress_behind(
        &self,
        src: &[u8],
        raw_len: usize,
        before: usize,
        out: &mut [u8],
        at: usize,
    ) -> Result<(), Error> {
        assert!((1..=PART).contains(&raw_len) && before <= at.min(MAX_DICT_SIZE));
        let dst = &mut out[at..];
        if dst.len() < raw_len {
            return Err(Error::OutputTooSmall);
        }
        let cap = dst.len().min(raw_len + ZPAD);
        // SAFETY: the table's level is available; there are cap >= raw_len bytes at `at`, and `before`
        // bytes in front of them in the same slice.
        unsafe { dec::decode(self.k, src, out.as_mut_ptr().add(at), before, raw_len, cap) }
    }
    /// The same to the end of `out`, which has at least `before` bytes. After an error it is unchanged.
    #[cfg(feature = "frame")]
    pub(crate) fn decompress_behind_append(
        &self,
        src: &[u8],
        raw_len: usize,
        before: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        let len = out.len();
        assert!((1..=PART).contains(&raw_len) && before <= len.min(MAX_DICT_SIZE));
        if src.len() == raw_len {
            out.extend_from_slice(src);
            return Ok(());
        }
        out.reserve(raw_len + ZPAD);
        // SAFETY: the table's level is available; the spare capacity has raw_len + ZPAD bytes, which may be
        // uninitialised, and `before` initialised bytes are in front of it. On Ok, the decoder has written
        // the first raw_len bytes, with initialised ones.
        unsafe {
            let dst = out.as_mut_ptr().add(len);
            dec::decode(self.k, src, dst, before, raw_len, raw_len + ZPAD)?;
            out.set_len(len + raw_len);
        }
        Ok(())
    }
    /// Turns this decompressor into one for blocks compressed with `dict`. It keeps the instruction
    /// set, and copies the dictionary.
    pub fn with_dict(self, dict: &Dict) -> DictDecompressor {
        DictDecompressor::on(self.k, dict.as_bytes())
    }
    /// Returns the instruction set in use.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Returns the heap memory in use, in bytes.
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity()
    }
}

/// Cache line of the buffer placement rule.
const LINE: usize = 64;
/// The block start in a [`DictDecompressor`] buffer sits at `BLOCK_LINE_OFFSET` modulo `LINE`:
/// a 32-byte match read that starts in the last 32 bytes of the dictionary then never straddles
/// a cache line between dictionary and block (such straddles were measured about ten times
/// slower on Apple M-series cores).
const BLOCK_LINE_OFFSET: usize = 32;

/// Decompresses blocks that were compressed with a dictionary.
///
/// It holds a copy of one dictionary, which [`DictDecompressor::rebind`] replaces. Reuse one for
/// many blocks. Blocks compressed without a dictionary decompress correctly too, if they have at most
/// [`MAX_BLOCK_SIZE_WITH_DICT`] bytes.
///
/// This is the fastest way to decompress many blocks with one dictionary. If the dictionary changes
/// every few blocks, use a [`MultiDictDecompressor`], which does not copy it.
///
/// The first block larger than any before it reallocates the memory and copies the dictionary
/// again; [`DictDecompressor::reserve`] avoids that.
///
/// A block does not record its dictionary. With the wrong one, the result can be wrong bytes
/// without an error.
///
/// ```
/// use simdlz::{Compressor, Dict, DictDecompressor, EncoderDict};
///
/// let dictionary = b"the quick brown fox jumps over the lazy dog";
/// let data = b"the lazy dog jumps over the quick brown fox";
///
/// let mut block = Vec::new();
/// let encoder_dict = EncoderDict::new(dictionary)?;
/// Compressor::new().compress_block_append(data, Some(&encoder_dict), &mut block)?;
///
/// let mut decompressor = DictDecompressor::new(&Dict::new(dictionary)?);
/// assert_eq!(decompressor.decompress_block_ref(&block, data.len())?, data);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub struct DictDecompressor {
    k: &'static Kernels,
    /// `[lead | dictionary (dn) | block | BTAIL | unused]`, zero-initialised.
    buf: Vec<u8>,
    lead: usize,
    dn: usize,
    /// Largest block reserved or seen.
    n_max: usize,
}

impl DictDecompressor {
    /// Creates a decompressor for blocks compressed with `dict`, using the best instruction set of
    /// this CPU. Copies the dictionary.
    pub fn new(dict: &Dict) -> DictDecompressor {
        DictDecompressor::on(Kernels::detect(), dict.as_bytes())
    }
    /// Creates a decompressor for blocks compressed with `dict` that uses `isa`. Copies the
    /// dictionary.
    ///
    /// # Errors
    ///
    /// [`Error::IsaUnavailable`] if `isa` is not available.
    pub fn with_isa(dict: &Dict, isa: Isa) -> Result<DictDecompressor, Error> {
        Ok(DictDecompressor::on(
            Kernels::for_isa(isa)?,
            dict.as_bytes(),
        ))
    }
    fn on(k: &'static Kernels, dict: &[u8]) -> DictDecompressor {
        let mut d = DictDecompressor {
            k,
            buf: Vec::new(),
            lead: 0,
            dn: 0,
            n_max: 0,
        };
        d.place(dict);
        d
    }
    /// Copies `dict` into the buffer so the block starts at `BLOCK_LINE_OFFSET` mod `LINE`, first
    /// replacing the buffer (zeroed) if it cannot hold `dict` and `n_max` bytes.
    fn place(&mut self, dict: &[u8]) {
        let dn = dict.len();
        let need = LINE + dn + self.n_max + BTAIL;
        if self.buf.len() < need {
            self.buf = Vec::new();
            self.buf = vec![0; need];
        }
        let at = (self.buf.as_ptr() as usize).wrapping_add(dn) % LINE;
        let lead = (BLOCK_LINE_OFFSET + LINE - at) % LINE;
        self.buf[lead..lead + dn].copy_from_slice(dict);
        self.lead = lead;
        self.dn = dn;
    }
    /// Makes the buffer hold blocks of `n` bytes (grow-only).
    #[inline(always)]
    fn ensure(&mut self, n: usize) {
        if n > self.n_max {
            self.grow(n);
        }
    }
    #[cold]
    #[inline(never)]
    fn grow(&mut self, n: usize) {
        self.n_max = n;
        if self.buf.len() < LINE + self.dn + n + BTAIL {
            let dict = self.buf[self.lead..self.lead + self.dn].to_vec();
            self.place(&dict);
        }
    }
    /// Allocates the working memory for blocks of up to `max_raw_len` decompressed bytes. Later
    /// calls for such blocks allocate nothing.
    ///
    /// # Errors
    ///
    /// [`Error::InputTooLarge`] if `max_raw_len` is more than [`MAX_BLOCK_SIZE_WITH_DICT`].
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE_WITH_DICT {
            return Err(Error::InputTooLarge);
        }
        self.ensure(max_raw_len);
        Ok(())
    }
    /// Replaces the dictionary with a copy of `dict`.
    ///
    /// Allocates only if the current buffer is too small for `dict` together with the largest block
    /// reserved or decompressed so far.
    pub fn rebind(&mut self, dict: &Dict) {
        self.place(dict.as_bytes());
    }
    /// Decompresses the block `src` into `dst[..raw_len]` and returns `raw_len`.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length. `dst` needs
    /// `raw_len` bytes. The block is decompressed in internal memory and then copied, unless the
    /// dictionary is empty; [`DictDecompressor::decompress_block_ref`] avoids the copy. The bytes
    /// of `dst` after `raw_len`, and all of `dst` after an error, are unspecified.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `raw_len` is 0, and [`Error::InputTooLarge`] if it is more than
    ///   [`MAX_BLOCK_SIZE_WITH_DICT`].
    /// - [`Error::OutputTooSmall`] if `dst` is shorter than `raw_len`.
    /// - Another [`Error`] if `src` is not a valid block of `raw_len` bytes.
    #[inline]
    pub fn decompress_block_into(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        self.dispatch_into(src, raw_len, dst, &mut ())
    }
    /// [`DictDecompressor::decompress_block_into`], reporting its path to `path`.
    #[inline(always)]
    fn dispatch_into<P: PathSink>(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
        path: &mut P,
    ) -> Result<usize, Error> {
        check_dst(raw_len, dst, true)?;
        self.ensure(raw_len);
        if self.dn == 0 {
            let buf = &mut self.buf[self.lead..];
            dec_slice(self.k, buf, src, raw_len, dst, path)?;
            return Ok(raw_len);
        }
        // With a dictionary the block decodes behind it in the context's own buffer, then is
        // copied to dst[..raw_len] (a padded dst gains nothing: the copy is exact).
        path.dict_copy();
        self.decode(src, raw_len)?;
        dst[..raw_len].copy_from_slice(self.block(raw_len));
        Ok(raw_len)
    }
    /// Decodes a block of `n` bytes behind the dictionary.
    #[inline(always)]
    fn decode(&mut self, src: &[u8], n: usize) -> Result<(), Error> {
        self.ensure(n);
        let (lead, dn) = (self.lead, self.dn);
        let buf = &mut self.buf[lead..][..dn + n + ZPAD];
        // SAFETY: the table's level is available; buf holds the dictionary, then n + ZPAD bytes.
        unsafe { dec::decode(self.k, src, buf.as_mut_ptr().add(dn), dn, n, n + ZPAD) }
    }
    /// The `n` bytes behind the dictionary.
    #[inline(always)]
    fn block(&self, n: usize) -> &[u8] {
        &self.buf[self.lead + self.dn..][..n]
    }
    /// Decompresses the block `src` in internal memory and returns the `raw_len` bytes, which stay
    /// valid until the decompressor is used again.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `raw_len` is 0, and [`Error::InputTooLarge`] if it is more than
    ///   [`MAX_BLOCK_SIZE_WITH_DICT`].
    /// - Another [`Error`] if `src` is not a valid block of `raw_len` bytes.
    pub fn decompress_block_ref(&mut self, src: &[u8], raw_len: usize) -> Result<&[u8], Error> {
        check_raw_len_with_dict(raw_len)?;
        self.decode(src, raw_len)?;
        Ok(self.block(raw_len))
    }
    /// Returns the instruction set in use.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Returns the heap memory in use, in bytes, including the copy of the dictionary.
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity()
    }
}

/// Decodes the block `src` of `n` bytes, compressed with `dict`, to `buf[SEAM..SEAM + n]`. The rest of
/// `buf` is working room, best of [`ZPAD`] bytes: what it holds afterwards is unspecified.
#[inline(always)]
fn dec_behind_seam(
    k: &'static Kernels,
    dict: &[u8],
    src: &[u8],
    n: usize,
    buf: &mut [u8],
) -> Result<(), Error> {
    let Some(cap) = buf.len().checked_sub(SEAM).filter(|&cap| cap >= n) else {
        return Err(Error::OutputTooSmall);
    };
    if let Some(last) = dict.last_chunk::<SEAM>() {
        buf[..SEAM].copy_from_slice(last);
    } else {
        buf[SEAM - dict.len()..SEAM].copy_from_slice(dict);
    }
    // SAFETY: the table's level is available; behind the first SEAM bytes, whose last ones are now
    // those of the dictionary, buf has cap >= n bytes.
    unsafe { dec::decode_in_place::<BEHIND_SEAM>(k, src, buf.as_mut_ptr().add(SEAM), dict, n, cap) }
}

/// Decompresses blocks that were compressed with a dictionary, which is given with each block.
///
/// It reads the dictionary where it is, instead of a copy, so another dictionary for each block costs
/// next to nothing. Use it if the dictionary changes every few blocks. For many blocks in a row with
/// the same one, a [`DictDecompressor`] is a few percent faster.
///
/// Reuse one for many blocks: it keeps its working memory between calls. Blocks compressed without a
/// dictionary decompress correctly with any, if they have at most [`MAX_BLOCK_SIZE_WITH_DICT`] bytes. To
/// get the result in a `Vec`,
/// [`MultiDictDecompressor::decompress_block_append`] writes straight into it.
///
/// A block does not record its dictionary. With the wrong one, the result can be wrong bytes
/// without an error.
///
/// ```
/// use simdlz::{Compressor, Dict, EncoderDict, MultiDictDecompressor};
///
/// let dictionaries = [&b"the quick brown fox jumps over"[..], b"a lazy dog sleeps in the sun"];
/// let texts = [&b"the brown fox jumps over the quick brown fox"[..], b"the lazy dog sleeps in the sun"];
///
/// let mut compressor = Compressor::new();
/// let mut decompressor = MultiDictDecompressor::new();
/// for (dictionary, text) in dictionaries.into_iter().zip(texts) {
///     let mut block = Vec::new();
///     compressor.compress_block_append(text, Some(&EncoderDict::new(dictionary)?), &mut block)?;
///
///     let dict = Dict::new(dictionary)?;
///     assert_eq!(decompressor.decompress_block_ref(&block, text.len(), &dict)?, text);
/// }
/// # Ok::<(), simdlz::Error>(())
/// ```
pub struct MultiDictDecompressor {
    k: &'static Kernels,
    /// `[lead | SEAM | block | BTAIL | unused]`, zero-initialised, or empty.
    buf: Vec<u8>,
    lead: usize,
    /// Largest block reserved or seen.
    n_max: usize,
}

impl MultiDictDecompressor {
    /// Creates a decompressor that uses the best instruction set of this CPU. Allocates nothing until
    /// the first block, or [`MultiDictDecompressor::reserve`].
    #[allow(clippy::new_without_default)]
    pub fn new() -> MultiDictDecompressor {
        MultiDictDecompressor::on(Kernels::detect())
    }
    /// Creates a decompressor that uses `isa`.
    ///
    /// # Errors
    ///
    /// [`Error::IsaUnavailable`] if `isa` is not available.
    pub fn with_isa(isa: Isa) -> Result<MultiDictDecompressor, Error> {
        Ok(MultiDictDecompressor::on(Kernels::for_isa(isa)?))
    }
    fn on(k: &'static Kernels) -> MultiDictDecompressor {
        MultiDictDecompressor {
            k,
            buf: Vec::new(),
            lead: 0,
            n_max: 0,
        }
    }
    /// Replaces the buffer with one for blocks of `n` bytes. The block starts where it does in a
    /// [`DictDecompressor`].
    #[cold]
    #[inline(never)]
    fn grow(&mut self, n: usize) {
        self.buf = Vec::new();
        self.buf = vec![0; LINE + SEAM + n + BTAIL];
        let at = (self.buf.as_ptr() as usize).wrapping_add(SEAM) % LINE;
        self.lead = (BLOCK_LINE_OFFSET + LINE - at) % LINE;
        self.n_max = n;
    }
    /// Allocates the working memory for blocks of up to `max_raw_len` decompressed bytes. Later
    /// calls for such blocks allocate nothing, whatever their dictionaries.
    ///
    /// # Errors
    ///
    /// [`Error::InputTooLarge`] if `max_raw_len` is more than [`MAX_BLOCK_SIZE_WITH_DICT`].
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE_WITH_DICT {
            return Err(Error::InputTooLarge);
        }
        if max_raw_len > self.n_max {
            self.grow(max_raw_len);
        }
        Ok(())
    }
    /// Decompresses the block `src`, compressed with `dict`, into `dst[..raw_len]` and returns
    /// `raw_len`.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length. `dst` needs
    /// `raw_len` bytes. The block is decompressed in internal memory and then copied;
    /// [`MultiDictDecompressor::decompress_block_ref`] avoids the copy. The bytes of `dst` after
    /// `raw_len`, and all of `dst` after an error, are unspecified.
    ///
    /// # Errors
    ///
    /// As [`DictDecompressor::decompress_block_into`].
    #[inline]
    pub fn decompress_block_into(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dict: &Dict,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        check_dst(raw_len, dst, true)?;
        dst[..raw_len].copy_from_slice(self.decompress_block_ref(src, raw_len, dict)?);
        Ok(raw_len)
    }
    /// Decompresses the block `src`, compressed with `dict`, in internal memory and returns the
    /// `raw_len` bytes, which stay valid until the decompressor is used again.
    ///
    /// `src` must be exactly one block, and `raw_len` its exact decompressed length.
    ///
    /// # Errors
    ///
    /// As [`DictDecompressor::decompress_block_ref`].
    #[inline]
    pub fn decompress_block_ref(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dict: &Dict,
    ) -> Result<&[u8], Error> {
        check_raw_len_with_dict(raw_len)?;
        if raw_len > self.n_max {
            self.grow(raw_len);
        }
        let buf = &mut self.buf[self.lead..][..SEAM + raw_len + ZPAD];
        dec_behind_seam(self.k, dict.as_bytes(), src, raw_len, buf)?;
        Ok(&buf[SEAM..][..raw_len])
    }
    /// Decompresses the block `src`, compressed with `dict`, and appends its `raw_len` bytes to `out`.
    ///
    /// It writes straight into the spare capacity of `out`, and does not use the memory that
    /// [`MultiDictDecompressor::reserve`] allocates. `src` must be exactly one block, and `raw_len` its
    /// exact decompressed length. The existing contents of `out` are kept. After an error they are
    /// unchanged, but the capacity may have grown.
    ///
    /// It reserves [`decompressed_buffer_len`]`(raw_len)` bytes of spare capacity, except for a block
    /// stored uncompressed. If `out` has that much already, nothing is allocated.
    ///
    /// # Errors
    ///
    /// As [`DictDecompressor::decompress_block_ref`].
    pub fn decompress_block_append(
        &mut self,
        src: &[u8],
        raw_len: usize,
        dict: &Dict,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        check_raw_len_with_dict(raw_len)?;
        let len = out.len();
        if src.len() == raw_len {
            // A raw block needs no working room.
            out.extend_from_slice(src);
            return Ok(());
        }
        out.reserve(raw_len + ZPAD);
        // SAFETY: the table's level is available; the spare capacity has raw_len + ZPAD bytes, which
        // may be uninitialised, and APART asks for nothing before them. After an error the length
        // stays. On Ok, the decoder has written the first raw_len bytes, with initialised ones.
        unsafe {
            let dst = out.as_mut_ptr().add(len);
            let cap = raw_len + ZPAD;
            dec::decode_in_place::<APART>(self.k, src, dst, dict.with_seam(), raw_len, cap)?;
            out.set_len(len + raw_len);
        }
        Ok(())
    }
    /// Returns the instruction set in use.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Returns the heap memory in use, in bytes. The dictionaries are not part of it.
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity()
    }
}

// ------------------------------------------------------------------ Debug (opaque)

impl fmt::Debug for Compressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Compressor")
            .field("isa", &self.k.isa)
            .field("level", &self.level)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for Decompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Decompressor")
            .field("isa", &self.k.isa)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for DictDecompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DictDecompressor")
            .field("isa", &self.k.isa)
            .field("dict_len", &self.dn)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for MultiDictDecompressor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultiDictDecompressor")
            .field("isa", &self.k.isa)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

// ------------------------------------------------------------------ one-call convenience

/// Functions that compress or decompress one block without a dictionary.
///
/// Each call allocates its working memory. For many blocks, reuse a [`Compressor`] and a
/// [`Decompressor`].
///
/// ```
/// use simdlz::block;
///
/// let data = b"abcdefgh".repeat(100);
/// let packed = block::compress(&data)?;
/// assert!(packed.len() < data.len());
/// assert_eq!(block::decompress(&packed, data.len())?, data);
/// # Ok::<(), simdlz::Error>(())
/// ```
pub mod block {
    use crate::{Compressor, Decompressor, Error};

    /// Compresses `src` into one block.
    ///
    /// # Errors
    ///
    /// - [`Error::EmptyInput`] if `src` is empty.
    /// - [`Error::InputTooLarge`] if `src` is longer than
    ///   [`MAX_BLOCK_SIZE`](crate::MAX_BLOCK_SIZE).
    pub fn compress(src: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        Compressor::new().compress_block_append(src, None, &mut out)?;
        Ok(out)
    }
    /// Compresses `src` into one block at the start of `dst`, and returns the length of the block.
    /// [`max_compressed_len`](crate::max_compressed_len)`(src.len())` bytes are always enough.
    ///
    /// # Errors
    ///
    /// As [`Compressor::compress_block_into`].
    pub fn compress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        Compressor::new().compress_block_into(src, None, dst)
    }
    /// Decompresses the block `src`. `src` must be exactly one block, and `raw_len` its exact
    /// decompressed length.
    ///
    /// # Errors
    ///
    /// As [`Decompressor::decompress_block_append`].
    pub fn decompress(src: &[u8], raw_len: usize) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        Decompressor::new().decompress_block_append(src, raw_len, &mut out)?;
        Ok(out)
    }
    /// Decompresses the block `src` into `dst[..raw_len]` and returns `raw_len`. `dst` needs at
    /// least `raw_len` bytes; with
    /// [`decompressed_buffer_len`](crate::decompressed_buffer_len)`(raw_len)` bytes, decompression
    /// is fastest.
    ///
    /// # Errors
    ///
    /// As [`Decompressor::decompress_block_into`].
    pub fn decompress_into(src: &[u8], raw_len: usize, dst: &mut [u8]) -> Result<usize, Error> {
        Decompressor::new().decompress_block_into(src, raw_len, dst)
    }
}

// ------------------------------------------------------------------ hidden test API

/// Per-kernel-set entry points for `simdlz-bench` and the differential tests
/// (`--cfg simdlz_internal`). No semver promise; not for users.
#[cfg(simdlz_internal)]
#[doc(hidden)]
pub mod __internal {
    use crate::simd::Kernels;
    use crate::{
        Compressor, Decompressor, Dict, DictDecompressor, EncoderDict, Error, Isa, Level, PathSink,
    };

    /// A kernel set: one ISA's primitives, or the scalar primitives driven through the AVX2
    /// level's control flow (`scalar_w32`).
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum KernelSet {
        /// The tables of one ISA.
        Isa(Isa),
        /// Scalar primitives, AVX2 control flow.
        ScalarW32,
    }

    fn table(k: KernelSet) -> Result<&'static Kernels, Error> {
        match k {
            KernelSet::Isa(i) => Kernels::for_isa(i),
            KernelSet::ScalarW32 => Ok(Kernels::scalar_w32()),
        }
    }

    /// Every kernel set this CPU can run, scalar first.
    pub fn kernel_sets() -> Vec<KernelSet> {
        let mut v: Vec<KernelSet> = [Isa::Scalar, Isa::Neon, Isa::Sse42, Isa::Avx2]
            .into_iter()
            .filter(|i| i.is_available())
            .map(KernelSet::Isa)
            .collect();
        v.push(KernelSet::ScalarW32);
        v
    }
    /// A compressor on `k`.
    pub fn compressor(k: KernelSet) -> Result<Compressor, Error> {
        Ok(Compressor::on(table(k)?))
    }
    /// A decompressor on `k`.
    pub fn decompressor(k: KernelSet) -> Result<Decompressor, Error> {
        Ok(Decompressor::on(table(k)?))
    }
    /// A dictionary decompressor on `k`.
    pub fn dict_decompressor(dict: &Dict, k: KernelSet) -> Result<DictDecompressor, Error> {
        Ok(DictDecompressor::on(table(k)?, dict.as_bytes()))
    }
    /// [`EncoderDict::new`] with the index built on `k` (that build is plain Rust on every
    /// set).
    pub fn encoder_dict(bytes: &[u8], level: Level, k: KernelSet) -> Result<EncoderDict, Error> {
        table(k)?;
        let _ = level;
        EncoderDict::new(bytes)
    }
    /// [`crate::train_encoder_dictionary`] with the index built on `k` (plain Rust as well).
    pub fn train_encoder_dictionary(
        samples: &[&[u8]],
        max_size: usize,
        level: Level,
        k: KernelSet,
    ) -> Result<EncoderDict, Error> {
        table(k)?;
        let _ = level;
        crate::train_encoder_dictionary(samples, max_size)
    }
    /// The path a slice decode (`decompress_block_into`) took.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum DecodePath {
        /// Straight into `dst` with the padded loop (`dst` has at least
        /// `decompressed_buffer_len(raw_len)` bytes).
        PaddedDirect,
        /// Exactly into `dst[..raw_len]` (`dst` shorter than `decompressed_buffer_len(raw_len)`).
        Exact,
        /// Behind the dictionary in the context's own buffer, then copied to `dst`.
        DictCopy,
    }
    /// [`Decompressor::decompress_block_into`], also returning the path it took. Runs the same
    /// code as the public entry (which is this with the path dropped), so a change to the path
    /// choice shows here.
    pub fn decompress_block_into_traced(
        d: &mut Decompressor,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
    ) -> Result<(usize, DecodePath), Error> {
        let mut p = Trace(None);
        let n = d.dispatch_into(src, raw_len, dst, &mut p)?;
        Ok((n, p.path()))
    }
    /// [`DictDecompressor::decompress_block_into`], also returning the path it took (as
    /// [`decompress_block_into_traced`]).
    pub fn dict_decompress_block_into_traced(
        d: &mut DictDecompressor,
        src: &[u8],
        raw_len: usize,
        dst: &mut [u8],
    ) -> Result<(usize, DecodePath), Error> {
        let mut p = Trace(None);
        let n = d.dispatch_into(src, raw_len, dst, &mut p)?;
        Ok((n, p.path()))
    }
    /// Records the one path a decode took.
    struct Trace(Option<DecodePath>);
    impl Trace {
        fn set(&mut self, p: DecodePath) {
            assert!(
                self.0.is_none(),
                "two decode paths: {:?} then {p:?}",
                self.0
            );
            self.0 = Some(p);
        }
        fn path(self) -> DecodePath {
            self.0.expect("a successful decode reports its path")
        }
    }
    impl PathSink for Trace {
        fn padded_direct(&mut self) {
            self.set(DecodePath::PaddedDirect);
        }
        fn exact(&mut self) {
            self.set(DecodePath::Exact);
        }
        fn dict_copy(&mut self) {
            self.set(DecodePath::DictCopy);
        }
    }
    /// Decodes a block as a `MultiDictDecompressor` does, to `buf[32..][..n]`, with the working room
    /// that is left in `buf`.
    pub fn decompress_in_place(
        k: KernelSet,
        dict: &[u8],
        src: &[u8],
        n: usize,
        buf: &mut [u8],
    ) -> Result<(), Error> {
        crate::check_raw_len_with_dict(n)?;
        if dict.len() > crate::MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        crate::dec_behind_seam(table(k)?, dict, src, n, buf)
    }
    /// Decodes a block as `MultiDictDecompressor::decompress_block_append` does, to `dst[..n]`, with the
    /// working room that is left in `dst`.
    pub fn decompress_into(
        k: KernelSet,
        dict: &[u8],
        src: &[u8],
        n: usize,
        dst: &mut [u8],
    ) -> Result<(), Error> {
        crate::check_dst(n, dst, true)?;
        if dict.len() > crate::MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        let (k, cap) = (table(k)?, dst.len());
        let dict = &Dict::followed(dict)[..];
        // SAFETY: the table's level is available; dst has cap >= n bytes; SEAM bytes are behind the
        // dictionary.
        unsafe {
            crate::dec::decode_in_place::<{ crate::APART }>(k, src, dst.as_mut_ptr(), dict, n, cap)
        }
    }
    /// Primitive self-test of `k` against scalar; the number of cases checked.
    pub fn selftest(k: KernelSet) -> Result<u64, String> {
        let t = table(k).map_err(|e| e.to_string())?;
        // SAFETY: the table's level is available (table() checks).
        unsafe { (t.selftest)() }
    }
}
