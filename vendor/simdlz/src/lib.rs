//! An LZ77-family block compressor for blocks of 1 to 65,536 bytes, with an optional shared
//! dictionary of up to 65,535 bytes, SIMD kernels chosen at run time (scalar, NEON, SSE4.2,
//! AVX2) and identical bytes on every level.
//!
//! - [`Compressor`] writes one block; [`Decompressor`] and [`DictDecompressor`] read one.
//!   Contexts are reusable and `Send`; use one per thread.
//! - [`EncoderDict`] (encode side) and [`Dict`] (decode side) are immutable and `Send + Sync`.
//! - [`block`] has one-call helpers; `frame` (feature `frame`) a self-describing container.
//!
//! A block stores neither its decoded length nor a checksum: the caller keeps the length (or
//! uses the frame). No call panics on any input: corrupt blocks are an [`Error`]. The block
//! format is specified in `FORMAT.md`.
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

use dec::{BTAIL, ZPAD};
use enc::{EncScratch, IndexRef, DIRECT_ROOM};
use format::{check_raw_len, RLE_ROOM};

/// Spare capacity [`Decompressor::decompress_block_append`] reserves past `raw_len`.
#[cfg(feature = "frame")]
pub(crate) const APPEND_ROOM: usize = ZPAD;
use simd::Kernels;

// ------------------------------------------------------------------ limits

/// Largest block: `raw_len` is in `1..=MAX_BLOCK_SIZE`.
pub const MAX_BLOCK_SIZE: usize = 65_536;

/// Largest dictionary, in bytes.
pub const MAX_DICT_SIZE: usize = 65_535;

/// The longest block the encoder writes for `raw_len` input bytes: `raw_len + 8` (a block that
/// would not be shorter is stored raw behind its 8-byte header). A destination of this size
/// always suffices for [`Compressor::compress_block_into`]. Monotonic; saturates at
/// `usize::MAX`.
pub const fn max_compressed_len(raw_len: usize) -> usize {
    raw_len.saturating_add(8)
}

/// The `dst` capacity at which [`Compressor::compress_block_into`] encodes straight into `dst`
/// (no internal copy): at least [`max_compressed_len`]`(src_len)`. Monotonic; saturates at
/// `usize::MAX`.
pub const fn compressed_buffer_len(src_len: usize) -> usize {
    src_len.saturating_add(DIRECT_ROOM)
}

/// The `dst` capacity at which the slice decode entries (`decompress_block_into`,
/// [`block::decompress_into`]) decode a block of `raw_len` bytes straight into `dst` at full
/// speed: `raw_len` plus the decoder's working room. Any `dst.len() >= raw_len` is accepted;
/// a shorter one than this takes the exact (slower) path. Monotonic; saturates at `usize::MAX`.
pub const fn decompressed_buffer_len(raw_len: usize) -> usize {
    raw_len.saturating_add(ZPAD)
}

// ------------------------------------------------------------------ errors

/// Every error a public call can return. No public call panics.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    /// Compress: `src` is empty. Decompress: `raw_len` is 0.
    EmptyInput,
    /// `raw_len > MAX_BLOCK_SIZE`, or a block longer than the format allows.
    InputTooLarge,
    /// A dictionary longer than [`MAX_DICT_SIZE`].
    DictTooLarge,
    /// Compress: `dst` cannot hold the block. Decompress into a slice: `dst` is shorter than
    /// `raw_len`.
    OutputTooSmall,
    /// Bad training parameters or frame options.
    InvalidParams,
    /// The instruction set is not available on this CPU.
    IsaUnavailable(Isa),
    /// A header that fails its check, has non-zero reserved bytes, or lengths that do not add
    /// up.
    BadHeader,
    /// A block type, literal encoding or offset width this version does not implement.
    Unsupported,
    /// Malformed input not covered by a more specific error.
    Corrupt,
    /// A match before the start of the dictionary.
    BadOffset,
    /// The block does not decode to exactly `raw_len` bytes.
    LengthMismatch,
    /// Frame: the magic bytes are wrong.
    #[cfg(feature = "frame")]
    BadMagic,
    /// A format version (of a frame or an encoder-dictionary blob), or a configuration inside
    /// one, that this release does not read. Carries the version byte.
    UnsupportedVersion(u8),
    /// Frame: the frame names a dictionary and none was given.
    #[cfg(feature = "frame")]
    DictRequired,
    /// Frame: the given dictionary is not the one the frame names.
    #[cfg(feature = "frame")]
    DictMismatch,
    /// Frame: the content checksum does not match.
    #[cfg(feature = "frame")]
    ChecksumMismatch,
    /// Frame: the content is larger than the caller's limit or than the input can hold.
    #[cfg(feature = "frame")]
    LimitExceeded,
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
            Error::ChecksumMismatch => f.write_str("frame content checksum mismatch"),
            #[cfg(feature = "frame")]
            Error::LimitExceeded => f.write_str("frame content larger than the limit or the input"),
        }
    }
}

impl std::error::Error for Error {}

// ------------------------------------------------------------------ instruction sets

/// An instruction-set level. Every level produces the same bytes.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    /// Portable code; defines the bytes.
    Scalar,
    /// AArch64 Advanced SIMD.
    Neon,
    /// x86-64-v2 (SSE4.2, POPCNT).
    Sse42,
    /// x86-64-v3 (AVX2, BMI1, BMI2, LZCNT).
    Avx2,
}

impl Isa {
    /// The best level available on this CPU (AVX2, SSE4.2, NEON, scalar).
    pub fn detect() -> Isa {
        [Isa::Avx2, Isa::Sse42, Isa::Neon]
            .into_iter()
            .find(|i| i.is_available())
            .unwrap_or(Isa::Scalar)
    }
    /// Whether this CPU can run the level.
    pub fn is_available(self) -> bool {
        simd::is_available(self)
    }
    /// `"scalar"`, `"neon"`, `"sse4.2"` or `"avx2"`.
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Neon => "neon",
            Isa::Sse42 => "sse4.2",
            Isa::Avx2 => "avx2",
        }
    }
}

/// Encoder configuration, set with [`Compressor::with_level`]. One configuration in 0.1.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Level {
    /// The default configuration.
    #[default]
    Default,
}

// ------------------------------------------------------------------ dictionaries

/// Trains a dictionary of at most `max_size` (1..=[`MAX_DICT_SIZE`]) bytes from `samples`,
/// with the default [`TrainParams`]. The samples are used concatenated in order.
pub fn train_dictionary(samples: &[&[u8]], max_size: usize) -> Result<Vec<u8>, Error> {
    train_dictionary_with(samples, &TrainParams::new(max_size)?)
}

/// Trains a dictionary with explicit parameters.
pub fn train_dictionary_with(samples: &[&[u8]], params: &TrainParams) -> Result<Vec<u8>, Error> {
    Ok(train::train(&train::concat(samples), params))
}

/// Trains a dictionary (as [`train_dictionary`]) and builds its encoder index by replaying
/// `samples` over it. The result encodes data like the samples better than [`EncoderDict::new`]
/// of the same bytes; its [`EncoderDict::as_bytes`] is the dictionary a decoder needs, and
/// [`EncoderDict::to_bytes`] saves the index with it.
pub fn train_encoder_dictionary(samples: &[&[u8]], max_size: usize) -> Result<EncoderDict, Error> {
    train_encoder_dictionary_on(Kernels::detect(), samples, &TrainParams::new(max_size)?)
}

/// [`train_encoder_dictionary`] with explicit parameters: the encoder dictionary of
/// [`train_dictionary_with`]`(samples, params)`.
pub fn train_encoder_dictionary_with(
    samples: &[&[u8]],
    params: &TrainParams,
) -> Result<EncoderDict, Error> {
    train_encoder_dictionary_on(Kernels::detect(), samples, params)
}

fn train_encoder_dictionary_on(
    k: &'static Kernels,
    samples: &[&[u8]],
    params: &TrainParams,
) -> Result<EncoderDict, Error> {
    let prefix = train::concat(samples);
    let bytes = train::train(&prefix, params);
    EncoderDict::with_replay(&bytes, &prefix, k.build_replay)
}

// ------------------------------------------------------------------ contexts

/// Compression context: one per thread, reusable. Holds scratch for the largest block seen or
/// reserved.
pub struct Compressor {
    k: &'static Kernels,
    s: EncScratch,
    level: Level,
}

impl Compressor {
    /// A context on [`Isa::detect`].
    #[allow(clippy::new_without_default)]
    pub fn new() -> Compressor {
        Compressor::on(Kernels::detect())
    }
    /// A context on `isa`; `Err(IsaUnavailable)` if this CPU cannot run it.
    pub fn with_isa(isa: Isa) -> Result<Compressor, Error> {
        Ok(Compressor::on(Kernels::for_isa(isa)?))
    }
    /// The context with the encoder configuration `level` (builder; the ISA is kept).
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
    /// Preallocates scratch for blocks of up to `max_raw_len` bytes: later calls within it do
    /// not allocate.
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE {
            return Err(Error::InputTooLarge);
        }
        self.s.reserve(max_raw_len);
        Ok(())
    }
    /// Writes one block to `dst[..n]` and returns `n`. Bytes of `dst` past `n` are unspecified.
    /// A `dst` of [`max_compressed_len`]`(src.len())` bytes always suffices; a smaller one works
    /// if the block fits (`Err(OutputTooSmall)` if not). With [`compressed_buffer_len`]`(src.len())`
    /// bytes or more, the encoder works in `dst` directly and saves one internal copy.
    pub fn compress_block_into(
        &mut self,
        src: &[u8],
        dict: Option<&EncoderDict>,
        dst: &mut [u8],
    ) -> Result<usize, Error> {
        check_raw_len(src.len())?;
        self.s.reserve(src.len());
        let ix = match dict {
            Some(d) => d.index(),
            None => IndexRef::empty(),
        };
        // SAFETY: the table's level is available (Kernels::for_isa); the scratch holds blocks of
        // src.len(); dst has dst.len() writable, initialised bytes.
        unsafe { (self.k.encode)(&mut self.s, src, &ix, dst.as_mut_ptr(), dst.len()) }
    }
    /// Appends one block to `out` (never clears it) and returns its length. On error `out` is
    /// unchanged.
    pub fn compress_block_append(
        &mut self,
        src: &[u8],
        dict: Option<&EncoderDict>,
        out: &mut Vec<u8>,
    ) -> Result<usize, Error> {
        check_raw_len(src.len())?;
        self.s.reserve(src.len());
        let ix = match dict {
            Some(d) => d.index(),
            None => IndexRef::empty(),
        };
        out.reserve(src.len() + DIRECT_ROOM);
        let len = out.len();
        let spare = out.capacity() - len;
        // SAFETY: as compress_block_into, into the spare capacity (>= src.len() + DIRECT_ROOM,
        // so the direct path, which only writes); on Ok the first k bytes are initialised.
        let k =
            unsafe { (self.k.encode)(&mut self.s, src, &ix, out.as_mut_ptr().add(len), spare) }?;
        // SAFETY: the encoder wrote k <= spare bytes at len.
        unsafe { out.set_len(len + k) };
        Ok(k)
    }
    /// The context's instruction set.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Heap bytes held.
    pub fn memory_bytes(&self) -> usize {
        self.s.bytes()
    }
}

/// Makes `rle` hold `n` bytes of RLE literals plus the decoder's slack without allocating later.
fn reserve_rle(rle: &mut Vec<u8>, n: usize) {
    if rle.capacity() < n + RLE_ROOM {
        rle.clear();
        rle.reserve_exact(n + RLE_ROOM);
    }
}

/// The argument checks of the slice decode entries: `raw_len` in range, then `dst` at least
/// `raw_len` bytes.
#[inline(always)]
fn check_dst(raw_len: usize, dst: &[u8]) -> Result<(), Error> {
    check_raw_len(raw_len)?;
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
    /// Exactly into `dst[..n]`.
    #[inline(always)]
    fn exact(&mut self) {}
    /// Behind the dictionary in the context's buffer, then copied.
    #[inline(always)]
    fn dict_copy(&mut self) {}
}
impl PathSink for () {}

/// Decodes a block without a dictionary of `n` bytes (checked by [`check_dst`]) into `dst`:
/// straight in `dst` with the padded loop of `decompress_block_append` when it has
/// [`decompressed_buffer_len`]`(n)` bytes, otherwise exactly into `dst[..n]`. Writes nothing
/// past `dst[..n + ZPAD]`.
#[inline(always)]
fn dec_slice<P: PathSink>(
    k: &'static Kernels,
    rle: &mut Vec<u8>,
    src: &[u8],
    n: usize,
    dst: &mut [u8],
    path: &mut P,
) -> Result<(), Error> {
    // n <= dst.len() (check_dst): no underflow.
    if dst.len() - n >= ZPAD {
        path.padded_direct();
        // SAFETY: the table's level is available; dst has n + ZPAD writable bytes, which is
        // all dec_append needs (it writes only below n + ZPAD, reads only bytes it wrote, and
        // checks every input bound).
        unsafe { (k.dec_append)(rle, src, n, dst.as_mut_ptr()) }
    } else {
        path.exact();
        // SAFETY: the table's level is available; dec_exact writes and reads only inside
        // dst[..n] and checks every input bound.
        unsafe { (k.dec_exact)(rle, src, &mut dst[..n]) }
    }
}

/// Decompression context for blocks without a dictionary.
pub struct Decompressor {
    k: &'static Kernels,
    rle: Vec<u8>,
}

impl Decompressor {
    /// A context on [`Isa::detect`].
    #[allow(clippy::new_without_default)]
    pub fn new() -> Decompressor {
        Decompressor {
            k: Kernels::detect(),
            rle: Vec::new(),
        }
    }
    /// A context on `isa`; `Err(IsaUnavailable)` if this CPU cannot run it.
    pub fn with_isa(isa: Isa) -> Result<Decompressor, Error> {
        Ok(Decompressor {
            k: Kernels::for_isa(isa)?,
            rle: Vec::new(),
        })
    }
    /// Preallocates scratch for blocks of up to `max_raw_len` bytes:
    /// [`Decompressor::decompress_block_into`] within it does not allocate.
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE {
            return Err(Error::InputTooLarge);
        }
        reserve_rle(&mut self.rle, max_raw_len);
        Ok(())
    }
    /// Decodes a block of exactly `raw_len` bytes into `dst[..raw_len]` and returns `raw_len`.
    /// `dst.len()` must be at least `raw_len` (`Err(OutputTooSmall)` if not); with
    /// [`decompressed_buffer_len`]`(raw_len)` bytes the decode runs straight in `dst` at full
    /// speed. Bytes of `dst` past `raw_len`, and all of `dst` on error, are unspecified. Never
    /// writes outside `dst`.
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
        check_dst(raw_len, dst)?;
        dec_slice(self.k, &mut self.rle, src, raw_len, dst, path)?;
        Ok(raw_len)
    }
    /// Appends exactly `raw_len` decoded bytes to `out`. On error `out.len()` and its contents
    /// are unchanged (its capacity may grow).
    pub fn decompress_block_append(
        &mut self,
        src: &[u8],
        raw_len: usize,
        out: &mut Vec<u8>,
    ) -> Result<(), Error> {
        check_raw_len(raw_len)?;
        out.reserve(raw_len + ZPAD);
        let len = out.len();
        // SAFETY: the table's level is available; raw_len + ZPAD writable bytes at len (spare
        // capacity); dec_append reads only bytes it wrote and checks every input bound.
        unsafe { (self.k.dec_append)(&mut self.rle, src, raw_len, out.as_mut_ptr().add(len)) }?;
        // SAFETY: on Ok the first raw_len spare bytes hold the block.
        unsafe { out.set_len(len + raw_len) };
        Ok(())
    }
    /// Binds this context to a dictionary (one copy of it).
    pub fn with_dict(self, dict: &Dict) -> DictDecompressor {
        DictDecompressor::on(self.k, self.rle, dict.as_bytes())
    }
    /// The context's instruction set.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Heap bytes held.
    pub fn memory_bytes(&self) -> usize {
        self.rle.capacity()
    }
}

/// Cache line of the buffer placement rule.
const LINE: usize = 64;
/// The block start in a [`DictDecompressor`] buffer sits at `BLOCK_LINE_OFFSET` modulo `LINE`:
/// a 32-byte match read that starts in the last 32 bytes of the dictionary then never straddles
/// a cache line between dictionary and block (such straddles were measured about ten times
/// slower on Apple M-series cores).
const BLOCK_LINE_OFFSET: usize = 32;

/// Decompression context bound to one dictionary; owns `[dictionary | block | working room]`.
pub struct DictDecompressor {
    k: &'static Kernels,
    rle: Vec<u8>,
    /// `[lead | dictionary (dn) | block | BTAIL | unused]`, zero-initialised.
    buf: Vec<u8>,
    lead: usize,
    dn: usize,
    /// Largest block reserved or seen.
    n_max: usize,
}

impl DictDecompressor {
    /// A context on [`Isa::detect`] bound to `dict` (one copy of the dictionary).
    pub fn new(dict: &Dict) -> DictDecompressor {
        DictDecompressor::on(Kernels::detect(), Vec::new(), dict.as_bytes())
    }
    /// A context on `isa` bound to `dict`.
    pub fn with_isa(dict: &Dict, isa: Isa) -> Result<DictDecompressor, Error> {
        Ok(DictDecompressor::on(
            Kernels::for_isa(isa)?,
            Vec::new(),
            dict.as_bytes(),
        ))
    }
    fn on(k: &'static Kernels, rle: Vec<u8>, dict: &[u8]) -> DictDecompressor {
        let mut d = DictDecompressor {
            k,
            rle,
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
    /// Preallocates the buffer for blocks of up to `max_raw_len` bytes: later calls within it
    /// do not allocate.
    pub fn reserve(&mut self, max_raw_len: usize) -> Result<(), Error> {
        if max_raw_len > MAX_BLOCK_SIZE {
            return Err(Error::InputTooLarge);
        }
        self.ensure(max_raw_len);
        reserve_rle(&mut self.rle, max_raw_len);
        Ok(())
    }
    /// Switches to another dictionary: one copy of it. Does not allocate when the buffer holds
    /// the new dictionary and the largest block reserved, or seen by a dictionary decode.
    pub fn rebind(&mut self, dict: &Dict) {
        self.place(dict.as_bytes());
    }
    /// Decodes a block of exactly `raw_len` bytes into `dst[..raw_len]` and returns `raw_len`,
    /// as [`Decompressor::decompress_block_into`] (`dst.len() >= raw_len`; bytes past `raw_len`
    /// unspecified). Never writes outside `dst`.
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
        check_dst(raw_len, dst)?;
        if self.dn == 0 {
            dec_slice(self.k, &mut self.rle, src, raw_len, dst, path)?;
            return Ok(raw_len);
        }
        // With a dictionary the block decodes behind it in the context's own buffer, then is
        // copied to dst[..raw_len] (a padded dst gains nothing: the copy is exact).
        path.dict_copy();
        self.ensure(raw_len);
        let (lead, dn) = (self.lead, self.dn);
        // SAFETY: the table's level is available; buf[lead..] holds the dictionary then at least
        // raw_len + BTAIL initialised bytes (ensure); dst[..raw_len] exists (check_dst);
        // dec_own_into checks every input bound.
        unsafe {
            (self.k.dec_own_into)(
                &mut self.rle,
                &mut self.buf[lead..],
                dn,
                src,
                &mut dst[..raw_len],
            )
        }?;
        Ok(raw_len)
    }
    /// Decodes into the context's own buffer and lends exactly `raw_len` bytes until the next
    /// call.
    pub fn decompress_block_ref(&mut self, src: &[u8], raw_len: usize) -> Result<&[u8], Error> {
        check_raw_len(raw_len)?;
        self.ensure(raw_len);
        let (lead, dn) = (self.lead, self.dn);
        // SAFETY: as decompress_block_into.
        unsafe { (self.k.dec_own_ref)(&mut self.rle, &mut self.buf[lead..], dn, src, raw_len) }?;
        Ok(&self.buf[lead + dn..lead + dn + raw_len])
    }
    /// The context's instruction set.
    pub fn isa(&self) -> Isa {
        self.k.isa
    }
    /// Heap bytes held.
    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity() + self.rle.capacity()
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

// ------------------------------------------------------------------ one-call convenience

/// One-call compression and decompression without a dictionary. Each call builds a context
/// (and its scratch); reuse a [`Compressor`] / [`Decompressor`] for many blocks.
pub mod block {
    use crate::{Compressor, Decompressor, Error};

    /// Compresses one block.
    pub fn compress(src: &[u8]) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        Compressor::new().compress_block_append(src, None, &mut out)?;
        Ok(out)
    }
    /// Compresses one block into `dst` and returns its length.
    pub fn compress_into(src: &[u8], dst: &mut [u8]) -> Result<usize, Error> {
        Compressor::new().compress_block_into(src, None, dst)
    }
    /// Decompresses one block of exactly `raw_len` bytes.
    pub fn decompress(src: &[u8], raw_len: usize) -> Result<Vec<u8>, Error> {
        let mut out = Vec::new();
        Decompressor::new().decompress_block_append(src, raw_len, &mut out)?;
        Ok(out)
    }
    /// Decompresses one block of exactly `raw_len` bytes into `dst[..raw_len]` and returns
    /// `raw_len`, as [`Decompressor::decompress_block_into`].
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
        /// Scalar primitives, AVX2 control flow (32-byte compare width).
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
        Ok(Decompressor {
            k: table(k)?,
            rle: Vec::new(),
        })
    }
    /// A dictionary decompressor on `k`.
    pub fn dict_decompressor(dict: &Dict, k: KernelSet) -> Result<DictDecompressor, Error> {
        Ok(DictDecompressor::on(table(k)?, Vec::new(), dict.as_bytes()))
    }
    /// [`EncoderDict::new`] with the index built on `k` (that build is plain Rust on every
    /// set).
    pub fn encoder_dict(bytes: &[u8], level: Level, k: KernelSet) -> Result<EncoderDict, Error> {
        table(k)?;
        let _ = level;
        EncoderDict::new(bytes)
    }
    /// [`crate::train_encoder_dictionary`] with the replay index built on `k`.
    pub fn train_encoder_dictionary(
        samples: &[&[u8]],
        max_size: usize,
        level: Level,
        k: KernelSet,
    ) -> Result<EncoderDict, Error> {
        let _ = level;
        crate::train_encoder_dictionary_on(table(k)?, samples, &crate::TrainParams::new(max_size)?)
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
    /// Primitive self-test of `k` against scalar; the number of cases checked.
    pub fn selftest(k: KernelSet) -> Result<u64, String> {
        let t = table(k).map_err(|e| e.to_string())?;
        // SAFETY: the table's level is available (table() checks).
        unsafe { (t.selftest)() }
    }
}
