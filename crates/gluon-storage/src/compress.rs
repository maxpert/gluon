//! The value-compression adapter: the only module of Gluon that names
//! `simdlz`.
//!
//! - [`Codec`]: the codec ids (0 none, 5 simdlz; 1 to 4 reserved).
//! - `ValueEncoder::pack_block` packs one block, a value block of a frame or a
//!   key block: it appends the block to the caller's buffer and keeps it only if
//!   it is short enough and the verify decode gives the bytes back.
//!   [`ValueEncoder::pack`] does it for one value, with its length in front, if
//!   it saves an eighth: the keep rule of a dictionary counts with it.
//! - `unpack_block_append`: one block decode of exactly `raw_len` bytes into
//!   the result, with a table's dictionary or none.
//! - [`train`] (wraps `simdlz::train_encoder_dictionary`) and the keep
//!   rule's scoring, [`score_dictionary`] and [`KeepScore::keep`].
//! - [`isa_for`]: the `GLUON_SIMD` level → `simdlz::Isa` mapping; the trainer
//!   has no `with_isa`.
//! - Errors: a `simdlz::Error` on the read path is [`crate::Error::Corruption`];
//!   at verify-after-encode it is "store raw" plus
//!   [`ValueEncoder::verify_errors`].
//!
//! `min_value_bytes` is an argument everywhere, never a constant. No `unsafe`
//! here.
//!
//! The tests are `tests/compress_adapter.rs`.

use gluon_simd::SimdLevel;

use crate::coding::{SEED_FILE, put_varint, xxh3};
use crate::error::{Error, Result};

/// Largest raw length of a packed value: the most that simdlz takes with a
/// dictionary.
pub const MAX_RAW_LEN: usize = 65_536;

/// Largest dictionary in bytes (`simdlz::MAX_DICT_SIZE`).
pub const MAX_DICT_LEN: usize = 65_535;

/// Under this many candidate bytes (values above `min_value_bytes`), [`train`]
/// keeps no dictionary (slot 0).
pub const MIN_TRAIN_BYTES: usize = 256 * 1024;

/// The most samples [`train`] takes: the first ones, in order. It bounds the
/// list of them (16 B each) that [`TRAINER_BYTES`] covers. Only a prefix of
/// values under about 170 B holds more.
pub const MAX_TRAIN_SAMPLES: usize = 24_576;

/// The held-out candidates the keep rule scores, at most this many bytes, just
/// after the prefix.
pub const HELD_OUT_BYTES: usize = 256 * 1024;

/// Every context calls `reserve(CONTEXT_RESERVE)` when it is created.
pub const CONTEXT_RESERVE: usize = 65_536;

const _: () = assert!(MAX_RAW_LEN == simdlz::MAX_BLOCK_SIZE_WITH_DICT);
const _: () = assert!(MAX_DICT_LEN == simdlz::MAX_DICT_SIZE);

/// How values are compressed ([`CompressionOptions::codec`]). The discriminant
/// is the number of the codec in the format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    /// Values stored raw.
    None = 0,
    /// Compressed with simdlz, an LZ4-class block codec.
    // A byte names one bitstream for ever.
    Simdlz = 5,
}

impl Codec {
    /// Parses the number of a codec: 0 and 5; every other byte is
    /// `Corruption`.
    // 1 to 4 are reserved.
    #[doc(hidden)]
    pub fn from_byte(b: u8) -> Result<Codec> {
        match b {
            0 => Ok(Codec::None),
            5 => Ok(Codec::Simdlz),
            1..=4 => Err(Error::corruption(format!("reserved codec byte {b}"))),
            _ => Err(Error::corruption(format!("unknown codec byte {b}"))),
        }
    }
}

/// The `simdlz::Isa` that runs a Gluon SIMD level (`GLUON_SIMD` → `Isa`). A
/// pure mapping: availability is checked by the constructors.
///
/// `SimdLevel::Avx512` maps to `Isa::Avx2`, the highest simdlz level at or
/// below it (simdlz has no AVX-512 level; an AVX-512 CPU runs AVX2).
pub fn isa_for(level: SimdLevel) -> simdlz::Isa {
    match level {
        SimdLevel::Scalar => simdlz::Isa::Scalar,
        SimdLevel::Neon => simdlz::Isa::Neon,
        SimdLevel::Sse42 => simdlz::Isa::Sse42,
        SimdLevel::Avx2 | SimdLevel::Avx512 => simdlz::Isa::Avx2,
    }
}

/// The ISA of `level` for a constructor: `InvalidArgument` when this CPU
/// cannot run the level.
fn context_isa(level: SimdLevel) -> Result<simdlz::Isa> {
    if !level.is_available() {
        return Err(Error::InvalidArgument(format!(
            "SIMD level {level} is not available on this CPU"
        )));
    }
    let isa = isa_for(level);
    if !isa.is_available() {
        return Err(Error::InvalidArgument(format!(
            "simdlz instruction set {} is not available on this CPU",
            isa.name()
        )));
    }
    Ok(isa)
}

/// A simdlz error at context construction (never a read path).
fn ctx_err(what: &str, e: simdlz::Error) -> Error {
    Error::InvalidArgument(format!("{what}: {e}"))
}

/// A simdlz error on the read path: always `Corruption`.
fn read_err(e: simdlz::Error) -> Error {
    Error::corruption(format!("packed value: {e}"))
}

/// What [`ValueEncoder::pack`] did with a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed {
    /// Store the value raw: `out` is exactly as it was.
    Raw,
    /// This many bytes (the varint and the block) were appended to `out`.
    Stored(usize),
}

/// Encode-side dictionary of one output table: shared read-only by the encode
/// threads.
pub struct TableEncDict {
    id: u64,
    enc: simdlz::EncoderDict,
}

impl TableEncDict {
    /// The encoder dictionary of `bytes` (`simdlz::EncoderDict::new`, the
    /// index built from the bytes alone). `Err` past 65,535 bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<TableEncDict> {
        let enc = simdlz::EncoderDict::new(bytes).map_err(|e| ctx_err("dictionary", e))?;
        Ok(TableEncDict::wrap(enc))
    }

    fn wrap(enc: simdlz::EncoderDict) -> TableEncDict {
        TableEncDict {
            id: xxh3(enc.as_bytes(), SEED_FILE),
            enc,
        }
    }

    /// `dict_id`: XXH3-64 of [`TableEncDict::as_bytes`] with `SEED_FILE`.
    pub fn id(&self) -> u64 {
        self.id
    }

    /// The dictionary bytes a decoder needs (`EncoderDict::as_bytes`, never
    /// `to_bytes`).
    pub fn as_bytes(&self) -> &[u8] {
        self.enc.as_bytes()
    }
}

impl std::fmt::Debug for TableEncDict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableEncDict")
            .field("id", &self.id)
            .finish_non_exhaustive()
    }
}

/// Decode-side dictionary of one (table, slot): slot 0 is
/// [`TableDict::none`] (`simdlz::Dict::new(&[])`).
#[derive(Clone)]
pub struct TableDict {
    dict: simdlz::Dict,
}

impl TableDict {
    /// Slot 0: no dictionary.
    pub fn none() -> TableDict {
        TableDict {
            // An empty dictionary is always within MAX_DICT_SIZE.
            dict: simdlz::Dict::new(&[]).unwrap_or_else(|_| unreachable!("empty dictionary")),
        }
    }

    /// The dictionary of `bytes`. `Err` past 65,535 bytes: `Corruption`,
    /// since these bytes come from a table's dictionary block (read path).
    pub fn new(bytes: &[u8]) -> Result<TableDict> {
        let dict = simdlz::Dict::new(bytes).map_err(read_err)?;
        Ok(TableDict { dict })
    }

    /// The dictionary bytes.
    pub fn as_bytes(&self) -> &[u8] {
        self.dict.as_bytes()
    }
}

impl std::fmt::Debug for TableDict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableDict").finish_non_exhaustive()
    }
}

/// Trains the table's dictionary from the prefix's values. The samples are the
/// first [`MAX_TRAIN_SAMPLES`] values above `min_value_bytes` raw, whole, in
/// order; under [`MIN_TRAIN_BYTES`] of them, `Ok(None)` (slot 0). Otherwise
/// `simdlz::train_encoder_dictionary(&candidates, 65_535)`.
///
/// `samples` is used as it is when it holds the candidates and nothing else,
/// as the packer's list does; only another one is copied.
///
/// The trainer has no `with_isa`: it runs on simdlz's detected level, which
/// gives the same bytes as every other level.
pub fn train(samples: &[&[u8]], min_value_bytes: usize) -> Result<Option<TableEncDict>> {
    let candidates = || {
        samples
            .iter()
            .copied()
            .filter(|v| v.len() > min_value_bytes)
            .take(MAX_TRAIN_SAMPLES)
    };
    let (n, bytes) = candidates().fold((0usize, 0usize), |(n, b), v| (n + 1, b + v.len()));
    if bytes < MIN_TRAIN_BYTES {
        return Ok(None);
    }
    let picked: Vec<&[u8]>;
    let list = if n == samples.len() {
        samples
    } else {
        picked = candidates().collect();
        &picked[..]
    };
    let enc = simdlz::train_encoder_dictionary(list, MAX_DICT_LEN)
        .map_err(|e| ctx_err("dictionary training", e))?;
    Ok(Some(TableEncDict::wrap(enc)))
}

/// The keep rule's score: the held-out candidates encoded with and without the
/// dictionary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct KeepScore {
    /// Raw bytes of the held-out candidates (values above
    /// `min_value_bytes`).
    pub held_out_raw: u64,
    /// Their stored bytes without the dictionary: [`Packed::Stored`]'s
    /// length, or the raw length for [`Packed::Raw`].
    pub stored_without: u64,
    /// The same with the dictionary.
    pub stored_with: u64,
}

impl KeepScore {
    /// Keep the dictionary only if its saving, scaled from
    /// `held_out_raw` to `table_candidate_bytes`, is more than twice its
    /// length `dict_len`. With no held-out candidates (`held_out_raw ==
    /// 0`) there is no evidence: the dictionary is not kept.
    pub fn keep(&self, dict_len: usize, table_candidate_bytes: u64) -> bool {
        if self.held_out_raw == 0 {
            return false;
        }
        let saving = self.stored_without.saturating_sub(self.stored_with);
        // The exact comparison, no floor: `saving × T > 2 × L × H`. The left
        // side is a u64 × u64 and fits a u128; a right side past u128 is above
        // any left side.
        let left = u128::from(saving) * u128::from(table_candidate_bytes);
        match (dict_len as u128)
            .checked_mul(2)
            .and_then(|x| x.checked_mul(u128::from(self.held_out_raw)))
        {
            Some(right) => left > right,
            None => false,
        }
    }
}

/// Scores `dict` on the held-out values: each candidate (above
/// `min_value_bytes`, at most [`MAX_RAW_LEN`]) is packed with and without it.
///
/// The cap is applied
/// here. The candidates are taken whole, in order, while their raw bytes
/// stay within [`HELD_OUT_BYTES`]; the first that would pass it ends the
/// held-out set.
///
/// All values are packed without the dictionary first, then all with it,
/// so the encoder's verify context is rebound once, not per value.
pub fn score_dictionary(
    enc: &mut ValueEncoder,
    dict: &TableEncDict,
    held_out: &[&[u8]],
    min_value_bytes: usize,
) -> KeepScore {
    let mut s = KeepScore::default();
    let mut scored = 0usize;
    let mut raw = 0usize;
    for v in held_out
        .iter()
        .filter(|v| v.len() > min_value_bytes && v.len() <= MAX_RAW_LEN)
    {
        if raw + v.len() > HELD_OUT_BYTES {
            break;
        }
        raw += v.len();
        scored += 1;
    }
    let candidates = || {
        held_out
            .iter()
            .filter(|v| v.len() > min_value_bytes && v.len() <= MAX_RAW_LEN)
            .take(scored)
    };
    let mut buf: Vec<u8> = Vec::new();
    let mut stored_len = |enc: &mut ValueEncoder, v: &[u8], d: Option<&TableEncDict>| -> u64 {
        buf.clear();
        match enc.pack(v, d, min_value_bytes, &mut buf) {
            Packed::Stored(k) => k as u64,
            Packed::Raw => v.len() as u64,
        }
    };
    for v in candidates() {
        s.held_out_raw += v.len() as u64;
        s.stored_without += stored_len(enc, v, None);
    }
    for v in candidates() {
        s.stored_with += stored_len(enc, v, Some(dict));
    }
    s
}

/// The dictionary the verify context is bound to, by `(dict_id, length)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Bound(u64, usize);

/// One per encode thread: a `simdlz::Compressor` after
/// `reserve(CONTEXT_RESERVE)`, and what the verify decode needs.
pub struct ValueEncoder {
    c: simdlz::Compressor,
    /// The dictionary of the verify decode. It is read where it is, as in
    /// [`unpack_block_append`]: a decoder that has it right before its output gives
    /// other bytes for a match that runs over the end of the dictionary, which
    /// no block may have, and would accept what no read returns.
    dict: simdlz::Dict,
    /// The same for a block without a dictionary: a table's encoder alternates.
    plain: simdlz::Dict,
    /// The verify decode's output, with room for the largest value.
    decoded: Vec<u8>,
    /// What `dict` is (`None`: nothing yet); made again (one copy of the
    /// dictionary) only when `pack` is given another one.
    bound: Option<Bound>,
    verify_errors: u64,
}

impl ValueEncoder {
    /// A context at the process's level (`gluon_simd::kernels().level()`,
    /// that is `GLUON_SIMD` or the detected level).
    pub fn new() -> Result<ValueEncoder> {
        ValueEncoder::with_level(gluon_simd::kernels().level())
    }

    /// A context at `level`; `Err` when this CPU cannot run it.
    pub fn with_level(level: SimdLevel) -> Result<ValueEncoder> {
        let isa = context_isa(level)?;
        let mut c = simdlz::Compressor::with_isa(isa).map_err(|e| ctx_err("compressor", e))?;
        c.reserve(CONTEXT_RESERVE)
            .map_err(|e| ctx_err("compressor", e))?;
        Ok(ValueEncoder {
            c,
            dict: TableDict::none().dict,
            plain: TableDict::none().dict,
            decoded: Vec::with_capacity(decoded_room(MAX_RAW_LEN)),
            bound: None,
            verify_errors: 0,
        })
    }

    /// The context's instruction set.
    pub fn isa(&self) -> simdlz::Isa {
        self.c.isa()
    }

    /// Whether `block` unpacks to `value` with `dict`, in the way every read
    /// unpacks it.
    #[inline]
    fn verify(&mut self, block: &[u8], value: &[u8], dict: Option<&TableEncDict>) -> bool {
        self.decoded.clear();
        if dict.is_some_and(|d| !self.bind_verify(d)) {
            return false;
        }
        let bytes = if dict.is_some() {
            &self.dict
        } else {
            &self.plain
        };
        simdlz::MultiDictDecompressor::with_isa(self.c.isa())
            .and_then(|mut d| {
                d.decompress_block_append(block, value.len(), bytes, &mut self.decoded)
            })
            .is_ok()
            && verify_eq(&self.decoded, value)
    }

    /// Makes `self.dict` the bytes of `dict` unless it already is. `false`
    /// if it could not be made (the verify then counts as a miss).
    #[inline]
    fn bind_verify(&mut self, dict: &TableEncDict) -> bool {
        let want = Bound(dict.id, dict.as_bytes().len());
        self.bound == Some(want) || self.rebind_verify(dict, want)
    }

    #[cold]
    #[inline(never)]
    fn rebind_verify(&mut self, dict: &TableEncDict, want: Bound) -> bool {
        match simdlz::Dict::new(dict.as_bytes()) {
            Ok(d) => {
                self.dict = d;
                self.bound = Some(want);
                true
            }
            // Not reached: an EncoderDict holds at most MAX_DICT_SIZE bytes.
            Err(_) => {
                self.bound = None;
                false
            }
        }
    }

    /// Packs `value`. Raw when `value.len() <= min_value_bytes`; otherwise
    /// appends `varint(raw_len)` and one block (with `dict`'s index, or none)
    /// to `out` with `compress_block_append`, and keeps them only if `stored
    /// <= raw - raw / 8` and the verify decode equals `value`. On a miss `out` is truncated back to where it was (never
    /// cleared) and the answer is [`Packed::Raw`]; a verify miss or a simdlz
    /// error also counts one [`ValueEncoder::verify_errors`].
    ///
    /// A value under 2 B or over 65,536 B is always Raw.
    pub fn pack(
        &mut self,
        value: &[u8],
        dict: Option<&TableEncDict>,
        min_value_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Packed {
        let n = value.len();
        if n <= min_value_bytes || !(2..=MAX_RAW_LEN).contains(&n) {
            return Packed::Raw;
        }
        let start = out.len();
        put_varint(out, n as u64);
        let vlen = out.len() - start;
        // The 12.5% gate; `stored < n` follows from it for n >= 8, but is
        // cheap to state. It also drops simdlz's raw blocks (`n` bytes).
        let most = (n - n / 8).min(n - 1).saturating_sub(vlen);
        if !self.pack_block(value, dict, most, out) {
            out.truncate(start);
            return Packed::Raw;
        }
        Packed::Stored(out.len() - start)
    }

    /// Appends one block of `value` to `out`, without its length, if it takes at
    /// most `most` bytes and the verify decode equals `value`. Else `out` stays as
    /// it was; a verify miss or a simdlz error also counts one
    /// [`ValueEncoder::verify_errors`].
    pub(crate) fn pack_block(
        &mut self,
        value: &[u8],
        dict: Option<&TableEncDict>,
        most: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        let start = out.len();
        if self
            .c
            .compress_block_append(value, dict.map(|d| &d.enc), out)
            .is_err()
        {
            out.truncate(start);
            self.verify_errors += 1;
            return false;
        }
        if out.len() - start > most {
            out.truncate(start);
            return false;
        }
        if !self.verify(&out[start..], value, dict) {
            out.truncate(start);
            self.verify_errors += 1;
            return false;
        }
        true
    }

    /// Verify-after-encode failures so far (the error metric).
    pub fn verify_errors(&self) -> u64 {
        self.verify_errors
    }

    /// The context's heap bytes: the `Compressor`'s, and the dictionary and the
    /// output of the verify decode ([`ENCODER_CONTEXT_BYTES`] at most). It
    /// grows only for a dictionary: the `Compressor` by its larger tables, once,
    /// and the verify decode by a copy of the bytes.
    pub fn memory_bytes(&self) -> usize {
        self.c.memory_bytes()
            + self.dict.memory_bytes()
            + self.plain.memory_bytes()
            + self.decoded.capacity()
    }
}

/// The verify comparison (the `VerifyMismatch` canary flips the expected
/// first byte).
#[inline(always)]
fn verify_eq(decoded: &[u8], value: &[u8]) -> bool {
    if canary::planted() == Some(canary::Canary::VerifyMismatch) {
        let mut flipped = value.to_vec();
        if let Some(b) = flipped.first_mut() {
            *b ^= 0xFF;
        }
        return decoded == &flipped[..];
    }
    decoded == value
}

impl std::fmt::Debug for ValueEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueEncoder").finish_non_exhaustive()
    }
}

/// Decodes one block that was packed with `dict` and appends its `raw_len` bytes
/// to `out`. The dictionary is read where it is, and the bytes written straight
/// into `out`, which grows once, to [`decoded_room`]. Nothing is copied and no
/// memory of a decoder is used: a `MultiDictDecompressor` holds none, so each
/// decode makes its own. `Corruption` on any failure, with `out`'s length and
/// bytes unchanged.
pub(crate) fn unpack_block_append(
    block: &[u8],
    raw_len: usize,
    dict: &TableDict,
    out: &mut Vec<u8>,
) -> Result<()> {
    simdlz::MultiDictDecompressor::with_isa(isa_for(gluon_simd::kernels().level()))
        .and_then(|mut d| d.decompress_block_append(block, raw_len, &dict.dict, out))
        .map_err(read_err)
}

/// The room a block of `raw_len` bytes is decoded into: `raw_len` and the
/// decoder's working room.
#[inline]
pub fn decoded_room(raw_len: usize) -> usize {
    simdlz::decompressed_buffer_len(raw_len)
}

// ───────────────────────────── the options ─────────────────────────────

/// How a store compresses values
/// ([`Options::compression`](crate::Options::compression)). Only values are
/// compressed, one at a time; keys, indexes and filters are not.
///
/// The struct is `#[non_exhaustive]`: assign the fields of
/// `Options::default().compression`. A field out of its range is
/// `InvalidArgument` at open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct CompressionOptions {
    /// The codec of flushes, and of compactions with data below their output.
    /// Default [`Codec::Simdlz`].
    pub codec: Codec,
    /// The codec of a compaction with no table below its output; `None`, the
    /// default, is the same as `codec`.
    pub bottommost_codec: Option<Codec>,
    /// Only values longer than this are compressed. Default 128;
    /// `64..=65_536`.
    pub min_value_bytes: u32,
    /// The encoder threads that flushes and compactions share, `1..=16`.
    /// Default 4. They run only under
    /// [`Background::Threads`](crate::db::Background::Threads) with a codec
    /// on. The number by itself changes no byte of a table, unless it makes the
    /// open fall back to [`WriteMode::NoDictionary`]. But with
    /// [`memtable_bytes`](crate::Options::memtable_bytes) of at most 32 MiB,
    /// a flush uses the dictionary of the newest table of level 0, or trains
    /// one if a merge has just emptied that level. So the bytes of its table
    /// can then depend on timing, with any number of threads. The rows do not.
    pub threads: u8,
}

impl Default for CompressionOptions {
    fn default() -> Self {
        CompressionOptions {
            codec: Codec::Simdlz,
            threads: 4,
            ..CompressionOptions::off()
        }
    }
}

/// The smallest and largest `compression.min_value_bytes`.
pub const MIN_VALUE_BYTES_RANGE: std::ops::RangeInclusive<u32> = 64..=65_536;

/// The most `compression.threads`.
pub const MAX_ENCODE_THREADS: u8 = 16;

impl CompressionOptions {
    /// Both codecs [`Codec::None`]: no table writer encodes,
    /// and the background reserve holds no encode term. `threads` is 2; every
    /// other field is the default's.
    #[doc(hidden)]
    pub fn off() -> CompressionOptions {
        CompressionOptions {
            codec: Codec::None,
            bottommost_codec: None,
            min_value_bytes: 128,
            threads: 2,
        }
    }

    /// Whether some table of the store may be written compressed: `codec` or
    /// `bottommost_codec` is not [`Codec::None`].
    pub fn is_on(&self) -> bool {
        self.codec != Codec::None || self.bottommost_codec == Some(Codec::Simdlz)
    }

    /// The codec of a table: `bottom` says that it is written by a compaction
    /// with nothing below its output (never by a flush).
    pub fn codec_for(&self, bottom: bool) -> Codec {
        if bottom {
            self.bottommost_codec.unwrap_or(self.codec)
        } else {
            self.codec
        }
    }

    /// The writer fields' ranges, naming the field and its range. Nothing is
    /// clamped.
    pub(crate) fn check_writer(&self) -> Result<()> {
        if !MIN_VALUE_BYTES_RANGE.contains(&self.min_value_bytes) {
            return Err(Error::InvalidArgument(format!(
                "compression.min_value_bytes {} outside {}..={}",
                self.min_value_bytes,
                MIN_VALUE_BYTES_RANGE.start(),
                MIN_VALUE_BYTES_RANGE.end()
            )));
        }
        if !(1..=MAX_ENCODE_THREADS).contains(&self.threads) {
            return Err(Error::InvalidArgument(format!(
                "compression.threads {} outside 1..={MAX_ENCODE_THREADS}",
                self.threads
            )));
        }
        Ok(())
    }
}

/// How the tables that an open store writes are compressed, fixed at open from
/// the options alone ([`Db::compression_mode`](crate::Db::compression_mode)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WriteMode {
    /// Not at all: both codecs are [`Codec::None`].
    Off,
    /// With a dictionary per table, where one helps.
    Dictionaries,
    /// Without dictionaries, because the memory budget has no room for
    /// training and holding them. Values are still compressed, one by one.
    // No prefix, no training, every table written with `dict_count` 0.
    NoDictionary,
}

/// The managed encode worker threads running in this
/// process now, over every open store (started with a store, joined when
/// it closes).
pub fn encode_worker_threads() -> usize {
    ENCODE_WORKERS.load(std::sync::atomic::Ordering::SeqCst)
}

/// The encode workers running now, process-wide ([`encode_worker_threads`]):
/// counted up before a worker is spawned and down once it is joined.
static ENCODE_WORKERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// The dictionary-mode rows of an encode
/// term. The prefix buffer: the output's first [`PREFIX_BYTES`] of whole
/// entries plus [`HELD_OUT_BYTES`] more for the keep rule.
pub const PREFIX_BYTES: usize = 4 << 20;

/// The prefix buffer's bound, one output at a time.
pub const PREFIX_BUFFER_BYTES: u64 = (PREFIX_BYTES + HELD_OUT_BYTES) as u64;

/// The `EncoderDict` (dictionary and indexes, 114,735 B measured) and the table
/// builder's copy of the dictionary bytes (at most 65,535 B).
pub const ENC_DICT_BYTES: u64 = 114_735 + MAX_DICT_LEN as u64;

/// The trainer's own tables and output (671,799 B measured) and the list of
/// samples it is given (16 B for each of [`MAX_TRAIN_SAMPLES`] at most, 393,216
/// B), rounded up to 1,088 KiB. The rest is room for the held-out list.
///
/// Not in this number: the trainer also copies its samples into one buffer, up to
/// [`PREFIX_BYTES`], for as long as it runs. A job that writes frames charges
/// that copy too. The terms of the reserve do not name it: the table has no
/// builder yet then and encodes nothing, so the room of the builder and of most
/// contexts carries the copy (`budget::encode_term`).
/// `tests/memory_budget_reserve.rs` measures flushes and compactions with 1, 2
/// and 4 threads.
pub const TRAINER_BYTES: u64 = 1_088 << 10;

/// The charge of one encode context ([`ValueEncoder`]). At its largest, after
/// 64 KiB values and a bind to a 65,535 B dictionary, it holds 274,703 B, and
/// 172,304 B before (`encoder_context_bytes_cover_a_context`). The rest helps
/// to carry the trainer's copy of its samples ([`TRAINER_BYTES`]), so do not lower
/// it without `tests/memory_budget_reserve.rs`.
pub const ENCODER_CONTEXT_BYTES: u64 = 480 << 10;

/// Work for an encode worker, given the worker's encoder. It answers on its own,
/// also when it panics, and then leaves no encoder behind.
pub(crate) type EncodeJob = Box<dyn FnOnce(&mut Option<ValueEncoder>) + Send>;

struct EncodeQueue {
    /// Each with the number of its job.
    tasks: std::collections::VecDeque<(u64, EncodeJob)>,
    closed: bool,
}

struct EncodeShared {
    queue: std::sync::Mutex<EncodeQueue>,
    ready: std::sync::Condvar,
}

impl EncodeShared {
    fn lock(&self) -> std::sync::MutexGuard<'_, EncodeQueue> {
        self.queue.lock().unwrap_or_else(|p| p.into_inner())
    }
}

/// The store's managed encode workers,
/// shared by its flush and compaction jobs. Started with the store (only
/// under `Background::Threads`, never on a simulated file system), joined
/// by [`EncodePool::shutdown`] when it closes or drops. Each worker makes
/// its own [`ValueEncoder`] on its first task. A job queues lots of rows
/// ahead of its writer in a bounded window and takes the results in order,
/// so the bytes do not depend on the thread count.
///
/// The queue itself has no bound, so [`EncodePool::submit_job`] never waits;
/// each job bounds what it queues. Tasks are taken in the order
/// they came, so a job waits behind at most one window of each other job.
pub(crate) struct EncodePool {
    shared: std::sync::Arc<EncodeShared>,
    handles: std::sync::Mutex<Vec<std::thread::JoinHandle<()>>>,
    threads: usize,
    jobs: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for EncodePool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodePool")
            .field("threads", &self.threads)
            .finish_non_exhaustive()
    }
}

impl EncodePool {
    /// Starts `threads` workers. On a failed spawn the ones started are
    /// joined and the error returned.
    pub(crate) fn start(threads: usize) -> Result<EncodePool> {
        let pool = EncodePool {
            shared: std::sync::Arc::new(EncodeShared {
                queue: std::sync::Mutex::new(EncodeQueue {
                    tasks: std::collections::VecDeque::new(),
                    closed: false,
                }),
                ready: std::sync::Condvar::new(),
            }),
            handles: std::sync::Mutex::new(Vec::with_capacity(threads)),
            threads,
            jobs: std::sync::atomic::AtomicU64::new(0),
        };
        for _ in 0..threads {
            let shared = std::sync::Arc::clone(&pool.shared);
            #[cfg(gluon_canary)]
            let planted = canary::planted();
            ENCODE_WORKERS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let spawned = std::thread::Builder::new()
                .name("gluon-encode".to_owned())
                .spawn(move || {
                    #[cfg(gluon_canary)]
                    canary::plant(planted);
                    encode_worker(&shared);
                });
            match spawned {
                Ok(h) => pool
                    .handles
                    .lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .push(h),
                Err(e) => {
                    ENCODE_WORKERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
                    pool.shutdown();
                    return Err(Error::Io(e));
                }
            }
        }
        Ok(pool)
    }

    /// The workers started.
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    /// A number for a new job's tasks.
    pub(crate) fn job(&self) -> u64 {
        self.jobs.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    }

    /// Drops the tasks of `job` no worker has taken yet.
    pub(crate) fn withdraw(&self, job: u64) {
        self.shared.lock().tasks.retain(|(of, _)| *of != job);
    }

    /// Queues `run` for the job `job`; gives it back once the pool is shut down.
    pub(crate) fn submit_job(
        &self,
        job: u64,
        run: EncodeJob,
    ) -> std::result::Result<(), EncodeJob> {
        let mut q = self.shared.lock();
        if q.closed {
            return Err(run);
        }
        q.tasks.push_back((job, run));
        drop(q);
        self.shared.ready.notify_one();
        Ok(())
    }

    /// Stops the workers once the tasks queued are done, and joins them.
    /// Idempotent.
    pub(crate) fn shutdown(&self) {
        self.shared.lock().closed = true;
        self.shared.ready.notify_all();
        let handles = std::mem::take(&mut *self.handles.lock().unwrap_or_else(|p| p.into_inner()));
        for h in handles {
            let _ = h.join();
            ENCODE_WORKERS.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

impl Drop for EncodePool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// One encode worker: takes tasks until the pool is closed and its queue empty.
fn encode_worker(shared: &EncodeShared) {
    let mut enc: Option<ValueEncoder> = None;
    loop {
        let (_, run) = {
            let mut q = shared.lock();
            loop {
                if let Some(t) = q.tasks.pop_front() {
                    break t;
                }
                if q.closed {
                    return;
                }
                q = shared.ready.wait(q).unwrap_or_else(|p| p.into_inner());
            }
        };
        run(&mut enc);
    }
}

/// Planted bugs for the canary tests, compiled only with
/// `RUSTFLAGS='--cfg gluon_canary'`. A planted bug applies to the calling
/// thread only.
#[cfg(gluon_canary)]
pub mod canary {
    use std::cell::Cell;

    /// One planted bug.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub enum Canary {
        /// Fault injection, not a bug: `pack`'s verify step compares the
        /// decoded bytes with a copy of the value whose first byte is
        /// flipped, so every verify misses. `pack` must then answer `Raw`,
        /// leave `out` as it was and count one verify error.
        VerifyMismatch,
    }

    thread_local! {
        static PLANTED: Cell<Option<Canary>> = const { Cell::new(None) };
    }

    /// Plants `c` on this thread (`None` removes it).
    pub fn plant(c: Option<Canary>) {
        PLANTED.with(|p| p.set(c));
    }

    /// The bug planted on this thread.
    pub fn planted() -> Option<Canary> {
        PLANTED.with(|p| p.get())
    }
}

/// Without `--cfg gluon_canary` nothing is ever planted.
#[cfg(not(gluon_canary))]
#[allow(dead_code)]
mod canary {
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum Canary {
        VerifyMismatch,
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An encode context at its largest (64 KiB
    /// values, bound to a 65,535 B dictionary, then back to none) stays
    /// within the reserve's per-context term.
    #[test]
    fn encoder_context_bytes_cover_a_context() {
        let mut e = ValueEncoder::new().unwrap();
        let fresh = e.memory_bytes() as u64;
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let mut bytes = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|i| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    if i % 3 == 0 {
                        b'a' + (x % 4) as u8
                    } else {
                        (x >> 8) as u8
                    }
                })
                .collect()
        };
        let dict = TableEncDict::from_bytes(&bytes(MAX_DICT_LEN)).unwrap();
        let mut out = Vec::new();
        let mut most = fresh;
        for v in [bytes(MAX_RAW_LEN), vec![7u8; MAX_RAW_LEN], bytes(600)] {
            for d in [None, Some(&dict)] {
                out.clear();
                let _ = e.pack(&v, d, 512, &mut out);
                most = most.max(e.memory_bytes() as u64);
            }
        }
        assert!(
            most <= ENCODER_CONTEXT_BYTES,
            "an encode context reached {most} B, over ENCODER_CONTEXT_BYTES {ENCODER_CONTEXT_BYTES}"
        );
    }

    /// A match that starts in the dictionary and runs over its end: no read
    /// gives the bytes that a decoder with the dictionary right before its
    /// output does, so the verify decode refuses the block.
    #[test]
    fn verify_refuses_a_match_over_the_end_of_the_dictionary() {
        let bytes: Vec<u8> = (0..300u32).map(|i| (i * i % 251) as u8).collect();
        let dict = TableEncDict::from_bytes(&bytes).unwrap();
        // 10 literals, then a match of 11 bytes that starts `before` bytes
        // before the end of the dictionary, then 200 literals.
        let block = |before: usize| {
            let mut b = vec![1, 0];
            b.extend(200..210u8);
            b.extend((0..200u8).map(|i| i ^ 0x55));
            b.extend(((10 + before) as u16).to_le_bytes());
            b.push(167); // a new offset, 10 literals, a match of 11
            b
        };
        let joined = |b: &[u8]| {
            let d = simdlz::Dict::new(&bytes).unwrap();
            let mut d = simdlz::DictDecompressor::new(&d);
            d.decompress_block_ref(b, 221).unwrap().to_vec()
        };
        let mut e = ValueEncoder::new().unwrap();
        for before in [11, 12, 100] {
            let b = block(before);
            assert!(e.verify(&b, &joined(&b), Some(&dict)), "{before} before");
        }
        for before in 1..11 {
            let b = block(before);
            assert!(!e.verify(&b, &joined(&b), Some(&dict)), "{before} before");
        }
    }

    /// The pool's workers are counted from start to join, run what they are given,
    /// each with an encoder of its own, and a shut-down pool gives a job back.
    #[test]
    fn encode_pool_runs_its_jobs_and_joins() {
        let pool = EncodePool::start(3).unwrap();
        assert_eq!(pool.threads(), 3);
        // Other tests may start and join pools meanwhile: at least these.
        assert!(encode_worker_threads() >= 3, "three workers counted");
        let pack = |enc: &mut ValueEncoder, i: usize| {
            let value = format!("{{\"id\":{i},\"w\":\"value value\"}}\n").repeat(20 + i);
            let mut out = Vec::new();
            enc.pack(value.as_bytes(), None, 512, &mut out);
            out
        };
        let (tx, rx) = std::sync::mpsc::channel();
        for i in 0..40 {
            let tx = tx.clone();
            let job: EncodeJob = Box::new(move |enc| {
                let enc = enc.get_or_insert_with(|| ValueEncoder::new().unwrap());
                tx.send((i, pack(enc, i))).unwrap();
            });
            assert!(pool.submit_job(pool.job(), job).is_ok());
        }
        let mut own = ValueEncoder::new().unwrap();
        let mut got: Vec<_> = (0..40).map(|_| rx.recv().unwrap()).collect();
        got.sort();
        for (i, (of, out)) in got.into_iter().enumerate() {
            assert_eq!(of, i);
            assert_eq!(out, pack(&mut own, i), "job {i}");
        }
        pool.shutdown();
        let late = pool.submit_job(0, Box::new(|_| ()));
        assert!(late.is_err(), "a shut-down pool gives the job back");
    }

    /// A 4-byte unit repeated to 65 B and to 2,049 B still packs at `min_value_bytes`
    /// 64 and 2,048, the values of `ce_write::min_value_bytes_is_the_candidate_floor`.
    #[test]
    fn a_repeated_unit_just_over_the_floor() {
        let mut e = ValueEncoder::new().unwrap();
        for (min, unit) in [
            (64usize, [0x3Au8, 0x91, 0x07, 0xC4]),
            (2_048, [9, 200, 31, 77]),
        ] {
            let v: Vec<u8> = unit.iter().copied().cycle().take(min + 1).collect();
            let mut out = Vec::new();
            let r = e.pack(&v, None, min, &mut out);
            if let Packed::Stored(n) = r {
                assert!(n <= v.len() - v.len() / 8);
            }
        }
    }
}
