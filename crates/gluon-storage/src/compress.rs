//! The value-compression adapter: the only module of Gluon that names
//! `simdlz`.
//!
//! - [`Codec`]: the codec ids (0 none, 4 simdlz; 1 retired, 2 and 3 reserved).
//! - [`ValueEncoder::pack`] packs one value. It appends `varint(raw_len)` and
//!   one simdlz block to the caller's buffer, keeps it only if `stored <=
//!   raw - raw / 8` and the verify decode gives the value back, and otherwise
//!   truncates the buffer back and answers [`Packed::Raw`]. It returns the
//!   stored length and never places the value: the builder does.
//! - [`ValueDecoder::unpack_into`] and [`ValueDecoder::unpack_ref`]: F6 on
//!   the varint ([`parse_raw_len`]), then one block decode of exactly
//!   `raw_len` bytes (F7 and F9 are simdlz's checks).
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
use crate::key::{Kind, MAX_KEY_LEN, Seq};

/// Largest raw length of a packed value (F6; `simdlz::MAX_BLOCK_SIZE`).
pub const MAX_RAW_LEN: usize = 65_536;

/// Largest dictionary in bytes (`simdlz::MAX_DICT_SIZE`; F13's `len`).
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

const _: () = assert!(MAX_RAW_LEN == simdlz::MAX_BLOCK_SIZE);
const _: () = assert!(MAX_DICT_LEN == simdlz::MAX_DICT_SIZE);

/// How values are compressed ([`CompressionOptions::codec`]). The discriminant
/// is the codec byte of a key page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    /// Values stored raw.
    None = 0,
    /// Compressed with simdlz, an LZ4-class block codec.
    // A byte names one bitstream for ever: 1 was the block format of
    // pre-release builds.
    Simdlz = 4,
}

impl Codec {
    /// Parses the codec byte of a key page: 0 and 4; every other byte is
    /// `Corruption`.
    // 1 is retired, 2 and 3 are reserved.
    #[doc(hidden)]
    pub fn from_byte(b: u8) -> Result<Codec> {
        match b {
            0 => Ok(Codec::None),
            4 => Ok(Codec::Simdlz),
            1..=3 => Err(Error::corruption(format!("reserved codec byte {b}"))),
            _ => Err(Error::corruption(format!("unknown codec byte {b}"))),
        }
    }
}

/// The `simdlz::Isa` that runs a Gluon SIMD level (`GLUON_SIMD` → `Isa`). A
/// pure mapping: availability is checked by the constructors.
///
/// `SimdLevel::Avx512` maps to `Isa::Avx2`, the highest simdlz level at or
/// below it (simdlz has no AVX-512 level; an AVX-512 CPU runs AVX2).
pub fn isa_for(level: SimdLevel) -> Result<simdlz::Isa> {
    Ok(match level {
        SimdLevel::Scalar => simdlz::Isa::Scalar,
        SimdLevel::Neon => simdlz::Isa::Neon,
        SimdLevel::Sse42 => simdlz::Isa::Sse42,
        SimdLevel::Avx2 | SimdLevel::Avx512 => simdlz::Isa::Avx2,
    })
}

/// The ISA of `level` for a constructor: `InvalidArgument` when this CPU
/// cannot run the level.
fn context_isa(level: SimdLevel) -> Result<simdlz::Isa> {
    if !level.is_available() {
        return Err(Error::InvalidArgument(format!(
            "SIMD level {level} is not available on this CPU"
        )));
    }
    let isa = isa_for(level)?;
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

/// F6, before any simdlz call: reads the canonical LEB128 `raw_len` at the
/// start of a packed value's stored bytes and checks it is in
/// `2..=65,536` and greater than `stored.len()`. Returns `(raw_len,
/// varint_len)`; the block is `stored[varint_len..]`. `Corruption` for
/// anything else.
///
/// 65,536 needs 3 LEB128 bytes, so a varint that has not ended by its third
/// byte is rejected without reading further (it is either over 65,536 or
/// non-canonical).
#[inline]
pub fn parse_raw_len(stored: &[u8]) -> Result<(usize, usize)> {
    let mut v: usize = 0;
    let mut i = 0usize;
    loop {
        let Some(&b) = stored.get(i) else {
            return Err(Error::corruption("packed value: truncated raw_len"));
        };
        v |= usize::from(b & 0x7F) << (7 * i);
        i += 1;
        if b & 0x80 == 0 {
            if i > 1 && b == 0 {
                return Err(Error::corruption("packed value: non-canonical raw_len"));
            }
            break;
        }
        if i == 3 {
            return Err(Error::corruption("packed value: raw_len over 65,536"));
        }
    }
    if !(2..=MAX_RAW_LEN).contains(&v) {
        return Err(Error::corruption(format!(
            "packed value: raw_len {v} outside 2..=65,536"
        )));
    }
    if v <= stored.len() {
        return Err(Error::corruption(format!(
            "packed value: raw_len {v} not greater than its {} stored bytes",
            stored.len()
        )));
    }
    Ok((v, i))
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

/// The dictionary the verify context is bound to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Bound {
    /// No dictionary (slot 0).
    None,
    /// A dictionary, by `(dict_id, length)`.
    Dict(u64, usize),
}

/// One per encode thread: a `simdlz::Compressor` and the verify
/// `simdlz::DictDecompressor`, both after `reserve(CONTEXT_RESERVE)`.
pub struct ValueEncoder {
    c: simdlz::Compressor,
    verify: simdlz::DictDecompressor,
    /// What `verify` is bound to (`None`: unknown); rebound (one copy of
    /// the dictionary) only when `pack` is given another one.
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
        let mut verify = simdlz::DictDecompressor::with_isa(&TableDict::none().dict, isa)
            .map_err(|e| ctx_err("verify decompressor", e))?;
        verify
            .reserve(CONTEXT_RESERVE)
            .map_err(|e| ctx_err("verify decompressor", e))?;
        Ok(ValueEncoder {
            c,
            verify,
            bound: Some(Bound::None),
            verify_errors: 0,
        })
    }

    /// The context's instruction set.
    pub fn isa(&self) -> simdlz::Isa {
        self.c.isa()
    }

    /// Binds the verify context to `dict` unless it already is. `false`
    /// if it could not be bound (the verify then counts as a miss).
    #[inline]
    fn bind_verify(&mut self, dict: Option<&TableEncDict>) -> bool {
        let want = match dict {
            Some(d) => Bound::Dict(d.id, d.as_bytes().len()),
            None => Bound::None,
        };
        self.bound == Some(want) || self.rebind_verify(dict, want)
    }

    #[cold]
    #[inline(never)]
    fn rebind_verify(&mut self, dict: Option<&TableEncDict>, want: Bound) -> bool {
        let bytes = dict.map_or(&[][..], |d| d.as_bytes());
        match simdlz::Dict::new(bytes) {
            Ok(d) => {
                self.verify.rebind(&d);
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
    /// <= raw - raw / 8` and the verify decode (`decompress_block_ref`) equals
    /// `value`. On a miss `out` is truncated back to where it was (never
    /// cleared) and the answer is [`Packed::Raw`]; a verify miss or a simdlz
    /// error also counts one [`ValueEncoder::verify_errors`].
    ///
    /// A value under 2 B or over 65,536 B (F6's range) is always Raw.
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
        if self
            .c
            .compress_block_append(value, dict.map(|d| &d.enc), out)
            .is_err()
        {
            out.truncate(start);
            self.verify_errors += 1;
            return Packed::Raw;
        }
        let stored = out.len() - start;
        // The 12.5% gate; `stored < n` (F6) follows from it for n >= 8, but is
        // cheap to state. It also drops simdlz's raw blocks (`n` bytes).
        if stored > n - n / 8 || stored >= n {
            out.truncate(start);
            return Packed::Raw;
        }
        let ok = self.bind_verify(dict)
            && match self.verify.decompress_block_ref(&out[start + vlen..], n) {
                Ok(decoded) => verify_eq(decoded, value),
                Err(_) => false,
            };
        if !ok {
            out.truncate(start);
            self.verify_errors += 1;
            return Packed::Raw;
        }
        Packed::Stored(stored)
    }

    /// Verify-after-encode failures so far (the error metric).
    pub fn verify_errors(&self) -> u64 {
        self.verify_errors
    }

    /// The context's heap bytes, the `Compressor`'s and the verify
    /// `DictDecompressor`'s `memory_bytes()`. Both reserve `CONTEXT_RESERVE`
    /// at construction; each grows again only for a dictionary longer than any
    /// before, which it copies ([`ENCODER_CONTEXT_BYTES`] at most).
    pub fn memory_bytes(&self) -> usize {
        self.c.memory_bytes() + self.verify.memory_bytes()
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

/// A decoder context bound to one dictionary (the pool holds N of them): a
/// `simdlz::DictDecompressor` after `reserve(CONTEXT_RESERVE)`.
pub struct ValueDecoder {
    d: simdlz::DictDecompressor,
    /// The bound dictionary is empty (slot 0): `unpack_into` then decodes
    /// straight into a padded `out` (simdlz's full-speed slice path).
    no_dict: bool,
}

impl ValueDecoder {
    /// A context at the process's level, bound to `dict`.
    pub fn new(dict: &TableDict) -> Result<ValueDecoder> {
        ValueDecoder::with_level(dict, gluon_simd::kernels().level())
    }

    /// A context at `level`, bound to `dict`; `Err` when this CPU cannot
    /// run the level.
    pub fn with_level(dict: &TableDict, level: SimdLevel) -> Result<ValueDecoder> {
        let isa = context_isa(level)?;
        let mut d = simdlz::DictDecompressor::with_isa(&dict.dict, isa)
            .map_err(|e| ctx_err("decompressor", e))?;
        d.reserve(CONTEXT_RESERVE)
            .map_err(|e| ctx_err("decompressor", e))?;
        Ok(ValueDecoder {
            d,
            no_dict: dict.as_bytes().is_empty(),
        })
    }

    /// A pool (or repair) context at `level`: bound to a 65,535-byte
    /// (zero) dictionary after `reserve(CONTEXT_RESERVE)`, so its buffer
    /// holds the largest dictionary and the largest block from the start
    /// and no rebind or decode grows it ([`DECODER_CONTEXT_BYTES`]).
    pub(crate) fn fixed(level: SimdLevel) -> Result<ValueDecoder> {
        let isa = context_isa(level)?;
        let room = simdlz::Dict::new(&[0u8; MAX_DICT_LEN])
            .map_err(|e| ctx_err("decoder pool dictionary", e))?;
        let mut d = simdlz::DictDecompressor::with_isa(&room, isa)
            .map_err(|e| ctx_err("decoder pool", e))?;
        d.reserve(CONTEXT_RESERVE)
            .map_err(|e| ctx_err("decoder pool", e))?;
        Ok(ValueDecoder { d, no_dict: false })
    }

    /// [`ValueDecoder::unpack_ref`] with the rule a failure
    /// breaks: F6 on the varint; F9 for simdlz's `BadHeader` (under 3
    /// bytes) and `Unsupported` (an op count of 0), where the block's start is
    /// not one it reads; F7 for any other decoder error.
    pub(crate) fn unpack_ruled(
        &mut self,
        stored: &[u8],
    ) -> std::result::Result<&[u8], DecodeFault> {
        let (raw_len, at) = if canary::planted() == Some(canary::Canary::SkipF6) {
            lenient_raw_len(stored)
        } else {
            parse_raw_len(stored).map_err(|_| DecodeFault::F6)?
        };
        self.d
            .decompress_block_ref(&stored[at.min(stored.len())..], raw_len)
            .map_err(|e| match e {
                simdlz::Error::BadHeader | simdlz::Error::Unsupported => DecodeFault::F9,
                _ => DecodeFault::F7,
            })
    }

    /// The context's instruction set.
    pub fn isa(&self) -> simdlz::Isa {
        self.d.isa()
    }

    /// The context's heap bytes, its `DictDecompressor`'s `memory_bytes()`,
    /// fixed from construction (it reserves `CONTEXT_RESERVE` there).
    pub fn memory_bytes(&self) -> usize {
        self.d.memory_bytes()
    }

    /// Binds the context to another dictionary (one copy of it).
    pub fn rebind(&mut self, dict: &TableDict) {
        if canary::planted() == Some(canary::Canary::RebindPanics) {
            panic!("planted: a panic inside the decoder context's rebind");
        }
        self.d.rebind(&dict.dict);
        self.no_dict = dict.as_bytes().is_empty();
    }

    /// F6 ([`parse_raw_len`]), then one block decode of exactly `raw_len`
    /// bytes into `out`. `Corruption` on any failure.
    ///
    /// `out` is **replaced**: it is cleared, then holds exactly the decoded
    /// value (its capacity is reused; no allocation once it has held
    /// `raw_len` plus the decoder's working room). On error `out` is empty.
    pub fn unpack_into(&mut self, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        out.clear();
        if canary::planted() == Some(canary::Canary::SkipF6) {
            let (raw_len, at) = lenient_raw_len(stored);
            let v = self
                .d
                .decompress_block_ref(&stored[at..], raw_len)
                .map_err(read_err)?;
            out.extend_from_slice(v);
            return Ok(());
        }
        let (raw_len, at) = parse_raw_len(stored)?;
        if !self.no_dict {
            // With a dictionary the decode runs in the context's buffer; the
            // value is copied out once, with no zero-fill of `out` first.
            let v = self
                .d
                .decompress_block_ref(&stored[at..], raw_len)
                .map_err(read_err)?;
            out.extend_from_slice(v);
            return Ok(());
        }
        // Without a dictionary a padded destination takes simdlz's
        // full-speed path.
        out.resize(simdlz::decompressed_buffer_len(raw_len), 0);
        match self.d.decompress_block_into(&stored[at..], raw_len, out) {
            Ok(_) => {
                out.truncate(raw_len);
                Ok(())
            }
            Err(e) => {
                out.clear();
                Err(read_err(e))
            }
        }
    }

    /// As [`ValueDecoder::unpack_into`], lending the decoded value from the
    /// context's own buffer (zero-copy: verify, fsck, compaction).
    pub fn unpack_ref(&mut self, stored: &[u8]) -> Result<&[u8]> {
        let (raw_len, at) = if canary::planted() == Some(canary::Canary::SkipF6) {
            lenient_raw_len(stored)
        } else {
            parse_raw_len(stored)?
        };
        self.d
            .decompress_block_ref(&stored[at..], raw_len)
            .map_err(read_err)
    }
}

/// A
/// slot-0 (no dictionary) decoder, a `simdlz::Decompressor` after
/// `reserve(CONTEXT_RESERVE)`, which appends a block straight into the
/// result (`decompress_block_append`: no zero-fill of the result, no copy
/// out of a context buffer). Reader-held: its holder charges
/// [`ZeroDecoder::memory_bytes`], fixed from construction.
pub struct ZeroDecoder {
    d: simdlz::Decompressor,
}

impl ZeroDecoder {
    /// A decoder at the process's level.
    pub fn new() -> Result<ZeroDecoder> {
        let isa = context_isa(gluon_simd::kernels().level())?;
        let mut d = simdlz::Decompressor::with_isa(isa).map_err(|e| ctx_err("decompressor", e))?;
        d.reserve(CONTEXT_RESERVE)
            .map_err(|e| ctx_err("decompressor", e))?;
        Ok(ZeroDecoder { d })
    }

    /// Heap bytes held (the decoder's working room).
    pub fn memory_bytes(&self) -> usize {
        self.d.memory_bytes()
    }

    /// F6 ([`parse_raw_len`]), then one block decode of exactly `raw_len`
    /// bytes appended to `out`, which grows once to `raw_len` plus the
    /// decoder's room past it (`decompressed_buffer_len`). `Corruption` on
    /// any failure, with `out`'s length and bytes unchanged.
    pub fn unpack_append(&mut self, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let (raw_len, at) = if canary::planted() == Some(canary::Canary::SkipF6) {
            lenient_raw_len(stored)
        } else {
            parse_raw_len(stored)?
        };
        self.d
            .decompress_block_append(&stored[at.min(stored.len())..], raw_len, out)
            .map_err(read_err)
    }
}

impl std::fmt::Debug for ZeroDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroDecoder").finish_non_exhaustive()
    }
}

/// The room a packed value of `raw_len` bytes is
/// decoded into (`raw_len` plus the slot-0 decoder's working room).
#[inline]
pub fn decoded_room(raw_len: usize) -> usize {
    simdlz::decompressed_buffer_len(raw_len)
}

/// The `SkipF6` canary's varint read: no canonical, range or length check
/// (at most 10 bytes, wrapping; never panics). A missing varint reads as 0.
#[cfg_attr(not(gluon_canary), allow(dead_code))]
fn lenient_raw_len(stored: &[u8]) -> (usize, usize) {
    let mut v: u64 = 0;
    let mut i = 0usize;
    while let Some(&b) = stored.get(i) {
        if i < 10 {
            v |= u64::from(b & 0x7F).wrapping_shl(7 * i as u32);
        }
        i += 1;
        if b & 0x80 == 0 || i == 10 {
            break;
        }
    }
    (usize::try_from(v).unwrap_or(usize::MAX), i)
}

impl std::fmt::Debug for ValueDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueDecoder").finish_non_exhaustive()
    }
}

// ───────────────────────────── the decoder pool ─────────────────────────────

/// The bytes one pool
/// context is charged at, fixed from its creation: a `DictDecompressor`
/// after `reserve(CONTEXT_RESERVE)` with room for a 65,535 B dictionary
/// (the `simdlz_smoke` figure for simdlz 5408990). A rebind never grows a
/// context past it, so the pool's charge is `N × DECODER_CONTEXT_BYTES`
/// for its whole life.
pub const DECODER_CONTEXT_BYTES: usize = 131_391;

/// The largest `compression.decoder_contexts`.
pub const MAX_DECODER_CONTEXTS: u8 = 64;

/// The default `compression.decoder_contexts`: 8, one context per
/// reader at the 8-reader bench cell, charged as every N is (`8 ×
/// DECODER_CONTEXT_BYTES`).
pub const DEFAULT_DECODER_CONTEXTS: u8 = 8;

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
    /// How many decoders the store's pool holds, `1..=64`. Default 8. Each
    /// read of a compressed value borrows one, and waits if none is free. The
    /// pool is created and charged at every open, whatever the codec.
    pub decoder_contexts: u8,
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
    /// on. The number changes no byte on disk, unless it makes the open fall
    /// back to [`WriteMode::NoDictionary`].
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
            decoder_contexts: DEFAULT_DECODER_CONTEXTS,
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

/// The bytes the prefix buffer counts per entry besides its key and value (its
/// header in the buffer), so the buffer is bounded whatever the entry sizes.
/// The same per-entry estimate as a compaction's cut
/// (`compaction::ENTRY_OVERHEAD`).
pub const PREFIX_ENTRY_OVERHEAD: usize = 16;

/// The `EncoderDict` (dictionary and indexes, 114,703 B measured) and the table
/// builder's copy of the dictionary bytes (at most 65,535 B).
pub const ENC_DICT_BYTES: u64 = 114_703 + MAX_DICT_LEN as u64;

/// The trainer's own tables and output (671,799 B measured) and the list of
/// samples it is given (16 B for each of [`MAX_TRAIN_SAMPLES`] at most, 393,216
/// B), rounded up to 1,088 KiB. The rest is room for the held-out list.
///
/// Not counted: the trainer also copies its samples into one buffer, up to
/// [`PREFIX_BYTES`], for as long as it runs. No value of the table is encoded
/// yet then, so the encode windows and the output buffer are empty and most
/// encode contexts unused: that slack of the job's term carries the copy.
/// The slack shrinks with `compression.threads`, so with dictionaries the term
/// holds the contexts and windows of at least 2 threads, also for a job with
/// one thread and for a repair, which has none (`budget::encode_term`).
/// `tests/memory_budget_reserve.rs` measures flushes and compactions with 1, 2
/// and 4 threads, and a repair.
pub const TRAINER_BYTES: u64 = 1_088 << 10;

/// One encode context ([`ValueEncoder`]: its `Compressor` and verify
/// `DictDecompressor`) at its largest: after 64 KiB values and a bind to a
/// 65,535 B dictionary. Measured 239,560 B fresh and 473,030 B at most
/// (`encoder_context_bytes_cover_a_context`, NEON); rounded up to 480 KiB.
pub const ENCODER_CONTEXT_BYTES: u64 = 480 << 10;

/// The encode-ahead window of one encode thread: the raw bytes (keys and
/// values) a job may have queued for the workers per thread, in batches of
/// [`ENCODE_BATCH_BYTES`].
pub const ENCODE_WINDOW_BYTES: usize = 256 << 10;

/// What one encode thread's window can hold at once: [`ENCODE_WINDOW_BYTES`] of
/// batches, each with room for its entries, their results (each at most its
/// value plus the encoder's room) and its list of entries. The term is three
/// windows and two entries of a 64 KiB value and a 1 KiB key, more than the
/// batches take (checked at compile time beside [`EncodeBatch`]).
pub const ENCODE_WINDOW_TERM: u64 = 3 * ENCODE_WINDOW_BYTES as u64 + 2 * (72 << 10);

/// One job's own encode output buffer (a 64 KiB value's stored bytes and the
/// encoder's room), and its decision's scratch.
pub const ENCODE_SCRATCH_BYTES: u64 = 160 << 10;

/// The raw bytes (keys and values) of one [`EncodeBatch`]. Handing a task to a
/// worker costs a lock, a wake-up and a reply, several times the encode of a
/// value of a few hundred bytes, so one task carries many values.
pub(crate) const ENCODE_BATCH_BYTES: usize = 64 << 10;

/// The most entries of one [`EncodeBatch`].
const ENCODE_BATCH_ITEMS: usize = 512;

/// The most batches a job with `threads` workers holds at once: queued, with a
/// worker, encoded, being filled or spare.
pub(crate) const fn window_batches(threads: usize) -> usize {
    let threads = if threads == 0 { 1 } else { threads };
    threads * (ENCODE_WINDOW_BYTES / ENCODE_BATCH_BYTES)
}

const _: () = assert!(
    (window_batches(1) * EncodeBatch::HELD) as u64 <= ENCODE_WINDOW_TERM,
    "a thread's batches fit its window's term"
);

/// One entry of an [`EncodeBatch`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct BatchItem {
    pub(crate) seq: Seq,
    pub(crate) original: Seq,
    vlen: u32,
    /// The length of its result in `out`; 0: none, the value stays raw.
    stored: u32,
    klen: u16,
    pub(crate) kind: Kind,
    /// Whether the workers encode it.
    pub(crate) candidate: bool,
}

/// A run of consecutive entries and their encodes. It goes to a worker and
/// back whole, and is then filled again.
///
/// Its three buffers are allocated at their largest size when it is made, and
/// nothing it takes makes them grow: a batch holds [`EncodeBatch::HELD`] bytes
/// for as long as it lives.
#[derive(Debug)]
pub(crate) struct EncodeBatch {
    /// Each entry's key, then its value, in order.
    buf: Vec<u8>,
    items: Vec<BatchItem>,
    /// The results, in order.
    out: Vec<u8>,
}

impl EncodeBatch {
    /// The largest entry (key and value) a batch takes: a 64 KiB value under
    /// the longest key.
    pub(crate) const MAX_ENTRY: usize = MAX_RAW_LEN + MAX_KEY_LEN;

    /// What `out` needs. A result kept is shorter than its value, so the ones
    /// before a value take at most their values' bytes; the value being
    /// encoded takes its length's varint (3 B), its bytes and the encoder's
    /// room.
    const OUT: usize = simdlz::compressed_buffer_len(EncodeBatch::MAX_ENTRY) + 3;

    /// The bytes a batch holds.
    pub(crate) const HELD: usize = EncodeBatch::MAX_ENTRY
        + EncodeBatch::OUT
        + ENCODE_BATCH_ITEMS * size_of::<BatchItem>()
        + size_of::<EncodeBatch>();

    pub(crate) fn new() -> EncodeBatch {
        EncodeBatch {
            buf: Vec::with_capacity(EncodeBatch::MAX_ENTRY),
            items: Vec::with_capacity(ENCODE_BATCH_ITEMS),
            out: Vec::with_capacity(EncodeBatch::OUT),
        }
    }

    /// Whether an entry of `n` bytes (key and value) still goes in. An empty
    /// batch takes any entry up to [`EncodeBatch::MAX_ENTRY`]: one that is
    /// larger than [`ENCODE_BATCH_BYTES`] is a batch of its own.
    pub(crate) fn takes(&self, n: usize) -> bool {
        self.items.is_empty() && n <= EncodeBatch::MAX_ENTRY
            || self.items.len() < ENCODE_BATCH_ITEMS && self.buf.len() + n <= ENCODE_BATCH_BYTES
    }

    /// Adds an entry the batch [`takes`](EncodeBatch::takes).
    pub(crate) fn push(
        &mut self,
        key: &[u8],
        seq: Seq,
        original: Seq,
        kind: Kind,
        value: &[u8],
        candidate: bool,
    ) {
        debug_assert!(self.takes(key.len() + value.len()));
        self.buf.extend_from_slice(key);
        self.buf.extend_from_slice(value);
        self.items.push(BatchItem {
            seq,
            original,
            // Both fit: `takes` bounds the entry by `MAX_ENTRY`, and a key is
            // at most `MAX_KEY_LEN`.
            vlen: value.len() as u32,
            stored: 0,
            klen: key.len() as u16,
            kind,
            candidate,
        });
    }

    /// Encodes the candidates, in order, with `enc` (made on first use).
    pub(crate) fn encode(
        &mut self,
        enc: &mut Option<ValueEncoder>,
        dict: Option<&TableEncDict>,
        min_value_bytes: usize,
    ) -> Result<()> {
        let enc = match enc {
            Some(e) => e,
            None => enc.insert(ValueEncoder::new()?),
        };
        self.out.clear();
        let mut at = 0usize;
        for it in &mut self.items {
            let value = at + usize::from(it.klen);
            at = value + it.vlen as usize;
            it.stored = 0;
            if it.candidate
                && let Packed::Stored(n) =
                    enc.pack(&self.buf[value..at], dict, min_value_bytes, &mut self.out)
            {
                it.stored = n as u32;
            }
        }
        Ok(())
    }

    /// The entries, in order: each with its key, its value and, if it packed,
    /// its result.
    pub(crate) fn entries(&self) -> impl Iterator<Item = BatchEntry<'_>> {
        let (mut buf, mut out) = (&self.buf[..], &self.out[..]);
        self.items.iter().map(move |it| {
            let (key, value, stored);
            (key, buf) = buf.split_at(usize::from(it.klen));
            (value, buf) = buf.split_at(it.vlen as usize);
            (stored, out) = out.split_at(it.stored as usize);
            BatchEntry {
                item: *it,
                key,
                value,
                stored: (it.stored > 0).then_some(stored),
            }
        })
    }

    /// Empties the batch; its buffers stay.
    pub(crate) fn clear(&mut self) {
        self.buf.clear();
        self.items.clear();
        self.out.clear();
    }

    /// Makes [`EncodeBatch::encode`] panic at its middle entry.
    #[cfg(test)]
    fn damage(&mut self) {
        let mid = self.items.len() / 2;
        self.items[mid].vlen = u32::MAX;
        self.items[mid].candidate = true;
    }

    /// The bytes held now, by capacity ([`EncodeBatch::HELD`], always).
    #[cfg(test)]
    pub(crate) fn held(&self) -> usize {
        self.buf.capacity()
            + self.out.capacity()
            + self.items.capacity() * size_of::<BatchItem>()
            + size_of::<EncodeBatch>()
    }
}

/// One entry of an [`EncodeBatch`], borrowed.
pub(crate) struct BatchEntry<'a> {
    pub(crate) item: BatchItem,
    pub(crate) key: &'a [u8],
    pub(crate) value: &'a [u8],
    /// The value's encode; `None`: raw, or no candidate.
    pub(crate) stored: Option<&'a [u8]>,
}

/// One batch for an encode worker. The batch travels to the worker and back
/// ([`EncodeDone::batch`]), so a job holds one copy of its entries.
pub(crate) struct EncodeTask {
    /// The job's number ([`EncodePool::job`]).
    pub(crate) job: u64,
    pub(crate) ticket: u64,
    pub(crate) batch: EncodeBatch,
    pub(crate) dict: Option<std::sync::Arc<TableEncDict>>,
    pub(crate) min_value_bytes: usize,
    pub(crate) reply: std::sync::mpsc::Sender<EncodeDone>,
}

/// What an encode worker did with an [`EncodeTask`].
pub(crate) struct EncodeDone {
    pub(crate) ticket: u64,
    pub(crate) batch: EncodeBatch,
    /// `Err` when the worker could not make its encoder, or panicked: the
    /// batch's results are then not to be used.
    pub(crate) result: Result<()>,
}

/// Encodes `value` with `enc` (made on first use) into a new buffer.
pub(crate) fn encode_one(
    enc: &mut Option<ValueEncoder>,
    value: &[u8],
    dict: Option<&TableEncDict>,
    min_value_bytes: usize,
) -> Result<Option<Vec<u8>>> {
    if value.len() <= min_value_bytes || value.len() > MAX_RAW_LEN {
        return Ok(None);
    }
    if enc.is_none() {
        *enc = Some(ValueEncoder::new()?);
    }
    let Some(e) = enc.as_mut() else {
        return Ok(None);
    };
    let mut out = Vec::new();
    Ok(match e.pack(value, dict, min_value_bytes, &mut out) {
        Packed::Stored(_) => Some(out),
        Packed::Raw => None,
    })
}

struct EncodeQueue {
    tasks: std::collections::VecDeque<EncodeTask>,
    closed: bool,
}

struct EncodeShared {
    queue: std::sync::Mutex<EncodeQueue>,
    ready: std::sync::Condvar,
    /// What goes wrong with the next task a worker takes.
    #[cfg(test)]
    fault: std::sync::Mutex<Option<EncodeFault>>,
}

/// A fault a test plants in an encode worker ([`EncodePool::plant`]).
#[cfg(test)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EncodeFault {
    /// The worker panics in the middle of the batch.
    Panic,
    /// The worker cannot make its encoder.
    NoEncoder,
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
/// its own [`ValueEncoder`] on its first task. A job queues batches of entries
/// ahead of its builder in a bounded window and takes the results in entry
/// order, so the bytes do not depend on the thread count.
///
/// The queue itself has no bound, so [`EncodePool::submit`] never waits; each
/// job bounds what it queues ([`window_batches`]). Tasks are taken in the order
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
                #[cfg(test)]
                fault: std::sync::Mutex::new(None),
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
        self.shared.lock().tasks.retain(|t| t.job != job);
    }

    /// Queues `task`; gives it back once the pool is shut down (the caller
    /// encodes it itself).
    pub(crate) fn submit(&self, task: EncodeTask) -> std::result::Result<(), EncodeTask> {
        let mut q = self.shared.lock();
        if q.closed {
            return Err(task);
        }
        q.tasks.push_back(task);
        drop(q);
        self.shared.ready.notify_one();
        Ok(())
    }

    /// The next task a worker takes meets `fault`.
    #[cfg(test)]
    pub(crate) fn plant(&self, fault: EncodeFault) {
        *self.shared.fault.lock().unwrap() = Some(fault);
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

/// One encode worker: takes tasks until the pool is closed and its queue
/// empty. A panic while encoding answers that task with an error (the job
/// fails) and the worker goes on with a new encoder.
fn encode_worker(shared: &EncodeShared) {
    let mut enc: Option<ValueEncoder> = None;
    loop {
        let task = {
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
        let EncodeTask {
            ticket,
            mut batch,
            dict,
            min_value_bytes,
            reply,
            ..
        } = task;
        #[cfg(test)]
        let fault = shared.fault.lock().unwrap().take();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            #[cfg(test)]
            match fault {
                Some(EncodeFault::Panic) => batch.damage(),
                Some(EncodeFault::NoEncoder) => {
                    return Err(Error::InvalidArgument("planted: no encoder".to_owned()));
                }
                None => {}
            }
            batch.encode(&mut enc, dict.as_deref(), min_value_bytes)
        }))
        .unwrap_or_else(|_| {
            enc = None;
            Err(Error::InvalidArgument(
                "an encode worker panicked while encoding a batch".to_owned(),
            ))
        });
        // Before the reply: a job with all its replies is the only one left
        // holding its dictionary.
        drop(dict);
        // A job that ended (an error, a dropped output) no longer listens.
        let _ = reply.send(EncodeDone {
            ticket,
            batch,
            result,
        });
    }
}

/// What the pool of decoders did since the store opened
/// ([`Db::decoder_pool_stats`](crate::Db::decoder_pool_stats)).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolStats {
    /// Decoders borrowed.
    pub checkouts: u64,
    /// Times a borrowed decoder had last served another table and had to copy
    /// the dictionary in. A decoder's first use counts.
    pub rebinds: u64,
    /// Times every decoder was in use and a read waited.
    pub waits: u64,
    /// Values decoded, those that need no dictionary included.
    // Each `unpack_into`, `unpack_ref` or `unpack_ruled` call on a
    // [`PooledDecoder`], whatever it returns. Counted by the checkout and
    // added to its context's counters as it gives the context back: no shared
    // write per decode. Plus the slot-0 decodes of readers' [`ZeroDecoder`]s
    // (one relaxed add each).
    pub decodes: u64,
}

/// The fixed pool of N decoder
/// contexts. N never changes; a checkout takes a free context bound to its
/// `(table, slot)` if there is one, else rebinds the least recently used
/// free one, else waits. Keyed by `(table, slot)`, never by `dict_id`.
///
/// Each context is made bound to a 65,535-byte dictionary after
/// `reserve(CONTEXT_RESERVE)`, so its buffer holds the largest dictionary
/// and the largest block from the start: a rebind copies the dictionary in
/// place and never allocates, and the charge stays `N ×
/// DECODER_CONTEXT_BYTES`.
///
/// No lock is shared by the
/// checkouts. Each context has a mutex of its own, on cache lines of its
/// own, and a checkout claims one with `try_lock`: first a context whose
/// binding tag (one read-mostly array, written only by a rebind) is the
/// key's, starting at the calling thread's own index, then the least
/// recently used one that is free. Only when every context is checked out
/// does a checkout block, on the pool's condition variable; a give-back
/// signals it only when a waiter is registered. The recency order is kept
/// in rebind epochs: a rebind advances the pool's clock, a hit stamps its
/// context as used since the last rebind (no shared write while no
/// rebind happens). The counters are per context, relaxed.
pub struct DecoderPool {
    level: SimdLevel,
    ctxs: Box<[PoolCtx]>,
    /// The binding tag of each context ([`pool_tag`] of its `(table,
    /// slot)`), 0 while it is bound to nothing: a hint the checkout scans
    /// before it takes any lock; the key under the context's mutex decides.
    tags: Box<[std::sync::atomic::AtomicU64]>,
    /// The recency clock: advanced by 2 on each rebind (module docs).
    clock: std::sync::atomic::AtomicU64,
    /// Checkouts blocked (or about to block) on `freed` now.
    waiters: std::sync::atomic::AtomicUsize,
    /// Checkouts that waited ([`PoolStats::waits`]).
    waits: std::sync::atomic::AtomicU64,
    /// Threads given a start index so far ([`DecoderPool::start`]).
    next_start: std::sync::atomic::AtomicUsize,
    /// Taken by a waiter around its last claim attempt and its wait, and by
    /// a give-back that signals: no wake-up is lost.
    wait_lock: std::sync::Mutex<()>,
    freed: std::sync::Condvar,
    /// Slot-0 decodes, which take no context (a
    /// reader's [`ZeroDecoder`] decodes them), counted into
    /// [`PoolStats::decodes`].
    zero_decodes: std::sync::atomic::AtomicU64,
}

/// One context of a [`DecoderPool`], on cache lines of its own: its
/// decoder and binding under its mutex, its recency stamp and its
/// counters beside it.
#[repr(align(128))]
struct PoolCtx {
    state: std::sync::Mutex<CtxState>,
    /// The clock value of its last checkout ([`DecoderPool`] docs).
    used: std::sync::atomic::AtomicU64,
    checkouts: std::sync::atomic::AtomicU64,
    rebinds: std::sync::atomic::AtomicU64,
    decodes: std::sync::atomic::AtomicU64,
}

/// A context's decoder and the `(table, slot)` it is bound to (`None`:
/// never bound, or a rebind that did not complete).
struct CtxState {
    dec: ValueDecoder,
    key: Option<(u64, u16)>,
}

impl PoolCtx {
    fn new(level: SimdLevel) -> Result<PoolCtx> {
        Ok(PoolCtx {
            state: std::sync::Mutex::new(CtxState {
                dec: ValueDecoder::fixed(level)?,
                key: None,
            }),
            used: std::sync::atomic::AtomicU64::new(0),
            checkouts: std::sync::atomic::AtomicU64::new(0),
            rebinds: std::sync::atomic::AtomicU64::new(0),
            decodes: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Its mutex, if free now (a poisoned one is taken as it is: a panic
    /// inside a rebind leaves the context bound to nothing).
    #[inline]
    fn try_claim(&self) -> Option<std::sync::MutexGuard<'_, CtxState>> {
        match self.state.try_lock() {
            Ok(g) => Some(g),
            Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => None,
        }
    }
}

/// The binding tag of `(table, slot)`: never 0 (0 is "bound to nothing").
/// A hint only: two keys may share a tag, and the key decides.
#[inline]
fn pool_tag(key: (u64, u16)) -> u64 {
    (key.0 ^ u64::from(key.1).rotate_left(48)).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1
}

thread_local! {
    /// The pool contexts this thread holds checked out now.
    static HELD: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// This thread's start index for a pool's hit scan, `usize::MAX` until
    /// its first checkout (from the first pool it checks out of).
    static POOL_START: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// A claimed context: its index, its guard, and whether the checkout must
/// rebind it.
type Claim<'p> = (usize, std::sync::MutexGuard<'p, CtxState>, bool);

impl DecoderPool {
    /// N contexts at the process's level. `InvalidArgument` unless
    /// `1 <= contexts <= 64`.
    pub fn new(contexts: usize) -> Result<DecoderPool> {
        DecoderPool::with_level(contexts, gluon_simd::kernels().level())
    }

    /// As [`DecoderPool::new`], at `level`.
    pub fn with_level(contexts: usize, level: SimdLevel) -> Result<DecoderPool> {
        if !(1..=usize::from(MAX_DECODER_CONTEXTS)).contains(&contexts) {
            return Err(Error::InvalidArgument(format!(
                "compression.decoder_contexts {contexts} outside 1..={MAX_DECODER_CONTEXTS}"
            )));
        }
        let mut ctxs = Vec::with_capacity(contexts);
        for _ in 0..contexts {
            ctxs.push(PoolCtx::new(level)?);
        }
        Ok(DecoderPool {
            level,
            ctxs: ctxs.into_boxed_slice(),
            tags: (0..contexts)
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            clock: std::sync::atomic::AtomicU64::new(0),
            waiters: std::sync::atomic::AtomicUsize::new(0),
            waits: std::sync::atomic::AtomicU64::new(0),
            next_start: std::sync::atomic::AtomicUsize::new(0),
            wait_lock: std::sync::Mutex::new(()),
            freed: std::sync::Condvar::new(),
            zero_decodes: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Counts one slot-0 decode (a [`ZeroDecoder`]'s,
    /// outside the pool) in [`PoolStats::decodes`].
    #[inline]
    pub fn count_zero_decode(&self) {
        self.zero_decodes
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    /// N.
    pub fn contexts(&self) -> usize {
        self.ctxs.len()
    }

    /// The pool's charge: `N × DECODER_CONTEXT_BYTES`, fixed.
    pub fn memory_bytes(&self) -> u64 {
        (self.contexts() as u64).saturating_mul(DECODER_CONTEXT_BYTES as u64)
    }

    /// The calling thread's start index for the hit scan, given round
    /// robin on its first checkout.
    #[inline]
    fn start(&self) -> usize {
        let s = POOL_START
            .try_with(|c| {
                let s = c.get();
                if s != usize::MAX {
                    return s;
                }
                let s = self
                    .next_start
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                c.set(s);
                s
            })
            .unwrap_or(0);
        s % self.ctxs.len()
    }

    /// One attempt, with no wait: a free context bound to `key` (its tag
    /// first, from the thread's start index), else the least recently used
    /// free one, to rebind. `None` when every context is checked out.
    fn try_checkout(&self, key: (u64, u16)) -> Option<Claim<'_>> {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.ctxs.len();
        let tag = pool_tag(key);
        let s = self.start();
        for k in 0..n {
            let i = (s + k) % n;
            if self.tags[i].load(Relaxed) == tag
                && let Some(g) = self.ctxs[i].try_claim()
            {
                if g.key == Some(key) {
                    return Some((i, g, false));
                }
                drop(g);
            }
        }
        // A miss: the free contexts from the least recently used. The
        // stamps are read without a lock (a hint); the claim decides.
        let mut tried = 0u64;
        for _ in 0..n {
            let pick = (0..n)
                .filter(|&i| tried >> i & 1 == 0)
                .min_by_key(|&i| (self.ctxs[i].used.load(Relaxed), i))?;
            tried |= 1 << pick;
            if let Some(g) = self.ctxs[pick].try_claim() {
                // Bound to the key after all (a rebind that raced the scan).
                let rebind = g.key != Some(key);
                return Some((pick, g, rebind));
            }
        }
        None
    }

    /// A context bound to `(table, slot)`, whose dictionary is `dict`
    /// (rebinding one on a miss; waiting while none is free). Hold it
    /// across one decode, never across I/O.
    pub fn checkout(&self, table: u64, slot: u16, dict: &TableDict) -> PooledDecoder<'_> {
        let key = if canary::planted() == Some(canary::Canary::PoolKeyedByDictId) {
            (xxh3(dict.as_bytes(), SEED_FILE), 0)
        } else {
            (table, slot)
        };
        if let Some((i, g, rebind)) = self.try_checkout(key) {
            return self.finish(i, &self.ctxs[i], g, rebind, key, dict);
        }
        // The canary: a context made for this checkout (the pool grows;
        // leaked, canary builds only) instead of a wait.
        if canary::planted() == Some(canary::Canary::PoolGrows)
            && let Ok(c) = PoolCtx::new(self.level)
        {
            let c: &'static PoolCtx = Box::leak(Box::new(c));
            if let Some(g) = c.try_claim() {
                return self.finish(usize::MAX, c, g, true, key, dict);
            }
        }
        let (i, g, rebind) = self.wait_checkout(key);
        self.finish(i, &self.ctxs[i], g, rebind, key, dict)
    }

    /// The checkout once context `i` (`ctx`) is claimed: its stamp and
    /// counters, then (outside every lock but its own) the rebind.
    fn finish<'p>(
        &'p self,
        i: usize,
        ctx: &'p PoolCtx,
        mut guard: std::sync::MutexGuard<'p, CtxState>,
        rebind: bool,
        key: (u64, u16),
        dict: &TableDict,
    ) -> PooledDecoder<'p> {
        use std::sync::atomic::Ordering::Relaxed;
        ctx.checkouts.fetch_add(1, Relaxed);
        if rebind {
            // A context being rebound is bound to nothing until its rebind
            // completes.
            guard.key = None;
            if let Some(t) = self.tags.get(i) {
                t.store(0, Relaxed);
            }
            ctx.rebinds.fetch_add(1, Relaxed);
            let t = self.clock.fetch_add(2, Relaxed).wrapping_add(2);
            ctx.used.store(t, Relaxed);
        } else {
            let t = self.clock.load(Relaxed).wrapping_add(1);
            if ctx.used.load(Relaxed) != t {
                ctx.used.store(t, Relaxed);
            }
        }
        // Built before the rebind: a panic inside it drops the checkout, which
        // gives the context back, still bound to nothing, so it is neither
        // leaked nor matched to a dictionary it never copied.
        HELD.with(|h| h.set(h.get() + 1));
        let mut out = PooledDecoder {
            pool: self,
            ctx,
            idx: i,
            guard: Some(guard),
            decodes: 0,
        };
        if rebind && let Some(g) = out.guard.as_mut() {
            // One copy of the dictionary, in place, under the context's
            // own lock only.
            g.dec.rebind(dict);
            g.key = Some(key);
            if let Some(t) = self.tags.get(i) {
                t.store(pool_tag(key), Relaxed);
            }
        }
        out
    }

    /// The slow path: every context was checked out. Registers as a
    /// waiter, then claims under the wait lock, waiting on `freed` until
    /// a give-back signals. Counts one wait for the checkout.
    #[cold]
    fn wait_checkout(&self, key: (u64, u16)) -> Claim<'_> {
        use std::sync::atomic::Ordering::{Relaxed, SeqCst};
        self.waiters.fetch_add(1, SeqCst);
        std::sync::atomic::fence(SeqCst);
        let mut g = self
            .wait_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut counted = false;
        loop {
            if let Some(c) = self.try_checkout(key) {
                drop(g);
                self.waiters.fetch_sub(1, SeqCst);
                return c;
            }
            if !counted {
                counted = true;
                self.waits.fetch_add(1, Relaxed);
            }
            g = self
                .freed
                .wait(g)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// What the pool did so far.
    pub fn stats(&self) -> PoolStats {
        use std::sync::atomic::Ordering::Relaxed;
        let mut s = PoolStats {
            waits: self.waits.load(Relaxed),
            decodes: self.zero_decodes.load(Relaxed),
            ..PoolStats::default()
        };
        for c in self.ctxs.iter() {
            s.checkouts += c.checkouts.load(Relaxed);
            s.rebinds += c.rebinds.load(Relaxed);
            s.decodes += c.decodes.load(Relaxed);
        }
        s
    }

    /// After a context's mutex is released: wakes one waiter, if any is
    /// registered (the fence pairs with the waiter's, so either it sees
    /// the context free or this sees it registered).
    #[inline]
    fn released(&self) {
        use std::sync::atomic::Ordering::{Relaxed, SeqCst};
        std::sync::atomic::fence(SeqCst);
        if self.waiters.load(Relaxed) > 0 {
            let _g = self
                .wait_lock
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            self.freed.notify_one();
        }
    }
}

impl std::fmt::Debug for DecoderPool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DecoderPool")
            .field("contexts", &self.contexts())
            .finish_non_exhaustive()
    }
}

/// A context checked out of a [`DecoderPool`]; back in the
/// pool when dropped. Not `Send` (it holds its context's mutex guard): it
/// is counted by the thread that holds it ([`held_by_this_thread`]).
pub struct PooledDecoder<'p> {
    pool: &'p DecoderPool,
    ctx: &'p PoolCtx,
    idx: usize,
    /// `Some` until the drop.
    guard: Option<std::sync::MutexGuard<'p, CtxState>>,
    /// Values decoded through this checkout.
    decodes: u64,
}

/// Why a packed value did not decode, by
/// the rule it breaks: F6 (`raw_len`, checked before any simdlz call), F9
/// (simdlz `BadHeader`: the block is not `8 + comp_len` bytes, or its
/// header is bad), F7 (any other decoder error).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecodeFault {
    F6,
    F7,
    F9,
}

impl PooledDecoder<'_> {
    fn ctx(&mut self) -> Result<&mut ValueDecoder> {
        self.guard
            .as_mut()
            .map(|g| &mut g.dec)
            .ok_or_else(|| Error::corruption("a decoder context used after its return"))
    }

    /// [`ValueDecoder::unpack_into`] with this context.
    pub fn unpack_into(&mut self, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        self.decodes += 1;
        self.ctx()?.unpack_into(stored, out)
    }

    /// [`ValueDecoder::unpack_ref`] with this context.
    pub fn unpack_ref(&mut self, stored: &[u8]) -> Result<&[u8]> {
        self.decodes += 1;
        self.ctx()?.unpack_ref(stored)
    }

    /// [`PooledDecoder::unpack_ref`] with the rule a failure
    /// breaks ([`DecodeFault`]), for verify.
    pub(crate) fn unpack_ruled(
        &mut self,
        stored: &[u8],
    ) -> std::result::Result<&[u8], DecodeFault> {
        self.decodes += 1;
        match self.guard.as_mut() {
            Some(g) => g.dec.unpack_ruled(stored),
            None => Err(DecodeFault::F7),
        }
    }

    /// This context's heap bytes: [`DECODER_CONTEXT_BYTES`] always.
    pub fn memory_bytes(&self) -> usize {
        DECODER_CONTEXT_BYTES
    }
}

impl Drop for PooledDecoder<'_> {
    /// Returns the context to its pool.
    fn drop(&mut self) {
        HELD.with(|h| h.set(h.get().saturating_sub(1)));
        if self.decodes > 0 {
            self.ctx
                .decodes
                .fetch_add(self.decodes, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(g) = self.guard.take() {
            drop(g);
            self.pool.released();
        }
    }
}

impl std::fmt::Debug for PooledDecoder<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledDecoder")
            .field("slot", &self.idx)
            .finish_non_exhaustive()
    }
}

/// The pool
/// contexts the calling thread holds checked out now, from any pool.
pub fn held_by_this_thread() -> usize {
    HELD.with(|h| h.get())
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
        /// `unpack_into` and `unpack_ref` skip F6: they read the varint
        /// without the canonical check and call the block decoder with
        /// whatever `raw_len` it holds, without the `2..=65,536` and
        /// `raw_len > stored.len()` checks. `parse_raw_len` is not
        /// changed. The hostile suite must fail.
        SkipF6,
        /// Fault injection, not a bug: `pack`'s verify step compares the
        /// decoded bytes with a copy of the value whose first byte is
        /// flipped, so every verify misses. `pack` must then answer `Raw`,
        /// leave `out` as it was and count one verify error.
        VerifyMismatch,
        /// A checkout that finds no free context makes a new
        /// one instead of waiting (the pool grows). Must fail
        /// `cc_pool`'s `pool_checkout_waits_when_every_context_is_out`.
        PoolGrows,
        /// A context is matched by its dictionary's
        /// `dict_id`, not by `(table, slot)`. Must fail `cc_pool`'s
        /// `pool_is_keyed_by_table_and_slot_not_dict_id`.
        PoolKeyedByDictId,
        /// Fault injection, not a bug:
        /// `ValueDecoder::rebind` panics. A panic in the rebind inside
        /// `DecoderPool::checkout` must not leak the context: with N = 1
        /// the next checkout must still get it (`cc_pool`'s
        /// `canaries::rebind_panic_does_not_leak_the_context`).
        RebindPanics,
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
        SkipF6,
        VerifyMismatch,
        PoolGrows,
        PoolKeyedByDictId,
        RebindPanics,
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The pinned constant is what a pool context holds, before and after
    /// rebinds to dictionaries of 0, 1 and 65,535 bytes and a decode.
    #[test]
    fn pool_context_bytes_are_the_pinned_constant() {
        let mut c = ValueDecoder::fixed(gluon_simd::kernels().level()).unwrap();
        assert_eq!(c.memory_bytes(), DECODER_CONTEXT_BYTES);
        for n in [0usize, 1, MAX_DICT_LEN, 7] {
            let d = TableDict::new(&vec![b'x'; n]).unwrap();
            c.rebind(&d);
            let raw = vec![b'a'; 4_000];
            let mut e = ValueEncoder::new().unwrap();
            let mut stored = Vec::new();
            assert!(matches!(
                e.pack(&raw, None, 512, &mut stored),
                Packed::Stored(_)
            ));
            let mut out = Vec::new();
            c.unpack_into(&stored, &mut out).unwrap();
            assert_eq!(out, raw);
            assert_eq!(c.memory_bytes(), DECODER_CONTEXT_BYTES, "dictionary {n} B");
        }
    }

    /// The pool's "fixed bytes" tests measured a constant: the largest decode,
    /// 65,536 B (F6's bound), through `unpack_into` and `unpack_ref`, bound to
    /// dictionaries of 0, 1 and 65,535 B (the slot-0 path decodes into a
    /// padded `out`), leaves the context at the pinned constant.
    #[test]
    fn pool_context_bytes_hold_through_a_65536_byte_decode() {
        let mut c = ValueDecoder::fixed(gluon_simd::kernels().level()).unwrap();
        let mut e = ValueEncoder::new().unwrap();
        // A 251-byte unit repeated: packs far under the 12.5% gate.
        let unit: Vec<u8> = (0..251u32)
            .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
            .collect();
        let raw: Vec<u8> = unit.iter().copied().cycle().take(MAX_RAW_LEN).collect();
        for n in [0usize, 1, MAX_DICT_LEN] {
            let src = vec![b'x'; n];
            let enc = (n > 0).then(|| TableEncDict::from_bytes(&src).unwrap());
            let d = match &enc {
                Some(enc) => TableDict::new(enc.as_bytes()).unwrap(),
                None => TableDict::none(),
            };
            c.rebind(&d);
            let mut stored = Vec::new();
            assert!(
                matches!(
                    e.pack(&raw, enc.as_ref(), 512, &mut stored),
                    Packed::Stored(_)
                ),
                "test bug: the 65,536 B value does not pack (dictionary {n} B)"
            );
            let mut out = Vec::new();
            c.unpack_into(&stored, &mut out).unwrap();
            assert!(out == raw, "unpack_into, dictionary {n} B");
            assert_eq!(
                c.memory_bytes(),
                DECODER_CONTEXT_BYTES,
                "after unpack_into, dictionary {n} B"
            );
            assert!(
                c.unpack_ref(&stored).unwrap() == &raw[..],
                "unpack_ref, dictionary {n} B"
            );
            assert_eq!(
                c.memory_bytes(),
                DECODER_CONTEXT_BYTES,
                "after unpack_ref, dictionary {n} B"
            );
        }
    }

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
        eprintln!("ValueEncoder: {fresh} B fresh, {most} B at most");
        assert!(
            most <= ENCODER_CONTEXT_BYTES,
            "an encode context reached {most} B, over ENCODER_CONTEXT_BYTES {ENCODER_CONTEXT_BYTES}"
        );
    }

    /// The pool's workers are counted from start to
    /// join, encode what `encode_one` encodes, and a shut-down pool gives
    /// a task back.
    #[test]
    fn encode_pool_encodes_as_the_job_thread_and_joins() {
        let pool = EncodePool::start(3).unwrap();
        assert_eq!(pool.threads(), 3);
        // Other tests may start and join pools meanwhile: at least these.
        assert!(encode_worker_threads() >= 3, "three workers counted");
        let (tx, rx) = std::sync::mpsc::channel();
        let values: Vec<Vec<u8>> = (0..40)
            .map(|i| {
                let rec = format!("{{\"id\":{i},\"w\":\"value value\"}}\n");
                rec.repeat(20 + i).into_bytes()
            })
            .chain([
                vec![1u8; 100],
                (0..2_000u32).map(|i| (i * 7919 % 251) as u8).collect(),
            ])
            .collect();
        let task = |ticket: usize, values: &[Vec<u8>]| {
            let mut batch = EncodeBatch::new();
            for (i, v) in values.iter().enumerate() {
                let key = [b'k'; 9];
                batch.push(&key[..i % 9], 7, 8, Kind::Value, v, v.len() > 512);
            }
            EncodeTask {
                job: 0,
                ticket: ticket as u64,
                batch,
                dict: None,
                min_value_bytes: 512,
                reply: tx.clone(),
            }
        };
        let batches: Vec<&[Vec<u8>]> = values.chunks(5).collect();
        for (i, b) in batches.iter().enumerate() {
            assert!(pool.submit(task(i, b)).is_ok());
        }
        let mut got: Vec<Option<EncodeDone>> = batches.iter().map(|_| None).collect();
        for _ in 0..batches.len() {
            let d = rx.recv().unwrap();
            let i = d.ticket as usize;
            got[i] = Some(d);
        }
        let mut enc = None;
        for (i, b) in batches.iter().enumerate() {
            let d = got[i].take().unwrap();
            assert!(d.result.is_ok());
            assert_eq!(d.batch.entries().count(), b.len());
            for (j, (e, v)) in d.batch.entries().zip(*b).enumerate() {
                assert_eq!(e.key.len(), j, "batch {i}, entry {j}: its key");
                assert_eq!((e.item.seq, e.item.original), (7, 8));
                assert_eq!(e.value, v, "batch {i}, entry {j} comes back");
                let want = encode_one(&mut enc, v, None, 512).unwrap();
                assert_eq!(
                    e.stored,
                    want.as_deref(),
                    "batch {i}, entry {j}: the worker's encode"
                );
            }
        }
        pool.shutdown();
        assert!(
            pool.submit(task(0, &[vec![0; 600]])).is_err(),
            "a shut-down pool gives the task back"
        );
        drop(pool);
    }

    /// Nothing a batch takes makes its buffers grow: the largest entry, many
    /// small ones, and results as large as the gate lets through with a value
    /// that does not pack behind them.
    #[test]
    fn a_batch_never_grows() {
        let mut x = 1u64;
        let mut noise = |n: usize| -> Vec<u8> {
            (0..n)
                .map(|_| {
                    x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    (x >> 56) as u8
                })
                .collect()
        };
        let raw = vec![noise(MAX_RAW_LEN)];
        let tail = noise(25_000);
        // Just under 7/8 of it noise.
        let mut close = |n: usize| {
            let mut v = noise(n * 27 / 32);
            v.resize(n, 0);
            v
        };
        let largest = vec![close(MAX_RAW_LEN)];
        let two = vec![close(30_000), close(35_000)];
        let small: Vec<_> = (0..ENCODE_BATCH_ITEMS).map(|_| close(100)).collect();
        let last = vec![close(20_000), close(20_000), tail];
        let (mut b, mut enc) = (EncodeBatch::new(), None);
        assert_eq!(b.held(), EncodeBatch::HELD);
        let mut packed = 0;
        for values in [&largest, &two, &small, &raw, &last, &largest] {
            let key: &[u8] = if values.len() == 1 {
                &[b'k'; MAX_KEY_LEN]
            } else {
                b"k"
            };
            for v in values {
                assert!(b.takes(key.len() + v.len()));
                b.push(key, 1, 1, Kind::Value, v, true);
            }
            assert!(!b.takes(ENCODE_BATCH_BYTES), "an entry is in it");
            if values.len() == ENCODE_BATCH_ITEMS {
                assert!(!b.takes(1), "full by its number of entries");
            }
            b.encode(&mut enc, None, 64).unwrap();
            packed += b.entries().filter(|e| e.stored.is_some()).count();
            b.clear();
            assert_eq!(b.held(), EncodeBatch::HELD);
        }
        assert!(packed >= 6, "fixture: {packed} values packed");
        assert!(!b.takes(EncodeBatch::MAX_ENTRY + 1));
    }

    /// What `pack` does with a
    /// 4-byte unit repeated to 65 B and to 2,049 B at `min_value_bytes`
    /// 64 and 2,048 (`ce_write::min_value_bytes_is_the_candidate_floor`'s
    /// "packs at any length" values). Recorded, and the gate holds.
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
            eprintln!("min {min}: a {} B repeated unit: {r:?}", v.len());
            if let Packed::Stored(n) = r {
                assert!(n <= v.len() - v.len() / 8);
            }
        }
    }
}
