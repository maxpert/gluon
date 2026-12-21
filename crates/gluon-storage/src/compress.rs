//! The value-compression adapter (design 06 §6.2; slice CA, part C2): the
//! only module of Gluon that names `simdlz`.
//!
//! - [`Codec`]: the codec ids (0 none, 1 simdlz block v1; 2 and 3 reserved).
//! - [`ValueEncoder::pack`]: §4.4 steps 2, 4 and 5 for one value. Appends
//!   `varint(raw_len)` and one simdlz block to the caller's buffer, keeps it
//!   only if `stored <= raw - raw / 8` and the verify decode gives the value
//!   back, and otherwise truncates the buffer back and answers
//!   [`Packed::Raw`]. It returns the stored length and never places the
//!   value: the builder does (C9b).
//! - [`ValueDecoder::unpack_into`] and [`ValueDecoder::unpack_ref`]: F6 on
//!   the varint ([`parse_raw_len`]), then one block decode of exactly
//!   `raw_len` bytes (F7 and F9 are simdlz's checks).
//! - [`train`] (wraps `simdlz::train_encoder_dictionary`) and the keep
//!   rule's scoring, [`score_dictionary`] and [`KeepScore::keep`] (§4.3).
//! - [`isa_for`]: the `GLUON_SIMD` level → `simdlz::Isa` mapping (§6.1);
//!   the trainer has no `with_isa`.
//! - Errors: a `simdlz::Error` on the read path is [`crate::Error::Corruption`];
//!   at verify-after-encode it is "store raw" plus
//!   [`ValueEncoder::verify_errors`].
//!
//! `min_value_bytes` is an argument everywhere, never a constant (§8.3).
//! No `unsafe` here.
//!
//! Red-commit stubs: every body below is `todo!()` except the canary
//! plumbing; the tests are `tests/compress_adapter.rs`.

use gluon_simd::SimdLevel;

use crate::error::Result;

/// Largest raw length of a packed value (F6; `simdlz::MAX_BLOCK_SIZE`).
pub const MAX_RAW_LEN: usize = 65_536;

/// Largest dictionary in bytes (`simdlz::MAX_DICT_SIZE`; F13's `len`).
pub const MAX_DICT_LEN: usize = 65_535;

/// §4.3 "Small tables": under this many candidate bytes (values above
/// `min_value_bytes`), [`train`] keeps no dictionary (slot 0).
pub const MIN_TRAIN_BYTES: usize = 256 * 1024;

/// §4.3: the held-out candidates the keep rule scores, at most this many
/// bytes, just after the prefix.
pub const HELD_OUT_BYTES: usize = 256 * 1024;

/// §6.2 "Memory": every context calls `reserve(CONTEXT_RESERVE)` when it
/// is created.
pub const CONTEXT_RESERVE: usize = 65_536;

/// The codec of a key page's trailer (design 06 §3.1, F1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Codec {
    /// Values stored raw.
    None = 0,
    /// simdlz block v1 (simdlz `FORMAT.md` v1).
    Simdlz = 1,
}

impl Codec {
    /// Parses a trailer codec byte: 0 and 1; 2 and 3 are reserved and,
    /// like every other byte, `Corruption`.
    pub fn from_byte(b: u8) -> Result<Codec> {
        let _ = b;
        todo!("slice CA (C2): Codec::from_byte")
    }
}

/// The `simdlz::Isa` that runs a Gluon SIMD level (§6.1: `GLUON_SIMD` →
/// `Isa`). A pure mapping: availability is checked by the constructors.
pub fn isa_for(level: SimdLevel) -> Result<simdlz::Isa> {
    let _ = level;
    todo!("slice CA (C2): isa_for")
}

/// F6, before any simdlz call: reads the canonical LEB128 `raw_len` at the
/// start of a packed value's stored bytes and checks it is in
/// `2..=65,536` and greater than `stored.len()`. Returns `(raw_len,
/// varint_len)`; the block is `stored[varint_len..]`. `Corruption` for
/// anything else.
pub fn parse_raw_len(stored: &[u8]) -> Result<(usize, usize)> {
    let _ = stored;
    todo!("slice CA (C2): parse_raw_len (F6)")
}

/// What [`ValueEncoder::pack`] did with a value.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Packed {
    /// Store the value raw: `out` is exactly as it was.
    Raw,
    /// This many bytes (the varint, the block's 8 B header and its
    /// payload) were appended to `out`.
    Stored(usize),
}

/// Encode-side dictionary of one output table (§6.2 sketch): shared
/// read-only by the encode threads.
pub struct TableEncDict {
    id: u64,
    enc: simdlz::EncoderDict,
}

impl TableEncDict {
    /// The encoder dictionary of `bytes` (`simdlz::EncoderDict::new`, the
    /// index built from the bytes alone). `Err` past 65,535 bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<TableEncDict> {
        let _ = bytes;
        todo!("slice CA (C2): TableEncDict::from_bytes")
    }

    /// `dict_id`: XXH3-64 of [`TableEncDict::as_bytes`] with `SEED_FILE`
    /// (§3.3, F14).
    pub fn id(&self) -> u64 {
        let _ = (self.id, &self.enc);
        todo!("slice CA (C2): TableEncDict::id")
    }

    /// The dictionary bytes a decoder needs (`EncoderDict::as_bytes`, never
    /// `to_bytes`).
    pub fn as_bytes(&self) -> &[u8] {
        todo!("slice CA (C2): TableEncDict::as_bytes")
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
        todo!("slice CA (C2): TableDict::none")
    }

    /// The dictionary of `bytes`. `Err` past 65,535 bytes.
    pub fn new(bytes: &[u8]) -> Result<TableDict> {
        let _ = bytes;
        todo!("slice CA (C2): TableDict::new")
    }

    /// The dictionary bytes.
    pub fn as_bytes(&self) -> &[u8] {
        let _ = &self.dict;
        todo!("slice CA (C2): TableDict::as_bytes")
    }
}

impl std::fmt::Debug for TableDict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TableDict").finish_non_exhaustive()
    }
}

/// §4.3: trains the table's dictionary from the prefix's values. The
/// samples are the values above `min_value_bytes` raw, whole, in order;
/// under [`MIN_TRAIN_BYTES`] of them, `Ok(None)` (slot 0). Otherwise
/// `simdlz::train_encoder_dictionary(&candidates, 65_535)`.
pub fn train(samples: &[&[u8]], min_value_bytes: usize) -> Result<Option<TableEncDict>> {
    let _ = (samples, min_value_bytes);
    todo!("slice CA (C2): train")
}

/// The keep rule's score (§4.3): the held-out candidates encoded with and
/// without the dictionary.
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
    /// length `dict_len`.
    pub fn keep(&self, dict_len: usize, table_candidate_bytes: u64) -> bool {
        let _ = (dict_len, table_candidate_bytes);
        todo!("slice CA (C2): KeepScore::keep")
    }
}

/// Scores `dict` on the held-out values (§4.3): each candidate (above
/// `min_value_bytes`) is packed with and without it.
pub fn score_dictionary(
    enc: &mut ValueEncoder,
    dict: &TableEncDict,
    held_out: &[&[u8]],
    min_value_bytes: usize,
) -> KeepScore {
    let _ = (enc, dict, held_out, min_value_bytes);
    todo!("slice CA (C2): score_dictionary")
}

/// One per encode thread (§6.2): a `simdlz::Compressor` and the verify
/// `simdlz::DictDecompressor`, both after `reserve(CONTEXT_RESERVE)`.
pub struct ValueEncoder {
    c: simdlz::Compressor,
    verify: simdlz::DictDecompressor,
    verify_errors: u64,
}

impl ValueEncoder {
    /// A context at the process's level (`gluon_simd::kernels().level()`,
    /// that is `GLUON_SIMD` or the detected level).
    pub fn new() -> Result<ValueEncoder> {
        todo!("slice CA (C2): ValueEncoder::new")
    }

    /// A context at `level`; `Err` when this CPU cannot run it.
    pub fn with_level(level: SimdLevel) -> Result<ValueEncoder> {
        let _ = level;
        todo!("slice CA (C2): ValueEncoder::with_level")
    }

    /// The context's instruction set.
    pub fn isa(&self) -> simdlz::Isa {
        let _ = (&self.c, &self.verify);
        todo!("slice CA (C2): ValueEncoder::isa")
    }

    /// §4.4 steps 2, 4 and 5 for `value`. Raw when `value.len() <=
    /// min_value_bytes`; otherwise appends `varint(raw_len)` and one block
    /// (with `dict`'s index, or none) to `out` with
    /// `compress_block_append`, and keeps them only if `stored <= raw - raw
    /// / 8` and the verify decode (`decompress_block_ref`) equals `value`.
    /// On a miss `out` is truncated back to where it was (never cleared)
    /// and the answer is [`Packed::Raw`]; a verify miss or a simdlz error
    /// also counts one [`ValueEncoder::verify_errors`].
    pub fn pack(
        &mut self,
        value: &[u8],
        dict: Option<&TableEncDict>,
        min_value_bytes: usize,
        out: &mut Vec<u8>,
    ) -> Packed {
        let _ = (value, dict, min_value_bytes, out);
        todo!("slice CA (C2): ValueEncoder::pack")
    }

    /// Verify-after-encode failures so far (the error metric).
    pub fn verify_errors(&self) -> u64 {
        let _ = self.verify_errors;
        todo!("slice CA (C2): ValueEncoder::verify_errors")
    }
}

impl std::fmt::Debug for ValueEncoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueEncoder").finish_non_exhaustive()
    }
}

/// A decoder context bound to one dictionary (§5.3's pool, C7, holds N of
/// them): a `simdlz::DictDecompressor` after `reserve(CONTEXT_RESERVE)`.
pub struct ValueDecoder {
    d: simdlz::DictDecompressor,
}

impl ValueDecoder {
    /// A context at the process's level, bound to `dict`.
    pub fn new(dict: &TableDict) -> Result<ValueDecoder> {
        let _ = dict;
        todo!("slice CA (C2): ValueDecoder::new")
    }

    /// A context at `level`, bound to `dict`; `Err` when this CPU cannot
    /// run the level.
    pub fn with_level(dict: &TableDict, level: SimdLevel) -> Result<ValueDecoder> {
        let _ = (dict, level);
        todo!("slice CA (C2): ValueDecoder::with_level")
    }

    /// The context's instruction set.
    pub fn isa(&self) -> simdlz::Isa {
        let _ = &self.d;
        todo!("slice CA (C2): ValueDecoder::isa")
    }

    /// Binds the context to another dictionary (one copy of it).
    pub fn rebind(&mut self, dict: &TableDict) {
        let _ = dict;
        todo!("slice CA (C2): ValueDecoder::rebind")
    }

    /// F6 ([`parse_raw_len`]), then one block decode of exactly `raw_len`
    /// bytes into `out`. `Corruption` on any failure.
    pub fn unpack_into(&mut self, stored: &[u8], out: &mut Vec<u8>) -> Result<()> {
        let _ = (stored, out);
        todo!("slice CA (C2): ValueDecoder::unpack_into")
    }

    /// As [`ValueDecoder::unpack_into`], lending the decoded value from the
    /// context's own buffer (zero-copy: verify, fsck, compaction).
    pub fn unpack_ref(&mut self, stored: &[u8]) -> Result<&[u8]> {
        let _ = stored;
        todo!("slice CA (C2): ValueDecoder::unpack_ref")
    }
}

impl std::fmt::Debug for ValueDecoder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueDecoder").finish_non_exhaustive()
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
    }

    #[inline(always)]
    pub(crate) fn planted() -> Option<Canary> {
        None
    }
}
