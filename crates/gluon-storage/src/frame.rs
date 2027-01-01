//! The frame: the unit a table of frames is read and written in.
//!
//! ```text
//! header | key block, packed | value blocks | end value
//! ```
//!
//! - The [`key_block`] holds the key, sequence number, value length and packed
//!   length of up to [`MAX_ROWS`] rows.
//! - Values lie behind it in blocks, each packed alone. Rows share a block of at
//!   most [`SHARE`] unpacked bytes; a longer value has a block of its own, and
//!   one of more than [`PIECE`] bytes is cut into pieces.
//! - The page in which a frame starts is its *first page*. One read of it gives
//!   the keys and every block that ends in it. At most one frame starts in a
//!   page.
//! - An *end value* is a value that is cut, or whose block passes the end of the
//!   first page. It is the last row of its frame ([`value`]).

pub(crate) mod encode;
pub(crate) mod header;
pub(crate) mod key_block;
mod lot;
pub(crate) mod value;
pub(crate) mod writer;

use crate::error::Error;

/// The most unpacked bytes of a block that rows share.
pub(crate) const SHARE: usize = 4096;
/// Unpacked bytes of every piece of a cut value but the last. A longer value is
/// cut.
pub(crate) const PIECE: usize = 16 << 10;
/// A frame starts at a multiple of this.
pub(crate) const UNIT: usize = 16;
/// The most rows of a frame.
pub(crate) const MAX_ROWS: usize = 255;
/// The most value blocks of a frame, without an end value.
pub(crate) const MAX_BLOCKS: usize = 16;
/// The most unpacked bytes of a key block.
pub(crate) const KEYS_RAW: usize = 16 << 10;
/// The least room behind an end value in which the next frame starts. The walk of a
/// repair relies on it: with a smaller one it would miss lost frames of older tables.
pub(crate) const TAIL_MIN: usize = 1024;

pub(crate) fn corrupt(msg: impl std::fmt::Display) -> Error {
    Error::Corruption(format!("frame: {msg}"))
}
