//! What the iterators over tables share: their bounds and their read-ahead.

use std::sync::Arc;

use crate::fs::BlockBuf;
use crate::key::{Kind, MAX_KEY_LEN, Seq};

/// The most pages an iterator reads per `read_block` on a miss: 64 (256
/// KiB), or one whole frame when a frame is longer. A `Direct` iterator
/// (compaction's inputs) reads this much from its first
/// read; an adaptive one (a user scan) grows to it.
pub const READAHEAD_PAGES: u64 = 64;

/// The widest range (in pages of one table) that the first read of an iterator
/// with an upper bound takes at once. A wider one starts at one frame and
/// doubles, so a caller that stops after a few rows reads a few pages, unless
/// the caller says it reads all of it (`IterOptions::whole_range`). At 8 pages
/// a caller that stops after 10 small rows, with 8 threads reading, already
/// waits longer than for one frame and now and then a second.
pub(crate) const BOUND_PAGES: u64 = 4;

/// A reader's lower bound, or its upper one (exclusive): lent for the reader's
/// life, or shared with it.
#[derive(Debug, Clone)]
pub(crate) enum BoundKey<'a> {
    Lent(&'a [u8]),
    Shared(Arc<[u8]>),
}

impl BoundKey<'_> {
    #[inline]
    pub(crate) fn key(&self) -> &[u8] {
        match self {
            BoundKey::Lent(k) => k,
            BoundKey::Shared(k) => k,
        }
    }
}

/// An iterator's read-ahead state that a scan hands from one table's
/// iterator to the next: the buffer, reused as the next read's spare so a scan
/// across a level allocates its buffers once, the next read's size in pages
/// (`None`: the iterator's own start, one frame or its hint), how many entries
/// the source has yielded so far (for a hinted scan's cap), and whether its
/// hint is spent.
#[derive(Debug, Default)]
pub(crate) struct ReadAhead {
    pub(crate) buf: Option<BlockBuf>,
    pub(crate) pages: Option<u64>,
    pub(crate) yielded: u64,
    pub(crate) spent: bool,
    /// The other buffers of an iterator over a table.
    pub(crate) frames: Option<Box<crate::table::Bufs>>,
}

/// When an iterator makes its buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Room {
    /// At once, for the longest key, a read of pages and a page of value:
    /// passing entries then allocates nothing as they vary, so what a bounded
    /// scan allocates does not depend on the entries it hides.
    Full,
    /// As entries need them, each growing to the largest it held and keeping
    /// that room: for a long-lived iterator, which is often opened for one seek
    /// and stops allocating once warm.
    OnDemand,
}

impl Room {
    /// What a key buffer starts with. On demand, most keys fit, and a longer
    /// one grows the buffer at most three times (`MAX_KEY_LEN`). Not less than
    /// 128 bytes, the longest cache line: every step writes these buffers, and
    /// smaller ones of two threads could share a line.
    pub(crate) fn key(self) -> usize {
        match self {
            Room::Full => MAX_KEY_LEN,
            Room::OnDemand => 128,
        }
    }
}

/// One decoded entry, owned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Entry {
    /// The user key.
    pub key: Vec<u8>,
    /// Its sequence number.
    pub seq: Seq,
    /// What the entry does to its key.
    pub kind: Kind,
    /// The value; empty for a tombstone.
    pub value: Vec<u8>,
}
