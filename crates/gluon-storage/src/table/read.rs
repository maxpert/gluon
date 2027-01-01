//! Point reads of a table.
//!
//! Every read goes through a [`ReadCache`]. All it holds of a table's frames is
//! unpacked:
//!
//! - **a value block and the keys of its rows** in one entry
//!   ([`KeyBlock::parse_entry`](crate::frame::key_block::KeyBlock::parse_entry)),
//!   named by the frame's first page and the block's number. The index in memory
//!   leads to it, so a value that is cached takes one probe;
//! - **the pieces of an end value**, an entry each, named by the frame's first
//!   page and the piece's number.
//!
//! No frame goes to the cache. An entry is named by its place in the file, so it
//! never changes. A miss admits the one block that holds the row, or that shows
//! that there is none, and the pieces it unpacked, unless it reads more than
//! [`BLOCKS_KEPT`] of them.

use std::cmp::Ordering;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::Ordering::Relaxed;

use crate::coding::{get_u64, xxh3};
use crate::compress::{TableDict, decoded_room, unpack_block_append};
use crate::error::Result;
use crate::frame::PIECE;
use crate::frame::header::{self, Head};
use crate::frame::key_block::{BlockAt, KeyBlock};
use crate::frame::value::{
    EndValue, LIST, PieceAt, SUM, is_cut, list_len, piece_seed, raw_of, read_list,
};
use crate::fs::{AlignedBuf, BlockBuf, ReadableFile};
use crate::key::{Seq, head, key_hash};
use crate::page::{IndexPageView, PAGE_SIZE, PageBuf};
use crate::pinned::Slot;
use crate::pipeline::point::{HeldFrame, ReadScratch, recycle, recycle_into};
use crate::planted::{Canary, planted};
use crate::table_base::cached::{
    BlockId, CachedPage, MetaClass, NoCache, ReadCache, Shell, meta_priority,
};
use crate::table_base::counters::count_frame_check;
use crate::table_base::filter::{filter_may_contain, paged_may_contain};
use crate::table_base::pages::in_table;
use crate::table_base::sink::BuildCharge;

use super::index::{FrameAt, Near, check_page, frame_of, starts_of};
use super::{Table, corrupt};

/// The most blocks, or pieces of an end value, of one read that go to the cache.
/// A read of more would push out much for bytes that are quick to read again.
pub(super) const BLOCKS_KEPT: usize = 4;
/// The most pages of an end value read at once.
const STEP_PAGES: u64 = 256;
/// The first bytes of an entry, which a search in it reads: the head and the keys
/// of 13 rows with short keys.
pub(super) const SEARCHED: usize = 448;
/// The most bytes of pages a store's reader holds between two reads.
const PAGES_KEPT: usize = 256 << 10;

/// The answer of a read; the bytes are in the caller's buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Got {
    /// The table has no version of the key at the snapshot.
    Absent,
    /// The newest version is a tombstone.
    Tombstone {
        /// Its sequence number.
        seq: Seq,
    },
    /// The newest version is a value.
    Value {
        /// Its sequence number.
        seq: Seq,
        /// Bytes of the whole value.
        len: usize,
    },
}

/// What a read asks for.
#[derive(Debug, Clone)]
pub(crate) struct Ask<'q> {
    pub key: &'q [u8],
    /// `key_hash(key)`.
    pub hash: u64,
    pub snapshot: Seq,
    /// The bytes of the value, as far as it has them.
    pub range: Range<usize>,
}

/// Where a table takes its dictionaries from.
pub(crate) trait Dicts {
    /// The dictionary of slot `slot`; 0: none.
    fn dict(&self, slot: usize) -> Result<&TableDict>;

    /// A packed block was unpacked.
    fn unpacked(&self) {}
}

impl Dicts for Table {
    fn dict(&self, slot: usize) -> Result<&TableDict> {
        match slot.checked_sub(1) {
            None => Ok(&self.no_dict),
            Some(i) => self
                .dicts
                .get(i)
                .ok_or_else(|| corrupt("a block names a dictionary the table does not have")),
        }
    }
}

/// Where a read takes its buffers from. A read whose bytes are all cached asks
/// for none.
pub(crate) trait Readers {
    fn reader(&mut self) -> &mut Reader;
}

impl Readers for Reader {
    fn reader(&mut self) -> &mut Reader {
        self
    }
}

/// The buffers of a reader, used again by every read.
#[derive(Debug, Default)]
pub struct Reader {
    pub(super) pages: Pages,
    /// An unpacked block of which only a part is wanted, or an entry for the
    /// cache.
    pub(super) scratch: Vec<u8>,
    /// The stored lengths of the pieces of an end value.
    pub(super) lens: Vec<u16>,
}

impl Reader {
    /// A store's reader: what it holds is reported to `charge`, before it
    /// grows.
    pub(crate) fn charged(charge: Box<dyn BuildCharge>) -> Reader {
        let mut r = Reader::default();
        r.pages.charge = Some(charge);
        r.settle();
        r
    }

    /// Bytes its buffers hold.
    pub(super) fn held(&self) -> usize {
        self.pages.held() + self.scratch.capacity() + self.lens.capacity() * size_of::<u16>()
    }

    /// Forgets the pages of the last read, which may be another table's.
    pub(crate) fn clear(&mut self) {
        self.pages.forget();
    }

    /// After a read by a store's reader: lets a large buffer go, and reports
    /// what is left.
    pub(crate) fn settle(&mut self) {
        let p = &mut self.pages;
        if p.buf.as_ref().is_some_and(|b| b.len() > PAGES_KEPT) {
            p.buf = None;
            p.forget();
        }
        p.rest =
            size_of::<Reader>() + self.scratch.capacity() + self.lens.capacity() * size_of::<u16>();
        p.report(0);
    }
}

const PAGE: u64 = PAGE_SIZE as u64;

/// The most pages that [`Pages::keep`] copies.
const PAGES_COPIED: usize = 16;

/// The pages of the last read.
#[derive(Debug, Default)]
pub(super) struct Pages {
    pub(super) buf: Option<BlockBuf>,
    /// The bytes of the file they hold.
    bytes: Range<u64>,
    charge: Option<Box<dyn BuildCharge>>,
    /// Bytes the reader holds besides `buf`.
    rest: usize,
}

impl Pages {
    /// Reports what the reader holds once `buf` has `len` bytes.
    fn report(&mut self, len: usize) {
        let held = self.buf.as_ref().map_or(0, |b| b.len()).max(len) + self.rest;
        if let Some(c) = &mut self.charge {
            c.set(held as u64);
        }
    }

    /// Bytes its buffer holds.
    pub(super) fn held(&self) -> usize {
        self.buf.as_ref().map_or(0, BlockBuf::alloc_len)
    }

    /// The bytes of the file that are here.
    pub(super) fn place(&self) -> Range<u64> {
        self.bytes.clone()
    }

    /// Keeps pages `[first, end)` of `from`, if it has them, for a reader that asks
    /// for them after the next read into `from`. They are copied, or all of `from`
    /// is taken if they are many. Without them, lets go of what is here.
    pub(super) fn keep(&mut self, from: &mut Pages, pages: Option<(u32, u32)>) -> Result<()> {
        self.forget();
        let Some((first, end)) = pages.filter(|&(a, z)| from.has(a, z)) else {
            if self.held() > PAGES_COPIED * PAGE_SIZE {
                self.buf = None;
            }
            return Ok(());
        };
        if (end - first) as usize > PAGES_COPIED {
            std::mem::swap(self, from);
            return Ok(());
        }
        let at = u64::from(first) * PAGE..u64::from(end) * PAGE;
        let bytes = from.bytes(at.clone()).ok_or_else(lost_pages)?;
        let spare = self.buf.take().filter(|b| b.len() >= bytes.len());
        let mut buf = match spare {
            Some(b) => b,
            None => BlockBuf::new(AlignedBuf::zeroed(bytes.len(), PAGE_SIZE)?, 0, bytes.len())?,
        };
        buf[..bytes.len()].copy_from_slice(bytes);
        self.buf = Some(buf);
        self.bytes = at;
        Ok(())
    }

    /// Forgets the pages and keeps the buffer.
    pub(super) fn forget(&mut self) {
        self.bytes = 0..0;
    }

    /// Whether pages `[first, end)` are here.
    pub(super) fn has(&self, first: u32, end: u32) -> bool {
        !self.bytes.is_empty()
            && self.bytes.start <= u64::from(first) * PAGE
            && u64::from(end) * PAGE <= self.bytes.end
    }

    /// The bytes `at` of the file, if they are here.
    pub(super) fn bytes(&self, at: Range<u64>) -> Option<&[u8]> {
        if self.bytes.is_empty() || at.start < self.bytes.start || at.end > self.bytes.end {
            return None;
        }
        let from = (at.start - self.bytes.start) as usize;
        self.buf
            .as_deref()?
            .get(from..from + at.end.checked_sub(at.start)? as usize)
    }

    /// Page `no`, if it is here.
    pub(super) fn page(&self, no: u64) -> Option<&PageBuf> {
        self.bytes(no * PAGE..(no + 1) * PAGE)?.first_chunk()
    }

    /// All pages that are here, and the number of the first.
    pub(super) fn all(&self) -> Option<(u32, &[PageBuf])> {
        if self.bytes.is_empty() {
            return None;
        }
        let first = u32::try_from(self.bytes.start / PAGE).ok()?;
        Some((first, self.buf.as_deref()?.as_chunks::<PAGE_SIZE>().0))
    }

    /// Reads pages `[first, end)` in one read, in place of those here.
    pub(super) fn fill(&mut self, file: &dyn ReadableFile, first: u64, end: u64) -> Result<()> {
        self.bytes = 0..0;
        let len =
            end.checked_sub(first)
                .filter(|&n| n > 0)
                .ok_or_else(|| corrupt("a read that ends before it starts"))? as usize
                * PAGE_SIZE;
        self.report(len);
        // A buffer that is too small goes before a larger one is made.
        let spare = self.buf.take().filter(|b| b.alloc_len() >= len);
        self.buf = Some(file.read_block(first * PAGE, len, spare)?);
        self.bytes = first * PAGE..end * PAGE;
        Ok(())
    }
}

/// The bytes of `raw` that `range` asks for.
pub(crate) fn clip(range: &Range<usize>, raw: usize) -> Range<usize> {
    let to = range.end.min(raw);
    range.start.min(to)..to
}

/// A cached block that decides a read, and the row in it that answers; no row:
/// the table has no version of the key at the snapshot.
type HeldRow = (Arc<CachedPage>, Option<usize>);

/// What a read goes through.
pub(super) struct Via<'v, 'k, C: ?Sized> {
    pub dicts: &'v dyn Dicts,
    pub cache: &'v mut C,
    pub sc: &'v mut ReadScratch<'k>,
    pub rs: &'v mut dyn Readers,
}

/// An end value, and whose it is.
#[derive(Debug, Clone, Copy)]
pub(super) struct End<'a> {
    /// The place of its frame.
    pub at: u64,
    /// `key_hash` of its key.
    pub hash: u64,
    pub seq: Seq,
    pub value: EndValue<'a>,
}

impl End<'_> {
    /// The first page of its frame.
    fn page(&self) -> u32 {
        // The index bounds it.
        (self.at / PAGE) as u32
    }
}

fn lost_pages() -> crate::error::Error {
    corrupt("bytes behind the pages of a read")
}

/// Appends `raw` bytes: `stored`, unpacked with the dictionary of slot `dict` if
/// it is shorter.
fn unpack(stored: &[u8], raw: usize, dict: u8, dicts: &dyn Dicts, out: &mut Vec<u8>) -> Result<()> {
    if stored.len() == raw {
        out.extend_from_slice(stored);
        return Ok(());
    }
    unpack_block_append(stored, raw, dicts.dict(dict.into())?, out)?;
    dicts.unpacked();
    Ok(())
}

/// Appends the unpacked bytes of block `b` of the frame whose first page is
/// `page`.
pub(super) fn unpack_block(
    page: &PageBuf,
    b: &BlockAt,
    dict: u8,
    dicts: &dyn Dicts,
    out: &mut Vec<u8>,
) -> Result<()> {
    let stored = page.get(b.at..b.at + b.stored);
    let stored = stored.ok_or_else(|| corrupt("a value block passes its page"))?;
    unpack(stored, b.raw, dict, dicts, out)
}

/// The answer that row `i` of the entry `kb` gives, whose value bytes are
/// `values`; appends the bytes `range` of its value. `None`: it is the row of an
/// end value.
fn in_block(
    kb: &KeyBlock<'_>,
    i: usize,
    values: &[u8],
    range: &Range<usize>,
    out: &mut Vec<u8>,
) -> Result<Option<Got>> {
    let row = kb.row(i);
    if row.end_value {
        return Ok(None);
    }
    let (seq, len) = (row.seq, row.raw as usize);
    if row.delete {
        return Ok(Some(Got::Tombstone { seq }));
    }
    let want = clip(range, len);
    if !want.is_empty() {
        let at = kb.block_of(i).offset;
        let bytes = values.get(at + want.start..at + want.end);
        out.extend_from_slice(bytes.ok_or_else(|| corrupt("a cached block"))?);
    }
    Ok(Some(Got::Value { seq, len }))
}

/// The bytes `at` of entry `p` as the answer: held, or copied to `out`.
#[inline]
fn lend(
    sc: &mut ReadScratch<'_>,
    p: Arc<CachedPage>,
    at: Range<usize>,
    out: &mut Vec<u8>,
) -> Result<()> {
    let b = p
        .all()
        .get(at.clone())
        .ok_or_else(|| corrupt("a cached value"))?;
    if sc.pin.wanted() {
        sc.pin = Slot::Held(p, at.start, at.len());
    } else {
        out.extend_from_slice(b);
    }
    Ok(())
}

impl Table {
    /// The newest version of `key` at or below `snapshot`; a value replaces
    /// what `out` holds. After an error `out` is empty.
    pub fn get(&self, key: &[u8], snapshot: Seq, r: &mut Reader, out: &mut Vec<u8>) -> Result<Got> {
        self.get_part(key, snapshot, 0..usize::MAX, r, out)
    }

    /// [`Table::get`] of the bytes `range` of the value, as far as it has
    /// them.
    pub fn get_part(
        &self,
        key: &[u8],
        snapshot: Seq,
        range: Range<usize>,
        r: &mut Reader,
        out: &mut Vec<u8>,
    ) -> Result<Got> {
        let ask = Ask {
            key,
            hash: key_hash(key),
            snapshot,
            range,
        };
        r.clear();
        self.read(&ask, self, &mut NoCache, &mut ReadScratch::new(), r, out)
    }

    /// [`Table::get_part`] through `cache` and the joined reads of `sc`.
    pub(crate) fn read<C: ReadCache + ?Sized>(
        &self,
        ask: &Ask<'_>,
        dicts: &dyn Dicts,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
        rs: &mut dyn Readers,
        out: &mut Vec<u8>,
    ) -> Result<Got> {
        out.clear();
        let got = self.find(ask, dicts, cache, sc, rs, out);
        if got.is_err() {
            out.clear();
        }
        got.map_err(|e| in_table(e, &*self.file, self.footer.object_id))
    }

    fn find<C: ReadCache + ?Sized>(
        &self,
        ask: &Ask<'_>,
        dicts: &dyn Dicts,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
        rs: &mut dyn Readers,
        out: &mut Vec<u8>,
    ) -> Result<Got> {
        let f = &self.footer;
        if f.entries == 0 {
            return Ok(Got::Absent);
        }
        // The level 0 page a shell read.
        let mut leaf = None;
        let at = match &self.shell {
            None => {
                if !filter_may_contain(f, &self.filter, ask.hash) {
                    return Ok(Got::Absent);
                }
                self.index
                    .find(ask.key, ask.snapshot, self.k, &mut sc.near)?
            }
            // The planted bug: the shell reads its whole index and filter for the get.
            Some(_) if planted(Canary::ShellReloadsRegion) => {
                return self.promoted()?.0.find(ask, dicts, cache, sc, rs, out);
            }
            Some(sh) => {
                let of = (f, &*self.file, self.seed, self.k);
                if !paged_may_contain(of, sh, ask.hash, cache, sc)? {
                    return Ok(Got::Absent);
                }
                let to = |v: &IndexPageView<'_>| v.seek_internal(ask.key, ask.snapshot);
                leaf = self.shell_leaf(sh, to, cache, sc)?;
                match &leaf {
                    Some((page, i)) => Some(frame_of(f, self.view(page)?, *i)?),
                    None => None,
                }
            }
        };
        let Some(at) = at else {
            return Ok(Got::Absent);
        };
        let leaf = match &leaf {
            Some((page, _)) => Some(self.view(page)?.page_no()),
            None => None,
        };
        let mut via = Via {
            dicts,
            cache,
            sc,
            rs,
        };
        if let Some(value) = self.noted(&at, ask.key) {
            // The last row of its frame, and `find` saw that its number is not
            // above the snapshot. No other version is in the frame, and those
            // before are newer than the snapshot.
            return self.end(&at, at.last_seq(), value, ask, &mut via, out);
        }

        let id = f.object_id;
        if via.cache.keeps_blocks() {
            let cache = &mut *via.cache;
            let probe = |b| cache.get_block_at(id, BlockId::entry(at.page(), b), 0, SEARCHED);
            if let Some((p, row)) = self.held_row(&at, ask.key, ask.snapshot, probe)? {
                let (kb, values) = KeyBlock::parse_entry(p.all())?;
                // A caller that holds entries gets the place, not the bytes.
                let pin = via.sc.pin.wanted();
                let copied = if pin { &(0..0) } else { &ask.range };
                let mut lent = None;
                let got = match row {
                    None => Some(Got::Absent),
                    Some(i) => match in_block(&kb, i, values, copied, out)? {
                        Some(got) => {
                            if let Got::Value { len, .. } = got
                                && pin
                            {
                                let want = clip(&ask.range, len);
                                let at = p.all().len() - values.len() + kb.block_of(i).offset;
                                lent = Some(at + want.start..at + want.end);
                            }
                            Some(got)
                        }
                        None => match self.note.find(at.no) {
                            Some(v) => Some(self.end(&at, kb.row(i).seq, v, ask, &mut via, out)?),
                            // Only the frame knows where the value lies.
                            None => None,
                        },
                    },
                };
                if let Some(got) = got {
                    match lent {
                        Some(at) => lend(via.sc, p, at, out)?,
                        None => recycle_into(p, via.cache.frames()),
                    }
                    return Ok(got);
                }
            }
        }
        self.first_page(&at, via.cache, via.sc)?;
        let keys = std::mem::take(&mut via.sc.keys);
        let got = self.in_frame(&at, leaf, &keys, ask, &mut via, out);
        via.sc.keys = keys;
        if via.sc.ahead().is_none()
            && let Some(f) = via.sc.frame.take()
        {
            recycle_into(f.page, via.cache.frames());
        }
        got
    }

    /// The end value that the note names for the frame at `at`, if the newest
    /// version of `key` in it is that value's.
    #[inline]
    fn noted(&self, at: &FrameAt<'_>, key: &[u8]) -> Option<EndValue<'_>> {
        let value = self.note.find(at.no).filter(|v| !v.same_key)?;
        (at.cmp_last(key) == Ordering::Equal).then_some(value)
    }

    /// The version of `key` that a reader at `snapshot` sees in the frame at `at`,
    /// from the entries that `probe` gives for its blocks. `None`: only the frame
    /// can tell.
    fn held_row(
        &self,
        at: &FrameAt<'_>,
        key: &[u8],
        snapshot: Seq,
        mut probe: impl FnMut(usize) -> Option<Arc<CachedPage>>,
    ) -> Result<Option<HeldRow>> {
        let led = self.index.blocks(at.no as usize, key);
        if let Some(b) = led.as_ref().filter(|b| b.start() == b.end()) {
            let Some(p) = probe(*b.start()) else {
                return Ok(None);
            };
            let row = KeyBlock::parse_entry(p.all())?
                .0
                .find(key, snapshot, self.k);
            return Ok(Some((p, row)));
        }
        // Several blocks start as `key` does, or nothing in memory leads to them.
        let blocks = led.unwrap_or(0..=usize::from(at.blocks).max(1) - 1);
        let last = *blocks.end();
        // Whether all rows before block `b` are known to come before the wanted one.
        let mut below = true;
        for b in blocks {
            let Some(p) = probe(b) else {
                below = false;
                continue;
            };
            let kb = KeyBlock::parse_entry(p.all())?.0;
            let (i, found) = kb.seek(key, snapshot, self.k);
            if i == kb.rows() {
                if b == last {
                    return Ok(Some((p, None)));
                }
                below = true;
                continue;
            }
            // Its first row is the newest version, or an older one may be hidden.
            if i == 0 && !below && (!found || kb.row(0).same_key) {
                return Ok(None);
            }
            return Ok(Some((p, found.then_some(i))));
        }
        Ok(None)
    }

    /// Leaves the first page of the frame at `at` in `sc`, checked: read now, or
    /// by the last key of this call.
    fn first_page<C: ReadCache + ?Sized>(
        &self,
        at: &FrameAt<'_>,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
    ) -> Result<()> {
        if sc.frame.as_ref().is_some_and(|f| f.at == at.at) {
            return Ok(());
        }
        if let Some(f) = sc.frame.take() {
            recycle_into(f.page, cache.frames());
        }
        let no = at.page();
        self.join(no, no + 1, cache, sc);
        let page = sc.read_frame(&*self.file, no, cache.frames())?;
        let mut keys = sc.take_keys();
        let head = self.open_frame(page.bytes(), at, &mut keys);
        sc.keys = keys;
        match head {
            Ok(head) => {
                let at = at.at;
                sc.frame = Some(HeldFrame { at, head, page });
                Ok(())
            }
            Err(e) => {
                recycle(page);
                Err(e)
            }
        }
    }

    /// Checks the frame at `at`, whose first page is `page`, also against its
    /// entry of the index and the note, and leaves its key block in `keys`. The
    /// index learns where its blocks start.
    ///
    /// Its checksum is computed and compared every time. If it is also the one
    /// the index remembers, these very bytes passed all other rules before, and
    /// are not checked for them again.
    pub(super) fn open_frame(
        &self,
        page: &PageBuf,
        at: &FrameAt<'_>,
        keys: &mut Vec<u8>,
    ) -> Result<Head> {
        let head = header::open(page, at.at, self.seed, &self.no_dict, self.k, keys)?;
        let seen = match &self.shell {
            None => self.index.checked(at.no as usize),
            Some(_) => None,
        };
        // 0 stands for a frame that has not passed yet.
        let known = head.sum != 0 && seen.is_some_and(|s| s.load(Relaxed) == head.sum);
        count_frame_check(!known);
        if !known {
            let kb = KeyBlock::parse(keys, &head)?;
            self.check_entry(&kb, &head, at)?;
            if let Some(s) = seen {
                let mut key = Vec::new();
                let heads = kb.block_starts().map(|i| {
                    key.clear();
                    kb.key_append(i, &mut key);
                    self::head(&key[kb.shared()..])
                });
                self.index.learn(at.no as usize, kb.shared(), heads);
                s.store(head.sum, Relaxed);
            }
        }
        Ok(head)
    }

    /// The key block of a frame against its entry of the index and the note.
    fn check_entry(&self, kb: &KeyBlock<'_>, head: &Head, at: &FrameAt<'_>) -> Result<()> {
        let bad = |m: &str| Err(corrupt(format!("the frame at byte {}: {m}", at.at)));
        let last = kb.rows() - 1;
        let mut key = Vec::new();
        kb.key_append(last, &mut key);
        if kb.rows() != usize::from(at.rows)
            || kb.blocks() != usize::from(at.blocks)
            || kb.row(last).seq != at.last_seq()
            || at.cmp_last(&key) != Ordering::Equal
        {
            return bad("the index disagrees with it");
        }
        if usize::from(head.dict) > self.footer.codec.dicts.len() {
            return bad("a dictionary the table does not have");
        }
        let noted = match &self.shell {
            None => self.note.find(at.no),
            Some(_) => None,
        };
        let own = kb.end_value(noted.map_or(&[], |v| v.lens));
        if self.shell.is_none() && own != noted {
            return bad("the note disagrees with it");
        }
        // The pieces of a cut value are not known on a shell.
        let known = own.filter(|v| !v.lens.is_empty());
        if known.is_some_and(|v| v.end(at.page()) > self.end_at_most(at)) {
            return bad("its end value passes its end");
        }
        Ok(())
    }

    /// Where the frame at `at` ends at the latest.
    pub(super) fn end_at_most(&self, at: &FrameAt<'_>) -> u64 {
        let pages = u64::from(self.footer.frame_pages) * PAGE;
        at.end
            .unwrap_or_else(|| (u64::from(at.next_page) + 1) * PAGE)
            .min(pages)
    }

    /// The answer of the frame at `at`, whose first page is in `via.sc` and whose
    /// key block is `keys`. If the cache keeps blocks, the one that decides goes
    /// there. `leaf`: the index page that led a shell here.
    fn in_frame<C: ReadCache + ?Sized>(
        &self,
        at: &FrameAt<'_>,
        leaf: Option<u32>,
        keys: &[u8],
        ask: &Ask<'_>,
        via: &mut Via<'_, '_, C>,
        out: &mut Vec<u8>,
    ) -> Result<Got> {
        let Some(HeldFrame { head, page, .. }) = &via.sc.frame else {
            return Err(corrupt("a frame that was not read"));
        };
        let kb = KeyBlock::parse_known(keys, head)?;
        let (i, found) = kb.seek(ask.key, ask.snapshot, self.k);
        // Without a row, the block where it would be: of the row before.
        let b = kb.block_of(if found { i } else { i.saturating_sub(1) });
        let info = found.then(|| kb.row(i));
        if via.cache.keeps_blocks() {
            let scratch = &mut via.rs.reader().scratch;
            let unpack =
                |out: &mut Vec<u8>| unpack_block(page.bytes(), &b, head.dict, via.dicts, out);
            match self.admit(&kb, at.page(), &b, via.cache, scratch, unpack) {
                Ok(p) => {
                    if let Some(info) = info.filter(|i| !i.end_value && !i.delete) {
                        let want = clip(&ask.range, info.raw as usize);
                        let at = p.all().len() - b.raw + b.offset;
                        let at = at + want.start..at + want.end;
                        if via.sc.pin.wanted() {
                            via.sc.pin = Slot::Held(p, at.start, at.len());
                        } else {
                            out.extend_from_slice(&p.all()[at]);
                        }
                    }
                }
                // Only a value in the block needs its bytes.
                Err(e) if info.is_some_and(|i| i.raw > 0 && !i.end_value) => return Err(e),
                Err(_) => {}
            }
        } else if let Some(info) = info.filter(|i| i.raw > 0 && !i.end_value) {
            let want = clip(&ask.range, info.raw as usize);
            if want == (0..b.raw) || b.stored == b.raw && !want.is_empty() {
                // The whole block, or bytes as they lie there.
                if b.stored == b.raw {
                    let from = b.at + b.offset;
                    out.extend_from_slice(&page.bytes()[from + want.start..from + want.end]);
                } else {
                    unpack_block(page.bytes(), &b, head.dict, via.dicts, out)?;
                }
            } else if !want.is_empty() {
                let scratch = &mut via.rs.reader().scratch;
                scratch.clear();
                unpack_block(page.bytes(), &b, head.dict, via.dicts, scratch)?;
                out.extend_from_slice(&scratch[b.offset + want.start..b.offset + want.end]);
            }
        }
        let Some(info) = info else {
            return Ok(Got::Absent);
        };
        let seq = info.seq;
        if info.delete {
            return Ok(Got::Tombstone { seq });
        }
        if !info.end_value {
            let len = info.raw as usize;
            return Ok(Got::Value { seq, len });
        }
        if let Some(value) = self.note.find(at.no).filter(|_| self.shell.is_none()) {
            return self.end(at, seq, value, ask, via, out);
        }
        // A shell: the frame has the place, and its end the lengths of the pieces.
        let mut lens = std::mem::take(&mut via.rs.reader().lens);
        let read = self.read_lens(at, leaf, &kb, ask, seq, via, &mut lens);
        let got = read.and_then(|()| match kb.end_value(&lens) {
            Some(value) => self.end(at, seq, value, ask, via, out),
            None => Err(corrupt("an end value without a place")),
        });
        via.rs.reader().lens = lens;
        got
    }

    /// Appends the entry of block `b` of the frame with first page `no` and key
    /// block `kb` to the cache, and returns it. `unpack` appends the block's
    /// bytes; `scratch` is a buffer to write the entry in.
    pub(super) fn admit<C: ReadCache + ?Sized>(
        &self,
        kb: &KeyBlock<'_>,
        no: u32,
        b: &BlockAt,
        cache: &mut C,
        scratch: &mut Vec<u8>,
        unpack: impl FnOnce(&mut Vec<u8>) -> Result<()>,
    ) -> Result<Arc<CachedPage>> {
        scratch.clear();
        kb.slice(b.rows.clone(), scratch);
        let keys = scratch.len();
        unpack(scratch)?;
        if scratch.len() - keys != b.raw {
            return Err(corrupt("a value block of another length"));
        }
        let p = CachedPage::entry(scratch);
        self.keep(BlockId::entry(no, b.no), Arc::clone(&p), cache);
        Ok(p)
    }

    /// Admits the keys of the frame with first page `no`, without values, to the cache:
    /// its key block `keys`, with header `head`. `scratch`: as in [`Table::admit`].
    pub(super) fn admit_keys<C: ReadCache + ?Sized>(
        &self,
        keys: &[u8],
        head: &Head,
        no: u32,
        cache: &mut C,
        scratch: &mut Vec<u8>,
    ) {
        scratch.clear();
        KeyBlock::keys_entry(keys, head, scratch);
        self.keep(BlockId::keys(no), CachedPage::entry(scratch), cache);
    }

    fn keep<C: ReadCache + ?Sized>(&self, id: BlockId, p: Arc<CachedPage>, cache: &mut C) {
        if let Some(old) = cache.insert_block(self.footer.object_id, id, p) {
            recycle_into(old, cache.frames());
        }
    }

    // ───────────────────────────── joined reads ─────────────────────────────

    /// Before a read of pages `[start, end)` for one key of a `multi_get`:
    /// reads with them what the next keys need ([`ReadScratch::join`]). Not on
    /// a shell, whose index is not in memory.
    fn join<C: ReadCache + ?Sized>(
        &self,
        start: u32,
        end: u32,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
    ) {
        if self.shell.is_some() || sc.ahead().is_none() {
            return;
        }
        let mut near = sc.near;
        let open = sc.frame.as_ref().map(|f| f.at);
        sc.join(
            &*self.file,
            (start, end),
            |hash| filter_may_contain(&self.footer, &self.filter, hash),
            |key, snapshot| self.next_need(key, snapshot, open, cache, &mut near),
        );
    }

    /// Where `key` leads, from memory alone: the first page of its frame, and the
    /// pages `[start, end)` a get of it would read now: those of its end value
    /// if the note or a cached block names it, else the first page of its frame,
    /// unless that is the one at `open`. `None`: past the last key, or something
    /// does not make sense (the key's own read then says so).
    fn next_need<C: ReadCache + ?Sized>(
        &self,
        key: &[u8],
        snapshot: Seq,
        open: Option<u64>,
        cache: &mut C,
        near: &mut Near,
    ) -> Option<(u32, Option<(u32, u32)>)> {
        let at = self.index.find(key, snapshot, self.k, near).ok()??;
        let (id, page) = (self.footer.object_id, at.page());
        let value = |v: EndValue<'_>, cache: &mut C| {
            let raw = v.raw as usize;
            if is_cut(raw) && cache.peek_block(id, BlockId::whole(page)).is_some() {
                return None;
            }
            let few = v.lens.len() <= BLOCKS_KEPT;
            let mut all = v.pieces(page);
            let missing = |p: &PieceAt| {
                !few || cache
                    .peek_block(id, BlockId::piece(page, p.no as usize))
                    .is_none()
            };
            let first = all.find(missing)?;
            let end = all.last().unwrap_or(first).end();
            Some((
                (first.start() / PAGE) as u32,
                u32::try_from(end.div_ceil(PAGE)).ok()?,
            ))
        };
        if let Some(v) = self.noted(&at, key) {
            return Some((page, value(v, cache)));
        }
        let probe = |b| cache.peek_block(id, BlockId::entry(page, b));
        let Some((p, row)) = self.held_row(&at, key, snapshot, probe).ok()? else {
            let read = open != Some(at.at);
            return Some((page, read.then_some((page, page + 1))));
        };
        let kb = KeyBlock::parse_entry(p.all()).ok()?.0;
        let end = row.is_some_and(|i| kb.row(i).end_value);
        let v = self.note.find(at.no).filter(|_| end);
        Some((page, v.and_then(|v| value(v, cache))))
    }

    // ───────────────────────────── end values ─────────────────────────────

    /// Reads the lengths of the pieces of the end value of the frame at `at`, a
    /// shell's, into `lens`, if it is cut. If all of the value is wanted, the
    /// same read brings it.
    #[allow(clippy::too_many_arguments)]
    fn read_lens<C: ReadCache + ?Sized>(
        &self,
        at: &FrameAt<'_>,
        leaf: Option<u32>,
        kb: &KeyBlock<'_>,
        ask: &Ask<'_>,
        seq: Seq,
        via: &mut Via<'_, '_, C>,
        lens: &mut Vec<u16>,
    ) -> Result<()> {
        lens.clear();
        let raw = kb.row(kb.rows() - 1).raw as usize;
        if !is_cut(raw) {
            return Ok(());
        }
        let end = self.frame_end(at, leaf, via.cache, via.sc)?;
        let value = kb.end_value(&[]).map_or(0, |v| u64::from(v.at));
        let value = u64::from(at.page()) * PAGE + value;
        let list = end
            .checked_sub(list_len(raw) as u64)
            .filter(|&l| l >= value)
            .ok_or_else(|| corrupt("a frame ends before its end value"))?;
        // The page of the value's first byte may be here already, but a piece can
        // start in it and pass its end.
        let (from, to) = (value / PAGE, end.div_ceil(PAGE));
        let whole = clip(&ask.range, raw) == (0..raw) && to - from <= STEP_PAGES;
        let from = if whole { from } else { list / PAGE };
        let first = list / PAGE;
        let b = match via.sc.window(first as u32, to as u32) {
            Some(pages) => {
                let at = (list - first * PAGE) as usize;
                pages.as_flattened().get(at..at + list_len(raw))
            }
            None => {
                let pages = &mut via.rs.reader().pages;
                if pages.bytes(list..end).is_none() {
                    pages.fill(&*self.file, from, to)?;
                }
                pages.bytes(list..end)
            }
        };
        let b = b.ok_or_else(lost_pages)?;
        read_list(b, raw, piece_seed(self.seed, ask.hash, seq, LIST), lens)
    }

    /// Where the frame at `at` of a shell ends. `leaf`: its index page. The next
    /// one says it for the last frame of a page.
    pub(super) fn frame_end<C: ReadCache + ?Sized>(
        &self,
        at: &FrameAt<'_>,
        leaf: Option<u32>,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
    ) -> Result<u64> {
        if let Some(end) = at.end {
            return Ok(end);
        }
        let (Some(sh), Some(leaf)) = (&self.shell, leaf) else {
            return Err(corrupt("index: a frame without an end"));
        };
        let page = self.index_page(sh, leaf + 1, 0, cache, sc)?;
        let mut starts = Vec::new();
        starts_of(&self.view(&page)?, &mut starts);
        starts
            .first()
            .copied()
            .filter(|s| s / PAGE == u64::from(at.next_page))
            .ok_or_else(|| corrupt("index: a level 0 page starts at another frame"))
    }

    /// On a shell: appends the end value that is the version `ask.snapshot` of
    /// `ask.key`. Only its frame has its place, and only the index the end of its
    /// frame.
    pub(super) fn read_shell_end<C: ReadCache + ?Sized>(
        &self,
        ask: &Ask<'_>,
        via: &mut Via<'_, '_, C>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let lost = || corrupt("an end value is not where its frame was");
        let sh = self.shell.as_deref().ok_or_else(lost)?;
        let to = |v: &IndexPageView<'_>| v.seek_internal(ask.key, ask.snapshot);
        let (page, i) = self
            .shell_leaf(sh, to, via.cache, via.sc)?
            .ok_or_else(lost)?;
        let v = self.view(&page)?;
        let at = frame_of(&self.footer, v, i)?;
        self.first_page(&at, via.cache, via.sc)?;
        let keys = std::mem::take(&mut via.sc.keys);
        let got = self.in_frame(&at, Some(v.page_no()), &keys, ask, via, out);
        via.sc.keys = keys;
        match got? {
            Got::Value { seq, .. } if seq == ask.snapshot => Ok(()),
            _ => Err(lost()),
        }
    }

    /// The answer that is the end value `value` of the frame at `at`, a row of
    /// sequence number `seq`.
    fn end<C: ReadCache + ?Sized>(
        &self,
        at: &FrameAt<'_>,
        seq: Seq,
        value: EndValue<'_>,
        ask: &Ask<'_>,
        via: &mut Via<'_, '_, C>,
        out: &mut Vec<u8>,
    ) -> Result<Got> {
        let end = End {
            at: at.at,
            hash: ask.hash,
            seq,
            value,
        };
        if end.value.end(end.page()) > self.end_at_most(at) {
            return Err(corrupt("an end value passes the end of its frame"));
        }
        self.read_end(&end, &ask.range, via, out)?;
        let len = value.raw as usize;
        Ok(Got::Value { seq, len })
    }

    /// Appends the bytes `range` of the end value `end`, as far as it has them.
    /// Only the pages of their pieces are read, at most [`STEP_PAGES`] at once.
    ///
    /// The caller checked that the value ends in its frame.
    pub(super) fn read_end<C: ReadCache + ?Sized>(
        &self,
        end: &End<'_>,
        range: &Range<usize>,
        via: &mut Via<'_, '_, C>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let raw = end.value.raw as usize;
        let want = clip(range, raw);
        if want.is_empty() {
            return Ok(());
        }
        let (id, no) = (self.footer.object_id, end.page());
        if !via.cache.keeps_blocks() || !is_cut(raw) {
            return self.read_pieces(end, want, true, via, out);
        }
        let all = want == (0..raw);
        if let Some(p) = via.cache.get_block(id, BlockId::whole(no)) {
            return lend(via.sc, p, want, out);
        }
        let base = out.len();
        self.read_pieces(end, want, !all, via, out)?;
        if !all {
            return Ok(());
        }
        if via.cache.earns(id, BlockId::whole(no), raw) {
            let p = CachedPage::entry(&out[base..]);
            self.keep(BlockId::whole(no), Arc::clone(&p), via.cache);
            if via.sc.pin.wanted() {
                out.truncate(base);
                via.sc.pin = Slot::Held(p, 0, raw);
            }
        } else if via.sc.pin.wanted() {
            via.sc.pin = Slot::Passing;
        }
        Ok(())
    }

    /// Appends the bytes `want` of the end value `end` from its pieces, those that
    /// are cached and those in the file. `put`: the ones it reads go to the cache,
    /// if they are at most [`BLOCKS_KEPT`].
    fn read_pieces<C: ReadCache + ?Sized>(
        &self,
        end: &End<'_>,
        want: Range<usize>,
        put: bool,
        via: &mut Via<'_, '_, C>,
        out: &mut Vec<u8>,
    ) -> Result<()> {
        let raw = end.value.raw as usize;
        let (id, no) = (self.footer.object_id, end.page());
        let (first, behind) = (want.start / PIECE, want.end.div_ceil(PIECE));
        let pieces = || end.value.pieces(no).skip(first).take(behind - first);
        let keeps = via.cache.keeps_blocks() && behind - first <= BLOCKS_KEPT;
        // One piece can be lent.
        let one = behind - first == 1 && via.sc.pin.wanted();
        // The bytes of piece `p` that are wanted.
        let part = |p: &PieceAt| {
            let from = p.no as usize * PIECE;
            let len = raw_of(raw, p.no as usize);
            want.start.max(from) - from..(want.end - from).min(len)
        };
        let mut held: [Option<Arc<CachedPage>>; BLOCKS_KEPT] = [const { None }; BLOCKS_KEPT];
        if keeps {
            for (p, held) in (first..behind).zip(&mut held) {
                *held = via.cache.get_block(id, BlockId::piece(no, p));
            }
        }
        // The first page, if this read has it. It was checked.
        let here = via.sc.frame.as_ref().filter(|f| f.at == end.at);
        let here = here.map(|f| Arc::clone(&f.page));
        let missing = |p: &PieceAt| {
            let held = held.get(p.no as usize - first).is_some_and(|h| h.is_some());
            !held && (p.sum || here.is_none())
        };
        let mut far = pieces().filter(missing);
        if let Some(a) = far.next() {
            let to = far.last().unwrap_or(a).end();
            // Not while a joined read still holds pages from here on: the next
            // keys wait for them.
            let from = (a.start() / PAGE) as u32;
            if via.sc.window_end() <= from {
                self.join(from, to.div_ceil(PAGE) as u32, via.cache, via.sc);
            }
        }
        // All of it at once, with the unpacker's room, so that it does not grow
        // by doubling.
        out.reserve(decoded_room(want.len()));
        let far_end = pieces().filter(missing).last().map_or(0, |p| p.end());
        let mut first_checked = false;
        for p in pieces() {
            let part = part(&p);
            let len = raw_of(raw, p.no as usize);
            let slot = p.no as usize - first;
            if let Some(h) = held.get(slot).and_then(|h| h.as_ref()) {
                if one {
                    return lend(via.sc, Arc::clone(h), part, out);
                }
                let b = h.all().get(part).ok_or_else(|| corrupt("a cached piece"))?;
                out.extend_from_slice(b);
                continue;
            }
            let bytes = p.start()..p.end();
            let r = via.rs.reader();
            let b = match &here {
                Some(page) if !p.sum => {
                    let from = (p.at % PAGE) as usize;
                    &page.bytes()[from..from + usize::from(p.stored)]
                }
                _ => {
                    let (from, to) = (bytes.start / PAGE, bytes.end.div_ceil(PAGE));
                    let lent = via.sc.window(from as u32, to as u32);
                    let b = match lent {
                        Some(pages) => {
                            let at = (bytes.start - from * PAGE) as usize;
                            let len = (bytes.end - bytes.start) as usize;
                            pages.as_flattened().get(at..at + len)
                        }
                        None => {
                            if r.pages.bytes(bytes.clone()).is_none() {
                                let to = far_end.div_ceil(PAGE).min(from + STEP_PAGES).max(to);
                                r.pages.fill(&*self.file, from, to)?;
                            }
                            r.pages.bytes(bytes.clone())
                        }
                    };
                    if !p.sum && !first_checked {
                        // The sum of the first page stands for this piece.
                        let page = match lent {
                            Some(pages) => pages.first(),
                            None => r.pages.page(from),
                        };
                        let page = page.ok_or_else(lost_pages)?;
                        let (none, keys) = (&self.no_dict, &mut r.scratch);
                        header::open(page, end.at, self.seed, none, self.k, keys)?;
                        first_checked = true;
                    }
                    b.ok_or_else(lost_pages)?
                }
            };
            let stored = if p.sum {
                let (sum, stored) = b.split_at(SUM);
                if xxh3(stored, piece_seed(self.seed, end.hash, end.seq, p.no)) != get_u64(sum, 0) {
                    return Err(corrupt(format!("checksum of the piece at byte {}", p.at)));
                }
                stored
            } else {
                b
            };
            let whole = part == (0..len);
            let base = out.len();
            let to = if whole {
                &mut *out
            } else {
                r.scratch.clear();
                &mut r.scratch
            };
            let from = to.len();
            unpack(stored, len, end.value.dict, via.dicts, to)?;
            if keeps && put {
                let entry = CachedPage::entry(&to[from..]);
                self.keep(
                    BlockId::piece(no, p.no as usize),
                    Arc::clone(&entry),
                    via.cache,
                );
                if one {
                    out.truncate(base);
                    return lend(via.sc, entry, part, out);
                }
            }
            if !whole {
                out.truncate(base);
                out.extend_from_slice(&r.scratch[part]);
            }
        }
        Ok(())
    }

    // ───────────────────────────── a shell's index ─────────────────────────────

    /// A cached page's keys.
    pub(super) fn view<'p>(&self, page: &'p CachedPage) -> Result<IndexPageView<'p>> {
        page.view(self.k)
            .ok_or_else(|| corrupt("the cache returned a page of another kind"))
    }

    /// The level 0 page and entry that `to` leads to, from the root down: it
    /// picks an entry of each page. `None`: past the last key.
    pub(super) fn shell_leaf<C: ReadCache + ?Sized>(
        &self,
        sh: &Shell,
        to: impl Fn(&IndexPageView<'_>) -> usize,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
    ) -> Result<Option<(Arc<CachedPage>, usize)>> {
        let f = &self.footer;
        let lost = || corrupt("index: a page out of place");
        let mut page = Arc::clone(sh.root().ok_or_else(lost)?);
        let mut no = f.index_root;
        for level in (0..f.index_levels).rev() {
            let v = self.view(&page)?;
            let i = to(&v);
            if i >= v.len() {
                return Ok(None);
            }
            if level == 0 {
                return Ok(Some((page, i)));
            }
            // Children lie before their parents, so the walk ends.
            let child = v.aux().checked_add(i as u32);
            let child = child
                .filter(|c| (f.index_first..no).contains(c))
                .ok_or_else(lost)?;
            let next = self.index_page(sh, child, level - 1, cache, sc)?;
            let below = self.view(&next)?;
            let last = below.len() - 1;
            if !planted(Canary::DescentSkipsSeparator)
                && (below.seq_at(last) != v.seq_at(i)
                    || !below.key_ref(last).eq_with(&v.key_ref(i), self.k))
            {
                return Err(corrupt("index: a separator is not its page's last key"));
            }
            recycle_into(std::mem::replace(&mut page, next), cache.frames());
            no = child;
        }
        Err(lost())
    }

    /// Page `no` of the index, from the cache, or read, checked and admitted.
    pub(super) fn index_page<C: ReadCache + ?Sized>(
        &self,
        sh: &Shell,
        no: u32,
        level: u8,
        cache: &mut C,
        sc: &mut ReadScratch<'_>,
    ) -> Result<Arc<CachedPage>> {
        let id = self.footer.object_id;
        if let Some(p) = cache.get_meta(id, no, MetaClass::Index) {
            sh.stats().hits.fetch_add(1, Relaxed);
            return Ok(p);
        }
        let mut p = sc.read_frame(&*self.file, no, cache.frames())?;
        let f = &self.footer;
        let meta = match check_page(f, p.bytes(), no, level, self.seed, self.k) {
            Ok(v) => v.detach(),
            Err(e) => {
                recycle(p);
                return Err(e);
            }
        };
        Arc::make_mut(&mut p).meta = Some(meta);
        sh.stats().reads.fetch_add(1, Relaxed);
        let kept = Arc::clone(&p);
        if let Some(old) = cache.insert_meta(id, no, MetaClass::Index, kept, meta_priority()) {
            recycle_into(old, cache.frames());
        }
        Ok(p)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io;

    use super::*;
    use crate::compress::Codec;
    use crate::frame::SHARE;
    use crate::key::{Kind, MAX_SEQ};
    use crate::page::ObjectIdentity;
    use crate::table::{TableBuilder, TableOptions};
    use crate::table_base::sink::MemSink;

    #[derive(Debug)]
    struct Mem(Vec<PageBuf>, std::sync::atomic::AtomicU64);

    impl ReadableFile for Mem {
        fn read_exact_at(&self, offset: u64, buf: &mut [u8]) -> io::Result<()> {
            let at = offset as usize;
            buf.copy_from_slice(&self.0.as_flattened()[at..at + buf.len()]);
            self.1.fetch_add(1, Relaxed);
            Ok(())
        }
        fn len(&self) -> u64 {
            (self.0.len() * PAGE_SIZE) as u64
        }
    }

    /// A cache that keeps every block, counts the probes and can hide blocks.
    #[derive(Default)]
    struct Keep {
        held: HashMap<u64, Arc<CachedPage>>,
        probes: u64,
        hide: Option<u16>,
    }
    impl ReadCache for Keep {
        fn keeps_blocks(&self) -> bool {
            true
        }
        fn get_block_at(
            &mut self,
            _: u64,
            id: BlockId,
            _: usize,
            _: usize,
        ) -> Option<Arc<CachedPage>> {
            self.probes += 1;
            let no = id.key() & 15;
            if self.hide.is_some_and(|h| h >> no & 1 == 1) {
                return None;
            }
            self.held.get(&id.key()).cloned()
        }
        fn insert_block(
            &mut self,
            _: u64,
            id: BlockId,
            p: Arc<CachedPage>,
        ) -> Option<Arc<CachedPage>> {
            self.held.insert(id.key(), p)
        }
    }

    const ID: ObjectIdentity = ObjectIdentity {
        store_uuid: *b"frame-entry-test",
        origin_shard: 0,
        object_id: 9,
        nonce: 5,
    };

    type Row = (Vec<u8>, Seq, Kind, Vec<u8>);

    /// Rows of every kind: versions that fill blocks and frames, keys that differ
    /// late, tombstones, empty, long and cut values, packed and not.
    fn rows() -> Vec<Row> {
        let mut rows = Vec::new();
        for i in 0..900u64 {
            let key = format!("user{:03}/{:05}", i / 40, i * 2).into_bytes();
            let versions = match i % 50 {
                7 => 60,
                n if n % 9 == 0 => 3,
                _ => 1,
            };
            for v in (1..=versions).rev() {
                let mut x = key_hash(&(i * 1_000 + v).to_le_bytes());
                let len = match x % 40 {
                    0 => 9_000,
                    1 | 2 => 0,
                    3..=5 => 3_500,
                    6 => 4_096,
                    7 => 20_000,
                    n => 20 * n as usize,
                };
                let value: Vec<u8> = if i % 100 < 50 {
                    std::iter::repeat_with(|| {
                        x = x.wrapping_mul(0x2545_F491_4F6C_DD1D).rotate_left(17) ^ i;
                        x as u8
                    })
                    .take(len)
                    .collect()
                } else {
                    let text = format!("{x} is the value of {i}, version {v}; ");
                    text.bytes().cycle().take(len).collect()
                };
                let dead = x % 11 == 3;
                rows.push(if dead {
                    (key.clone(), 10 * v, Kind::Tombstone, Vec::new())
                } else {
                    (key.clone(), 10 * v, Kind::Value, value)
                });
            }
        }
        rows
    }

    fn table(rows: &[Row]) -> (Table, Arc<Mem>) {
        let o = TableOptions {
            codec: Codec::Simdlz,
            ..TableOptions::default()
        };
        let mut b = TableBuilder::new(MemSink::default(), o, ID, None);
        for (k, s, kind, v) in rows {
            b.add(k, *s, *kind, v).unwrap();
        }
        let (sink, meta) = b.finish().unwrap();
        let mem = Arc::new(Mem(sink.pages, Default::default()));
        let file: Arc<dyn ReadableFile> = mem.clone();
        (Table::open(file, meta.pages, &ID).unwrap(), mem)
    }

    /// The entries of a frame have all its rows, in order, and nothing else.
    #[test]
    fn the_entries_of_a_frame_are_its_rows() {
        let rows = rows();
        let (t, _) = table(&rows);
        let (mut row, mut keys, mut bytes) = (0, Vec::new(), Vec::new());
        let (mut ends, mut most) = (0, 0);
        for no in 0.. {
            let Some(at) = t.index.nth(no, t.k) else {
                break;
            };
            let mut page = [0; PAGE_SIZE];
            t.file
                .read_exact_at(u64::from(at.page()) * PAGE, &mut page)
                .unwrap();
            let head = t.open_frame(&page, &at, &mut keys).unwrap();
            let kb = KeyBlock::parse_known(&keys, &head).unwrap();
            let blocks = kb.blocks().max(1);
            assert_eq!(t.index.entries(no), blocks);
            for b in 0..blocks {
                let first = kb.first_row(b);
                let b = kb.block_of(first);
                let unpack = |o: &mut Vec<u8>| unpack_block(&page, &b, head.dict, &t, o);
                let p = t
                    .admit(&kb, at.page(), &b, &mut NoCache, &mut bytes, unpack)
                    .unwrap();
                most = most.max(p.all().len());
                let (e, values) = KeyBlock::parse_entry(p.all()).unwrap();
                assert_eq!(e.rows(), b.rows.len());
                let one = b.rows.clone().filter(|&r| kb.raw(r) as usize == b.raw);
                assert!(b.raw <= SHARE || one.count() == 1);
                for i in 0..e.rows() {
                    let (k, s, kind, v) = &rows[row];
                    assert!(e.cmp_key(i, k).is_eq(), "row {row}");
                    let info = e.row(i);
                    assert_eq!(info, kb.row(first + i), "row {row}");
                    assert_eq!((info.seq, info.delete), (*s, *kind == Kind::Tombstone));
                    assert_eq!(info.raw as usize, v.len());
                    let mut out = Vec::new();
                    let got = in_block(&e, i, values, &(0..usize::MAX), &mut out).unwrap();
                    assert_eq!(got.is_none(), info.end_value, "row {row}");
                    assert!(info.end_value || out == *v, "row {row}");
                    ends += usize::from(info.end_value);
                    assert_eq!(e.find(k, *s, t.k), Some(i), "row {row}");
                    row += 1;
                }
            }
        }
        assert_eq!(row, rows.len());
        // The largest is a value alone in its block.
        assert!(ends > 10 && most <= PIECE + 2_048, "{ends} {most}");
    }

    fn ask<'q>(key: &'q [u8], snapshot: Seq) -> Ask<'q> {
        Ask {
            key,
            hash: key_hash(key),
            snapshot,
            range: 0..usize::MAX,
        }
    }

    /// Whatever blocks a cache holds, and whether the index leads to them or not, a
    /// read gives the version a reader sees; it reads only if it must.
    #[test]
    fn any_part_of_the_blocks_gives_the_same_answers() {
        let rows = rows();
        let (mut t, mut mem) = table(&rows);
        let mut r = Reader::default();
        let mut keys: Vec<&[u8]> = rows.iter().map(|r| &r.0[..]).collect();
        keys.dedup();
        let absent: Vec<Vec<u8>> = keys.iter().map(|k| [k, &b"+"[..]].concat()).collect();
        let mut cache = Keep::default();
        let (mut out, mut once) = (Vec::new(), 0);
        for round in 0..6u64 {
            // From the 4th round on without the places of the blocks, as on a shell.
            if round == 3 {
                (t, mem) = table(&rows);
            }
            let all = keys.iter().copied();
            for (n, key) in all.chain(absent.iter().map(Vec::as_slice)).enumerate() {
                for snapshot in [MAX_SEQ, 305, 25, 9] {
                    let want = rows
                        .iter()
                        .find(|r| r.0 == key && r.1 <= snapshot)
                        .map(|r| (r.1, r.2, &r.3));
                    let mask = key_hash(&(round * 100_000 + n as u64).to_le_bytes()) as u16;
                    cache.hide = (round % 3 == 1).then_some(mask);
                    let (reads, probes) = (mem.1.load(Relaxed), cache.probes);
                    let mut sc = ReadScratch::new();
                    let ask = ask(key, snapshot);
                    let got = t.read(&ask, &t, &mut cache, &mut sc, &mut r, &mut out);
                    let got = got.unwrap();
                    let (reads, probes) = (mem.1.load(Relaxed) - reads, cache.probes - probes);
                    match want {
                        Some((seq, Kind::Value, v)) => {
                            assert_eq!(got, Got::Value { seq, len: v.len() });
                            assert!(out == *v, "{key:?} at {snapshot}");
                            if round == 2 && snapshot == MAX_SEQ {
                                assert_eq!(reads, 0, "{key:?}");
                                once += u64::from(probes == 1);
                            }
                        }
                        Some((seq, ..)) => assert_eq!(got, Got::Tombstone { seq }),
                        None => assert_eq!(got, Got::Absent, "{key:?} at {snapshot}"),
                    }
                }
            }
        }
        // Nearly every key has 4 bytes of its own behind the prefix of its frame.
        println!("{once} of {} keys took one probe", keys.len());
        assert!(once > 500, "{once}");
    }

    /// A miss unpacks and admits one block of its frame.
    #[test]
    fn a_miss_admits_one_block() {
        let rows = rows();
        let (t, mem) = table(&rows);
        let mut cache = Keep::default();
        let (mut r, mut out) = (Reader::default(), Vec::new());
        for i in (5..rows.len()).step_by(211) {
            let (key, seq, _, v) = &rows[i];
            let (before, held) = (mem.1.load(Relaxed), cache.held.len());
            let mut sc = ReadScratch::new();
            let ask = ask(key, *seq);
            t.read(&ask, &t, &mut cache, &mut sc, &mut r, &mut out)
                .unwrap();
            assert!(mem.1.load(Relaxed) - before <= 2);
            let took = cache.held.len() - held;
            assert!(took <= 1 + v.len().div_ceil(PIECE), "{took} for row {i}");
        }
    }
}
