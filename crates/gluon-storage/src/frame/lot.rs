//! A lot: consecutive rows that one encoder turns into finished frames. What it
//! makes of them depends on the rows and the dictionary alone, so a table has the
//! same bytes with any number of encoders.
//!
//! **Filling a frame.** Blocks are packed as they fill. The first that does not
//! fit is cut between two rows, after a guess from what its own rows pack to, and
//! packed at most [`TRIES`] times in all. The key block is packed when the frame
//! is full; until then its size is the one that the ratio of the last one gives.
//! If it is larger than that, the last rows go to the next frame. If it is
//! smaller, rows are added.
//!
//! **An end value** is one that is cut, or that does not fit the first page. A
//! value of at most [`SHARE`] bytes is one only if it does not fit a page alone.
//! A longer one that does not fit goes where it leaves less room free: behind this
//! frame, or in the next one. Its pieces are packed once.

use std::mem::{swap, take};
use std::ops::Range;
use std::sync::Arc;

use crate::coding::{get_u32, get_u64, xxh3};
use crate::compress::{TableEncDict, ValueEncoder};
use crate::error::Result;
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq, key_hash};
use crate::page::PAGE_SIZE;

use super::encode::{RowRef, Shape, encode};
use super::value::{self, LIST, SUM, is_cut, piece_seed, pieces_of};
use super::{KEYS_RAW, MAX_BLOCKS, MAX_ROWS, PIECE, SHARE, TAIL_MIN, UNIT, corrupt, header};

/// The most a lot counts for its rows: the bytes of the keys and values and 16
/// for each row, where a key counts for at least [`KEY_MIN`]. A longer value is
/// written as a stream.
pub(super) const LOT: usize = 512 << 10;
/// A key takes a byte in each key plane, and there are 32: with this a frame is
/// never larger than its rows count for, but for a few bytes.
const KEY_MIN: usize = 32;
/// Unpacked bytes of the pieces of a stream that one encoder packs at once.
pub(super) const GROUP: usize = 4 * PIECE;
/// Bytes in front of the key and the value of a row in [`Lot::rows`]: the sequence
/// number with the flags, `u32` value length, `u32` key length.
const HEAD: usize = 16;
// So a merge can take [`Lot::raw`] from what it counts for its rows.
const _: () = assert!(HEAD as u64 == crate::compaction::ENTRY_OVERHEAD);
const DELETE: u64 = 1 << 56;
const SAME_KEY: u64 = 1 << 57;

/// The most the rows of a lot hold: a row that is alone in its lot passes the
/// limit by its key.
pub(super) const ROWS_HELD: usize = LOT + HEAD + MAX_KEY_LEN;
/// The most frames of a lot, about: two that touch count for more than a page.
const FRAMES: usize = 264;
/// The most the frames of a lot take: their rows, 36 bytes for each frame, the room
/// in front of pieces and what the encoder writes over.
const FRAMES_HELD: usize = ROWS_HELD + (26 << 10);
/// With the list of the frames and the lengths of their pieces.
pub(super) const OUT_HELD: usize = FRAMES_HELD + FRAMES * (size_of::<Framed>() + 2);
/// The most an encoder holds beside them: the place of each row, and the blocks
/// it works on, unpacked and packed, with their rows.
pub(super) const SCRATCH: usize = 108 << 10;

/// Blocks of at most this many bytes are not packed.
const MIN_PACK: usize = 64;
/// How often the last block of a frame is packed, and how often the key block
/// before the frame is taken as it is.
const TRIES: usize = 3;
/// A frame with at most this many bytes free is full.
const FREE: usize = 64;
/// Room for two first pages in front of the pieces of a value whose frame is not
/// closed yet: that of the frame before and its own.
const AHEAD: usize = 3 * PAGE_SIZE;
/// More than the checksums of all pieces of a value take.
const SUMS: usize = 512;
const _: () = assert!(LOT / PIECE * SUM < SUMS);

/// What all lots of a table share.
#[derive(Debug)]
pub(super) struct Ctx {
    /// The object seed.
    pub seed: u64,
    pub pack: bool,
    pub dict: Option<Arc<TableEncDict>>,
}

/// One row of a lot.
#[derive(Debug, Clone, Copy)]
pub(super) struct Row<'a> {
    pub row: RowRef<'a>,
    /// Its key is that of the row before it in the table.
    same_key: bool,
    /// Empty if it is written as a stream.
    value: &'a [u8],
}

impl Row<'_> {
    fn raw(&self) -> usize {
        self.row.raw as usize
    }

    fn is_stream(&self) -> bool {
        self.raw() > LOT
    }
}

/// The end value of a frame.
#[derive(Debug, Clone, Copy)]
pub(super) struct End {
    /// Its place from the start of the first page.
    pub at: u16,
    pub same_key: bool,
    /// Its pieces do not follow.
    pub stream: bool,
}

/// A finished frame. Its bytes lie in [`Lot::out`]: the stored key block, what
/// follows it, and the list of the lengths of a cut value.
#[derive(Debug)]
pub(super) struct Framed {
    /// Where it starts and where the next one does, from the start of the lot.
    pub at: u32,
    pub end: u32,
    pub body: u32,
    /// The place of its last row in [`Lot::rows`].
    last: u32,
    pub keys: u16,
    pub keys_raw: u16,
    pub list: u16,
    pub rows: u8,
    pub blocks: u8,
    pub value: Option<End>,
    /// The lengths of its pieces in [`Lot::lens`].
    pub lens: Range<u16>,
}

/// Rows, and then their frames; or some pieces of a stream.
#[derive(Debug)]
pub(super) struct Lot {
    /// The rows one behind the other; or unpacked bytes of a stream.
    rows: Vec<u8>,
    /// What the rows count for ([`LOT`]).
    count: usize,
    pub out: Vec<u8>,
    pub frames: Vec<Framed>,
    pub lens: Vec<u16>,
    /// Unpacked bytes of all packed value blocks and pieces.
    pub packed_raw: u64,
    /// Whether anything is packed.
    pub packed: bool,
    /// `out` holds pieces, each behind its checksum, and no frames.
    pub group: bool,
}

impl Lot {
    pub(super) fn new() -> Lot {
        Lot {
            rows: Vec::with_capacity(ROWS_HELD),
            count: 0,
            out: Vec::new(),
            frames: Vec::new(),
            lens: Vec::new(),
            packed_raw: 0,
            packed: false,
            group: false,
        }
    }

    /// Empties it; the buffers stay.
    pub(super) fn clear(&mut self) {
        self.rows.clear();
        self.out.clear();
        self.frames.clear();
        self.lens.clear();
        (self.count, self.packed_raw) = (0, 0);
        (self.packed, self.group) = (false, false);
    }

    pub(super) fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// The bytes of its keys and values and [`HEAD`] for each row, without the value
    /// of a stream.
    pub(super) fn raw(&self) -> usize {
        self.rows.len()
    }

    /// Whether it has room for frames.
    pub(super) fn has_out(&self) -> bool {
        self.out.capacity() > 0
    }

    /// Exchanges the room for frames with that of `other`; both have none in it.
    pub(super) fn swap_out(&mut self, other: &mut Lot) {
        swap(&mut self.out, &mut other.out);
        swap(&mut self.frames, &mut other.frames);
        swap(&mut self.lens, &mut other.lens);
    }

    /// Bytes it holds.
    pub(super) fn held(&self) -> usize {
        self.rows.capacity()
            + self.out.capacity()
            + self.frames.capacity() * size_of::<Framed>()
            + self.lens.capacity() * size_of::<u16>()
    }

    /// Whether a row still goes in; an empty lot takes every row.
    pub(super) fn takes(&self, key: usize, value: usize) -> bool {
        let value = if value > LOT { 0 } else { value };
        self.rows.is_empty() || self.count + HEAD + key.max(KEY_MIN) + value <= LOT
    }

    /// Adds a row, and gives the place for its value, which has the length it says
    /// unless it is a stream.
    pub(super) fn add(&mut self, row: &RowRef<'_>, same_key: bool) -> &mut [u8] {
        let raw = row.raw as usize;
        let value = if raw > LOT { 0 } else { raw };
        self.count += HEAD + row.key.len().max(KEY_MIN) + value;
        let flags = if row.delete { DELETE } else { 0 } | if same_key { SAME_KEY } else { 0 };
        let b = &mut self.rows;
        b.extend_from_slice(&(row.seq | flags).to_le_bytes());
        b.extend_from_slice(&row.raw.to_le_bytes());
        // A key is at most 1,024 bytes long.
        b.extend_from_slice(&(row.key.len() as u32).to_le_bytes());
        b.extend_from_slice(row.key);
        let at = b.len();
        b.resize(at + value, 0);
        &mut b[at..]
    }

    /// Adds a row whose value is at hand.
    pub(super) fn add_with(&mut self, row: &RowRef<'_>, same_key: bool, value: &[u8]) {
        let none = RowRef { raw: 0, ..*row };
        let at = self.rows.len();
        self.add(&none, same_key);
        self.rows[at + 8..at + 12].copy_from_slice(&row.raw.to_le_bytes());
        self.rows.extend_from_slice(value);
        self.count += value.len();
    }

    /// Makes it a group of pieces of a stream, `raw` bytes of it.
    pub(super) fn pieces(&mut self, raw: usize) -> &mut [u8] {
        self.group = true;
        self.rows.resize(raw, 0);
        &mut self.rows
    }

    /// The last row of `f`.
    pub(super) fn last_row(&self, f: &Framed) -> RowRef<'_> {
        row_at(&self.rows, f.last as usize).0.row
    }

    /// Turns the rows into frames.
    pub(super) fn run(&mut self, ctx: &Ctx, enc: &mut Option<ValueEncoder>) -> Result<()> {
        self.frames.reserve_exact(FRAMES);
        self.lens.reserve_exact(FRAMES);
        let mut at = Vec::with_capacity(self.count / (HEAD + KEY_MIN) + 1);
        let mut next = 0;
        while next < self.rows.len() {
            // Below `ROWS_HELD`.
            at.push(next as u32);
            next = row_at(&self.rows, next).1;
        }
        let mut f = Filler {
            rows: Rows {
                bytes: &self.rows,
                at,
            },
            pack: Packer::new(ctx, enc)?,
            out: &mut self.out,
            base: 0,
            frames: &mut self.frames,
            lens: &mut self.lens,
            packed_raw: 0,
            packed: false,
            at: 0,
            first: 0,
            stored: Vec::with_capacity(MAX_ROWS),
            refs: Vec::with_capacity(MAX_ROWS),
            blocks: Vec::with_capacity(MAX_BLOCKS),
            vals: Vec::with_capacity(PAGE_SIZE),
            shape: Shape::default(),
            packs: 0,
            exact: false,
            key_ratio: (3, 4),
            value_ratio: None,
            pending: None,
            s: Scratch::default(),
        };
        f.fill()?;
        (self.packed_raw, self.packed) = (f.packed_raw, f.packed);
        Ok(())
    }

    /// Packs the pieces of a stream from piece `no` on, each with its checksum in
    /// front.
    pub(super) fn run_pieces(
        &mut self,
        ctx: &Ctx,
        enc: &mut Option<ValueEncoder>,
        (hash, seq): (u64, Seq),
        no: usize,
    ) -> Result<()> {
        let mut pack = Packer::new(ctx, enc)?;
        for (i, raw) in self.rows.chunks(PIECE).enumerate() {
            let at = self.out.len();
            self.out.extend_from_slice(&[0; SUM]);
            let n = pack.value(raw, &mut self.out);
            // A value has at most 4,096 pieces.
            let sum = xxh3(
                &self.out[at + SUM..],
                piece_seed(ctx.seed, hash, seq, (no + i) as u32),
            );
            self.out[at..at + SUM].copy_from_slice(&sum.to_le_bytes());
            self.lens.push(n as u16);
            if n < raw.len() {
                self.packed_raw += raw.len() as u64;
                self.packed = true;
            }
        }
        Ok(())
    }
}

/// The row at place `at` of `b`, which [`Lot::add`] wrote, and the place of the
/// next.
fn row_at(b: &[u8], at: usize) -> (Row<'_>, usize) {
    let (word, raw) = (get_u64(b, at), get_u32(b, at + 8));
    let key = at + HEAD;
    let value = key + get_u32(b, at + 12) as usize;
    let in_lot = if raw as usize > LOT { 0 } else { raw as usize };
    let end = value + in_lot;
    let row = Row {
        row: RowRef {
            key: &b[key..value],
            seq: word & MAX_SEQ,
            delete: word & DELETE != 0,
            raw,
        },
        same_key: word & SAME_KEY != 0,
        value: &b[value..end],
    };
    (row, end)
}

#[derive(Debug)]
struct Rows<'l> {
    bytes: &'l [u8],
    at: Vec<u32>,
}

impl<'l> Rows<'l> {
    fn len(&self) -> usize {
        self.at.len()
    }

    fn get(&self, i: usize) -> Row<'l> {
        row_at(self.bytes, self.at[i] as usize).0
    }
}

/// Makes room for `more` bytes, by doubling, but not above what a lot can need.
fn grow(out: &mut Vec<u8>, more: usize) {
    let need = out.len() + more;
    if need > out.capacity() {
        let to = need.max((2 * out.capacity()).min(FRAMES_HELD));
        out.reserve_exact(to - out.len());
    }
}

struct Packer<'e> {
    /// `None`: nothing is packed.
    enc: Option<&'e mut ValueEncoder>,
    ctx: &'e Ctx,
}

impl<'e> Packer<'e> {
    fn new(ctx: &'e Ctx, enc: &'e mut Option<ValueEncoder>) -> Result<Packer<'e>> {
        if ctx.pack && enc.is_none() {
            *enc = Some(ValueEncoder::new()?);
        }
        Ok(Packer {
            enc: enc.as_mut().filter(|_| ctx.pack),
            ctx,
        })
    }

    /// Appends `raw`, a value block or a piece, packed if that saves an eighth.
    /// Returns its stored length.
    fn value(&mut self, raw: &[u8], out: &mut Vec<u8>) -> usize {
        self.block(
            raw,
            self.ctx.dict.as_deref(),
            raw.len() - raw.len() / 8,
            out,
        )
    }

    /// Appends the key block `raw`, packed if that saves anything.
    fn keys(&mut self, raw: &[u8], out: &mut Vec<u8>) -> usize {
        self.block(raw, None, raw.len().saturating_sub(1), out)
    }

    fn block(
        &mut self,
        raw: &[u8],
        dict: Option<&TableEncDict>,
        most: usize,
        out: &mut Vec<u8>,
    ) -> usize {
        let at = out.len();
        if let Some(enc) = self.enc.as_mut().filter(|_| raw.len() > MIN_PACK) {
            grow(out, simdlz::compressed_buffer_len(raw.len()));
            if enc.pack_block(raw, dict, most, out) {
                return out.len() - at;
            }
        }
        grow(out, raw.len());
        out.extend_from_slice(raw);
        raw.len()
    }
}

/// `n` by `ratio`, rounded up.
fn by(n: usize, (part, whole): (usize, usize)) -> usize {
    (n * part).div_ceil(whole.max(1))
}

/// Where an end value ends that starts at `at` of its first page, with its list
/// of `list` bytes, and whether it passes the page.
fn end_of(at: usize, lens: &[u16], list: usize) -> (usize, bool) {
    let end = value::pieces(at as u64, PAGE_SIZE as u64, lens)
        .last()
        .map_or(at, |p| p.end() as usize);
    (end + list, end > PAGE_SIZE)
}

/// Where the next frame may start, behind a frame that ends at `end`. `passes`:
/// behind an end value that passes the first page.
fn next_start(end: usize, passes: bool) -> usize {
    let at = end.next_multiple_of(UNIT);
    let room = PAGE_SIZE - at % PAGE_SIZE;
    if passes && room >= TAIL_MIN {
        at
    } else {
        end.next_multiple_of(PAGE_SIZE)
    }
}

/// The room behind that place that no frame uses.
fn lost((end, passes): (usize, bool)) -> usize {
    let at = next_start(end, passes);
    if at.is_multiple_of(PAGE_SIZE) {
        at - end
    } else {
        0
    }
}

/// A value block of the open frame.
#[derive(Debug, Clone, Copy)]
struct Block {
    /// Its first row in the lot; rows without bytes in front of it are not its.
    row: usize,
    /// Where it starts in `vals`.
    at: usize,
    raw: usize,
    stored: usize,
}

/// The packed pieces of a value whose frame is not closed.
#[derive(Debug)]
struct Pending {
    row: usize,
    /// Where they lie in `out`, without gaps.
    from: usize,
    lens: Vec<u16>,
}

/// Buffers that are used again.
#[derive(Debug, Default)]
struct Scratch<'l> {
    /// The rows of a block, its unpacked bytes, two blocks packed, and for each
    /// number of its rows the unpacked bytes and those of the key block.
    rows: Vec<Row<'l>>,
    raw: Vec<u8>,
    best: Vec<u8>,
    next: Vec<u8>,
    sizes: Vec<(u32, u32)>,
    /// The key block, unpacked and stored.
    keys_raw: Vec<u8>,
    keys: Vec<u8>,
}

/// Fills the frames of one lot.
struct Filler<'l, 'e> {
    rows: Rows<'l>,
    pack: Packer<'e>,
    out: &'l mut Vec<u8>,
    /// Where the bytes of the next frame go in `out`. Behind lie pending pieces.
    base: usize,
    frames: &'l mut Vec<Framed>,
    lens: &'l mut Vec<u16>,
    packed_raw: u64,
    packed: bool,
    // The open frame: its place from the start of the lot, its first row, for each
    // row the packed length, and its rows.
    at: usize,
    first: usize,
    stored: Vec<u16>,
    refs: Vec<RowRef<'l>>,
    blocks: Vec<Block>,
    /// The stored value blocks.
    vals: Vec<u8>,
    shape: Shape<'l>,
    /// How often its key block was packed.
    packs: usize,
    /// Count key blocks as unpacked: a single row did not fit as was guessed.
    exact: bool,
    // What the last key block and the last shared block packed to.
    key_ratio: (usize, usize),
    value_ratio: Option<(usize, usize)>,
    pending: Option<Pending>,
    s: Scratch<'l>,
}

impl<'l> Filler<'l, '_> {
    fn n(&self) -> usize {
        self.stored.len()
    }

    /// Where the frame starts in its first page.
    fn start(&self) -> usize {
        self.at % PAGE_SIZE
    }

    /// What a key block of `raw` bytes will take.
    fn keys_guess(&self, raw: usize) -> usize {
        if self.exact {
            raw
        } else {
            (by(raw, self.key_ratio) + 2).min(raw)
        }
    }

    /// What `raw` bytes of a shared block will take; a short one packs worse.
    fn value_guess(&self, raw: usize) -> usize {
        match self.value_ratio {
            Some(r) => (by(raw, r) + raw / 128 + 1).min(raw),
            None => raw,
        }
    }

    /// Where the value bytes would end in the page with a key block of `keys`
    /// bytes.
    fn used(&self, keys: usize) -> usize {
        self.start() + header::LEN + keys + self.vals.len()
    }

    fn fill(&mut self) -> Result<()> {
        let all = self.rows.len();
        let mut i = 0;
        loop {
            while i < all {
                if self.n() == 0 {
                    self.first = i;
                }
                i = if self.n() == MAX_ROWS {
                    self.close(i, false)?
                } else if self.rows.get(i).raw() > SHARE {
                    self.single(i)?
                } else {
                    self.shared(i)?
                };
            }
            if self.n() == 0 {
                break;
            }
            i = self.close(i, false)?;
        }
        self.out.truncate(self.base);
        // The next lot starts on a page.
        if let Some(f) = self.frames.last_mut() {
            f.end = f.end.next_multiple_of(PAGE_SIZE as u32);
        }
        Ok(())
    }

    /// Adds a block of rows from `i` on, or as many of them as fit. Returns the
    /// next row; the frame is closed if it was full.
    fn shared(&mut self, i: usize) -> Result<usize> {
        let n = self.n();
        let full = self.blocks.len() == MAX_BLOCKS;
        let mut rows = take(&mut self.s.rows);
        rows.clear();
        let (mut shape, mut raw) = (self.shape, 0);
        // The most rows that fit a key block, and the shape with them.
        let mut fits = (0, shape);
        for j in i..self.rows.len().min(i + MAX_ROWS - n) {
            let r = self.rows.get(j);
            if r.raw() > SHARE || raw + r.raw() > SHARE || (full && r.raw() > 0) {
                break;
            }
            raw += r.raw();
            shape.push(&r.row, r.same_key);
            rows.push(r);
            if shape.raw_len() <= KEYS_RAW {
                fits = (rows.len(), shape);
            } else if shape.least() > KEYS_RAW {
                break;
            }
        }
        let (all, shape) = fits;
        rows.truncate(all);
        let got = if all == 0 { 0 } else { self.cut(&rows, &shape) };
        if got > 0 {
            let shape = (got == all).then_some(shape);
            self.put(i, &rows[..got], shape, self.s.best.len());
            self.vals.extend_from_slice(&self.s.best);
        }
        self.s.rows = rows;
        if got == 0 && n == 0 {
            // Not even one row: on the next page, or behind the page.
            if self.start() > 0 {
                self.at = self.at.next_multiple_of(PAGE_SIZE);
                return Ok(i);
            }
            return self.single(i);
        }
        if got < all || all == 0 {
            self.close(i + got, all > 0)
        } else {
            Ok(i + got)
        }
    }

    /// How many of `rows` fit the frame as one block, which is then in `s.best`.
    /// `shape`: that of the frame with all of them.
    fn cut(&mut self, rows: &[Row<'l>], shape: &Shape<'l>) -> usize {
        let all = rows.len();
        // The unpacked bytes and those of the key block with the first 1, 2, ..
        // rows; most blocks fit whole and do not need them.
        let mut sizes = take(&mut self.s.sizes);
        sizes.clear();
        // The most rows of `lo..=hi` that should fit.
        let guess = |f: &Self, sizes: &mut Vec<(u32, u32)>, lo: usize, hi: usize| {
            if sizes.is_empty() {
                // At most `SHARE`, and a little above `KEYS_RAW`.
                let (mut shape, mut raw) = (f.shape, 0);
                sizes.extend(rows.iter().map(|r| {
                    shape.push(&r.row, r.same_key);
                    raw += r.raw();
                    (raw as u32, shape.raw_len() as u32)
                }));
            }
            (lo..=hi).rev().find(|&k| {
                let (raw, keys) = sizes[k - 1];
                f.used(f.keys_guess(keys as usize)) + f.value_guess(raw as usize) <= PAGE_SIZE
            })
        };
        let raw: usize = rows.iter().map(Row::raw).sum();
        let whole = self.used(self.keys_guess(shape.raw_len())) + self.value_guess(raw);
        let (mut lo, mut hi) = (0, all + 1);
        let mut k = all;
        if whole > PAGE_SIZE && self.value_ratio.is_some() {
            k = match guess(self, &mut sizes, 1, all) {
                Some(k) => k,
                None if self.n() == 0 => 1,
                // The guess may be wrong for this row, if there is much room.
                None if self.used(self.keys_guess(sizes[0].1 as usize)) + 4 * FREE < PAGE_SIZE => 1,
                None => 0,
            };
        }
        for tries in 1.. {
            if k == 0 {
                break;
            }
            self.gather(&rows[..k]);
            let mut next = take(&mut self.s.next);
            next.clear();
            let stored = self.pack.value(&self.s.raw, &mut next);
            self.s.next = next;
            if !self.s.raw.is_empty() {
                self.value_ratio = Some((stored, self.s.raw.len()));
            }
            let keys = if k == all {
                shape.raw_len()
            } else {
                sizes[k - 1].1 as usize
            };
            let used = self.used(self.keys_guess(keys)) + stored;
            if used <= PAGE_SIZE {
                lo = k;
                swap(&mut self.s.best, &mut self.s.next);
                if used + FREE >= PAGE_SIZE {
                    break;
                }
            } else {
                hi = k;
            }
            if lo + 1 == hi || (tries >= TRIES && (lo > 0 || self.n() > 0)) {
                break;
            }
            k = match guess(self, &mut sizes, lo + 1, hi - 1) {
                Some(k) => k,
                None if lo > 0 => break,
                None if tries + 1 < TRIES => (hi / 2).max(1),
                None => 1,
            };
        }
        self.s.sizes = sizes;
        lo
    }

    /// The unpacked bytes of `rows` into `s.raw`.
    fn gather(&mut self, rows: &[Row<'_>]) {
        self.s.raw.clear();
        for r in rows {
            self.s.raw.extend_from_slice(r.value);
        }
    }

    /// Adds `rows`, which start at row `i` and are one block of `stored` bytes; the
    /// caller appends it to `vals`. `shape`: that of the frame with them, if it is
    /// known.
    fn put(&mut self, i: usize, rows: &[Row<'l>], shape: Option<Shape<'l>>, mut stored: usize) {
        for (j, r) in (i..).zip(rows) {
            self.refs.push(r.row);
            if r.raw() > 0 && stored > 0 {
                self.blocks.push(Block {
                    row: j,
                    at: self.vals.len(),
                    raw: rows.iter().map(Row::raw).sum(),
                    stored,
                });
                // At most `PIECE`.
                self.stored.push(stored as u16);
                stored = 0;
            } else {
                self.stored.push(0);
            }
        }
        match shape {
            Some(s) => self.shape = s,
            None => (rows.iter()).for_each(|r| self.shape.push(&r.row, r.same_key)),
        }
    }

    /// Adds row `i`, whose value has a block of its own, or closes the frame
    /// before it. Returns the next row.
    fn single(&mut self, i: usize) -> Result<usize> {
        let r = self.rows.get(i);
        let mut shape = self.shape;
        shape.push(&r.row, r.same_key);
        let used = self.used(self.keys_guess(shape.raw_len()));
        if shape.raw_len() > KEYS_RAW {
            return self.close(i, false);
        }
        if used > PAGE_SIZE {
            if self.n() > 0 {
                return self.close(i, false);
            }
            self.next_page()?;
            return Ok(i);
        }
        if r.is_stream() {
            return self.end_with(i, &[]);
        }
        // With room for this frame's first page in front of them.
        let near = self.base + 2 * PAGE_SIZE;
        let pending = self.pending.take();
        let p = match pending.filter(|p| p.row == i && p.from >= near) {
            Some(p) => p,
            None => self.pack_pieces(i, r.value),
        };
        let cut = is_cut(r.raw());
        let list = if cut { value::list_len(r.raw()) } else { 0 };
        let stored: usize = p.lens.iter().map(|&l| usize::from(l)).sum();
        if !cut && self.blocks.len() == MAX_BLOCKS {
            self.pending = Some(p);
            return self.close(i, false);
        }
        if used + stored + list <= PAGE_SIZE && !cut {
            self.put_single(i, p);
            return Ok(i + 1);
        }
        if used + stored + list > PAGE_SIZE && self.n() > 0 {
            let here = lost(end_of(used, &p.lens, list));
            let free = PAGE_SIZE
                - self
                    .used(self.keys_guess(self.shape.raw_len()))
                    .min(PAGE_SIZE);
            let mut alone = Shape::default();
            alone.push(&r.row, false);
            let alone = header::LEN + alone.raw_len();
            let next = if alone + stored + list <= PAGE_SIZE {
                0
            } else {
                lost(end_of(alone, &p.lens, list))
            };
            if here > free + next {
                self.pending = Some(p);
                return self.close(i, false);
            }
        }
        let lens = p.lens.clone();
        self.pending = Some(p);
        self.end_with(i, &lens)
    }

    /// Adds row `i` with the packed block `p`, which fits.
    fn put_single(&mut self, i: usize, p: Pending) {
        let stored = usize::from(p.lens[0]);
        self.put(i, &[self.rows.get(i)], None, stored);
        let block = &self.out[p.from..p.from + stored];
        self.vals.extend_from_slice(block);
        // Kept: the key block may turn out too large for it.
        self.pending = Some(p);
    }

    /// Moves the frame without rows to the next page.
    fn next_page(&mut self) -> Result<()> {
        if self.start() == 0 {
            return Err(corrupt("a row that fits no page"));
        }
        self.at = self.at.next_multiple_of(PAGE_SIZE);
        Ok(())
    }

    /// Packs the pieces of row `i`'s value behind the room for its frame.
    fn pack_pieces(&mut self, i: usize, raw: &[u8]) -> Pending {
        let from = self.base + AHEAD;
        self.out.truncate(self.base);
        grow(self.out, AHEAD + raw.len());
        self.out.resize(from, 0);
        let mut lens = Vec::with_capacity(pieces_of(raw.len()));
        for piece in raw.chunks(PIECE) {
            // At most `PIECE`.
            lens.push(self.pack.value(piece, self.out) as u16);
        }
        Pending { row: i, from, lens }
    }

    /// Adds row `i` with its end value, whose packed pieces are pending with the
    /// lengths `lens`, and closes the frame. If its key block does not fit after
    /// all, the row stays for the next frame.
    fn end_with(&mut self, i: usize, lens: &[u16]) -> Result<usize> {
        let r = self.rows.get(i);
        let cut = is_cut(r.raw());
        let before = self.shape;
        self.shape.push(&r.row, r.same_key);
        self.refs.push(r.row);
        if !cut {
            self.stored.push(lens[0]);
        }
        let n = self.refs.len();
        self.pack_keys()?;
        let used = self.used(self.s.keys.len());
        let whole = !cut && used + usize::from(lens[0]) <= PAGE_SIZE;
        if used <= PAGE_SIZE && !whole {
            let end = End {
                at: used as u16,
                same_key: n > 1 && r.same_key,
                stream: r.is_stream(),
            };
            self.emit(n, Some(end), lens)?;
            return Ok(i + 1);
        }
        self.shape = before;
        self.refs.pop();
        if !cut {
            self.stored.pop();
        }
        if whole {
            // It fits after all, so it is a block like others.
            if let Some(p) = self.pending.take() {
                self.put_single(i, p);
            }
            return Ok(i + 1);
        }
        if n > 1 {
            return self.close(i, false);
        }
        self.exact = true;
        Ok(i)
    }

    /// Packs the key block of the open frame.
    fn pack_keys(&mut self) -> Result<()> {
        self.s.keys_raw.clear();
        self.s.keys.clear();
        encode(&self.refs, &self.stored, &mut self.s.keys_raw)?;
        let stored = self.pack.keys(&self.s.keys_raw, &mut self.s.keys);
        self.key_ratio = (stored, self.shape.raw_len());
        self.packs += 1;
        Ok(())
    }

    /// Closes the frame before row `i`. Returns the next row: an earlier one if
    /// the key block left less room than was guessed. With `more`, a frame that
    /// has room for row `i` after all stays open.
    fn close(&mut self, mut i: usize, more: bool) -> Result<usize> {
        loop {
            self.pack_keys()?;
            let used = self.used(self.s.keys.len());
            if used <= PAGE_SIZE {
                let more = more && self.packs < TRIES && self.n() < MAX_ROWS;
                if more && used + FREE < PAGE_SIZE && self.has_room(i) {
                    return Ok(i);
                }
                self.emit(self.n(), None, &[])?;
                return Ok(i);
            }
            self.drop_rows(used - PAGE_SIZE);
            i = self.first + self.n();
            if self.n() == 0 {
                self.exact = true;
                return Ok(i);
            }
        }
    }

    /// Whether row `i`, whose value may share a block, should fit the open frame.
    fn has_room(&self, i: usize) -> bool {
        if i >= self.rows.len() {
            return false;
        }
        let r = self.rows.get(i);
        let mut shape = self.shape;
        shape.push(&r.row, r.same_key);
        let keys = self.keys_guess(shape.raw_len());
        r.raw() <= SHARE && self.used(keys) + self.value_guess(r.raw()) <= PAGE_SIZE
    }

    /// Takes rows from the end of the frame that hold about `excess` stored bytes.
    fn drop_rows(&mut self, excess: usize) {
        let n = self.n();
        let keys = self.s.keys.len() / n;
        let (from, stored) = match self.blocks.last() {
            Some(b) => (b.row - self.first, b.stored),
            None => (0, 0),
        };
        let rows = n - from;
        let gone = excess.div_ceil(stored / rows + keys + 1).clamp(1, rows);
        let last = self.blocks.pop();
        if let Some(b) = last {
            self.vals.truncate(b.at);
        }
        self.stored.truncate(from);
        self.refs.truncate(from);
        self.shape = Shape::default();
        for j in self.first..self.first + from {
            let r = self.rows.get(j);
            self.shape.push(&r.row, r.same_key);
        }
        // A value with a block of its own goes: its packed bytes may still be there.
        let alone = last.is_some_and(|b| b.raw > SHARE);
        let keep = if alone { 0 } else { rows - gone };
        if keep > 0 {
            let i = self.first + from;
            let kept: Vec<Row<'l>> = (i..i + keep).map(|j| self.rows.get(j)).collect();
            self.gather(&kept);
            self.s.best.clear();
            let stored = self.pack.value(&self.s.raw, &mut self.s.best);
            self.put(i, &kept, None, stored);
            self.vals.extend_from_slice(&self.s.best);
        }
    }

    /// Appends `b` to the frames; pieces that would lie in its place are packed
    /// again later.
    fn append(&mut self, b: &[u8]) {
        let end = self.base + b.len();
        if self.pending.as_ref().is_some_and(|p| p.from < end + SUMS) {
            self.pending = None;
            self.out.truncate(self.base);
        }
        if self.out.len() < end {
            grow(self.out, end - self.out.len());
            self.out.resize(end, 0);
        }
        self.out[self.base..end].copy_from_slice(b);
        self.base = end;
    }

    /// Writes the frame of the first `n` rows, whose key block is packed, and
    /// opens the next behind it.
    fn emit(&mut self, n: usize, value: Option<End>, lens: &[u16]) -> Result<()> {
        let last = self.first + n - 1;
        let row = self.rows.get(last);
        let (keys, vals) = (take(&mut self.s.keys), take(&mut self.vals));
        self.append(&keys);
        self.append(&vals);
        let mut at = self.used(keys.len()) + vals.len();
        let mut body = vals.len();
        for b in &self.blocks {
            if b.stored < b.raw {
                self.packed_raw += b.raw as u64;
                self.packed = true;
            }
        }
        self.packed |= keys.len() < self.s.keys_raw.len();
        let from_lens = self.lens.len();
        let mut list = 0;
        let (mut end, mut passes) = (at, false);
        if value.is_some_and(|v| !v.stream) {
            let Some(p) = self.pending.take().filter(|p| p.row == last) else {
                return Err(corrupt("the pieces of a value are gone"));
            };
            let hash = key_hash(row.row.key);
            let ctx = self.pack.ctx;
            let seed = |no| piece_seed(ctx.seed, hash, row.row.seq, no);
            let mut from = p.from;
            for (no, &len) in (0u32..).zip(lens) {
                let len = usize::from(len);
                if at + len > PAGE_SIZE {
                    // `SUMS` bytes lie between, so no piece is written over.
                    let sum = xxh3(&self.out[from..from + len], seed(no));
                    self.out[self.base..self.base + SUM].copy_from_slice(&sum.to_le_bytes());
                    self.base += SUM;
                    (at, body) = (at + SUM, body + SUM);
                    passes = true;
                }
                self.out.copy_within(from..from + len, self.base);
                (from, self.base) = (from + len, self.base + len);
                (at, body) = (at + len, body + len);
                let raw = value::raw_of(row.raw(), no as usize);
                if len < raw {
                    self.packed_raw += raw as u64;
                    self.packed = true;
                }
            }
            self.out.truncate(self.base);
            if is_cut(row.raw()) {
                value::put_list(lens, seed(LIST), self.out);
                list = self.out.len() - self.base;
                self.base = self.out.len();
            }
            self.lens.extend_from_slice(lens);
            end = at + list;
        }
        if let Some(f) = self.frames.last_mut() {
            f.end = self.at as u32;
        }
        let page = self.at - self.start();
        let next = page + next_start(end, passes);
        // A lot has at most 2 MiB of pages, a key block 16 KiB, and a value in a lot
        // 32 pieces.
        self.frames.push(Framed {
            at: self.at as u32,
            // Where the next one starts, unless it moves to the next page.
            end: next as u32,
            body: body as u32,
            last: self.rows.at[last],
            keys: keys.len() as u16,
            keys_raw: self.s.keys_raw.len() as u16,
            list: list as u16,
            rows: n as u8,
            blocks: self.blocks.len() as u8,
            value,
            lens: from_lens as u16..self.lens.len() as u16,
        });
        (self.s.keys, self.vals) = (keys, vals);
        self.vals.clear();
        self.stored.clear();
        self.refs.clear();
        self.blocks.clear();
        self.shape = Shape::default();
        (self.at, self.packs, self.exact) = (next, 0, false);
        Ok(())
    }
}

#[cfg(test)]
impl Lot {
    /// Cuts its last row short, so that the encoder that gets it panics.
    pub(super) fn damage(&mut self) {
        self.rows.pop();
    }
}

#[cfg(test)]
mod tests {
    use super::super::encode::PUSHED;
    use super::*;
    use crate::fs::SimRng;

    /// Makes frames of rows with these keys and values of a byte. Returns the hash
    /// of all bytes and places, the number of rows of each frame, and how many rows
    /// were added to a shape.
    fn frames(keys: &[Vec<u8>]) -> (u64, Vec<usize>, usize) {
        let ctx = Ctx {
            seed: 1,
            pack: true,
            dict: None,
        };
        let (mut hash, mut rows, mut enc) = (0, Vec::new(), None);
        let mut lot = Lot::new();
        let before = PUSHED.get();
        let mut i = 0;
        while i < keys.len() {
            lot.clear();
            while i < keys.len() && lot.takes(keys[i].len(), 1) {
                let row = RowRef {
                    key: &keys[i],
                    seq: 7,
                    delete: false,
                    raw: 1,
                };
                lot.add_with(&row, false, b"x");
                i += 1;
            }
            lot.run(&ctx, &mut enc).unwrap();
            hash = xxh3(&lot.out, hash);
            for f in &lot.frames {
                hash = xxh3(&f.at.to_le_bytes(), hash ^ u64::from(f.rows));
                rows.push(f.rows.into());
            }
        }
        assert_eq!(rows.iter().sum::<usize>(), keys.len());
        (hash, rows, PUSHED.get() - before)
    }

    /// The rows behind the last that can fit are not looked at. The hashes are those
    /// of a writer that looked at all of them.
    #[test]
    fn long_keys_are_measured_a_few_times() {
        let mut wrong = Vec::new();
        for (len, n, want) in [
            (16, 20_000, 0x4025_e11b_7802_15cc),
            (200, 3000, 0x8e22_e9c5_abc3_cee5),
            (1000, 1500, 0xe91f_94ef_66a2_f06f_u64),
        ] {
            let mut rng = SimRng::new(len as u64);
            let mut keys = vec![vec![0u8; len]; n];
            for k in &mut keys {
                k.fill_with(|| rng.next_u64() as u8);
            }
            keys.sort();
            let (hash, frames, pushed) = frames(&keys);
            let each = pushed / n;
            println!(
                "keys of {len}: {hash:#x}, {} frames, {each} a row",
                frames.len()
            );
            if hash != want || each > 60 {
                wrong.push((len, hash, each));
            }
        }
        assert!(wrong.is_empty(), "(key length, hash, times): {wrong:x?}");
    }

    /// The size of a key block is at first a little too high if only some keys pass
    /// the planes. A row that shortens the prefix makes it exact, and smaller: rows
    /// that seemed too many fit again.
    #[test]
    fn a_key_block_that_seems_too_large_may_fit_with_more_rows() {
        let mut keys = Vec::new();
        for g in 0..60u8 {
            for i in 0..245u8 {
                let (part, i) = if i < 240 { (b'a', i) } else { (b'b', i - 240) };
                let mut k = vec![1, g, part, i];
                k.resize(if (part, i) == (b'a', 120) { 1024 } else { 34 }, b'x');
                keys.push(k);
            }
        }
        let (hash, frames, _) = frames(&keys);
        let (mut at, mut seemed) = (0, 0);
        for n in frames {
            let (mut shape, mut least, mut too_large) = (Shape::default(), 0, false);
            for key in &keys[at..at + n] {
                let row = RowRef {
                    key,
                    seq: 7,
                    delete: false,
                    raw: 1,
                };
                shape.push(&row, false);
                assert!(least <= shape.least() && shape.least() <= shape.raw_len());
                least = shape.least();
                too_large |= shape.raw_len() > KEYS_RAW;
            }
            seemed += usize::from(too_large);
            at += n;
        }
        println!("{seemed} such frames, {hash:#x}");
        assert!(seemed > 0, "fixture");
        assert_eq!(hash, 0x03ec_935d_5068_2030, "{hash:#x}");
    }
}
