//! The index of a frame: places where a reader can start, in the last trailer.

use xxhash_rust::xxh3::Xxh3;

use super::{int, low32, TRAILER_HEAD, WORD};
use crate::Error;

/// The tag of the trailer.
pub(super) const TAG: u32 = 1;
/// What the footer ends with, so also the frame.
const MAGIC: [u8; 4] = *b"SDLX";
/// The bytes behind the points.
pub(super) const FOOTER: usize = 40;
/// The most points in an index. This limits the memory of a reader.
const MOST_POINTS: usize = 1 << 16;
/// The most bytes that a point takes: two numbers of 64 bits, with 7 bits in each byte.
const POINT_MAX: usize = 20;

/// The start of a record.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(super) struct Place {
    /// How much content is before it in its frame.
    pub(super) content: u64,
    /// How many bytes of the frame are before it.
    pub(super) stored: u64,
}

// ------------------------------------------------------------------ writing

/// Collects the points of a frame of any length, in memory that grows up to a fixed size. When it is
/// full, it drops about every second point.
pub(super) struct Table {
    /// Point `i` is in the part that [`Table::part`] says. The parts are allocated one after another,
    /// whole, so growing copies nothing and never needs old and new memory at once.
    parts: [Vec<Place>; Table::PARTS],
    len: usize,
    /// The least content from one point to the next.
    gap: u64,
}

impl Table {
    /// The points in the first part and in the second. Each of the others has as many as all before.
    const FIRST: usize = 64;
    const PARTS: usize = 7;
    const MOST: usize = Table::FIRST << (Table::PARTS - 1);
    pub(super) const GAP: u64 = 64 * 1024;
    /// The heap memory of a table that has all its parts.
    pub(super) const MEMORY: usize = Table::MOST * size_of::<Place>();

    /// Allocates nothing.
    pub(super) fn new() -> Table {
        Table {
            parts: [const { Vec::new() }; Table::PARTS],
            len: 0,
            gap: Table::GAP,
        }
    }
    /// Allocates the parts for `points` points at once, so that offering that many allocates nothing.
    pub(super) fn with_room(points: usize) -> Table {
        let mut t = Table::new();
        for k in 0..Table::PARTS {
            // Every part starts at the number of points in the ones before.
            let start = if k > 0 { Table::FIRST << (k - 1) } else { 0 };
            if start < points {
                t.set(start, Place::default());
            }
        }
        t
    }
    /// Keeps the memory.
    pub(super) fn clear(&mut self) {
        self.len = 0;
        self.gap = Table::GAP;
    }
    pub(super) fn capacity(&self) -> usize {
        self.parts.iter().map(Vec::capacity).sum::<usize>() * size_of::<Place>()
    }
    /// Where point `i` is: the part, how many points that has, and the place in it.
    fn part(i: usize) -> (usize, usize, usize) {
        match (i / Table::FIRST).checked_ilog2() {
            None => (0, Table::FIRST, i),
            Some(k) => (k as usize + 1, Table::FIRST << k, i - (Table::FIRST << k)),
        }
    }
    /// Point `i`, which is below `len`.
    fn point(&self, i: usize) -> Place {
        let (part, _, at) = Table::part(i);
        self.parts[part][at]
    }
    /// `i` is below [`Table::MOST`].
    fn set(&mut self, i: usize, p: Place) {
        let (part, size, at) = Table::part(i);
        let part = &mut self.parts[part];
        if part.is_empty() {
            *part = vec![Place::default(); size];
        }
        part[at] = p;
    }
    /// A record with content starts at `p`, behind the ones before.
    pub(super) fn offer(&mut self, p: Place) {
        while self.gap_before(p) >= self.gap {
            if self.len < Table::MOST {
                self.set(self.len, p);
                self.len += 1;
                return;
            }
            self.gap *= 2;
            let (mut last, mut kept) = (0, 0);
            for i in 0..self.len {
                let q = self.point(i);
                if q.content - last >= self.gap {
                    last = q.content;
                    self.set(kept, q);
                    kept += 1;
                }
            }
            self.len = kept;
        }
    }
    /// How much content is between the last point and `p`.
    fn gap_before(&self, p: Place) -> u64 {
        let last = match self.len {
            0 => 0,
            n => self.point(n - 1).content,
        };
        p.content - last
    }
}

/// Writes the number to the start of `dst`, with 7 bits in each byte. Returns how many bytes it took.
fn put(dst: &mut [u8], mut v: u64) -> usize {
    let mut n = 0;
    while v >= 0x80 {
        dst[n] = v as u8 | 0x80;
        v >>= 7;
        n += 1;
    }
    dst[n] = v as u8;
    n + 1
}

/// The trailer with the points of a table. It is written in parts, and needs no memory for the whole.
pub(super) struct IndexWriter {
    /// Where the first record starts. It is not stored.
    first: Place,
    head: [u8; TRAILER_HEAD],
    footer: [u8; FOOTER],
    /// The next part: the head, then each point, then the footer.
    next: usize,
    /// How many bytes of the next part are written.
    passed: usize,
    /// How many bytes are left.
    left: usize,
}

impl IndexWriter {
    /// `first` is the length of the header, `end` is behind the last record, `others` is the length of
    /// the trailers between that and the index, and `last_check` is the check of the last record, or 0.
    pub(super) fn new(
        table: &Table,
        first: u64,
        end: Place,
        others: u64,
        h: u32,
        last_check: u32,
    ) -> IndexWriter {
        let first = Place {
            content: 0,
            stored: first,
        };
        let mut hash = Xxh3::new();
        let mut len = 0;
        let mut b = [0; POINT_MAX];
        for i in 0..table.len {
            let n = put_point(table, first, i, &mut b);
            hash.update(&b[..n]);
            len += n;
        }
        let mut footer = [0; FOOTER];
        footer[..4].copy_from_slice(&(table.len as u32).to_le_bytes());
        footer[4..12].copy_from_slice(&end.content.to_le_bytes());
        footer[12..20].copy_from_slice(&end.stored.to_le_bytes());
        footer[20..28].copy_from_slice(&others.to_le_bytes());
        let n = ((len + FOOTER) as u32).to_le_bytes();
        footer[28..32].copy_from_slice(&n);
        hash.update(&footer[..32]);
        let check = (hash.digest() as u32)
            .wrapping_add(h)
            .wrapping_add(last_check);
        footer[32..36].copy_from_slice(&check.to_le_bytes());
        footer[36..].copy_from_slice(&MAGIC);

        let mut head = [0; TRAILER_HEAD];
        head[..4].copy_from_slice(&TAG.to_le_bytes());
        head[4..8].copy_from_slice(&n);
        let n_check = low32(&head[..8]).wrapping_add(h);
        head[8..].copy_from_slice(&n_check.to_le_bytes());
        IndexWriter {
            first,
            head,
            footer,
            next: 0,
            passed: 0,
            left: TRAILER_HEAD + len + FOOTER,
        }
    }
    /// How many bytes are left to write.
    pub(super) fn left(&self) -> usize {
        self.left
    }
    /// Writes the next bytes to `dst`, as many as fit, and returns how many. `table` is the one that this
    /// was made for.
    pub(super) fn write(&mut self, table: &Table, dst: &mut [u8]) -> usize {
        let mut at = 0;
        while self.left > 0 && at < dst.len() {
            let mut point = [0; POINT_MAX];
            let part = match self.next {
                0 => &self.head[..],
                i if i <= table.len => {
                    let n = put_point(table, self.first, i - 1, &mut point);
                    &point[..n]
                }
                _ => &self.footer[..],
            };
            let rest = &part[self.passed..];
            let n = rest.len().min(dst.len() - at);
            dst[at..at + n].copy_from_slice(&rest[..n]);
            at += n;
            self.left -= n;
            self.passed += n;
            if self.passed == part.len() {
                self.next += 1;
                self.passed = 0;
            }
        }
        at
    }
}

/// Writes point `i` of the table to `dst`, as its distance from the one before or from `first`.
fn put_point(table: &Table, first: Place, i: usize, dst: &mut [u8; POINT_MAX]) -> usize {
    let before = if i > 0 { table.point(i - 1) } else { first };
    let p = table.point(i);
    let n = put(dst, p.content - before.content);
    n + put(&mut dst[n..], p.stored - before.stored)
}

/// The most bytes that the index of a frame of this many blocks can take.
pub(super) fn most_len(blocks: usize) -> usize {
    TRAILER_HEAD + FOOTER + blocks.min(Table::MOST) * POINT_MAX
}

// ------------------------------------------------------------------ reading

/// The last bytes of an index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Footer {
    /// How many points are stored. The start of the first record is not.
    points: usize,
    /// The length of the content, and of the header and all records.
    pub(super) end: Place,
    /// The length of the trailers between the last record and this one.
    pub(super) others: u64,
    /// The opaque bytes of this trailer.
    pub(super) len: usize,
    check: u32,
}

impl Footer {
    /// None if `b`, of [`FOOTER`] bytes, is not the end of an index.
    pub(super) fn parse(b: &[u8]) -> Result<Option<Footer>, Error> {
        if b[36..] != MAGIC {
            return Ok(None);
        }
        let (points, len) = (int(&b[..4]) as usize, int(&b[28..32]) as usize);
        if points > MOST_POINTS
            || !(2 * points..=POINT_MAX * points).contains(&len.wrapping_sub(FOOTER))
        {
            return Err(Error::Corrupt);
        }
        Ok(Some(Footer {
            points,
            end: Place {
                content: int(&b[4..12]),
                stored: int(&b[12..20]),
            },
            others: int(&b[20..28]),
            len,
            check: int(&b[32..36]) as u32,
        }))
    }
    /// Reads the points from the opaque bytes `b`, which end with this footer. The first one is
    /// `first`, the start of the first record. `least` is the length of the shortest record.
    pub(super) fn points(
        &self,
        b: &[u8],
        h: u32,
        last_check: u32,
        first: u64,
        least: u64,
    ) -> Result<Vec<Place>, Error> {
        let check = low32(&b[..self.len - 8])
            .wrapping_add(h)
            .wrapping_add(last_check);
        if check != self.check {
            return Err(Error::ChecksumMismatch);
        }
        let mut b = &b[..self.len - FOOTER];
        let mut points = Vec::with_capacity(self.points + 1);
        let mut at = Place {
            content: 0,
            stored: first,
        };
        points.push(at);
        for _ in 0..self.points {
            let content = take(&mut b)?;
            let stored = take(&mut b)?;
            let left = self.end.stored - at.stored;
            // Each point leaves something for the ones behind it, so nothing can overflow.
            if content == 0
                || content >= self.end.content - at.content
                || stored < least
                || left.checked_sub(stored).is_none_or(|left| left < least)
            {
                return Err(Error::Corrupt);
            }
            at.content += content;
            at.stored += stored;
            points.push(at);
        }
        if !b.is_empty() {
            return Err(Error::Corrupt);
        }
        Ok(points)
    }
}

/// Reads a number from the start of `b`. Only its shortest form is valid.
fn take(b: &mut &[u8]) -> Result<u64, Error> {
    let mut v = 0;
    for shift in (0..64).step_by(7) {
        let (&x, rest) = b.split_first().ok_or(Error::Corrupt)?;
        *b = rest;
        if (x == 0 && shift > 0) || (x > 1 && shift == 63) {
            break;
        }
        v |= ((x & 0x7F) as u64) << shift;
        if x < 0x80 {
            return Ok(v);
        }
    }
    Err(Error::Corrupt)
}

/// The shortest record with content, or if there is none, the end.
pub(super) fn least_record(check: usize) -> u64 {
    (WORD + 1 + check) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_have_one_form() {
        for v in [0, 1, 127, 128, 16_383, 16_384, u64::MAX >> 1, u64::MAX] {
            let mut b = [0; 10];
            let n = put(&mut b, v);
            assert_eq!(n, (64 - v.leading_zeros() as usize).div_ceil(7).max(1));
            let mut rest = &b[..n];
            assert_eq!((take(&mut rest), rest.len()), (Ok(v), 0));
            assert_eq!(take(&mut &b[..n - 1]), Err(Error::Corrupt));
        }
        let long = [0xFF; 11];
        let mut over = [0xFF; 10];
        over[9] = 2;
        for b in [&[0x80, 0][..], &[0xFF, 0x80, 0], &long, &over] {
            assert_eq!(take(&mut &b[..]), Err(Error::Corrupt), "{b:?}");
        }
    }

    fn points(t: &Table) -> Vec<Place> {
        (0..t.len).map(|i| t.point(i)).collect()
    }

    /// The parts are full one after another.
    #[test]
    fn every_point_has_a_place() {
        let mut next = (0, 0);
        for i in 0..Table::MOST {
            let (part, size, at) = Table::part(i);
            assert_eq!((part, at), next);
            next = if at + 1 == size {
                (part + 1, 0)
            } else {
                (part, at + 1)
            };
        }
        assert_eq!(next, (Table::PARTS, 0));
    }

    /// The memory has a limit for any length, and points stay everywhere.
    #[test]
    fn a_table_stays_small_and_covers_everything() {
        for block in [256u64, 5000, 65_536] {
            let mut t = Table::new();
            let blocks = 1_500_000;
            for i in 1..blocks {
                t.offer(Place {
                    content: i * block,
                    stored: i * 100,
                });
                assert!(t.len <= Table::MOST);
                // Never more than twice what the points need, but for the first part.
                let used = t.capacity() / size_of::<Place>();
                assert!(t.gap > Table::GAP || used <= (2 * t.len).max(Table::FIRST));
            }
            assert_eq!(t.capacity(), Table::MEMORY);
            let end = blocks * block;
            let mut last = 0;
            for p in points(&t).iter().map(|p| p.content).chain([end]) {
                assert!(
                    p - last <= t.gap / Table::GAP * (Table::GAP + block),
                    "{p} behind {last}"
                );
                last = p;
            }
            assert!(t.gap == Table::GAP || t.gap <= 4 * end / Table::MOST as u64);
        }
    }

    /// A table with room has the memory of one that grew, and allocates nothing more.
    #[test]
    fn a_table_with_room_does_not_grow() {
        for n in [0, 1, 63, 64, 65, 128, 129, 4000, 4096, 5000] {
            let (mut t, mut grown) = (Table::with_room(n), Table::new());
            let room = t.capacity();
            for i in 1..=n as u64 {
                let p = Place {
                    content: i * 65_536,
                    stored: i,
                };
                t.offer(p);
                grown.offer(p);
            }
            assert_eq!((t.capacity(), grown.capacity()), (room, room), "{n}");
            assert_eq!(points(&t), points(&grown), "{n}");
        }
    }

    /// After a long frame, a table takes the same points as a new one.
    #[test]
    fn a_cleared_table_is_like_a_new_one() {
        let offer = |t: &mut Table, n: u64| {
            for i in 1..n {
                t.offer(Place {
                    content: i * 65_536,
                    stored: i * 100,
                });
            }
        };
        let mut t = Table::new();
        offer(&mut t, 10_000);
        assert!(t.gap > Table::GAP);
        t.clear();
        offer(&mut t, 100);
        let mut new = Table::new();
        offer(&mut new, 100);
        assert_eq!(new.len, 99);
        assert_eq!(points(&t), points(&new));
    }

    /// Whatever room each call has, the bytes are the same.
    #[test]
    fn an_index_is_written_in_parts() {
        let mut t = Table::new();
        for i in 1..500 {
            t.offer(Place {
                content: i << 20,
                stored: 8 + i * 77_777,
            });
        }
        let end = Place {
            content: 500 << 20,
            stored: 40_000_000,
        };
        let write = |room: usize| {
            let mut w = IndexWriter::new(&t, 8, end, 0, 7, 9);
            let mut all = Vec::new();
            while w.left() > 0 {
                let mut b = vec![0; room];
                let n = w.write(&t, &mut b);
                assert!(n > 0);
                all.extend_from_slice(&b[..n]);
            }
            all
        };
        let all = write(100_000);
        assert_eq!(write(FOOTER), all);
        assert_eq!(write(1), all);
        assert_eq!(write(7), all);
        assert_eq!(write(300), all);
        let b = &all[TRAILER_HEAD..];
        let f = Footer::parse(&b[b.len() - FOOTER..]).unwrap().unwrap();
        assert_eq!((f.end, f.others, f.len), (end, 0, b.len()));
        let stored = f.points(b, 7, 9, 8, 8).unwrap();
        assert_eq!(stored[1..], points(&t));
        assert_eq!(f.points(b, 7, 8, 8, 8), Err(Error::ChecksumMismatch));
    }
}
