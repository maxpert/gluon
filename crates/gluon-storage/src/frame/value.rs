//! Where the pieces of an end value lie, and the list of their lengths.
//!
//! An *end value* is a value of more than [`PIECE`] bytes, which is cut into
//! pieces that are packed alone, or a shorter one whose block passes the end `E`
//! of its frame's first page; that one counts as piece 0. It is always the last
//! row of its frame.
//!
//! **Pieces** lie one behind the other from the end of the last value block on.
//! A piece that ends at or before `E` is covered by the checksum of the first
//! page. Every other one has 8 bytes in front of it: the XXH3-64 of its stored
//! bytes, seeded by [`piece_seed`]. They do not count in its stored length.
//!
//! **The list.** The stored lengths of a cut value lie at the very end of its
//! frame, where the next frame starts: `u16` for each piece, then the XXH3-64 of
//! those bytes, seeded as a piece with the number [`LIST`]. Zeros lie between
//! the last piece and the list. The length of an uncut value is in the key block.
//!
//! A piece whose stored length is its unpacked one is not packed; a larger
//! stored length is damage.

use crate::coding::{get_u16, get_u64, xxh3};
use crate::error::Result;
use crate::key::{MAX_VALUE_LEN, Seq};
use crate::page::PAGE_SIZE;

use super::{PIECE, corrupt};

/// Bytes of a checksum in front of a piece or behind the list.
pub(crate) const SUM: usize = 8;
/// The number under which the list has its checksum.
pub(crate) const LIST: u32 = u32::MAX;

// A stored length fits its 16 bits.
const _: () = assert!(PIECE <= u16::MAX as usize);

/// Whether a value of `raw` bytes is cut.
#[inline]
pub(crate) fn is_cut(raw: usize) -> bool {
    raw > PIECE
}

/// Pieces of an end value of `raw` bytes.
#[inline]
pub(crate) fn pieces_of(raw: usize) -> usize {
    raw.div_ceil(PIECE)
}

/// Unpacked bytes of piece `no` of a value of `raw` bytes.
#[inline]
pub(crate) fn raw_of(raw: usize, no: usize) -> usize {
    raw.saturating_sub(no.saturating_mul(PIECE)).min(PIECE)
}

/// The seed of the checksum of piece `piece`: XXH3-64, seeded by the object
/// seed, of `key_hash` (u64), the row's sequence number (u64) and the piece's
/// number (u32), all little-endian.
pub(crate) fn piece_seed(object_seed: u64, key_hash: u64, seq: Seq, piece: u32) -> u64 {
    let mut b = [0u8; 20];
    b[..8].copy_from_slice(&key_hash.to_le_bytes());
    b[8..16].copy_from_slice(&seq.to_le_bytes());
    b[16..].copy_from_slice(&piece.to_le_bytes());
    xxh3(&b, object_seed)
}

/// Where a piece lies in the file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PieceAt {
    pub no: u32,
    /// Its stored bytes, behind its checksum if it has one.
    pub at: u64,
    pub stored: u16,
    /// Whether 8 bytes of checksum lie in front of `at`.
    pub sum: bool,
}

impl PieceAt {
    /// The first byte of the piece, with its checksum.
    pub(crate) fn start(&self) -> u64 {
        self.at - if self.sum { SUM as u64 } else { 0 }
    }

    pub(crate) fn end(&self) -> u64 {
        self.at + u64::from(self.stored)
    }
}

/// The pieces of an end value that starts at place `at` of the file, from their
/// stored lengths. `page_end`: the end of the frame's first page.
///
/// Scalar; one sum over the lengths.
pub(crate) fn pieces(
    mut at: u64,
    page_end: u64,
    lens: &[u16],
) -> impl Iterator<Item = PieceAt> + '_ {
    (0u32..).zip(lens).map(move |(no, &stored)| {
        let sum = at + u64::from(stored) > page_end;
        let p = PieceAt {
            no,
            at: at + if sum { SUM as u64 } else { 0 },
            stored,
            sum,
        };
        at = p.end();
        p
    })
}

/// An end value: as the note of the table has it, or as its frame says. Both
/// must be equal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct EndValue<'a> {
    /// Its place, counted from the start of the frame's first page; at most
    /// 4,096.
    pub at: u16,
    /// Bytes of the value.
    pub raw: u32,
    /// The row before it in its frame has the same key.
    pub same_key: bool,
    /// The dictionary slot of its pieces; 0: none.
    pub dict: u8,
    /// The stored length of each piece.
    pub lens: &'a [u16],
}

impl<'a> EndValue<'a> {
    /// Its pieces, for a frame whose first page is number `page`.
    pub(crate) fn pieces(&self, page: u32) -> impl Iterator<Item = PieceAt> + 'a {
        let first = u64::from(page) * PAGE_SIZE as u64;
        let page_end = first + PAGE_SIZE as u64;
        pieces(first + u64::from(self.at), page_end, self.lens)
    }

    /// The least place where its frame can end: behind the last piece, and
    /// behind the list if the value is cut.
    pub(crate) fn end(&self, page: u32) -> u64 {
        let start = u64::from(page) * PAGE_SIZE as u64 + u64::from(self.at);
        let end = self.pieces(page).last().map_or(start, |p| p.end());
        let raw = self.raw as usize;
        end + if is_cut(raw) { list_len(raw) as u64 } else { 0 }
    }
}

/// Whether the pieces of an end value of `raw` bytes can have the stored
/// lengths `lens`.
///
/// Scalar; one loop over the lengths.
pub(crate) fn check_lens(raw: usize, lens: &[u16]) -> Result<()> {
    let ok = (1..=MAX_VALUE_LEN).contains(&raw)
        && lens.len() == pieces_of(raw)
        && lens
            .iter()
            .enumerate()
            .all(|(no, &l)| (1..=raw_of(raw, no)).contains(&l.into()));
    if ok {
        Ok(())
    } else {
        Err(corrupt("the lengths of an end value's pieces"))
    }
}

/// Bytes of the list of a cut value of `raw` bytes.
#[inline]
pub(crate) fn list_len(raw: usize) -> usize {
    2 * pieces_of(raw) + SUM
}

/// Appends the list of the stored lengths `lens`. `seed`: [`piece_seed`] of
/// [`LIST`].
pub(crate) fn put_list(lens: &[u16], seed: u64, out: &mut Vec<u8>) {
    let at = out.len();
    for l in lens {
        out.extend_from_slice(&l.to_le_bytes());
    }
    let sum = xxh3(&out[at..], seed);
    out.extend_from_slice(&sum.to_le_bytes());
}

/// Checks `b`, the last [`list_len`] bytes of the frame of a cut value of `raw`
/// bytes, and replaces what `out` holds with the stored lengths. After an error
/// `out` is empty.
pub(crate) fn read_list(b: &[u8], raw: usize, seed: u64, out: &mut Vec<u16>) -> Result<()> {
    out.clear();
    if !is_cut(raw) || raw > MAX_VALUE_LEN || b.len() != list_len(raw) {
        return Err(corrupt("a list of piece lengths of another size"));
    }
    let (lens, sum) = b.split_at(b.len() - SUM);
    if xxh3(lens, seed) != get_u64(sum, 0) {
        return Err(corrupt("checksum of a list of piece lengths"));
    }
    out.extend(lens.as_chunks::<2>().0.iter().map(|l| get_u16(l, 0)));
    check_lens(raw, out).inspect_err(|_| out.clear())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;

    fn damaged(r: Result<()>, what: &str) {
        match r {
            Err(Error::Corruption(m)) => assert!(m.contains(what), "{m}, not {what}"),
            other => panic!("{what}: {other:?}"),
        }
    }

    #[test]
    fn a_value_is_cut_into_pieces_of_16_kib() {
        for (raw, n, last) in [
            (1, 1, 1),
            (PIECE, 1, PIECE),
            (PIECE + 1, 2, 1),
            (3 * PIECE - 5, 3, PIECE - 5),
            (MAX_VALUE_LEN, 4096, PIECE),
        ] {
            assert_eq!((pieces_of(raw), raw_of(raw, n - 1)), (n, last), "{raw}");
            assert_eq!((0..n + 2).map(|i| raw_of(raw, i)).sum::<usize>(), raw);
            assert_eq!(is_cut(raw), n > 1);
        }
    }

    /// The seed is the hash of 20 bytes, and every part of it counts.
    #[test]
    fn the_seed_of_a_piece_names_the_piece() {
        let mut b = Vec::new();
        b.extend_from_slice(&2u64.to_le_bytes());
        b.extend_from_slice(&3u64.to_le_bytes());
        b.extend_from_slice(&4u32.to_le_bytes());
        let seed = piece_seed(1, 2, 3, 4);
        assert_eq!(seed, xxh3(&b, 1));
        for other in [
            piece_seed(9, 2, 3, 4),
            piece_seed(1, 9, 3, 4),
            piece_seed(1, 2, 9, 4),
            piece_seed(1, 2, 3, LIST),
        ] {
            assert_ne!(seed, other);
        }
    }

    /// (place, has a checksum) of each piece, in a frame whose first page ends
    /// at 8,192.
    fn walk(at: u64, lens: &[u16]) -> Vec<(u64, bool)> {
        pieces(at, 8192, lens).map(|p| (p.at, p.sum)).collect()
    }

    /// A piece has a checksum of its own exactly if it does not end in the first
    /// page, on both sides of that limit.
    #[test]
    fn pieces_that_pass_the_first_page_have_a_checksum() {
        assert_eq!(walk(5000, &[3192]), [(5000, false)]);
        assert_eq!(walk(5000, &[3193]), [(5008, true)]);
        // One ends where the page does; the next starts there.
        assert_eq!(
            walk(5000, &[3192, 10, 7]),
            [(5000, false), (8200, true), (8218, true)]
        );
        // Less room than a checksum takes is no exception.
        for left in 1..=9 {
            let at = 8192 - left;
            assert_eq!(walk(at, &[100, 1]), [(at + 8, true), (at + 116, true)]);
        }
        assert_eq!(walk(8192, &[1]), [(8200, true)]);
        assert_eq!(walk(8192, &[]), []);
        let p = pieces(8000, 8192, &[500]).next().unwrap();
        assert_eq!((p.no, p.start(), p.end()), (0, 8000, 8508));
        let p = pieces(8000, 8192, &[92]).next().unwrap();
        assert_eq!((p.start(), p.end()), (8000, 8092));
    }

    #[test]
    fn a_frame_ends_behind_the_last_piece_and_the_list() {
        fn v(raw: u32, lens: &[u16]) -> EndValue<'_> {
            EndValue {
                at: 100,
                raw,
                same_key: false,
                dict: 0,
                lens,
            }
        }
        let page = 3 * 4096;
        assert_eq!(v(9000, &[5000]).end(3), page + 100 + 8 + 5000);
        // Cut, and all of it in the first page.
        assert_eq!(v(17_000, &[40, 30]).end(3), page + 170 + 12);
        assert_eq!(
            v(17_000, &[4000, 30]).end(3),
            page + 100 + 8 + 4000 + 38 + 12
        );
        let at: Vec<_> = v(17_000, &[3990, 30]).pieces(3).map(|p| p.at).collect();
        assert_eq!(at, [page + 100, page + 4098]);
    }

    #[test]
    fn the_list_comes_back() {
        for raw in [PIECE + 1, 5 * PIECE, MAX_VALUE_LEN] {
            let lens: Vec<u16> = (0..pieces_of(raw))
                .map(|no| (1 + no * 977 % raw_of(raw, no)) as u16)
                .collect();
            let mut b = vec![0xEE; 3];
            put_list(&lens, 77, &mut b);
            assert_eq!(b.len(), 3 + list_len(raw));
            assert_eq!(b[3..5], lens[0].to_le_bytes());
            let mut out = vec![1, 2];
            read_list(&b[3..], raw, 77, &mut out).unwrap();
            assert_eq!(out, lens);
        }
    }

    #[test]
    fn a_damaged_list_is_refused() {
        let raw = 2 * PIECE + 100;
        let list = |lens: &[u16]| {
            let mut b = Vec::new();
            put_list(lens, 77, &mut b);
            b
        };
        let mut out = Vec::new();
        let good = list(&[16_384, 1, 100]);
        read_list(&good, raw, 77, &mut out).unwrap();
        damaged(read_list(&good, raw, 78, &mut out), "checksum");
        assert!(out.is_empty());
        for i in 0..good.len() {
            let mut b = good.clone();
            b[i] ^= 4;
            damaged(read_list(&b, raw, 77, &mut out), "checksum");
        }
        // Another number of pieces than the value has, or no cut value.
        for raw in [PIECE, 2 * PIECE, 3 * PIECE + 1, 0, usize::MAX] {
            damaged(read_list(&good, raw, 77, &mut out), "another size");
        }
        damaged(read_list(&good[1..], raw, 77, &mut out), "another size");
        damaged(read_list(&[], raw, 77, &mut out), "another size");
        // Lengths that no piece has, under a checksum that holds.
        for lens in [[0, 1, 100], [16_385, 1, 100], [16_384, 1, 101]] {
            damaged(read_list(&list(&lens), raw, 77, &mut out), "the lengths");
            assert!(out.is_empty());
        }
        damaged(check_lens(0, &[]), "the lengths");
        damaged(check_lens(10, &[5, 5]), "the lengths");
        check_lens(10, &[10]).unwrap();
    }
}
