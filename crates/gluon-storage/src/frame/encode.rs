//! Writes the key block of a frame. Its layout is at
//! [`KeyBlock`](super::key_block::KeyBlock).

use crate::error::{Error, Result};
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq};
use crate::table_base::pages::common_prefix;

use super::key_block::{DELETE, HEAD, KINDS, LENGTHS, LENGTHS_2, PLANES, SAME_KEY};
use super::value::is_cut;
use super::{KEYS_RAW, MAX_ROWS};

/// A row, as the writer gives it.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowRef<'a> {
    pub key: &'a [u8],
    pub seq: Seq,
    pub delete: bool,
    /// Bytes of its value.
    pub raw: u32,
}

/// Bytes that hold `x`; 0 for 0.
fn width(x: u64) -> usize {
    (64 - x.leading_zeros() as usize).div_ceil(8)
}

#[cfg(test)]
thread_local! {
    /// The rows that this thread added to a [`Shape`].
    pub(super) static PUSHED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// The numbers from which the size of a key block follows, for some rows.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Shape<'a> {
    first: &'a [u8],
    n: usize,
    prefix: usize,
    /// The shortest and the longest key, and the bytes of all.
    min_key: usize,
    max_key: usize,
    keys: usize,
    max_raw: u32,
    min_seq: Seq,
    max_seq: Seq,
    kinds: bool,
    /// The last value is cut.
    cut: bool,
}

impl<'a> Shape<'a> {
    /// Adds the row behind the last. `same_key`: its key is that of the row before
    /// it, which does not count for the first.
    pub(crate) fn push(&mut self, r: &RowRef<'a>, same_key: bool) {
        #[cfg(test)]
        PUSHED.set(PUSHED.get() + 1);
        let len = r.key.len();
        if self.n == 0 {
            *self = Shape {
                first: r.key,
                prefix: len,
                min_key: len,
                min_seq: r.seq,
                ..Shape::default()
            };
        } else {
            // Keys rise, so the first and the last share what all share.
            self.prefix = common_prefix(&self.first[..self.prefix], r.key);
            self.kinds |= same_key;
        }
        self.n += 1;
        self.min_key = self.min_key.min(len);
        self.max_key = self.max_key.max(len);
        self.keys += len;
        self.max_raw = self.max_raw.max(r.raw);
        self.min_seq = self.min_seq.min(r.seq);
        self.max_seq = self.max_seq.max(r.seq);
        self.kinds |= r.delete;
        self.cut = is_cut(r.raw as usize);
    }

    /// Unpacked bytes of the key block. Exact, unless some rests are longer than
    /// the planes and others are not: then it is a little more.
    pub(crate) fn raw_len(&self) -> usize {
        let (n, rest) = (self.n, self.max_key - self.prefix);
        let tails = if rest <= PLANES {
            0
        } else if self.min_key >= self.prefix + PLANES {
            self.keys - n * (self.prefix + PLANES)
        } else {
            (n * (rest - PLANES)).min(self.keys - n * self.prefix)
        };
        HEAD + self.prefix + n * self.row() + tails - 2 * usize::from(self.cut)
    }

    /// A size that [`Shape::raw_len`] never goes below, now and with any rows behind
    /// these. It never falls with a row: a shorter prefix or a longer key makes the
    /// others longer. `raw_len` may: a shorter prefix can make its tails exact.
    pub(crate) fn least(&self) -> usize {
        let tails = self.keys.saturating_sub(self.n * (self.prefix + PLANES));
        HEAD + self.n * self.row() + tails - 2
    }

    /// Bytes of a row outside the prefix and the tails.
    fn row(&self) -> usize {
        let rest = self.max_key - self.prefix;
        let len = match (self.min_key == self.max_key, rest > 255) {
            (true, _) => 0,
            (_, false) => 1,
            (_, true) => 2,
        };
        rest.min(PLANES)
            + len
            + width(self.max_raw.into())
            + width(self.max_seq - self.min_seq)
            + usize::from(self.kinds)
            + 2
    }
}

/// Puts the lowest `width` bytes of each number into planes.
///
/// Scalar; one loop over the rows for each plane.
fn planes(out: &mut Vec<u8>, width: usize, of: impl Iterator<Item = u64> + Clone) {
    for b in 0..width {
        out.extend(of.clone().map(|x| (x >> (8 * b)) as u8));
    }
}

/// Appends the key block of `rows`, unpacked. `stored`: the packed length of each
/// row, 0 for one that is in the block of the row before it; one less than there
/// are rows if the value of the last row is cut.
///
/// `InvalidArgument` for rows that no key block can hold.
pub(crate) fn encode(rows: &[RowRef<'_>], stored: &[u16], out: &mut Vec<u8>) -> Result<()> {
    let bad = |m: &str| Error::InvalidArgument(format!("frame: {m}"));
    let (Some(first), Some(last)) = (rows.first(), rows.last()) else {
        return Err(bad("a key block without rows"));
    };
    let n = rows.len();
    if n > MAX_ROWS || stored.len() + usize::from(is_cut(last.raw as usize)) != n {
        return Err(bad("the number of rows or packed lengths of a key block"));
    }
    let mut kinds = [0u8; MAX_ROWS];
    for (i, r) in rows.iter().enumerate() {
        let mut order = true;
        if i > 0 {
            let before = &rows[i - 1];
            order = !is_cut(before.raw as usize);
            match before.key.cmp(r.key) {
                std::cmp::Ordering::Less => {}
                std::cmp::Ordering::Equal if before.seq > r.seq => kinds[i] = SAME_KEY,
                _ => order = false,
            }
        }
        kinds[i] |= if r.delete { DELETE } else { 0 };
        if !order || r.key.len() > MAX_KEY_LEN || r.seq > MAX_SEQ || (r.delete && r.raw > 0) {
            return Err(bad("rows that no key block can hold"));
        }
    }
    let p = common_prefix(first.key, last.key);
    let rest = |r: &RowRef<'_>| r.key.len() - p;
    let longest = rows.iter().map(rest).max().unwrap_or(0);
    let w = longest.min(PLANES);
    let same_lens = rows.iter().all(|r| rest(r) == longest);
    let tails: usize = rows.iter().map(|r| rest(r).saturating_sub(PLANES)).sum();
    let l = width(rows.iter().map(|r| r.raw).max().unwrap_or(0).into());
    let min_seq = rows.iter().map(|r| r.seq).min().unwrap_or(0);
    let s = width(rows.iter().map(|r| r.seq - min_seq).max().unwrap_or(0));
    let kinds = &kinds[..n];
    let has_kinds = kinds.iter().any(|&k| k != 0);
    let len_bytes = match (same_lens, longest > 255) {
        (true, _) => 0,
        (_, false) => 1,
        (_, true) => 2,
    };
    let row = w + len_bytes + l + s + usize::from(has_kinds);
    let len = HEAD + p + n * row + tails + 2 * stored.len();
    if len > KEYS_RAW {
        return Err(bad("a key block of more than 16 KiB"));
    }

    let from = out.len();
    out.reserve(len);
    let flags = [0, LENGTHS, LENGTHS | LENGTHS_2][len_bytes];
    // All below 2^16: `len` is at most 16,384.
    out.extend_from_slice(&[n as u8, w as u8]);
    out.extend_from_slice(&(p as u16).to_le_bytes());
    out.extend_from_slice(&(longest as u16).to_le_bytes());
    let kinds_bit = if has_kinds { KINDS } else { 0 };
    out.extend_from_slice(&[flags | kinds_bit, l as u8, s as u8, 0]);
    out.extend_from_slice(&(tails as u16).to_le_bytes());
    out.extend_from_slice(&min_seq.to_le_bytes());
    out.extend_from_slice(&first.key[..p]);
    let at = out.len();
    out.resize(at + w * n, 0);
    let key_planes = &mut out[at..];
    // Scalar; row by row, since a row's bytes lie together.
    for (i, r) in rows.iter().enumerate() {
        for (plane, &b) in key_planes.chunks_exact_mut(n).zip(&r.key[p..]) {
            plane[i] = b;
        }
    }
    planes(out, len_bytes, rows.iter().map(|r| rest(r) as u64));
    for r in rows.iter().filter(|r| rest(r) > PLANES) {
        out.extend_from_slice(&r.key[p + PLANES..]);
    }
    planes(out, l, rows.iter().map(|r| r.raw.into()));
    planes(out, s, rows.iter().map(|r| r.seq - min_seq));
    if has_kinds {
        out.extend_from_slice(kinds);
    }
    planes(out, 2, stored.iter().map(|&x| x.into()));
    debug_assert_eq!(out.len() - from, len);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn r(key: &[u8], seq: Seq, raw: u32) -> RowRef<'_> {
        RowRef {
            key,
            seq,
            delete: false,
            raw,
        }
    }

    fn block(rows: &[RowRef<'_>], stored: &[u16]) -> Vec<u8> {
        let mut out = vec![7];
        encode(rows, stored, &mut out).unwrap();
        let mut s = Shape::default();
        for (i, r) in rows.iter().enumerate() {
            s.push(r, i > 0 && rows[i - 1].key == r.key);
        }
        assert!(s.raw_len() >= out.len() - 1, "{s:?}");
        out.split_off(1)
    }

    /// Every column, byte for byte as the format says.
    #[test]
    fn every_column_lies_where_the_format_says() {
        let rows = [
            r(b"key-a", 0x1234, 3),
            RowRef {
                delete: true,
                ..r(b"key-bcd", 0x1200, 0)
            },
            r(b"key-bcd", 0x1100, 300),
            r(b"key-c", 0x1100, 20_000),
        ];
        let mut want = vec![4, 3, 4, 0, 3, 0, 0b101, 2, 2, 0, 0, 0];
        want.extend_from_slice(&0x1100u64.to_le_bytes());
        want.extend_from_slice(b"key-");
        want.extend_from_slice(b"abbc\0cc\0\0dd\0");
        want.extend_from_slice(&[1, 3, 3, 1]);
        want.extend_from_slice(&[3, 0, 44, 0x20, 0, 0, 1, 0x4E]);
        want.extend_from_slice(&[0x34, 0, 0, 0, 1, 1, 0, 0]);
        want.extend_from_slice(&[0, 1, 2, 0]);
        want.extend_from_slice(&[0x2F, 0, 0, 1, 0, 0]);
        assert_eq!(block(&rows, &[0x12F, 0, 0]), want);
    }

    #[test]
    fn columns_of_equal_rows_are_left_out() {
        let b = block(&[r(b"", 9, 0)], &[0]);
        let mut want = vec![1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        want.extend_from_slice(&9u64.to_le_bytes());
        want.extend_from_slice(&[0, 0]);
        assert_eq!(b, want);
    }

    /// Rests of 31, 32 and 33 bytes, and the longest key.
    #[test]
    fn what_passes_32_bytes_of_a_rest_is_a_tail() {
        let key = |c: u8, n: usize| [&[c][..], &vec![b'x'; n - 1]].concat();
        for (n, planes, tail) in [(31, 31, 0), (32, 32, 0), (33, 32, 1), (1024, 32, 992)] {
            let keys = [key(b'a', n), key(b'b', 2)];
            let b = block(&[r(&keys[0], 1, 1), r(&keys[1], 1, 1)], &[1, 1]);
            assert_eq!(
                (b[1], b[10], b[11]),
                (planes, tail as u8, (tail >> 8) as u8)
            );
            assert_eq!(b[6], if n > 255 { 3 } else { 1 }, "{n}");
            let lens = if n > 255 { 4 } else { 2 };
            assert_eq!(b.len(), 20 + 2 * planes as usize + lens + tail + 2 + 4);
        }
        // A key that is another one plus zero bytes differs in its length alone.
        let b = block(&[r(b"k", 1, 1), r(b"k\0\0", 1, 1)], &[1, 1]);
        assert_eq!(b[20..], [b'k', 0, 0, 0, 0, 0, 2, 1, 1, 1, 1, 0, 0]);
    }

    #[test]
    fn the_largest_distance_of_sequence_numbers_takes_7_bytes() {
        let b = block(&[r(b"a", MAX_SEQ, 0), r(b"b", 0, 0)], &[0, 0]);
        assert_eq!(b[8], 7);
        assert_eq!(
            b[22..36].iter().step_by(2).copied().collect::<Vec<_>>(),
            [255; 7]
        );
    }

    #[test]
    fn rows_that_no_key_block_can_hold_are_refused() {
        let long = [b'k'; MAX_KEY_LEN + 1];
        let many = vec![r(b"k", 1, 0); MAX_ROWS + 1];
        let wide: Vec<Vec<u8>> = (0..17u8)
            .map(|i| [&[i][..], &[b'x'; 1000]].concat())
            .collect();
        let wide: Vec<_> = wide.iter().map(|k| r(k, 1, 0)).collect();
        let del = RowRef {
            delete: true,
            ..r(b"k", 1, 1)
        };
        for (rows, lens) in [
            (&[][..], 0),
            (&many, MAX_ROWS + 1),
            (&wide, 17),
            (&[r(b"b", 1, 0), r(b"a", 1, 0)], 2),
            (&[r(b"a", 1, 0), r(b"a", 1, 0)], 2),
            (&[r(b"a", 1, 20_000), r(b"b", 1, 0)], 2),
            (&[r(b"a", 1, 20_000)], 1),
            (&[r(b"a", 1, 2)], 0),
            (&[r(&long, 1, 0)], 1),
            (&[r(b"a", MAX_SEQ + 1, 0)], 1),
            (&[del], 1),
        ] {
            let got = encode(rows, &vec![0; lens], &mut Vec::new());
            assert!(matches!(got, Err(Error::InvalidArgument(_))), "{rows:?}");
        }
    }
}
