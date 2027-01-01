//! The section of a table that holds its range tombstones: written, read, and
//! salvaged.

use gluon_simd::Kernels;

use super::footer::{Footer, FooterRd};
use super::pages::*;
use super::sink::PageSink;
use crate::coding::get_u32;
use crate::error::Result;
use crate::key::{MAX_KEY_LEN, MAX_SEQ, Seq};
use crate::planted::{Canary, planted};
use crate::range_del::{FragList, FragListBuilder};

/// Stream bytes per range-tombstone section page.
pub(crate) const RD_USED_MAX: usize = PAYLOAD_END - RD_STREAM;
/// A section page's `used`, its reserved word, its stream.
const RD_USED: usize = 0x00;
const RD_RESERVED: usize = 0x04;
pub(crate) const RD_STREAM: usize = 0x08;
/// The smallest stream record: three one-byte varints and one sequence.
pub(crate) const RD_MIN_RECORD: u64 = 11;

/// The range-tombstone section of `frags` (canonical, not empty) as its stream
/// records, written straight into `n_pages` pages: each page `used`, a zero
/// word, then `used` stream bytes, every page but the last full. Not sealed.
fn section_pages(frags: &FragList, n_pages: usize) -> Vec<PageBuf> {
    struct Out {
        pages: Vec<PageBuf>,
        /// Stream bytes in the last page.
        used: usize,
    }
    impl Out {
        fn put(&mut self, mut b: &[u8]) {
            while !b.is_empty() {
                if self.pages.is_empty() || self.used == RD_USED_MAX {
                    self.pages.push([0u8; PAGE_SIZE]);
                    self.used = 0;
                }
                let take = b.len().min(RD_USED_MAX - self.used);
                if let Some(page) = self.pages.last_mut() {
                    let at = RD_STREAM + self.used;
                    page[at..at + take].copy_from_slice(&b[..take]);
                    self.used += take;
                    put32(page, RD_USED, self.used as u32);
                }
                b = &b[take..];
            }
        }
    }
    let mut out = Out {
        pages: Vec::with_capacity(n_pages),
        used: 0,
    };
    let mut head = Vec::with_capacity(30);
    for i in 0..frags.len() {
        let (start, end, seqs) = (frags.start(i), frags.end(i), frags.seqs(i));
        head.clear();
        crate::coding::put_varint(&mut head, start.len() as u64);
        crate::coding::put_varint(&mut head, end.map_or(0, <[u8]>::len) as u64);
        crate::coding::put_varint(&mut head, seqs.len() as u64);
        out.put(&head);
        out.put(start);
        out.put(end.unwrap_or_default());
        for q in seqs {
            out.put(&q.to_le_bytes());
        }
    }
    out.pages
}

/// Appends the range-tombstone section of `l` (canonical, not empty) to `sink`
/// as logical pages `first..`, sealed (type 9), and returns the footer's `rd`
/// fields. `on_held` gets the bytes its pages take before they are built,
/// then 0.
pub(crate) fn write_section<S: PageSink>(
    sink: &mut S,
    l: &FragList,
    first: u32,
    id: ObjectIdentity,
    k: &Kernels,
    on_held: &mut dyn FnMut(u64),
) -> Result<FooterRd> {
    let too_big = || invalid("the range-tombstone section passes 2^32 pages or its totals u32");
    let n = l.len();
    let stream_len: u64 = (0..n)
        .map(|i| {
            let (s, e, q) = (l.start(i), l.end(i).unwrap_or_default(), l.seqs(i));
            (crate::coding::varint_len(s.len() as u64)
                + crate::coding::varint_len(e.len() as u64)
                + crate::coding::varint_len(q.len() as u64)
                + s.len()
                + e.len()
                + 8 * q.len()) as u64
        })
        .sum();
    let n_pages = u32::try_from(stream_len.div_ceil(RD_USED_MAX as u64)).map_err(|_| too_big())?;
    if first.checked_add(n_pages).is_none() {
        return Err(too_big());
    }
    let rd = FooterRd {
        pages: n_pages,
        fragments: u32::try_from(n).map_err(|_| too_big())?,
        seqs: u32::try_from(l.seq_count()).map_err(|_| too_big())?,
        min_seq: l.min_seq(),
        max_seq: l.max_seq(),
        key_bytes: l.key_bytes(),
    };
    on_held(u64::from(n_pages) * PAGE_SIZE as u64);
    let mut pages = section_pages(l, n_pages as usize);
    debug_assert_eq!(pages.len(), n_pages as usize);
    let seed = id.seed();
    for (i, page) in pages.iter_mut().enumerate() {
        seal(
            page,
            id.object_id,
            first + i as u32,
            PAGE_TYPE_RANGE_DEL,
            seed,
            k,
        );
    }
    sink.append_pages(&pages)?;
    drop(pages);
    on_held(0);
    Ok(rd)
}

/// The stream of a verified section, read across its pages (a record may cross
/// a page boundary) without copying it whole: a key that crosses is copied
/// into a scratch buffer of [`MAX_KEY_LEN`] bytes.
struct Stream<'a> {
    pages: &'a [PageBuf],
    /// The page being read, and the offset in its stream bytes.
    page: usize,
    at: usize,
}

impl<'a> Stream<'a> {
    /// The stream bytes of page `i` (its `used` was verified).
    fn part(&self, i: usize) -> &'a [u8] {
        self.pages.get(i).map_or(&[][..], |b| {
            let used = (get_u32(b, RD_USED) as usize).min(RD_USED_MAX);
            &b[RD_STREAM..RD_STREAM + used]
        })
    }

    /// The bytes not yet read in the current page, moving to the next page
    /// when it is done; empty at the stream's end.
    fn rest(&mut self) -> &'a [u8] {
        loop {
            if self.page >= self.pages.len() {
                return &[];
            }
            let p = self.part(self.page);
            if self.at < p.len() {
                return &p[self.at..];
            }
            self.page += 1;
            self.at = 0;
        }
    }

    fn at_end(&mut self) -> bool {
        self.rest().is_empty()
    }

    fn u8(&mut self) -> Result<u8> {
        let b = *self
            .rest()
            .first()
            .ok_or_else(|| corrupt("range tombstones: the stream ends inside a record"))?;
        self.at += 1;
        Ok(b)
    }

    /// A canonical LEB128 varint of at most `max`.
    fn varint(&mut self, max: u64) -> Result<u64> {
        let mut v: u64 = 0;
        for i in 0..10 {
            let b = self.u8()?;
            if i == 9 && b > 1 {
                return Err(corrupt("range tombstones: a varint overflows"));
            }
            v |= u64::from(b & 0x7F) << (7 * i);
            if b & 0x80 == 0 {
                if i > 0 && b == 0 {
                    return Err(corrupt("range tombstones: a non-canonical varint"));
                }
                if v > max {
                    return Err(corrupt(format!(
                        "range tombstones: a length of {v}, above {max}"
                    )));
                }
                return Ok(v);
            }
        }
        Err(corrupt("range tombstones: a varint is too long"))
    }

    /// The next `n` bytes (`n <= scratch.len()`): in place when they lie in
    /// one page, else copied into `scratch`.
    fn bytes<'s>(&mut self, n: usize, scratch: &'s mut [u8]) -> Result<&'s [u8]>
    where
        'a: 's,
    {
        let r = self.rest();
        if r.len() >= n {
            self.at += n;
            return Ok(&r[..n]);
        }
        let out = scratch
            .get_mut(..n)
            .ok_or_else(|| corrupt("range tombstones: a key above 1,024 bytes"))?;
        let mut got = 0;
        while got < n {
            let r = self.rest();
            if r.is_empty() {
                return Err(corrupt("range tombstones: the stream ends inside a record"));
            }
            let take = r.len().min(n - got);
            out[got..got + take].copy_from_slice(&r[..take]);
            got += take;
            self.at += take;
        }
        Ok(out)
    }

    fn u64(&mut self) -> Result<Seq> {
        let mut d = [0u8; 8];
        let b = self.bytes(8, &mut d)?;
        let mut w = [0u8; 8];
        w.copy_from_slice(b);
        Ok(u64::from_le_bytes(w))
    }
}

/// Verifies the range-tombstone section `pages` (logical pages `first..`) of
/// the table with footer `f`, whose `rd` is `rd` ([`Footer::parse`]
/// checked both), and decodes it into a flat list: each page's trailer (type 9,
/// the object's id, its own number), `used` (4,064 in every page but the last,
/// `1..=4,064` in it), the zero reserved word and the zeros after `used`; then
/// exactly `rd_fragments` records ending exactly at the stream's end, with
/// canonical varints, keys of at most 1,024 bytes, `start < end` when bounded
/// and only the last unbounded, sorted without overlap, non-empty strictly
/// descending lists within `[rd_min_seq, rd_max_seq]` attaining both, the
/// totals equal to `rd_seqs` and `rd_key_bytes`, and the canonical form. The
/// list's columns are sized by the footer's totals (which its check bounded
/// by the section's size) and filled with no further allocation, but for the
/// fence above 16 fragments and the copy of a long list that crosses a page.
pub(crate) fn decode_section(
    f: &Footer,
    rd: &FooterRd,
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    k: &Kernels,
) -> Result<FragList> {
    if pages.len() != rd.pages as usize {
        return Err(corrupt("range tombstones: a short read of the section"));
    }
    for (i, b) in pages.iter().enumerate() {
        let no = first
            .checked_add(i as u32)
            .ok_or_else(|| corrupt("range tombstones: a page past 2^32"))?;
        check_trailer(
            b,
            seed,
            f.object_id,
            no,
            PAGE_TYPE_RANGE_DEL,
            "range tombstone page",
            k,
        )?;
        let used = get_u32(b, RD_USED) as usize;
        let last = i + 1 == pages.len();
        let ok_used = if last {
            (1..=RD_USED_MAX).contains(&used)
        } else {
            used == RD_USED_MAX
        };
        if !ok_used || get_u32(b, RD_RESERVED) != 0 || !zero(k, &b[RD_STREAM + used..PAYLOAD_END]) {
            return Err(corrupt(format!(
                "range tombstone page at {no}: used, the reserved word or a byte after the \
                 stream is wrong"
            )));
        }
    }
    // The footer's check bounded the totals by the section's bytes (at most 2^44).
    let (n, total_seqs) = (rd.fragments as usize, rd.seqs as usize);
    let key_bytes = usize::try_from(rd.key_bytes)
        .map_err(|_| corrupt("range tombstones: rd_key_bytes above the address space"))?;
    let mut b = FragListBuilder::with_capacity(n, total_seqs, key_bytes);
    let mut s = Stream {
        pages,
        page: 0,
        at: 0,
    };
    let (mut start_buf, mut end_buf) = ([0u8; MAX_KEY_LEN], [0u8; MAX_KEY_LEN]);
    // A list's sequences, reused; at most the stream's bytes over 8.
    let mut seqs: Vec<Seq> = Vec::new();
    let (mut seen_seqs, mut seen_keys) = (0u64, 0u64);
    let (mut lo, mut hi) = (Seq::MAX, 0);
    let max_key = MAX_KEY_LEN as u64;
    for i in 0..n {
        let start_len = s.varint(max_key)? as usize;
        let end_len = s.varint(max_key)? as usize;
        let n_seqs = s.varint(u64::from(rd.seqs))?;
        if n_seqs == 0 {
            return Err(corrupt(format!(
                "range tombstones: fragment {i} has no sequence"
            )));
        }
        if end_len == 0 && i + 1 != n {
            return Err(corrupt(format!(
                "range tombstones: fragment {i} is unbounded and not the last"
            )));
        }
        seen_seqs += n_seqs;
        seen_keys += (start_len + end_len) as u64;
        if seen_seqs > u64::from(rd.seqs) || seen_keys > rd.key_bytes {
            return Err(corrupt(
                "range tombstones: the stream holds more sequences or key bytes than the footer",
            ));
        }
        let start = s.bytes(start_len, &mut start_buf)?;
        let end = match end_len {
            0 => None,
            len => Some(s.bytes(len, &mut end_buf)?),
        };
        seqs.clear();
        // `n_seqs <= rd_seqs`, which the footer's check bounded by the section.
        seqs.reserve(n_seqs as usize);
        for _ in 0..n_seqs {
            let q = s.u64()?;
            if q < rd.min_seq || q > rd.max_seq {
                return Err(corrupt(format!(
                    "range tombstones: fragment {i}: sequence {q} outside [rd_min_seq, \
                     rd_max_seq]"
                )));
            }
            lo = lo.min(q);
            hi = hi.max(q);
            seqs.push(q);
        }
        b.push(start, end, &seqs)
            .map_err(|e| corrupt(format!("range tombstones: fragment {i}: {e}")))?;
    }
    if !s.at_end() {
        return Err(corrupt(
            "range tombstones: the stream does not end after rd_fragments records",
        ));
    }
    if seen_seqs != u64::from(rd.seqs) || seen_keys != rd.key_bytes {
        return Err(corrupt(
            "range tombstones: rd_seqs or rd_key_bytes differs from the stream's",
        ));
    }
    if lo != rd.min_seq || hi != rd.max_seq {
        return Err(corrupt(
            "range tombstones: rd_min_seq or rd_max_seq is not attained",
        ));
    }
    let list = b.finish();
    if !list.is_canonical() && !planted(Canary::RdAcceptsEqualTouching) {
        return Err(corrupt(
            "range tombstones: touching fragments with equal lists (not canonical)",
        ));
    }
    Ok(list)
}

/// One range tombstone a repair salvaged: `[start, end)` (`None`: unbounded)
/// and the newest sequence of its fragment, the only one a repair needs (every
/// version below it in the range is deleted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SalvagedFrag {
    pub start: Vec<u8>,
    pub end: Option<Vec<u8>>,
    pub seq: Seq,
}

/// The range-tombstone section `pages` (logical pages `first..`) of the table
/// with footer `f` (its `rd` set), salvaged. Returns the fragments and whether
/// the section was read whole: when every page verifies and the section
/// decodes under every rule of the read path ([`decode_section`]), all of them
/// and `true`; otherwise the records of the pages before the first page that
/// does not verify, as far as they decode ([`salvage_section_prefix`]), and
/// `false`.
pub(crate) fn salvage_section(
    f: &Footer,
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    k: &Kernels,
) -> (Vec<SalvagedFrag>, bool) {
    if let Some(rd) = &f.rd
        && let Ok(l) = decode_section(f, rd, pages, first, seed, k)
    {
        let frags = (0..l.len())
            .map(|i| SalvagedFrag {
                start: l.start(i).to_vec(),
                end: l.end(i).map(<[u8]>::to_vec),
                seq: l.seqs(i).iter().copied().max().unwrap_or(0),
            })
            .collect();
        return (frags, true);
    }
    let (frags, _) = salvage_section_prefix(pages, first, seed, f.object_id, k);
    (frags, false)
}

/// The records of a range-tombstone section read up to its first page that
/// does not verify as a section page (type 9, page `first + i` of `(object_id,
/// seed)`), each page's stream bytes being its first `used` bytes (at most
/// 4,064), and decoded up to the first record that does not decode whole (a
/// record a lost page cut is dropped; one with a sequence of 0 or above
/// [`MAX_SEQ`] does not decode). Returns them, and whether every page
/// verified and the stream ended on a record boundary. Every read is
/// bounds-checked: no panic on any bytes.
///
/// `first` must be the section's first page. A later one may start inside a
/// record, and nothing in the bytes says so: they can decode as range
/// tombstones that never were.
pub(crate) fn salvage_section_prefix(
    pages: &[PageBuf],
    first: u32,
    seed: u64,
    object_id: u64,
    k: &Kernels,
) -> (Vec<SalvagedFrag>, bool) {
    let mut stream = Vec::new();
    let mut whole = true;
    for (i, b) in pages.iter().enumerate() {
        let Some(no) = u32::try_from(i).ok().and_then(|i| first.checked_add(i)) else {
            whole = false;
            break;
        };
        if !sealed_as(b, seed, object_id, no, PAGE_TYPE_RANGE_DEL, k) {
            whole = false;
            break;
        }
        let used = (get_u32(b, RD_USED) as usize).min(RD_USED_MAX);
        stream.extend_from_slice(&b[RD_STREAM..RD_STREAM + used]);
    }
    fn varint(b: &[u8], at: &mut usize) -> Option<u64> {
        let mut v = 0u64;
        for i in 0..10 {
            let x = *b.get(*at)?;
            *at += 1;
            if i == 9 && x > 1 {
                return None;
            }
            v |= u64::from(x & 0x7F) << (7 * i);
            if x & 0x80 == 0 {
                return Some(v);
            }
        }
        None
    }
    fn record(b: &[u8], at: &mut usize) -> Option<SalvagedFrag> {
        let sl = usize::try_from(varint(b, at)?).ok()?;
        let el = usize::try_from(varint(b, at)?).ok()?;
        let n = usize::try_from(varint(b, at)?).ok()?;
        if sl > MAX_KEY_LEN || el > MAX_KEY_LEN || n == 0 {
            return None;
        }
        let start = b.get(*at..at.checked_add(sl)?)?.to_vec();
        *at += sl;
        let end = b.get(*at..at.checked_add(el)?)?.to_vec();
        *at += el;
        let bytes = n.checked_mul(8)?;
        let seqs = b.get(*at..at.checked_add(bytes)?)?;
        *at += bytes;
        let mut seq = 0;
        for c in seqs.as_chunks::<8>().0 {
            let q = u64::from_le_bytes(*c);
            // No writer has another one (`FragListBuilder::push`).
            if q == 0 || q > MAX_SEQ {
                return None;
            }
            seq = seq.max(q);
        }
        if el > 0 && start.as_slice() >= end.as_slice() {
            return None;
        }
        Some(SalvagedFrag {
            start,
            end: (el > 0).then_some(end),
            seq,
        })
    }
    let mut out = Vec::new();
    let mut at = 0usize;
    while at < stream.len() {
        match record(&stream, &mut at) {
            Some(f) => out.push(f),
            None => {
                whole = false;
                break;
            }
        }
    }
    (out, whole)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coding::get_u64;

    /// A record with a sequence that no writer gives a range tombstone (0, or
    /// above `MAX_SEQ`) ends a salvage: it and what follows it are not used.
    #[test]
    fn salvage_refuses_an_impossible_sequence() {
        let k = gluon_simd::kernels();
        let (seed, obj) = (3, 49);
        let mut lb = crate::range_del::FragListBuilder::with_capacity(3, 3, 6);
        for (s, e, q) in [("a", "b", 7), ("c", "d", MAX_SEQ), ("e", "f", 9)] {
            lb.push(s.as_bytes(), Some(e.as_bytes()), &[q]).unwrap();
        }
        let list = lb.finish();
        for (seq, kept) in [(MAX_SEQ, 3), (0, 1), (MAX_SEQ + 1, 1), (u64::MAX, 1)] {
            let mut pages = section_pages(&list, 1);
            // A record: three lengths, two keys of one byte, one sequence.
            let at = RD_STREAM + 13 + 5;
            assert_eq!(get_u64(&pages[0], at), MAX_SEQ, "the second record's");
            put64(&mut pages[0], at, seq);
            seal(&mut pages[0], obj, 0, PAGE_TYPE_RANGE_DEL, seed, k);
            let (got, whole) = salvage_section_prefix(&pages, 0, seed, obj, k);
            assert_eq!((got.len(), whole), (kept, kept == 3), "sequence {seq}");
        }
    }
}
