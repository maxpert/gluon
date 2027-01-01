//! Dictionary training (FastCover-like): segment 1024, k-mer 7, step 2, 2^16 counters, segments
//! ordered by score. Plain Rust on every level: training is not a hot loop.
//!
//! Derived from zstd's dictionary builder, `lib/dictBuilder/fastcover.c` and `cover.c`
//! (Copyright (c) Meta Platforms, Inc. and affiliates, BSD License; see LICENSE-THIRD-PARTY): the
//! counts of hashed k-mers, the sliding window that finds the best segment of each epoch, the end
//! after a run of epochs without a score, and how the last segment is cut to the room that is left.

use core::hint::cold_path;
use std::borrow::Cow;

use crate::enc::hmul;
use crate::{Error, MAX_BLOCK_SIZE_WITH_DICT, MAX_DICT_SIZE};

/// Counter table bits.
const F: u32 = 16;
/// x86: the frequency count as an index loop, and the segment scan split into a fill phase
/// and a full-window phase that reads through a slice ending at `end + 8` and takes a new best
/// as a (cold) branch. Same counts and choices, so the same dictionary. The plain loops run
/// out of registers on x86-64 and take more instructions. aarch64 keeps the plain loops.
const SPLIT_LOOPS: bool = cfg!(target_arch = "x86_64");

/// Settings for dictionary training.
///
/// Training counts how often each short byte sequence occurs in the samples, and builds the
/// dictionary from the segments of the samples that contain the most frequent ones. The defaults
/// are a good start; the best values depend on the data.
///
/// ```
/// use simdlz::TrainParams;
///
/// let samples: Vec<Vec<u8>> = (0..500)
///     .map(|i| format!("user={i} action=login result=ok\n").into_bytes())
///     .collect();
/// let samples: Vec<&[u8]> = samples.iter().map(|s| &s[..]).collect();
///
/// let params = TrainParams::new(8192)?.segment(256)?.step(1)?;
/// let dictionary = simdlz::train_dictionary_with(&samples, &params)?;
/// # assert!(!dictionary.is_empty() && dictionary.len() <= 8192);
/// # Ok::<(), simdlz::Error>(())
/// ```
#[derive(Debug, Clone)]
pub struct TrainParams {
    size: usize,
    k: usize,
    d: usize,
    cstep: usize,
}

impl TrainParams {
    /// Default settings for a dictionary of at most `max_size` bytes.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if `max_size` is 0, and [`Error::DictTooLarge`] if it is more than
    /// [`MAX_DICT_SIZE`].
    pub fn new(max_size: usize) -> Result<TrainParams, Error> {
        if max_size == 0 {
            return Err(Error::InvalidParams);
        }
        if max_size > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        Ok(TrainParams {
            size: max_size,
            k: 1024,
            d: 7,
            cstep: 2,
        })
    }
    /// Sets the length of a segment in bytes. The default is 1024. A segment longer than the
    /// dictionary is shortened to its size.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if `bytes` is more than 65,536 or less than the current
    /// [`TrainParams::kmer`] length. For segments of less than 7 bytes, set that first.
    pub fn segment(mut self, bytes: usize) -> Result<TrainParams, Error> {
        if bytes < self.d || bytes > MAX_BLOCK_SIZE_WITH_DICT {
            return Err(Error::InvalidParams);
        }
        self.k = bytes;
        Ok(self)
    }
    /// Sets the length in bytes of the sequences that are counted. The default is 7.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if `d` is not in 1 to 8, or is more than the current
    /// [`TrainParams::segment`] length.
    pub fn kmer(mut self, d: usize) -> Result<TrainParams, Error> {
        if d == 0 || d > 8 || d > self.k {
            return Err(Error::InvalidParams);
        }
        self.d = d;
        Ok(self)
    }
    /// Counts the sequences at every `c`-th position of the samples only. The default is 2. A
    /// larger step counts less, so training takes less time but sees less of the samples.
    ///
    /// # Errors
    ///
    /// [`Error::InvalidParams`] if `c` is not in 1 to 65,536.
    pub fn step(mut self, c: usize) -> Result<TrainParams, Error> {
        if c == 0 || c > MAX_BLOCK_SIZE_WITH_DICT {
            return Err(Error::InvalidParams);
        }
        self.cstep = c;
        Ok(self)
    }
}

/// The samples concatenated in order: training (and the index replay) runs over one contiguous
/// buffer. A single sample is borrowed, not copied.
pub(crate) fn concat<'a>(samples: &[&'a [u8]]) -> Cow<'a, [u8]> {
    if let [one] = samples {
        return Cow::Borrowed(one);
    }
    let total = samples
        .iter()
        .fold(0usize, |a, s| a.saturating_add(s.len()));
    let mut v = Vec::with_capacity(total);
    for s in samples {
        v.extend_from_slice(s);
    }
    Cow::Owned(v)
}

/// A window counter of the segment scan. The window holds at most `kd + 1` k-mers, so `u16`
/// counters suffice unless `kd + 1` exceeds 65,535; `u16` halves the table (128 KiB instead of
/// 256 KiB), which keeps the scan's random accesses in cache.
trait WinCtr: Copy {
    const ZERO: Self;
    /// A zeroed table of `n` counters (allocated zeroed, not filled).
    fn zeros(n: usize) -> Vec<Self>;
    fn is_zero(self) -> bool;
    fn inc(&mut self);
    fn dec(&mut self);
}

impl WinCtr for u16 {
    const ZERO: u16 = 0;
    fn zeros(n: usize) -> Vec<u16> {
        vec![0; n]
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn inc(&mut self) {
        *self += 1;
    }
    #[inline(always)]
    fn dec(&mut self) {
        *self -= 1;
    }
}

impl WinCtr for u32 {
    const ZERO: u32 = 0;
    fn zeros(n: usize) -> Vec<u32> {
        vec![0; n]
    }
    #[inline(always)]
    fn is_zero(self) -> bool {
        self == 0
    }
    #[inline(always)]
    fn inc(&mut self) {
        *self += 1;
    }
    #[inline(always)]
    fn dec(&mut self) {
        *self -= 1;
    }
}

#[inline(always)]
fn rd64(s: &[u8], i: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&s[i..i + 8]);
    u64::from_le_bytes(b)
}

/// The trainer over the concatenated samples `s`: count k-mer frequencies (every `cstep`-th
/// position), then per epoch pick the segment with the highest score of not-yet-used k-mers,
/// until `size` bytes are chosen; the segments are emitted in ascending score order. Window
/// counters are `u16`, or `u32` when a window of `kd + 1` k-mers could overflow a `u16`;
/// frequency counters saturate (unchecked when fewer than 2^32 positions are counted). The
/// segment is clamped to `size` (with at least one k-mer), so a dictionary smaller than the
/// segment still trains.
pub(crate) fn train(s: &[u8], c: &TrainParams) -> Vec<u8> {
    let (size, d, cstep) = (c.size, c.d, c.cstep);
    let k = c.k.min(size.max(d));
    if s.len() < k + 16 || size < k {
        return s[..s.len().min(size)].to_vec();
    }
    let sh = 64 - 8 * d as u32;
    let nd = s.len() - 8;
    let key = |i: usize| -> usize { (hmul(rd64(s, i), sh) >> (64 - F)) as usize };
    let mut freq = vec![0u32; 1 << F];
    if nd / cstep < u32::MAX as usize {
        // At most nd / cstep + 1 <= u32::MAX counts in all: no counter can overflow.
        if SPLIT_LOOPS {
            let mut i = 0;
            while i < nd {
                freq[key(i)] += 1;
                i += cstep;
            }
        } else {
            for i in (0..nd).step_by(cstep) {
                freq[key(i)] += 1;
            }
        }
    } else {
        for i in (0..nd).step_by(cstep) {
            let f = &mut freq[key(i)];
            *f = f.saturating_add(1);
        }
    }
    let kd = k - d + 1;
    if kd < u16::MAX as usize {
        select::<u16>(s, &key, freq, c, k)
    } else {
        select::<u32>(s, &key, freq, c, k)
    }
}

/// The segment selection and output of [`train`], with window counters of type `W`.
#[inline(always)]
fn select<W: WinCtr>(
    s: &[u8],
    key: &impl Fn(usize) -> usize,
    freq: Vec<u32>,
    c: &TrainParams,
    k: usize,
) -> Vec<u8> {
    select_with::<W, SPLIT_LOOPS>(s, key, freq, c, k)
}

/// [`select`] with the segment scan split (`SPLIT`, [`SPLIT_LOOPS`]) or not.
fn select_with<W: WinCtr, const SPLIT: bool>(
    s: &[u8],
    key: &impl Fn(usize) -> usize,
    mut freq: Vec<u32>,
    c: &TrainParams,
    k: usize,
) -> Vec<u8> {
    let (size, d) = (c.size, c.d);
    let nd = s.len() - 8;
    let kd = k - d + 1;
    let epochs = (size / k).max(1);
    let esz = (nd / epochs).max(kd);
    let epochs = (nd / esz).max(1);
    let mut segf = W::zeros(1 << F);
    let mut tail = size;
    let mut segs: Vec<(u64, usize, usize)> = vec![]; // score, begin, byte length
    let max_zero = 10.max(100.min(epochs >> 3));
    let mut zero_run = 0;
    let mut e = 0usize;
    let mut guard = 0usize;
    while tail > 0 && guard < 64 * epochs {
        guard += 1;
        let start = e * esz;
        let end = (start + esz).min(nd);
        e = (e + 1) % epochs;
        if end < start + kd {
            continue;
        }
        let mut score = 0u64;
        let mut best = (0u64, start);
        let mut ws = start;
        if SPLIT {
            // The scan reads below end + 8 <= s.len(): one slice for it lets the compiler drop
            // the per-read bounds checks (ws < we < end).
            let sw = &s[..end + 8];
            let sh = 64 - 8 * d as u32;
            let key = |i: usize| -> usize { (hmul(rd64(sw, i), sh) >> (64 - F)) as usize };
            // Fill: the first kd k-mers (end >= start + kd); the window is full at the last.
            for we in start..start + kd {
                let h = key(we);
                if segf[h].is_zero() {
                    score += freq[h] as u64;
                }
                segf[h].inc();
            }
            if score > best.0 {
                best = (score, ws);
            }
            // Full window: add k-mer we, drop k-mer ws, then compare.
            for we in start + kd..end {
                let h = key(we);
                if segf[h].is_zero() {
                    score += freq[h] as u64;
                }
                segf[h].inc();
                let h0 = key(ws);
                segf[h0].dec();
                if segf[h0].is_zero() {
                    score -= freq[h0] as u64;
                }
                ws += 1;
                if score > best.0 {
                    // A new best is rare once the scan is under way: a branch, not a select
                    // (a select chains every step on the previous best).
                    cold_path();
                    best = (score, ws);
                }
            }
        } else {
            for we in start..end {
                let h = key(we);
                if segf[h].is_zero() {
                    score += freq[h] as u64;
                }
                segf[h].inc();
                if we + 1 - ws > kd {
                    let h0 = key(ws);
                    segf[h0].dec();
                    if segf[h0].is_zero() {
                        score -= freq[h0] as u64;
                    }
                    ws += 1;
                }
                if we + 1 - ws == kd && score > best.0 {
                    best = (score, ws);
                }
            }
        }
        for t in ws..end {
            segf[key(t)] = W::ZERO;
        }
        if best.0 == 0 {
            zero_run += 1;
            if zero_run >= max_zero {
                break;
            }
            continue;
        }
        zero_run = 0;
        let (b, en) = (best.1, best.1 + kd);
        let seg_len = (en - b + d - 1).min(tail).min(s.len() - b);
        if seg_len < d {
            break;
        }
        for p in b..en {
            freq[key(p)] = 0;
        }
        tail -= seg_len;
        segs.push((best.0, b, seg_len));
    }
    segs.sort_by_key(|x| x.0);
    let mut o = Vec::with_capacity(size);
    for (_, b, l) in &segs {
        o.extend_from_slice(&s[*b..*b + l]);
    }
    let cut = o.len().saturating_sub(size.min(MAX_DICT_SIZE));
    o[cut..].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The trainer split at the window-counter width: `u16` and `u32` counters choose the same
    /// dictionary, including at the largest window a `u16` holds (one k-mer repeated across a
    /// full 65,535-byte segment), and the `u32` path trains when `u16` would overflow. Debug
    /// builds check every counter add.
    #[test]
    fn window_counter_width() {
        let zeros = vec![0u8; 4 * 65536 + 64];
        let mut mixed = Vec::with_capacity(zeros.len());
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        while mixed.len() < zeros.len() {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            mixed.push(b"abcdefgh"[(x % 8) as usize]);
        }
        for s in [&zeros, &mixed] {
            for d in 1..=4 {
                let c = TrainParams::new(MAX_DICT_SIZE)
                    .unwrap()
                    .segment(MAX_BLOCK_SIZE_WITH_DICT)
                    .unwrap()
                    .kmer(d)
                    .unwrap();
                let got = train(s, &c);
                let k = c.k.min(c.size.max(c.d));
                let nd = s.len() - 8;
                let key = |i: usize| -> usize {
                    (hmul(rd64(s, i), 64 - 8 * d as u32) >> (64 - F)) as usize
                };
                let mut freq = vec![0u32; 1 << F];
                for i in (0..nd).step_by(c.cstep) {
                    freq[key(i)] += 1;
                }
                let wide = select::<u32>(s, &key, freq.clone(), &c, k);
                assert_eq!(got, wide, "d {d}");
                if k - d + 1 < u16::MAX as usize {
                    assert_eq!(select::<u16>(s, &key, freq, &c, k), wide, "d {d}");
                }
                assert!(!got.is_empty() && got.len() <= MAX_DICT_SIZE);
            }
        }
    }

    /// The split segment scan (x86's form) and the original one choose the same segments, for
    /// every k-mer length, short and long segments, dictionaries smaller than, equal to and
    /// larger than a segment, and run-rich, small-alphabet and random samples (both counter
    /// widths).
    #[test]
    fn split_scan_matches_original() {
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let n = 300_000;
        let random: Vec<u8> = (0..n).map(|_| next() as u8).collect();
        let small: Vec<u8> = (0..n).map(|_| b"abcd"[(next() % 4) as usize]).collect();
        let mut runs = Vec::with_capacity(n);
        while runs.len() < n {
            let b = next() as u8;
            let l = 1 + (next() % 40) as usize;
            runs.extend(core::iter::repeat_n(b, l));
        }
        runs.truncate(n);
        let text: Vec<u8> = (0..n)
            .map(|i| {
                b"the quick brown fox jumps over the lazy dog "
                    [(i * 7 + (next() % 3) as usize) % 44]
            })
            .collect();
        for s in [&random, &small, &runs, &text] {
            for (size, seg, d, step) in [
                (16384, 1024, 7, 2),
                (65535, 1024, 7, 2),
                (4096, 1024, 8, 1),
                (1000, 1024, 3, 1),
                (1024, 1024, 1, 3),
                (65535, 64, 5, 2),
                (2000, 300, 2, 7),
                (65535, 65536, 7, 2),
            ] {
                let c = TrainParams::new(size)
                    .unwrap()
                    .segment(seg)
                    .unwrap()
                    .kmer(d)
                    .unwrap()
                    .step(step)
                    .unwrap();
                let k = c.k.min(c.size.max(c.d));
                let nd = s.len() - 8;
                let key = |i: usize| -> usize {
                    (hmul(rd64(s, i), 64 - 8 * d as u32) >> (64 - F)) as usize
                };
                let mut freq = vec![0u32; 1 << F];
                for i in (0..nd).step_by(step) {
                    freq[key(i)] += 1;
                }
                let want = select_with::<u32, false>(s, &key, freq.clone(), &c, k);
                assert_eq!(
                    select_with::<u32, true>(s, &key, freq.clone(), &c, k),
                    want,
                    "u32 size {size} seg {seg} d {d} step {step}"
                );
                if k - d + 1 < u16::MAX as usize {
                    assert_eq!(select_with::<u16, true>(s, &key, freq.clone(), &c, k), want);
                    assert_eq!(select_with::<u16, false>(s, &key, freq, &c, k), want);
                }
                assert_eq!(train(s, &c), want, "train size {size} seg {seg} d {d}");
            }
        }
    }
}
