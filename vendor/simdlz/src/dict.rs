//! Dictionaries: [`Dict`] (decode side), [`EncoderDict`] (encode side: bytes and match indexes),
//! the two index builds (replay of the training data; most-frequent-content from the bytes
//! alone) and the encoder-dictionary blob.

use core::fmt;
use std::sync::Arc;

use xxhash_rust::xxh3::xxh3_64;

use crate::dec::SEAM;
use crate::enc::{common, hmul, IndexRef, IX_HSH, IX_LARGE_BITS, IX_SMALL_BITS};
use crate::{Error, MAX_DICT_SIZE};

/// A dictionary for decompression, used by [`DictDecompressor`](crate::DictDecompressor) and
/// [`MultiDictDecompressor`](crate::MultiDictDecompressor).
///
/// It holds a copy of the bytes, never changes, and can be shared between threads. A clone shares the
/// bytes, so it costs next to nothing.
#[derive(Clone)]
pub struct Dict {
    /// The bytes, then [`SEAM`] zeros, which the copies of matches near the end may read.
    bytes: Arc<[u8]>,
}

impl Dict {
    /// Creates a dictionary with a copy of `bytes`, which must be the ones used to compress. Any
    /// bytes are valid, and they may be empty.
    ///
    /// # Errors
    ///
    /// [`Error::DictTooLarge`] if `bytes` is longer than [`MAX_DICT_SIZE`].
    pub fn new(bytes: &[u8]) -> Result<Dict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        Ok(Dict {
            bytes: Dict::followed(bytes).into(),
        })
    }
    /// Returns the bytes of the dictionary.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.bytes.len() - SEAM]
    }
    /// The bytes and the [`SEAM`] zeros behind them.
    #[inline(always)]
    pub(crate) fn with_seam(&self) -> &[u8] {
        &self.bytes
    }
    /// A copy of `bytes` with [`SEAM`] zeros behind them.
    pub(crate) fn followed(bytes: &[u8]) -> Vec<u8> {
        [bytes, &[0; SEAM]].concat()
    }
    /// Returns the heap memory in use, in bytes. Clones share it.
    pub fn memory_bytes(&self) -> usize {
        // The bytes and the two counters of an `Arc`.
        self.bytes.len() + 2 * size_of::<usize>()
    }

    /// Reads the dictionary from the output of [`EncoderDict::to_bytes`].
    ///
    /// This works for the output of any release, including later ones that
    /// [`EncoderDict::from_bytes`] cannot load.
    ///
    /// # Errors
    ///
    /// - [`Error::BadHeader`] if `blob` is not a saved encoder dictionary.
    /// - [`Error::DictTooLarge`] if the stored length is more than [`MAX_DICT_SIZE`].
    /// - [`Error::Corrupt`] if `blob` is cut short or its checksum is wrong. The checksum is not
    ///   checked if a later version of the format is used.
    pub fn from_encoder_blob(blob: &[u8]) -> Result<Dict, Error> {
        if blob.len() < BLOB_FIXED || blob[..4] != BLOB_MAGIC {
            return Err(Error::BadHeader);
        }
        let n = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
        if n > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        let Some(bytes) = blob.get(BLOB_FIXED..BLOB_FIXED + n) else {
            return Err(Error::Corrupt);
        };
        // Version 1 ended with the same checksum.
        if matches!(blob[4], 1..=BLOB_VERSION) && !checksum_ok(blob) {
            return Err(Error::Corrupt);
        }
        Dict::new(bytes)
    }
}

impl fmt::Debug for Dict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dict")
            .field("len", &self.as_bytes().len())
            .finish_non_exhaustive()
    }
}

/// Whether the blob ends with the XXH3-64 of everything before it.
fn checksum_ok(blob: &[u8]) -> bool {
    let Some(k) = blob.len().checked_sub(8) else {
        return false;
    };
    let (body, sum) = blob.split_at(k);
    let mut s8 = [0u8; 8];
    s8.copy_from_slice(sum);
    xxh3_64(body) == u64::from_le_bytes(s8)
}

/// A dictionary for compression, used by [`Compressor`](crate::Compressor).
///
/// It holds the bytes of the dictionary and two indexes to find matches in them, for short and for
/// long blocks. It never changes and can be shared between threads. A clone shares the memory, so it
/// costs next to nothing.
///
/// Make one with [`EncoderDict::new`] from existing bytes, or with
/// [`train_encoder_dictionary`](crate::train_encoder_dictionary) from samples.
///
/// ```
/// use simdlz::{Compressor, Dict, EncoderDict};
///
/// let encoder_dict = EncoderDict::new(b"the quick brown fox jumps over the lazy dog")?;
/// let mut block = Vec::new();
/// let data = b"the lazy dog jumps over the quick brown fox";
/// Compressor::new().compress_block_append(data, Some(&encoder_dict), &mut block)?;
///
/// // To decompress, use the same bytes.
/// let dict = Dict::new(encoder_dict.as_bytes())?;
/// # let mut decompressor = simdlz::DictDecompressor::new(&dict);
/// # assert_eq!(decompressor.decompress_block_ref(&block, data.len())?, data);
/// # Ok::<(), simdlz::Error>(())
/// ```
#[derive(Clone)]
pub struct EncoderDict {
    shared: Arc<Prepared>,
}

/// What the clones of an [`EncoderDict`] share.
struct Prepared {
    /// The bytes, then [`SEAM`] zeros, as in a [`Dict`].
    bytes: Vec<u8>,
    /// 2^`IX_SMALL_BITS` and 2^`IX_LARGE_BITS` slots: 0 (empty), or a position in the dictionary with 6
    /// bytes behind it, minus the length of the dictionary, modulo 2^16. The encoder relies on that
    /// ([`IndexRef`]), so every constructor ensures it.
    small: Vec<u16>,
    large: Vec<u16>,
    /// Tells a [`Compressor`](crate::Compressor) whether it used this dictionary last.
    id: Arc<()>,
}

impl EncoderDict {
    /// From the bytes and the two indexes, whose slots are 0 or positions with 6 bytes behind them.
    fn share(bytes: &[u8], mut small: Vec<u16>, mut large: Vec<u16>) -> EncoderDict {
        for slot in small.iter_mut().chain(&mut large) {
            *slot = slot.wrapping_sub(bytes.len() as u16);
        }
        EncoderDict {
            shared: Arc::new(Prepared {
                bytes: Dict::followed(bytes),
                small,
                large,
                id: Arc::new(()),
            }),
        }
    }
    /// Prepares `bytes` for compression. Any bytes are valid, and they may be empty.
    ///
    /// If you have the samples that the dictionary was trained on,
    /// [`train_encoder_dictionary`](crate::train_encoder_dictionary) usually gives slightly smaller
    /// blocks.
    ///
    /// # Errors
    ///
    /// [`Error::DictTooLarge`] if `bytes` is longer than [`MAX_DICT_SIZE`].
    pub fn new(bytes: &[u8]) -> Result<EncoderDict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        let d = padded(bytes);
        Ok(EncoderDict::share(
            bytes,
            freq3(&d, bytes.len(), IX_SMALL_BITS),
            freq3(&d, bytes.len(), IX_LARGE_BITS),
        ))
    }

    /// Returns the bytes of the dictionary. Keep them, and pass them to [`Dict::new`] to
    /// decompress.
    pub fn as_bytes(&self) -> &[u8] {
        &self.shared.bytes[..self.shared.bytes.len() - SEAM]
    }

    /// Returns the heap memory in use, in bytes: the dictionary and its indexes. Clones share it.
    pub fn memory_bytes(&self) -> usize {
        // The identity is the two counters of an `Arc`.
        self.shared.bytes.capacity()
            + (self.shared.small.capacity() + self.shared.large.capacity()) * 2
            + 2 * size_of::<usize>()
    }

    /// Saves the dictionary and its indexes, with a version and a checksum. An `EncoderDict` loaded
    /// with [`EncoderDict::from_bytes`] compresses to the same bytes as this one.
    ///
    /// A later release may be unable to load the result. Its dictionary can still be read with
    /// [`Dict::from_encoder_blob`], and prepared again with [`EncoderDict::new`].
    ///
    /// ```
    /// use simdlz::{Dict, EncoderDict};
    ///
    /// let dict = EncoderDict::new(b"the quick brown fox")?;
    /// let saved = dict.to_bytes();
    ///
    /// let loaded = match EncoderDict::from_bytes(&saved) {
    ///     Err(simdlz::Error::UnsupportedVersion(_)) => {
    ///         EncoderDict::new(Dict::from_encoder_blob(&saved)?.as_bytes())?
    ///     }
    ///     result => result?,
    /// };
    /// assert_eq!(loaded.as_bytes(), dict.as_bytes());
    /// # Ok::<(), simdlz::Error>(())
    /// ```
    pub fn to_bytes(&self) -> Vec<u8> {
        let bytes = self.as_bytes();
        let mut b = Vec::with_capacity(BLOB_FIXED + bytes.len() + BLOB_SLOTS * 2 + 8);
        b.extend_from_slice(&BLOB_MAGIC);
        b.extend_from_slice(&[BLOB_VERSION, BLOB_INDEX_CONFIG, IX_LARGE_BITS as u8, 0]);
        b.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
        b.extend_from_slice(bytes);
        for &pos in self.shared.large.iter().chain(&self.shared.small) {
            b.extend_from_slice(&pos.wrapping_add(bytes.len() as u16).to_le_bytes());
        }
        let h = xxh3_64(&b);
        b.extend_from_slice(&h.to_le_bytes());
        b
    }

    /// Loads the output of [`EncoderDict::to_bytes`].
    ///
    /// The indexes are checked against the dictionary, so `blob` may come from an untrusted source.
    ///
    /// # Errors
    ///
    /// - [`Error::BadHeader`] if `blob` is not a saved encoder dictionary.
    /// - [`Error::UnsupportedVersion`] if this release cannot load the version.
    /// - [`Error::DictTooLarge`] if the stored length is more than [`MAX_DICT_SIZE`].
    /// - [`Error::Corrupt`] if `blob` is damaged.
    pub fn from_bytes(blob: &[u8]) -> Result<EncoderDict, Error> {
        if blob.len() < 5 || blob[..4] != BLOB_MAGIC {
            return Err(Error::BadHeader);
        }
        if blob[4] != BLOB_VERSION {
            return Err(Error::UnsupportedVersion(blob[4]));
        }
        if blob.len() < BLOB_FIXED + 8 {
            return Err(Error::BadHeader);
        }
        if !checksum_ok(blob) {
            return Err(Error::Corrupt);
        }
        if blob[5] != BLOB_INDEX_CONFIG || blob[6] != IX_LARGE_BITS as u8 {
            return Err(Error::UnsupportedVersion(blob[4]));
        }
        if blob[7] != 0 {
            return Err(Error::Corrupt);
        }
        let body = &blob[..blob.len() - 8];
        let n = u32::from_le_bytes([blob[8], blob[9], blob[10], blob[11]]) as usize;
        if n > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        if body.len() != BLOB_FIXED + n + BLOB_SLOTS * 2 {
            return Err(Error::Corrupt);
        }
        let (bytes, slots) = body[BLOB_FIXED..].split_at(n);
        let (large, small) = slots.split_at(2 << IX_LARGE_BITS);
        let d = padded(bytes);
        Ok(EncoderDict::share(
            bytes,
            load_index(&d, n, small, IX_SMALL_BITS)?,
            load_index(&d, n, large, IX_LARGE_BITS)?,
        ))
    }

    /// The dictionary as the encoder reads it. It must not be empty.
    pub(crate) fn index(&self) -> IndexRef<'_> {
        IndexRef {
            dict: &self.shared.bytes,
            small: &self.shared.small,
            large: &self.shared.large,
            id: &self.shared.id,
        }
    }

    /// The replay-built encoder dictionary of `bytes` over the training data `prefix`.
    pub(crate) fn with_replay(bytes: &[u8], prefix: &[u8]) -> Result<EncoderDict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        Ok(EncoderDict::share(
            bytes,
            replay(bytes, prefix, IX_SMALL_BITS),
            replay(bytes, prefix, IX_LARGE_BITS),
        ))
    }
}

impl fmt::Debug for EncoderDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderDict")
            .field("len", &self.as_bytes().len())
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

/// The blob's fixed part: magic, version, index configuration, bits of the large index, reserved,
/// dictionary length.
const BLOB_FIXED: usize = 12;
const BLOB_MAGIC: [u8; 4] = *b"SDLD";
const BLOB_VERSION: u8 = 2;
/// The index configuration byte: 0 is the only pair of indexes this release builds.
const BLOB_INDEX_CONFIG: u8 = 0;
/// The slots of both indexes.
const BLOB_SLOTS: usize = (1 << IX_LARGE_BITS) + (1 << IX_SMALL_BITS);

/// Zero bytes after the dictionary bytes in the copy the index builds read.
const DPAD: usize = 64;

/// The dictionary bytes followed by `DPAD` zero bytes (8-byte reads at every position).
fn padded(dict: &[u8]) -> Vec<u8> {
    let mut d = Vec::with_capacity(dict.len() + DPAD);
    d.extend_from_slice(dict);
    d.resize(dict.len() + DPAD, 0);
    d
}

#[inline(always)]
fn rd64(d: &[u8], i: usize) -> u64 {
    let mut b = [0u8; 8];
    b.copy_from_slice(&d[i..i + 8]);
    u64::from_le_bytes(b)
}

/// The slot of the first 6 bytes of `x` in an index of 2^`bits` slots.
#[inline(always)]
fn bucket(x: u64, bits: u32) -> usize {
    (hmul(x, IX_HSH) >> (64 - bits)) as usize
}

/// Reads and checks an index of 2^`bits` slots: a slot is 0, or a hashed position (<= n - 6) that
/// belongs there. The builds give nothing else. `d` is the padded copy of the `n` bytes.
fn load_index(d: &[u8], n: usize, slots: &[u8], bits: u32) -> Result<Vec<u16>, Error> {
    let mut index = vec![0u16; 1 << bits];
    for (b, (to, from)) in index.iter_mut().zip(slots.as_chunks::<2>().0).enumerate() {
        let pos = u16::from_le_bytes(*from);
        let p = pos as usize;
        if p != 0 && (p + 6 > n || bucket(rd64(d, p), bits) != b) {
            return Err(Error::Corrupt);
        }
        *to = pos;
    }
    Ok(index)
}

/// No position: the ones in the chains are at most `MAX_DICT_SIZE` - 6.
const NONE: u16 = u16::MAX;

/// The positions of the `n`-byte dictionary by their slot in an index of 2^`bits` slots, as chains
/// from the newest to the oldest: the first of each slot, and the one after each position. `d` is
/// the padded copy, and `n >= 6`.
fn chains(d: &[u8], n: usize, bits: u32) -> (Vec<u16>, Vec<u16>) {
    let mut head = vec![NONE; 1 << bits];
    let mut next = vec![NONE; n];
    for (i, nx) in next[..=n - 6].iter_mut().enumerate() {
        let b = bucket(rd64(d, i), bits);
        *nx = head[b];
        head[b] = i as u16;
    }
    (head, next)
}

/// A position for slot `b` when nothing tells its positions apart: one of them by a hash of `b`.
///
/// The newest of each would leave the start of a dictionary without slots, because the positions
/// there nearly always have a newer one in their chain. Chosen like this, the slots are spread evenly
/// over the dictionary. The chain of `b` must not be empty.
fn spread(head: &[u16], next: &[u16], b: usize) -> u16 {
    let chain = || {
        core::iter::successors(Some(head[b]), |&c| {
            Some(next[c as usize]).filter(|&c| c != NONE)
        })
    };
    let len = chain().count() as u32;
    // 16 bits of hash and a length below 2^16.
    let k = (((b as u32).wrapping_mul(0x9E37_79B1) >> 16) * len) >> 16;
    chain().nth(k as usize).unwrap_or(head[b])
}

/// The index from the dictionary bytes alone, with 2^`bits` slots (group 64, cap 64): per bucket,
/// among the newest 64 chain entries, the one whose exact 6 bytes recur most among them wins; ties
/// go to the largest summed common prefix (capped at 64 bytes, clipped at the dictionary end) with those
/// copies, then to the newest. If none of them recurs, [`spread`] chooses. `d` is the padded copy of
/// an `n`-byte dictionary.
fn freq3(d: &[u8], n: usize, bits: u32) -> Vec<u16> {
    const MAXG: usize = 64;
    const CAP: usize = 64;
    let mut tab = vec![0u16; 1 << bits];
    if n < 6 {
        return tab;
    }
    let (head, next) = chains(d, n, bits);
    // Common prefix of d[i..] and d[j..], at most lim (<= 64 and <= n - max(i, j)) bytes;
    // the 8-byte reads stay inside the 64 bytes of padding.
    let lcp_w = |i: usize, j: usize, lim: usize| -> usize {
        let mut k = 0;
        while k < lim {
            let x = rd64(d, i + k) ^ rd64(d, j + k);
            if x != 0 {
                return (k + (x.trailing_zeros() as usize >> 3)).min(lim);
            }
            k += 8;
        }
        lim
    };
    let mut ent = [0usize; MAXG];
    let mut key = [0u64; MAXG];
    let mut cnt = [0u32; MAXG];
    let mut cons = [0u32; MAXG];
    for b in 0..1 << bits {
        let mut g = 0;
        let mut c = head[b];
        while c != NONE && g < MAXG {
            ent[g] = c as usize;
            key[g] = rd64(d, c as usize) & 0xFFFF_FFFF_FFFF;
            cnt[g] = 0;
            cons[g] = 0;
            g += 1;
            c = next[c as usize];
        }
        if g == 0 {
            continue;
        }
        for ii in 0..g {
            for jj in ii + 1..g {
                if key[ii] == key[jj] {
                    let (i, j) = (ent[ii], ent[jj]);
                    let l = lcp_w(i, j, CAP.min(n - i.max(j))) as u32;
                    cnt[ii] += 1;
                    cnt[jj] += 1;
                    cons[ii] += l;
                    cons[jj] += l;
                }
            }
        }
        let mut bi = 0;
        for ii in 1..g {
            if (cnt[ii], cons[ii]) > (cnt[bi], cons[bi]) {
                bi = ii;
            }
        }
        tab[b] = if cnt[bi] == 0 {
            spread(&head, &next, b)
        } else {
            ent[bi] as u16
        };
    }
    tab
}

/// Replay: probe every `RP_STEP`-th position, up to `RP_MAXC` chain entries, matches capped at
/// `RP_LCAP` bytes, credited from `MM` bytes.
const RP_STEP: usize = 16;
const RP_MAXC: usize = 4;
const RP_LCAP: usize = 64;
const MM: usize = 5;

/// Index replay: chains of the dictionary's 6-byte hashes; every 16th position of the training
/// data `prefix` probes up to 4 chain entries and credits the longest match (>= 5, capped at
/// 64) to its entry; each of the 2^`bits` buckets keeps its most credited entry (the one that
/// [`spread`] chooses when none is).
fn replay(dict: &[u8], prefix: &[u8], bits: u32) -> Vec<u16> {
    let n = dict.len();
    let d = padded(dict);
    let mut tab = vec![0u16; 1 << bits];
    if n < 6 {
        return tab;
    }
    let (head, next) = chains(&d, n, bits);
    let mut score = vec![0u32; n];
    if prefix.len() > 16 {
        // A credit is at most RP_LCAP per probed position: below 2^32 in all, no score can
        // overflow and the add needs no saturation.
        let total = (prefix.len() / RP_STEP + 1).saturating_mul(RP_LCAP);
        // SAFETY: as `replay_credit` requires: d is the padded copy of the n-byte `dict`,
        // n >= 6, head/next/score as built above.
        unsafe {
            if total < u32::MAX as usize {
                replay_credit::<false>(&d, n, prefix, &head, &next, &mut score, bits);
            } else {
                replay_credit::<true>(&d, n, prefix, &head, &next, &mut score, bits);
            }
        }
    }
    for b in 0..1 << bits {
        let mut c = head[b];
        if c == NONE {
            continue;
        }
        let (mut bs, mut bc) = (0u32, c);
        while c != NONE {
            if score[c as usize] > bs {
                bs = score[c as usize];
                bc = c;
            }
            c = next[c as usize];
        }
        tab[b] = if bs == 0 { spread(&head, &next, b) } else { bc };
    }
    tab
}

/// The probe pass of [`replay`]: every `RP_STEP`-th position of `prefix` credits its
/// longest chain match (>= `MM`) to that chain entry's score; `SAT` saturates the add (needed
/// only when the credits could sum past `u32::MAX`).
///
/// # Safety
/// `d` is `padded` of an `n`-byte dictionary, `n >= 6`; `head` has 2^`bits`
/// entries and `next` and `score` `n`, every chain entry `<= n - 6`.
#[inline(always)]
unsafe fn replay_credit<const SAT: bool>(
    d: &[u8],
    n: usize,
    prefix: &[u8],
    head: &[u16],
    next: &[u16],
    score: &mut [u32],
    bits: u32,
) {
    let pl = prefix.len();
    let pp = prefix.as_ptr();
    let dpp = d.as_ptr();
    let mut p = 0;
    while p + 8 <= pl {
        // SAFETY: p + 8 <= pl; chain entries ci <= n - 6 so dpp + ci + 4 is inside d
        // (n + 64 bytes); common reads lim - 4 <= min(n - ci, pl - p) - 4 bytes past ci + 4
        // and p + 4, inside d and prefix; head/next indexes are < 2^bits / n.
        unsafe {
            let x = u64::from_le(core::ptr::read_unaligned(pp.add(p) as *const u64));
            let mut c = *head.get_unchecked(bucket(x, bits));
            let (mut best, mut bc, mut cnt) = (0usize, NONE, 0);
            while c != NONE && cnt < RP_MAXC {
                let ci = c as usize;
                if u32::from_le(core::ptr::read_unaligned(dpp.add(ci) as *const u32)) == x as u32 {
                    let lim = RP_LCAP.min(n - ci).min(pl - p);
                    let l = if lim > 4 {
                        4 + common(dpp.add(ci + 4), pp.add(p + 4), lim - 4)
                    } else {
                        lim
                    };
                    if l > best {
                        best = l;
                        bc = c;
                    }
                }
                c = *next.get_unchecked(ci);
                cnt += 1;
            }
            if best >= MM {
                let sc = score.get_unchecked_mut(bc as usize);
                *sc = if SAT {
                    sc.saturating_add(best as u32)
                } else {
                    *sc + best as u32
                };
            }
        }
        p += RP_STEP;
    }
}
