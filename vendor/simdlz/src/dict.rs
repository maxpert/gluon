//! Dictionaries: [`Dict`] (decode side), [`EncoderDict`] (encode side: bytes and match index),
//! the two index builds (replay of the training data; most-frequent-content from the bytes
//! alone) and the encoder-dictionary blob.

use core::fmt;

use xxhash_rust::xxh3::xxh3_64;

use crate::enc::{common, hmul, IndexRef, DPAD, IX_BITS, IX_HSH, IX_SLOTS};
use crate::simd::Simd;
use crate::{Error, MAX_DICT_SIZE};

/// Decode-side dictionary: validated dictionary bytes. Immutable; `Send + Sync`.
#[derive(Clone)]
pub struct Dict {
    bytes: Vec<u8>,
}

impl Dict {
    /// Copies `bytes`. Any bytes are a valid dictionary; `Err(DictTooLarge)` past
    /// [`MAX_DICT_SIZE`].
    pub fn new(bytes: &[u8]) -> Result<Dict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        Ok(Dict {
            bytes: bytes.to_vec(),
        })
    }
    /// The dictionary bytes.
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }
    /// Heap bytes held.
    pub fn memory_bytes(&self) -> usize {
        self.bytes.capacity()
    }

    /// The dictionary bytes stored in an encoder-dictionary blob ([`EncoderDict::to_bytes`]),
    /// of this or of any later blob version: the blob's prefix (magic, version, dictionary
    /// length, dictionary) never changes, so a decoder can always be built from a saved blob.
    /// A blob of a version this release writes is also checksum-verified.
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
        if blob[4] == BLOB_VERSION && !checksum_ok(blob) {
            return Err(Error::Corrupt);
        }
        Dict::new(bytes)
    }
}

impl fmt::Debug for Dict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dict")
            .field("len", &self.bytes.len())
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

/// Encode-side dictionary: the dictionary bytes (with zero padding for the match extension)
/// and the match index. Read-only and `Send + Sync`: share one between threads with `Arc` or
/// a reference.
pub struct EncoderDict {
    /// The dictionary bytes, then `DPAD` zero bytes.
    d: Vec<u8>,
    n: usize,
    tab: Box<[u32; IX_SLOTS]>,
}

impl EncoderDict {
    /// Builds the match index from the dictionary bytes alone. Any bytes are a valid
    /// dictionary; `Err(DictTooLarge)` past [`MAX_DICT_SIZE`]. When the training samples are at
    /// hand, [`crate::train_encoder_dictionary`] builds a better index for data like them.
    pub fn new(bytes: &[u8]) -> Result<EncoderDict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        let d = padded(bytes);
        let tab = freq3(&d, bytes.len());
        Ok(EncoderDict {
            d,
            n: bytes.len(),
            tab,
        })
    }

    /// The dictionary a decoder needs ([`crate::Dict::new`] of these bytes).
    pub fn as_bytes(&self) -> &[u8] {
        &self.d[..self.n]
    }

    /// Heap bytes held (dictionary copy and index).
    pub fn memory_bytes(&self) -> usize {
        self.d.capacity() + IX_SLOTS * 4
    }

    /// The versioned, checksummed encoder-dictionary blob: the dictionary bytes and the index
    /// as built. [`EncoderDict::from_bytes`] of it encodes exactly like `self`.
    ///
    /// The blob is an encoder cache, not the dictionary of record: a later release may not
    /// load it ([`Error::UnsupportedVersion`]). Keep [`EncoderDict::as_bytes`] as well (or
    /// recover them with [`Dict::from_encoder_blob`], which reads every blob version), and when
    /// `from_bytes` fails rebuild with [`EncoderDict::new`] of those bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(BLOB_FIXED + self.n + IX_SLOTS * 4 + 8);
        b.extend_from_slice(&BLOB_MAGIC);
        b.extend_from_slice(&[BLOB_VERSION, BLOB_INDEX_CONFIG, IX_BITS as u8, 0]);
        b.extend_from_slice(&(self.n as u32).to_le_bytes());
        b.extend_from_slice(&self.d[..self.n]);
        for &s in self.tab.iter() {
            b.extend_from_slice(&s.to_le_bytes());
        }
        let h = xxh3_64(&b);
        b.extend_from_slice(&h.to_le_bytes());
        b
    }

    /// Loads a blob written by [`EncoderDict::to_bytes`]. A damaged blob is an error; every
    /// index slot is checked against the dictionary bytes, so even a blob with a valid
    /// checksum cannot make the encoder probe outside its dictionary. A blob of another
    /// version, or of an index configuration this release does not build, is
    /// `Err(UnsupportedVersion)`.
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
        if blob[5] != BLOB_INDEX_CONFIG || blob[6] != IX_BITS as u8 {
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
        if body.len() != BLOB_FIXED + n + IX_SLOTS * 4 {
            return Err(Error::Corrupt);
        }
        let bytes = &body[BLOB_FIXED..BLOB_FIXED + n];
        let d = padded(bytes);
        let mut tab = empty_tab();
        for (i, c) in body[BLOB_FIXED + n..].as_chunks::<4>().0.iter().enumerate() {
            let s = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            if !slot_is_valid(&d, n, i, s) {
                return Err(Error::Corrupt);
            }
            tab[i] = s;
        }
        Ok(EncoderDict { d, n, tab })
    }

    /// The index as the encoder reads it.
    pub(crate) fn index(&self) -> IndexRef<'_> {
        IndexRef {
            d: &self.d,
            n: self.n,
            tab: &self.tab,
        }
    }

    /// The replay-built encoder dictionary of `bytes` over the training data `prefix`.
    pub(crate) fn with_replay(
        bytes: &[u8],
        prefix: &[u8],
        build: unsafe fn(&[u8], &[u8]) -> Vec<u32>,
    ) -> Result<EncoderDict, Error> {
        if bytes.len() > MAX_DICT_SIZE {
            return Err(Error::DictTooLarge);
        }
        // SAFETY: `build` is a kernel table entry, handed out only for an available level.
        let v = unsafe { build(bytes, prefix) };
        let tab: Box<[u32; IX_SLOTS]> = v
            .into_boxed_slice()
            .try_into()
            .map_err(|_| Error::Corrupt)?;
        Ok(EncoderDict {
            d: padded(bytes),
            n: bytes.len(),
            tab,
        })
    }
}

impl fmt::Debug for EncoderDict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("EncoderDict")
            .field("len", &self.n)
            .field("memory_bytes", &self.memory_bytes())
            .finish_non_exhaustive()
    }
}

/// The blob's fixed part: magic, version, index configuration, index bits, reserved,
/// dictionary length.
const BLOB_FIXED: usize = 12;
const BLOB_MAGIC: [u8; 4] = *b"SDLD";
const BLOB_VERSION: u8 = 1;
/// The index configuration byte: 0 is the only index this release builds.
const BLOB_INDEX_CONFIG: u8 = 0;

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

#[inline(always)]
fn bucket(x: u64) -> usize {
    (hmul(x, IX_HSH) >> (64 - IX_BITS)) as usize
}

/// The slot value for dictionary position `pos`: `(tag << 16) | pos`.
#[inline(always)]
fn slot_of(d: &[u8], pos: usize) -> u32 {
    let h = hmul(rd64(d, pos), IX_HSH);
    let tag = ((h >> (64 - IX_BITS - 16)) & 0xFFFF) as u32;
    (tag << 16) | pos as u32
}

/// A loaded slot is empty, or names a hashed position (<= n - 6) of the bucket it sits in,
/// with that position's tag: exactly the slots both builds produce.
fn slot_is_valid(d: &[u8], n: usize, b: usize, s: u32) -> bool {
    if s == u32::MAX {
        return true;
    }
    let pos = (s & 0xFFFF) as usize;
    n >= 6 && pos <= n - 6 && bucket(rd64(d, pos)) == b && slot_of(d, pos) == s
}

const NONE: u32 = u32::MAX;

/// An index with every slot empty, built on the heap (64 KiB: not through the stack).
fn empty_tab() -> Box<[u32; IX_SLOTS]> {
    match vec![u32::MAX; IX_SLOTS].into_boxed_slice().try_into() {
        Ok(b) => b,
        Err(_) => unreachable!("IX_SLOTS elements"),
    }
}

/// The index from the dictionary bytes alone (bits 14, group 64, cap 64): per bucket, among the
/// newest 64 chain entries, the one whose exact 6 bytes recur most among them wins; ties go to the
/// largest summed common prefix (capped at 64 bytes, clipped at the dictionary end) with those
/// copies, then to the newest. `d` is the padded copy of an `n`-byte dictionary.
fn freq3(d: &[u8], n: usize) -> Box<[u32; IX_SLOTS]> {
    const MAXG: usize = 64;
    const CAP: usize = 64;
    let mut tab = empty_tab();
    if n < 6 {
        return tab;
    }
    let mut head = vec![NONE; IX_SLOTS];
    let mut next = vec![NONE; n];
    for (i, nx) in next[..=n - 6].iter_mut().enumerate() {
        let b = bucket(rd64(d, i));
        *nx = head[b];
        head[b] = i as u32;
    }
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
    for b in 0..IX_SLOTS {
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
        tab[b] = slot_of(d, ent[bi]);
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
/// 64) to its entry; each bucket keeps its most credited entry (the newest when none is).
/// Called only through a level's entry point (`common` uses the level's compare).
#[inline(always)]
pub(crate) unsafe fn replay_impl<S: Simd>(dict: &[u8], prefix: &[u8]) -> Vec<u32> {
    let n = dict.len();
    let d = padded(dict);
    let mut tab = vec![u32::MAX; IX_SLOTS];
    if n < 6 {
        return tab;
    }
    const NO: u16 = u16::MAX; // positions <= n - 6 <= 65529
    let mut head = vec![NO; IX_SLOTS];
    let mut next = vec![NO; n];
    for (i, nx) in next[..=n - 6].iter_mut().enumerate() {
        let b = bucket(rd64(&d, i));
        *nx = head[b];
        head[b] = i as u16;
    }
    let mut score = vec![0u32; n];
    if prefix.len() > 16 {
        // A credit is at most RP_LCAP per probed position: below 2^32 in all, no score can
        // overflow and the add needs no saturation.
        let total = (prefix.len() / RP_STEP + 1).saturating_mul(RP_LCAP);
        // SAFETY: as `replay_credit` requires: d is the padded copy of the n-byte `dict`,
        // n >= 6, head/next/score as built above.
        unsafe {
            if total < u32::MAX as usize {
                replay_credit::<S, false>(&d, n, prefix, &head, &next, &mut score);
            } else {
                replay_credit::<S, true>(&d, n, prefix, &head, &next, &mut score);
            }
        }
    }
    for b in 0..IX_SLOTS {
        let mut c = head[b];
        let (mut bs, mut bc) = (0u32, head[b]);
        while c != NO {
            if score[c as usize] > bs {
                bs = score[c as usize];
                bc = c;
            }
            c = next[c as usize];
        }
        if bc != NO {
            tab[b] = slot_of(&d, bc as usize);
        }
    }
    tab
}

/// The probe pass of [`replay_impl`]: every `RP_STEP`-th position of `prefix` credits its
/// longest chain match (>= `MM`) to that chain entry's score; `SAT` saturates the add (needed
/// only when the credits could sum past `u32::MAX`).
///
/// # Safety
/// `d` is `padded` of an `n`-byte dictionary, `n >= 6`; `head` has `IX_SLOTS` entries and
/// `next` and `score` `n`, every chain entry `<= n - 6`; `common::<S>` is available.
#[inline(always)]
unsafe fn replay_credit<S: Simd, const SAT: bool>(
    d: &[u8],
    n: usize,
    prefix: &[u8],
    head: &[u16],
    next: &[u16],
    score: &mut [u32],
) {
    const NO: u16 = u16::MAX;
    let pl = prefix.len();
    let pp = prefix.as_ptr();
    let dpp = d.as_ptr();
    let mut p = 0;
    while p + 8 <= pl {
        // SAFETY: p + 8 <= pl; chain entries ci <= n - 6 so dpp + ci + 4 is inside d
        // (n + 64 bytes); common reads lim - 4 <= min(n - ci, pl - p) - 4 bytes past ci + 4
        // and p + 4, inside d and prefix; head/next indexes are < IX_SLOTS / n.
        unsafe {
            let x = u64::from_le(core::ptr::read_unaligned(pp.add(p) as *const u64));
            let mut c = *head.get_unchecked(bucket(x));
            let (mut best, mut bc, mut cnt) = (0usize, NO, 0);
            while c != NO && cnt < RP_MAXC {
                let ci = c as usize;
                if u32::from_le(core::ptr::read_unaligned(dpp.add(ci) as *const u32)) == x as u32 {
                    let lim = RP_LCAP.min(n - ci).min(pl - p);
                    let l = if lim > 4 {
                        4 + common::<S>(dpp.add(ci + 4), pp.add(p + 4), lim - 4, lim - 4)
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
