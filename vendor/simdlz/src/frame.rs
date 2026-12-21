//! Frame v1: magic, version, content size, optional dictionary id and checksum, then the
//! blocks.

use xxhash_rust::xxh3::xxh3_64;

use crate::{Compressor, Decompressor, Dict, DictDecompressor, EncoderDict, Error, APPEND_ROOM};

const MAGIC: [u8; 4] = *b"SDLZ";
const VERSION: u8 = 1;
const F_DICT: u8 = 1;
const F_CHECK: u8 = 2;
/// Smallest block (an 8-byte header and at least one payload byte).
const MIN_BLOCK: usize = 9;

/// Frame options (builder). Defaults: content checksum on, block size 65,536.
#[derive(Debug, Clone)]
pub struct FrameOptions {
    checksum: bool,
    block_log2: u8,
}

impl FrameOptions {
    /// The default options: checksum on, block size 65,536.
    pub fn new() -> FrameOptions {
        FrameOptions {
            checksum: true,
            block_log2: 16,
        }
    }
    /// Whether the frame carries a content checksum.
    pub fn checksum(mut self, on: bool) -> FrameOptions {
        self.checksum = on;
        self
    }
    /// Block size: a power of two in 256..=65,536 (`Err(InvalidParams)` otherwise).
    pub fn block_size(mut self, bytes: usize) -> Result<FrameOptions, Error> {
        if !bytes.is_power_of_two() || !(256..=65_536).contains(&bytes) {
            return Err(Error::InvalidParams);
        }
        self.block_log2 = bytes.trailing_zeros() as u8;
        Ok(self)
    }
}

impl Default for FrameOptions {
    fn default() -> FrameOptions {
        FrameOptions::new()
    }
}

fn dict_id(d: &[u8]) -> [u8; 4] {
    (xxh3_64(d) as u32).to_le_bytes()
}

/// Compresses `src` into one frame (every block with `dict` when given).
pub fn compress(
    src: &[u8],
    dict: Option<&EncoderDict>,
    opts: &FrameOptions,
) -> Result<Vec<u8>, Error> {
    let bs = 1usize << opts.block_log2;
    let flags = if dict.is_some() { F_DICT } else { 0 } | if opts.checksum { F_CHECK } else { 0 };
    let mut f = Vec::with_capacity(32 + src.len() + src.len() / bs * 8 + 8);
    f.extend_from_slice(&MAGIC);
    f.extend_from_slice(&[VERSION, flags, opts.block_log2, 0]);
    f.extend_from_slice(&(src.len() as u64).to_le_bytes());
    if let Some(d) = dict {
        f.extend_from_slice(&dict_id(d.as_bytes()));
    }
    f.push(xxh3_64(&f) as u8);
    let mut c = Compressor::new();
    c.reserve(bs.min(src.len()))?;
    for chunk in src.chunks(bs) {
        c.compress_block_append(chunk, dict, &mut f)?;
    }
    if opts.checksum {
        f.extend_from_slice(&(xxh3_64(src) as u32).to_le_bytes());
    }
    Ok(f)
}

/// The block decoder of a frame: with or without its dictionary.
enum Dec {
    Plain(Decompressor),
    Dict(DictDecompressor),
}

/// Decompresses one frame of at most `max_size` content bytes. `dict` is required when the
/// frame names one (and must be it); it is ignored otherwise.
pub fn decompress(src: &[u8], dict: Option<&Dict>, max_size: usize) -> Result<Vec<u8>, Error> {
    if src.len() < 4 || src[..4] != MAGIC {
        return Err(Error::BadMagic);
    }
    let Some(&version) = src.get(4) else {
        return Err(Error::BadHeader);
    };
    if version != VERSION {
        return Err(Error::UnsupportedVersion(version));
    }
    if src.len() < 17 {
        return Err(Error::BadHeader);
    }
    let flags = src[5];
    let hl = 16 + if flags & F_DICT != 0 { 4 } else { 0 };
    if src.len() < hl + 1 || src[hl] != xxh3_64(&src[..hl]) as u8 {
        return Err(Error::BadHeader);
    }
    let log2 = src[6];
    if flags & !(F_DICT | F_CHECK) != 0 || !(8..=16).contains(&log2) || src[7] != 0 {
        return Err(Error::BadHeader);
    }
    let bs = 1usize << log2;
    let mut cs8 = [0u8; 8];
    cs8.copy_from_slice(&src[8..16]);
    let cs = u64::from_le_bytes(cs8);
    let mut dec = if flags & F_DICT != 0 {
        let Some(d) = dict else {
            return Err(Error::DictRequired);
        };
        if src[16..20] != dict_id(d.as_bytes()) {
            return Err(Error::DictMismatch);
        }
        Dec::Dict(DictDecompressor::new(d))
    } else {
        Dec::Plain(Decompressor::new())
    };
    let tail = if flags & F_CHECK != 0 { 4 } else { 0 };
    let body = src.len().saturating_sub(hl + 1 + tail);
    // Checked before allocating from content_size (the frame's "Limits" rule).
    if cs > max_size as u64 || cs as u128 > (body / MIN_BLOCK) as u128 * bs as u128 {
        return Err(Error::LimitExceeded);
    }
    let cs = cs as usize;
    // One allocation: the content plus the working room a block decode reserves past it.
    let mut out = Vec::with_capacity(cs + APPEND_ROOM);
    let mut p = hl + 1;
    let end = src.len() - tail;
    while out.len() < cs {
        let n = bs.min(cs - out.len());
        let Some(h) = src.get(p..p + 8) else {
            return Err(Error::BadHeader);
        };
        let blen = 8 + u32::from_le_bytes([h[3], h[4], h[5], h[6]]) as usize;
        if blen > end - p {
            return Err(Error::BadHeader);
        }
        let b = &src[p..p + blen];
        match &mut dec {
            Dec::Plain(d) => d.decompress_block_append(b, n, &mut out)?,
            Dec::Dict(d) => {
                let at = out.len();
                out.resize(at + n, 0);
                d.decompress_block_into(b, n, &mut out[at..])?;
            }
        }
        p += blen;
    }
    if p != end {
        return Err(Error::Corrupt);
    }
    if tail == 4 && src[end..] != (xxh3_64(&out) as u32).to_le_bytes() {
        return Err(Error::ChecksumMismatch);
    }
    Ok(out)
}
