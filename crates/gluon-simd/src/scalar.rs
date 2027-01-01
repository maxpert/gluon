//! Scalar reference kernels. These define the semantics every SIMD backend must
//! reproduce bit for bit, and they are the test oracle.

/// Returns `(lt, le)`: the number of heads `< needle` and `<= needle`.
/// `group` is 16 little-endian `i32` lanes, exactly as stored on disk.
pub fn rank16_i32(group: &[u8; 64], needle: i32) -> (u32, u32) {
    let mut lt = 0;
    let mut le = 0;
    let (lanes, _) = group.as_chunks::<4>();
    for lane in lanes {
        let g = i32::from_le_bytes(*lane);
        lt += u32::from(g < needle);
        le += u32::from(g <= needle);
    }
    (lt, le)
}

/// Bit `i` is set when `tags[i] == tag`.
pub fn match16_u8(tags: &[u8; 16], tag: u8) -> u16 {
    let mut m = 0u16;
    for (i, &t) in tags.iter().enumerate() {
        m |= u16::from(t == tag) << i;
    }
    m
}

/// Index of the first differing byte, or the shorter length if one slice is a
/// prefix of the other.
pub fn mismatch(a: &[u8], b: &[u8]) -> usize {
    a.iter()
        .zip(b)
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

/// `(lt, le)`, how many of `heads[..n]` are `< needle` and `<= needle`,
/// compared as unsigned `u64`. Lanes `n..16` are ignored, whatever they hold.
/// `n <= 16`. Exact for every input, sorted or not.
pub fn rank16_u64(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
    let (mut lt, mut le) = (0u32, 0u32);
    for &h in heads.iter().take(n) {
        lt += u32::from(h < needle);
        le += u32::from(h <= needle);
    }
    (lt, le)
}

/// How many elements of `seqs` are `> snapshot`. For a strictly descending
/// list that is the index of the first element `<= snapshot` (`seqs.len()` if
/// none). Exact for every input, sorted or not.
pub fn first_le_u64(seqs: &[u64], snapshot: u64) -> usize {
    seqs.iter().map(|&s| usize::from(s > snapshot)).sum()
}

/// `(below, equal)`: how many of `n` keys are below `needle`, and how many are
/// equal to it, as strings of bytes. All have the length of `needle`, and lie in
/// planes: byte `b` of key `i` is `planes[b * n + i]`, and `planes` has
/// `n * needle.len()` bytes. Exact for every input, sorted or not. For sorted
/// keys the equal ones are `below..below + equal`.
pub fn rank_planes(planes: &[u8], n: usize, needle: &[u8]) -> (usize, usize) {
    let (mut below, mut equal) = (0, 0);
    for i in 0..n {
        let key = planes.iter().skip(i).step_by(n).take(needle.len());
        match key.cmp(needle) {
            std::cmp::Ordering::Less => below += 1,
            std::cmp::Ordering::Equal => equal += 1,
            std::cmp::Ordering::Greater => {}
        }
    }
    (below, equal)
}

/// Bytes `at..at + N` of `planes` for a vector. Behind the end of `planes` there
/// are zeros: lanes that no key has.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
pub(crate) fn lanes_at<const N: usize>(planes: &[u8], at: usize) -> [u8; N] {
    let b = &planes[at..];
    match b.first_chunk() {
        Some(whole) => *whole,
        None => {
            let mut short = [0; N];
            short[..b.len()].copy_from_slice(b);
            short
        }
    }
}

// `unsafe fn` shims so the scalar code fits the same kernel table as the
// `#[target_feature]` backends. They have no safety requirements.

pub(crate) unsafe fn rank16_i32_unsafe(group: &[u8; 64], needle: i32) -> (u32, u32) {
    rank16_i32(group, needle)
}

pub(crate) unsafe fn match16_u8_unsafe(tags: &[u8; 16], tag: u8) -> u16 {
    match16_u8(tags, tag)
}

pub(crate) unsafe fn mismatch_unsafe(a: &[u8], b: &[u8]) -> usize {
    mismatch(a, b)
}

pub(crate) unsafe fn rank16_u64_unsafe(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
    rank16_u64(heads, n, needle)
}

pub(crate) unsafe fn first_le_u64_unsafe(seqs: &[u64], snapshot: u64) -> usize {
    first_le_u64(seqs, snapshot)
}

pub(crate) unsafe fn rank_planes_unsafe(planes: &[u8], n: usize, needle: &[u8]) -> (usize, usize) {
    rank_planes(planes, n, needle)
}
