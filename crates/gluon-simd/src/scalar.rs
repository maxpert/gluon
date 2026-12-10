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
