//! Every SIMD backend this CPU supports must match the scalar reference bit for
//! bit. This is the rule that keeps persisted bytes identical across x86-64 and ARM.

use gluon_simd::{Kernels, SimdLevel, scalar};
use proptest::prelude::*;

fn backends() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

/// Proptest cases per property: `PROPTEST_CASES` if set (CI lowers it under Miri), else 4096.
fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096)
}

/// Encodes 16 heads as the 64 bytes stored on disk (little-endian lanes).
fn lanes(heads: &[i32; 16]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (chunk, h) in out.as_chunks_mut::<4>().0.iter_mut().zip(heads) {
        *chunk = h.to_le_bytes();
    }
    out
}

/// Values that sit on comparison edges: extremes, zero, and near-neighbours.
fn edgy_i32() -> impl Strategy<Value = i32> {
    prop_oneof![
        Just(i32::MIN),
        Just(i32::MIN + 1),
        Just(-1),
        Just(0),
        Just(1),
        Just(i32::MAX - 1),
        Just(i32::MAX),
        -4i32..4,
        any::<i32>(),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases()))]

    #[test]
    fn rank16_matches_scalar(mut group in prop::array::uniform16(edgy_i32()), needle in edgy_i32(), sorted: bool) {
        if sorted {
            group.sort_unstable();
        }
        let want = (
            group.iter().filter(|&&g| g < needle).count() as u32,
            group.iter().filter(|&&g| g <= needle).count() as u32,
        );
        let bytes = lanes(&group);
        prop_assert_eq!(scalar::rank16_i32(&bytes, needle), want);
        for k in backends() {
            prop_assert_eq!(k.rank16_i32(&bytes, needle), want, "level {}", k.level());
        }
    }

    #[test]
    fn match16_matches_scalar(tags in prop::array::uniform16(0u8..4), tag in 0u8..4, raw in prop::array::uniform16(any::<u8>()), raw_tag: u8) {
        for (t, x) in [(&tags, tag), (&raw, raw_tag)] {
            let want = scalar::match16_u8(t, x);
            for k in backends() {
                prop_assert_eq!(k.match16_u8(t, x), want, "level {}", k.level());
            }
        }
    }

    #[test]
    fn mismatch_matches_scalar(
        prefix in prop::collection::vec(any::<u8>(), 0..200),
        a_tail in prop::collection::vec(any::<u8>(), 0..80),
        b_tail in prop::collection::vec(any::<u8>(), 0..80),
    ) {
        let a: Vec<u8> = prefix.iter().chain(&a_tail).copied().collect();
        let b: Vec<u8> = prefix.iter().chain(&b_tail).copied().collect();
        let want = scalar::mismatch(&a, &b);
        for k in backends() {
            prop_assert_eq!(k.mismatch(&a, &b), want, "level {}", k.level());
            prop_assert_eq!(k.mismatch(&b, &a), want, "level {} (swapped)", k.level());
        }
    }
}

/// Every lane position and every vector-boundary length, exhaustively.
#[test]
fn mismatch_every_position_and_length() {
    // Interpreted under Miri this loop is slow; 80 bytes still spans every AVX-512 lane plus a tail.
    let max_len = if cfg!(miri) { 80 } else { 200 };
    for len in 0..=max_len {
        let a: Vec<u8> = (0..len).map(|i| (i * 7 + 3) as u8).collect();
        for k in backends() {
            assert_eq!(
                k.mismatch(&a, &a),
                len,
                "equal, len {len}, level {}",
                k.level()
            );
            for pos in 0..len {
                let mut b = a.clone();
                b[pos] ^= 0x80;
                assert_eq!(
                    k.mismatch(&a, &b),
                    pos,
                    "len {len}, pos {pos}, level {}",
                    k.level()
                );
            }
        }
    }
}

#[test]
fn rank16_bounds_on_sorted_group() {
    let group = lanes(&core::array::from_fn(|i| (i as i32) * 10 - 80));
    for k in backends() {
        assert_eq!(k.rank16_i32(&group, i32::MIN), (0, 0));
        assert_eq!(k.rank16_i32(&group, i32::MAX), (16, 16));
        assert_eq!(k.rank16_i32(&group, -80), (0, 1));
        assert_eq!(k.rank16_i32(&group, -75), (1, 1));
        assert_eq!(k.rank16_i32(&group, 70), (15, 16));
    }
}

/// Design §6.1: the head of key bytes `b` is stored as `[b3, b2, b1, b0 ^ 0x80]`, and
/// head order must equal byte order. Checks the encoding end to end through the kernel.
#[test]
fn head_bytes_preserve_key_order() {
    fn stored(b: [u8; 4]) -> [u8; 4] {
        [b[3], b[2], b[1], b[0] ^ 0x80]
    }
    let keys: [[u8; 4]; 6] = [
        [0, 0, 0, 0],
        [0, 0, 0, 1],
        [0x7F, 0xFF, 0xFF, 0xFF],
        [0x80, 0, 0, 0],
        [0xFE, 0, 0, 0],
        [0xFF, 0xFF, 0xFF, 0xFE],
    ];
    let mut group = [0u8; 64];
    for (i, k) in keys.iter().enumerate() {
        group[4 * i..4 * i + 4].copy_from_slice(&stored(*k));
    }
    for lane in keys.len()..16 {
        group[4 * lane..4 * lane + 4].copy_from_slice(&[0xFF, 0xFF, 0xFF, 0x7F]); // padding = i32::MAX
    }
    for k in backends() {
        for (i, key) in keys.iter().enumerate() {
            let needle = i32::from_le_bytes(stored(*key));
            assert_eq!(
                k.rank16_i32(&group, needle),
                (i as u32, i as u32 + 1),
                "key {key:?}, level {}",
                k.level()
            );
        }
    }
}

#[test]
fn match16_every_lane() {
    for lane in 0..16 {
        let mut tags = [0xAAu8; 16];
        tags[lane] = 0x55;
        for k in backends() {
            assert_eq!(k.match16_u8(&tags, 0x55), 1 << lane, "level {}", k.level());
            assert_eq!(
                k.match16_u8(&tags, 0xAA),
                !(1u16 << lane),
                "level {}",
                k.level()
            );
        }
    }
}

#[test]
fn level_parsing_and_detection() {
    for l in SimdLevel::ALL {
        assert_eq!(SimdLevel::parse(l.name()), Some(l));
    }
    assert_eq!(SimdLevel::parse("bogus"), None);
    assert!(SimdLevel::detect().is_available());
    assert_eq!(SimdLevel::available()[0], SimdLevel::Scalar);
}
