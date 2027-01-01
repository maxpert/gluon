//! `rank_planes` at every available level against the scalar form, and the scalar
//! form against a plain compare of the keys.
//!
//! Run: `cargo test -p gluon-simd --release --test rank_planes`.

use gluon_simd::{Kernels, SimdLevel, scalar};

/// The keys in planes, as `rank_planes` wants them.
fn planes(keys: &[Vec<u8>], width: usize) -> Vec<u8> {
    (0..width)
        .flat_map(|b| keys.iter().map(move |k| k[b]))
        .collect()
}

fn check(keys: &[Vec<u8>], needle: &[u8]) {
    let p = planes(keys, needle.len());
    let below = keys.iter().filter(|k| k.as_slice() < needle).count();
    let equal = keys.iter().filter(|k| k.as_slice() == needle).count();
    let want = (below, equal);
    assert_eq!(scalar::rank_planes(&p, keys.len(), needle), want, "scalar");
    for level in SimdLevel::available() {
        let k = Kernels::for_level(level).unwrap();
        let got = k.rank_planes(&p, keys.len(), needle);
        assert_eq!(got, want, "{level}, {} keys, {needle:x?}", keys.len());
    }
}

/// Keys of `width` bytes from few different bytes, on both sides of the sign
/// bit, so that many share a long start and some are equal.
fn keys(n: usize, width: usize) -> Vec<Vec<u8>> {
    let pick = [0, 1, 0x7F, 0x80, 0xFF];
    (0..n)
        .map(|i| {
            (0..width)
                .map(|b| match width - b {
                    left @ 1..=3 => pick[i * 7 / (left * left) % pick.len()],
                    _ => 0x80,
                })
                .collect()
        })
        .collect()
}

/// Every count of keys around the vector lengths, sorted and not.
#[test]
fn all_levels_agree_with_a_plain_compare() {
    for n in (0..=70).chain([127, 128, 129, 254, 255]) {
        for width in [0, 1, 2, 5, 31, 32] {
            let mut all = keys(n, width);
            for sorted in [false, true] {
                if sorted {
                    all.sort();
                }
                for i in [0, n / 3, n / 2, n.saturating_sub(1)] {
                    let Some(key) = all.get(i) else { continue };
                    check(&all, key);
                    // One off in the first, a middle and the last byte.
                    for b in [0, width / 2, width.saturating_sub(1)] {
                        for d in [1, 0xFF] {
                            let mut key = key.clone();
                            if let Some(c) = key.get_mut(b) {
                                *c = c.wrapping_add(d);
                            }
                            check(&all, &key);
                        }
                    }
                }
                check(&all, &vec![0; width]);
                check(&all, &vec![0xFF; width]);
            }
        }
    }
}

#[test]
#[should_panic(expected = "rank_planes")]
fn planes_of_another_length_are_refused() {
    gluon_simd::kernels().rank_planes(&[0; 31], 16, &[0, 0]);
}
