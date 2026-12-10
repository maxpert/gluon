//! Added by the implementer (not part of the red commit): the benchmark
//! comparators `SealSort::PrefixStd` and `SealSort::PrefixRadix` build the
//! same bytes as `SealSort::Scalar`, so the `p2` sort comparison compares
//! equal work.

use gluon_lab::ingest::{ActiveBuffer, MAX_KEY_LEN, SealSort};
use gluon_simd::SimdLevel;

fn splitmix(s: &mut u64) -> u64 {
    *s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn key(shape: u8, s: &mut u64) -> Vec<u8> {
    match shape {
        0 => (0..16).map(|_| splitmix(s) as u8).collect(),
        1 => {
            let mut k = vec![0u8; 16];
            k[..8].copy_from_slice(&(2 * (splitmix(s) % 5000)).to_be_bytes());
            k
        }
        2 => format!(
            "tenant-{:04}:entity-customer-orders:id-{:010}",
            splitmix(s) % 4,
            splitmix(s) % 10_000_000_000
        )
        .into_bytes(),
        _ => {
            let len = if splitmix(s).is_multiple_of(4) {
                MAX_KEY_LEN - (splitmix(s) % 24) as usize
            } else {
                (splitmix(s) % 13) as usize
            };
            (0..len)
                .map(|_| [0x00, 0x7F, 0x80, 0xFF, b'a'][(splitmix(s) % 5) as usize])
                .collect()
        }
    }
}

#[test]
fn comparator_sorts_build_identical_runs() {
    let mut s = 0x50_32u64;
    for shape in 0..4u8 {
        for n in [1u64, 2, 17, 300, 4000] {
            let mut buf = ActiveBuffer::with_capacity(4 << 20);
            for seq in 1..=n {
                let k = key(shape, &mut s);
                if splitmix(&mut s).is_multiple_of(5) {
                    buf.delete(seq, &k).unwrap();
                } else {
                    buf.put(seq, &k, &seq.to_le_bytes()).unwrap();
                }
            }
            let want = buf.seal(7, SealSort::Scalar);
            let mut sorts = vec![SealSort::PrefixStd, SealSort::PrefixRadix];
            sorts.extend(SimdLevel::available().into_iter().map(SealSort::Simd));
            for sort in sorts {
                let got = buf.seal(7, sort);
                assert!(
                    got.bytes() == want.bytes(),
                    "shape {shape}, n {n}, {sort:?}"
                );
            }
        }
    }
}
