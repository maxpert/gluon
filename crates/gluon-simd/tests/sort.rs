//! `sort::sort_u64` at every available level against the oracle,
//! `slice::sort_unstable` (a sorted permutation of `u64`s is unique).
//! Includes the columns the P2 seal sorts: packed key prefixes of
//! `tenant:entity:id` keys (D01 key shape 3), where most prefixes tie.

use gluon_simd::SimdLevel;
use gluon_simd::sort::{scalar, sort_u64};
use proptest::prelude::*;

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1024)
}

/// Sorts `v` at every available level, and with the scalar kernel
/// directly, and checks each against the oracle.
fn check(v: &[u64], what: &str) {
    let mut want = v.to_vec();
    want.sort_unstable();
    let mut scratch = Vec::new();
    let mut got = v.to_vec();
    scalar::sort_u64(&mut got, &mut scratch);
    assert!(got == want, "{what}: scalar::sort_u64, n = {}", v.len());
    for level in SimdLevel::available() {
        let mut got = v.to_vec();
        // A dirty, too-short scratch buffer must not matter.
        let mut scratch = vec![0xDEAD_BEEF; v.len() / 3];
        sort_u64(level, &mut got, &mut scratch).expect("available level");
        assert!(got == want, "{what}: level {level}, n = {}", v.len());
    }
}

fn edgy_u64() -> impl Strategy<Value = u64> {
    prop_oneof![
        Just(0u64),
        Just(1),
        Just(u64::MAX),
        Just(u64::MAX - 1),
        Just(1 << 63),
        0u64..4,
        any::<u64>(),
    ]
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases()))]

    #[test]
    fn sort_matches_oracle(v in prop::collection::vec(edgy_u64(), 0..700)) {
        check(&v, "proptest");
    }
}

fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Every length around the block and merge boundaries, in several orders.
#[test]
fn every_length_and_order() {
    let mut s = 7u64;
    for n in 0..=300usize {
        let asc: Vec<u64> = (0..n as u64).collect();
        let desc: Vec<u64> = (0..n as u64).rev().collect();
        let same = vec![42u64; n];
        let max = vec![u64::MAX; n];
        let rnd: Vec<u64> = (0..n).map(|_| splitmix(&mut s)).collect();
        let few: Vec<u64> = (0..n).map(|_| splitmix(&mut s) % 3).collect();
        for (v, what) in [
            (asc, "ascending"),
            (desc, "descending"),
            (same, "all equal"),
            (max, "all MAX"),
            (rnd, "random"),
            (few, "three values"),
        ] {
            check(&v, &format!("{what}, n = {n}"));
        }
    }
}

#[test]
fn large_columns() {
    let mut s = 99u64;
    for n in [4096usize, 4097, 65_536 + 5, 200_000] {
        let v: Vec<u64> = (0..n).map(|_| splitmix(&mut s)).collect();
        check(&v, "large random");
    }
}

/// D01 key shape 3: `tenant-tttt:entity-...:id-dddddddddd`.
fn tenant_key(s: &mut u64) -> Vec<u8> {
    const ENTITIES: [&str; 3] = [
        "entity-customer-orders",
        "entity-customer-invoices",
        "entity-customer-addresses",
    ];
    let t = splitmix(s) % 4;
    let e = ENTITIES[(splitmix(s) % 3) as usize];
    let id = splitmix(s) % 10_000_000_000;
    format!("tenant-{t:04}:{e}:id-{id:010}").into_bytes()
}

/// The P2 seal's column: the 8 bytes after the keys' common prefix, big
/// endian and zero padded, with the low `b` bits replaced by the inverted
/// arrival index (`b` bits hold every index).
fn packed_prefixes(keys: &[Vec<u8>]) -> Vec<u64> {
    let cp = keys
        .iter()
        .map(|k| k.iter().zip(&keys[0]).take_while(|(a, b)| a == b).count())
        .min()
        .unwrap_or(0);
    let n = keys.len() as u64;
    let b = 64 - (n.max(2) - 1).leading_zeros();
    let mask = (1u64 << b) - 1;
    keys.iter()
        .enumerate()
        .map(|(i, k)| {
            let mut p = [0u8; 8];
            let rest = &k[cp..];
            let m = rest.len().min(8);
            p[..m].copy_from_slice(&rest[..m]);
            (u64::from_be_bytes(p) & !mask) | (n - 1 - i as u64)
        })
        .collect()
}

#[test]
fn key_shape_3_prefix_columns() {
    let mut s = 3u64;
    for n in [1usize, 15, 16, 17, 255, 1000, 7777] {
        let keys: Vec<Vec<u8>> = (0..n).map(|_| tenant_key(&mut s)).collect();
        let packed = packed_prefixes(&keys);
        check(&packed, &format!("shape 3 packed, n = {n}"));
        // The raw prefixes alone: almost every value ties.
        let raw: Vec<u64> = packed.iter().map(|v| v >> 20).collect();
        check(&raw, &format!("shape 3 raw prefixes, n = {n}"));
    }
}
