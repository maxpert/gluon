//! A cross-level differential per kernel. Each `GB2` kernel of
//! `gluon_simd::page` (K1, K4, K10, K11, K12, K13) runs at every level
//! this CPU supports (`SimdLevel::available()`, iterated inside each test) and
//! must equal both its scalar reference and an independent oracle written in
//! `g2_util` from the kernel's documented semantics.
//!
//! Seeds: `GLUON_G2_SEEDS` (default per test, 2 to 4) or `GLUON_G2_SEED`.

mod g2_util;

use g2_util::named;
use g2_util::*;
use gluon_simd::page::{self, GroupCheck, HEAD_PAD_BYTES, PAGE_LEN};
use gluon_simd::{Kernels, SimdLevel};

// ───────────────────────────── the table ─────────────────────────────

#[test]
fn every_available_level_has_a_table_with_its_level() {
    let lv = SimdLevel::available();
    assert_eq!(lv[0], SimdLevel::Scalar, "scalar is always available");
    for l in lv {
        let k = Kernels::for_level(l).expect("table");
        assert_eq!(k.level(), l);
    }
}

// ───────────────────────────── K1 ─────────────────────────────

#[test]
fn k1_every_level_equals_scalar() {
    named::k1_every_level_equals_scalar();
}

#[test]
fn k1_covers_every_byte_before_the_checksum() {
    // A page's checksum covers bytes 0..4,088 only, so bytes 4,088..4,096 must not
    // change it.
    let mut rng = Rng::new(1);
    let mut a = [0u8; PAGE_LEN];
    rng.fill(&mut a);
    let mut b = a;
    b[4090] ^= 0x40;
    let seed = u64::from_le_bytes(*b"GLNFILE-");
    for k in levels() {
        let a88: &[u8; 4088] = a[..4088].try_into().unwrap();
        let b88: &[u8; 4088] = b[..4088].try_into().unwrap();
        assert_eq!(
            k.xxh3_4088(a88, seed),
            k.xxh3_4088(b88, seed),
            "level {}",
            k.level()
        );
        // Every byte position counts: one flipped bit anywhere changes it.
        for at in [0usize, 1, 63, 64, 1023, 1024, 4024, 4031, 4032, 4087] {
            let mut c = a;
            c[at] ^= 1;
            let c88: &[u8; 4088] = c[..4088].try_into().unwrap();
            assert_ne!(
                k.xxh3_4088(a88, seed),
                k.xxh3_4088(c88, seed),
                "level {}: byte {at}",
                k.level()
            );
        }
    }
}

// ───────────────────────────── K4 ─────────────────────────────

#[test]
fn k4_matches_oracle() {
    named::k4_matches_oracle();
}

#[test]
fn k4_ignores_bytes_outside_its_columns() {
    // Bytes K4 does not read (the header, the heaps, the trailer) never
    // change its verdict: randomise them on a valid page.
    for seed in seeds(2) {
        let mut rng = Rng::new(seed ^ 0x44);
        for (n, w) in k4_shapes() {
            let s = synth(&mut rng, n, w);
            let groups_end = GROUPS + GROUP * n.div_ceil(16);
            let seq_end = if w == 0 {
                groups_end
            } else {
                usize::from(s.check.seq_off) + n * w
            };
            for _ in 0..20 {
                let mut b = s.page;
                rng.fill(&mut b[..HINTS]);
                rng.fill(&mut b[seq_end.max(groups_end)..]);
                for k in levels() {
                    assert!(
                        k.validate_groups(&b, &s.check),
                        "seed {seed} n {n} seq_w {w}: level {} reads outside its columns",
                        k.level()
                    );
                }
            }
        }
    }
}

#[test]
fn k4_single_entry_and_full_page_edges() {
    // n = 1: hint 0 is entry 0's head; hints 1..16 and lanes 1..16 are
    // padding; the span must be 0.
    let mut rng = Rng::new(7);
    let s = synth(&mut rng, 1, 0);
    for k in levels() {
        assert!(k.validate_groups(&s.page, &s.check), "level {}", k.level());
        let mut p = s.check;
        p.seq_span = 1;
        assert!(
            !k.validate_groups(&s.page, &p),
            "level {}: span 1 with one entry",
            k.level()
        );
    }
    // n = 256: no unused lane, every hint is a last head, no padding hint.
    let s = synth(&mut rng, 256, 4);
    for k in levels() {
        assert!(k.validate_groups(&s.page, &s.check), "level {}", k.level());
    }
    let mut b = s.page;
    b[HINTS + 4 * 15..HINTS + 4 * 16].copy_from_slice(&HEAD_PAD_BYTES);
    for k in levels() {
        let want = g2_util::o_validate_groups(&b, &s.check);
        assert_eq!(
            k.validate_groups(&b, &s.check),
            want,
            "level {}: hint 15 padded at n = 256",
            k.level()
        );
    }
    // Garbage everywhere: the verdict is the oracle's, never a panic.
    for case in 0..500 {
        let mut b = [0u8; PAGE_LEN];
        rng.fill(&mut b);
        let p = GroupCheck {
            n: rng.below(300) as u16,
            cp_len: rng.next_u64() as u16,
            kheap_len: rng.next_u64() as u16,
            seq_off: rng.next_u64() as u16,
            seq_w: rng.pick(&[0u8, 1, 2, 4, 8, 3, 255]),
            seq_span: rng.next_u64(),
        };
        let want = g2_util::o_validate_groups(&b, &p);
        assert_eq!(
            page::validate_groups(&b, &p),
            want,
            "case {case}: scalar on garbage"
        );
        for k in levels() {
            assert_eq!(
                k.validate_groups(&b, &p),
                want,
                "case {case}: level {} on garbage",
                k.level()
            );
        }
    }
}

// ───────────────────────────── K10 ─────────────────────────────

#[test]
fn k10_matches_oracle() {
    named::k10_matches_oracle();
}

#[test]
fn k10_known_heads() {
    // Hand-checked values: "abcd" → 0x61626364 ^ 0x80000000 = 0xE1626364,
    // stored little-endian; an empty key → 0x80000000; FF FF FF FF →
    // 0x7FFFFFFF, which equals the pad value (a real key can tie with
    // padding).
    let mut raw = [0u8; 64];
    raw[0..4].copy_from_slice(b"abcd");
    raw[4..8].copy_from_slice(b"zz\x99\x99");
    raw[12..16].copy_from_slice(&[0xFF; 4]);
    let valid = [4, 2, 0, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4];
    for k in levels() {
        let out = k.heads16(&raw, &valid, 4);
        assert_eq!(
            &out[0..4],
            &0xE162_6364u32.to_le_bytes(),
            "level {}",
            k.level()
        );
        assert_eq!(
            &out[4..8],
            &0xFA7A_0000u32.to_le_bytes(),
            "level {}",
            k.level()
        );
        assert_eq!(
            &out[8..12],
            &0x8000_0000u32.to_le_bytes(),
            "level {}",
            k.level()
        );
        assert_eq!(&out[12..16], &HEAD_PAD_BYTES, "level {}", k.level());
        for lane in 4..16 {
            assert_eq!(
                &out[4 * lane..4 * lane + 4],
                &HEAD_PAD_BYTES,
                "level {}: lane {lane}",
                k.level()
            );
        }
    }
}

// ───────────────────────────── K11 ─────────────────────────────

#[test]
fn k11_prefix_sums_match_oracle() {
    named::k11_prefix_sums_match_oracle();
}

// ───────────────────────────── K12 ─────────────────────────────

#[test]
fn k12_matches_oracle() {
    named::k12_matches_oracle();
}

// ───────────────────────────── K13 ─────────────────────────────

#[test]
fn k13_matches_oracle() {
    named::k13_matches_oracle();
}

#[test]
fn k13_copy_at_the_very_end_of_dst_writes_nothing_past_it() {
    // No room for slack: dst ends exactly where the copy does.
    let mut rng = Rng::new(13);
    for len in [0usize, 1, 15, 16, 17, 31, 32, 33, 64, 200, 4096] {
        let src = rng.bytes(len);
        for k in levels() {
            let mut dst = vec![0u8; 5 + len];
            k.copy_slack(&mut dst, 5, &src);
            assert_eq!(&dst[5..], &src[..], "level {}: len {len}", k.level());
            assert_eq!(&dst[..5], &[0u8; 5], "level {}: len {len}", k.level());
        }
    }
}
