//! Slice 035 (G2), acceptance 3: a cross-level differential per kernel.
//! Each `GB2` kernel of `gluon_simd::page` (K1, K4, K10, K11, K12, K13,
//! K15) runs at every level this CPU supports (`SimdLevel::available()`,
//! iterated inside each test) and must equal both its scalar reference and
//! an independent oracle written in `g2_util` from the kernel's documented
//! semantics.
//!
//! K1 is also checked against `xxhash-rust`, its normative oracle (design 03
//! §9.3), in `gluon-storage/tests/g2_bytes.rs`: this crate has no
//! `xxhash-rust` dependency. K2 and K3 are stages in `gluon-storage` over
//! the existing `rank16_i32`, `match16_u8` and `mismatch` kernels (whose
//! differential is `tests/differential.rs`); their page-level tests are
//! `gluon-storage/tests/g2_search.rs`.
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
fn k1_the_4088_path_is_not_the_4096_path() {
    // The two lengths hash different byte counts: a page's checksum covers
    // bytes 0..4,088 only, so bytes 4,088..4,096 must not change it, and
    // must change rhash.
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
        assert_ne!(
            k.xxh3_4096(&a, seed),
            k.xxh3_4096(&b, seed),
            "level {}",
            k.level()
        );
        // Every byte position counts: one flipped bit anywhere changes both.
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
            assert_ne!(
                k.xxh3_4096(&a, seed),
                k.xxh3_4096(&c, seed),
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

#[test]
fn k11_leaf_sum_matches_oracle() {
    named::k11_leaf_sum_matches_oracle();
}

#[test]
fn k11_rend_of_a_64_page_run() {
    // Four 65,536-byte values: rend = 65,536 .. 262,144, every step at the
    // largest a run value may be.
    let lens = [65_536u32, 0, 65_536, 65_536, 0, 65_536];
    let want = [65_536u32, 65_536, 131_072, 196_608, 196_608, 262_144];
    for k in levels() {
        let mut out = [0u32; 6];
        k.prefix_sum_u32(&lens, 0, &mut out);
        assert_eq!(out, want, "level {}", k.level());
    }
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

// ───────────────────────────── K15 ─────────────────────────────

#[test]
fn k15_matches_oracle() {
    named::k15_matches_oracle();
}

#[test]
fn k15_named_cases() {
    // §3.4's formula by hand. rend = [5000, 5000, 8192, 8193, 12288]:
    // entry 0 holds pages 0-1, entry 1 is empty, entry 2 ends exactly on a
    // boundary (page 1 only), entry 3 is one byte in page 2, entry 4 pages
    // 2 to 2 (8193..12288 ends at the boundary of page 3).
    let rend = rend_bytes(&[5000, 5000, 8192, 8193, 12_288]);
    let cases: [(u64, u64); 8] = [
        (0b00000, 0),
        (0b00001, 0b011),
        (0b00010, 0),     // an empty value wants nothing
        (0b00100, 0b010), // 5000..8192: page 1 only
        (0b01000, 0b100), // 8192..8193: page 2
        (0b10000, 0b100), // 8193..12288: page 2
        (0b10101, 0b111),
        (0b11111, 0b111),
    ];
    for (sel, want) in cases {
        let mask = [sel, 0, 0, 0];
        assert_eq!(
            o_wanted_pages(&mask, &[5000, 5000, 8192, 8193, 12_288]),
            want,
            "oracle: {sel:#b}"
        );
        for k in levels() {
            assert_eq!(
                k.wanted_pages(&mask, &rend),
                want,
                "level {}: select {sel:#b}",
                k.level()
            );
        }
    }
    // A 64-page run, wholly selected: every bit.
    let rend = rend_bytes(&[65_536, 131_072, 196_608, 262_144]);
    for k in levels() {
        assert_eq!(
            k.wanted_pages(&[0xF, 0, 0, 0], &rend),
            u64::MAX,
            "level {}",
            k.level()
        );
        assert_eq!(
            k.wanted_pages(&[0x8, 0, 0, 0], &rend),
            0xFFFF << 48,
            "level {}",
            k.level()
        );
    }
    // Bits past n are ignored; an empty column wants nothing.
    for k in levels() {
        assert_eq!(
            k.wanted_pages(&[u64::MAX; 4], &[]),
            0,
            "level {}",
            k.level()
        );
        let one = rend_bytes(&[10]);
        assert_eq!(
            k.wanted_pages(&[!1, u64::MAX, u64::MAX, u64::MAX], &one),
            0,
            "level {}",
            k.level()
        );
    }
}

#[test]
fn k15_never_panics_on_an_invalid_column() {
    // Decreasing steps and values past 262,144: the result is unspecified
    // but no level panics, and a trailing partial u32 is ignored.
    let mut rng = Rng::new(15);
    for _ in 0..2000 {
        let n = rng.below(300) as usize;
        let extra = rng.below(4) as usize;
        let mut bytes = rng.bytes(4 * n + extra);
        if rng.chance(1, 2) {
            for b in bytes.iter_mut().skip(3).step_by(4) {
                *b = 0;
            }
        }
        let mask = [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ];
        for k in levels() {
            let _ = k.wanted_pages(&mask, &bytes);
        }
    }
}
