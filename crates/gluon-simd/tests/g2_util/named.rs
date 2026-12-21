//! The named test bodies of slice 035's kernel canaries (acceptance 5).
//! Each is a plain function that panics on failure: `g2_kernels.rs` runs it
//! as a `#[test]`, and `g2_canary.rs` runs it with one bug planted and
//! requires it to fail.
//!
//! | Planted bug (`gluon_simd::page::canary::Canary`) | Named test |
//! |---|---|
//! | `K1LastByteAt(level)` | [`k1_every_level_equals_scalar`] |
//! | `K4SkipHints` | [`k4_matches_oracle`] |
//! | `K10WrongLane` | [`k10_matches_oracle`] |
//! | `K11RendOffByOne` | [`k11_prefix_sums_match_oracle`] |
//! | `K12LastNotRebased` | [`k12_matches_oracle`] |
//! | `K13ShortLongCopy` | [`k13_matches_oracle`] |
//! | `K15DropStretch` | [`k15_matches_oracle`] |

use super::*;

// ───────────────────────────── K1 ─────────────────────────────

/// Seeds K1 is checked under: 0, both of Gluon's file and table seeds,
/// the extremes and random ones.
pub fn k1_seeds(rng: &mut Rng) -> Vec<u64> {
    vec![
        0,
        u64::from_le_bytes(*b"GLNFILE-"),
        u64::from_le_bytes(*b"GLNTABLE"),
        u64::MAX,
        1,
        rng.next_u64(),
        rng.next_u64(),
    ]
}

/// Page-shaped inputs: random, all zero, all `FF`, a key page's shape
/// (header and groups, a zero middle, a trailer), random with a zero tail,
/// and a single set bit.
pub fn k1_inputs(rng: &mut Rng) -> Vec<Vec<u8>> {
    let mut out = vec![
        rng.bytes(PAGE_LEN),
        vec![0u8; PAGE_LEN],
        vec![0xFF; PAGE_LEN],
    ];
    let mut kp = vec![0u8; PAGE_LEN];
    rng.fill(&mut kp[..0x400]);
    rng.fill(&mut kp[0xF00..]);
    out.push(kp);
    let mut tail = rng.bytes(PAGE_LEN);
    tail[3000..].fill(0);
    out.push(tail);
    let mut bit = vec![0u8; PAGE_LEN];
    let at = rng.below(PAGE_LEN as u64) as usize;
    bit[at] = 1 << rng.below(8);
    out.push(bit);
    // Every input ends in a non-zero byte at least once (both lengths).
    let mut ends = rng.bytes(PAGE_LEN);
    ends[CHECKSUM_LEN - 1] |= 1;
    ends[PAGE_LEN - 1] |= 1;
    out.push(ends);
    out
}

/// K1 at both fixed lengths: every level equals the scalar reference, on
/// page-shaped inputs, several seeds and every alignment from 0 to 63.
pub fn k1_every_level_equals_scalar() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed);
        let hseeds = k1_seeds(&mut rng);
        for (ii, input) in k1_inputs(&mut rng).iter().enumerate() {
            for align in [0usize, 1, 3, 7, 8, 15, 31, 63] {
                let mut a = Aligned::new(PAGE_LEN, align);
                a.bytes_mut().copy_from_slice(input);
                let p4096: &[u8; PAGE_LEN] = a.bytes().try_into().unwrap();
                let p4088: &[u8; CHECKSUM_LEN] = a.bytes()[..CHECKSUM_LEN].try_into().unwrap();
                for &hs in &hseeds {
                    let w88 = page::xxh3_4088(p4088, hs);
                    let w96 = page::xxh3_4096(p4096, hs);
                    for k in levels() {
                        assert_eq!(
                            k.xxh3_4088(p4088, hs),
                            w88,
                            "seed {seed} input {ii} align {align} hash seed {hs:#x}: K1 4,088 at {}",
                            k.level()
                        );
                        assert_eq!(
                            k.xxh3_4096(p4096, hs),
                            w96,
                            "seed {seed} input {ii} align {align} hash seed {hs:#x}: K1 4,096 at {}",
                            k.level()
                        );
                    }
                }
            }
        }
    }
}

// ───────────────────────────── K4 ─────────────────────────────

/// One mutation of a synthesised page, checked at every level against the
/// oracle.
fn k4_case(b: &[u8; PAGE_LEN], p: &GroupCheck, ctx: &dyn Fn() -> String) -> bool {
    let want = o_validate_groups(b, p);
    all_levels(
        &want,
        || page::validate_groups(b, p),
        |k| k.validate_groups(b, p),
        ctx,
    );
    want
}

/// K4 against its oracle at every level: valid column regions of every
/// shape, then single-byte mutations anywhere in the hint line, the
/// groups and the seq column, targeted mutations of each rule (a hint, an
/// unused lane's head, tag, `kend` and `kinds`, a `kend` step, a short
/// head with a suffix, a seq order break in a `SAME_KEY` run, the span
/// bounds) and out-of-range parameters.
pub fn k4_matches_oracle() {
    let mut rejected = [0usize; 8];
    for seed in seeds(2) {
        let mut rng = Rng::new(seed ^ 0x4);
        for (n, w) in k4_shapes() {
            let s = synth(&mut rng, n, w);
            let ctx0 = || format!("seed {seed} n {n} seq_w {w}");
            assert!(k4_case(&s.page, &s.check, &ctx0), "{}: valid page", ctx0());
            let g = n.div_ceil(16);
            let groups_end = GROUPS + GROUP * g;
            let seq_end = if w == 0 {
                groups_end
            } else {
                usize::from(s.check.seq_off) + n * w
            };
            // Single bytes, anywhere K4 reads.
            for m in 0..300 {
                let mut b = s.page;
                let at = if rng.chance(1, 4) && w > 0 {
                    rng.range(groups_end as u64, seq_end as u64 - 1) as usize
                } else {
                    rng.range(HINTS as u64, groups_end as u64 - 1) as usize
                };
                let v = match rng.below(4) {
                    0 => b[at] ^ 1,
                    1 => b[at] ^ 0x80,
                    2 => rng.next_u64() as u8,
                    _ => b[at].wrapping_add(1),
                };
                b[at] = v;
                let ctx =
                    || format!("seed {seed} n {n} seq_w {w} mutation {m}: byte {at:#x} = {v:#04x}");
                if !k4_case(&b, &s.check, &ctx) {
                    rejected[0] += 1;
                }
            }
            // Rule 7: each hint, including those past the last group.
            for j in 0..16 {
                let mut b = s.page;
                b[HINTS + 4 * j + rng.below(4) as usize] ^= 1 << rng.below(8);
                let ctx = || format!("seed {seed} n {n} seq_w {w}: hint {j} flipped");
                assert!(!k4_case(&b, &s.check, &ctx), "{}: must fail", ctx());
                rejected[7] += 1;
            }
            // Rule 6: each field of each unused lane.
            for lane in n..16 * g {
                for (f, at) in [
                    ("head", head_at(lane)),
                    ("tag", tag_at(lane)),
                    ("kend", kend_at(lane)),
                    ("kinds", kinds_at(lane)),
                ] {
                    let mut b = s.page;
                    b[at] ^= 0x01;
                    let ctx = || format!("seed {seed} n {n} seq_w {w}: unused lane {lane} {f}");
                    assert!(!k4_case(&b, &s.check, &ctx), "{}: must fail", ctx());
                    rejected[6] += 1;
                }
            }
            // Rules 1 to 4 on random entries.
            for _ in 0..8 {
                let i = rng.below(n as u64) as usize;
                for (rule, f) in [
                    // Slice CB (C3): codes 2 and 5 are valid kinds now; 6 is
                    // the first code K4 still rejects.
                    (1usize, "kind code 6"),
                    (1, "kinds bit 6"),
                    (1, "head count 5"),
                    (2, "head byte past valid"),
                    (3, "kend step back"),
                    (3, "kend past kheap"),
                    (4, "same_key without a descent"),
                    (4, "delta above span"),
                ] {
                    let mut b = s.page;
                    let mut p = s.check;
                    match f {
                        "kind code 6" => b[kinds_at(i)] = (b[kinds_at(i)] & !7) | 6,
                        "kinds bit 6" => b[kinds_at(i)] |= 0x40,
                        "head count 5" => b[kinds_at(i)] = (b[kinds_at(i)] & !0x38) | (5 << 3),
                        "head byte past valid" => {
                            // Make entry i's head claim 3 valid bytes, with a
                            // non-zero fourth byte.
                            let mut h =
                                o_head_key_bytes(b[head_at(i)..head_at(i) + 4].try_into().unwrap());
                            h[3] |= 1;
                            b[head_at(i)..head_at(i) + 4].copy_from_slice(&o_head(&h));
                            b[kinds_at(i)] = (b[kinds_at(i)] & !0x38) | (1 << 3);
                        }
                        "kend step back" => {
                            let prev = if i == 0 {
                                p.cp_len
                            } else {
                                rd16(&b, kend_at(i - 1))
                            };
                            if prev == 0 {
                                continue;
                            }
                            b[kend_at(i)..kend_at(i) + 2]
                                .copy_from_slice(&(prev - 1).to_le_bytes());
                        }
                        "kend past kheap" => {
                            b[kend_at(i)..kend_at(i) + 2]
                                .copy_from_slice(&(p.kheap_len + 1).to_le_bytes());
                        }
                        "same_key without a descent" => {
                            if i == 0 || w == 0 && p.seq_span == 0 && n == 1 {
                                continue;
                            }
                            // Equal deltas with SAME_KEY: a version that does
                            // not descend.
                            if w > 0 {
                                let at = usize::from(p.seq_off);
                                let prev: Vec<u8> = b[at + (i - 1) * w..at + i * w].to_vec();
                                b[at + i * w..at + (i + 1) * w].copy_from_slice(&prev);
                            }
                            b[kinds_at(i)] |= 0x80;
                        }
                        "delta above span" => {
                            if p.seq_span == u64::MAX {
                                continue;
                            }
                            p.seq_span = p.seq_span.wrapping_sub(1);
                            if s.check.seq_span == 0 {
                                continue;
                            }
                        }
                        _ => unreachable!(),
                    }
                    let ctx = || format!("seed {seed} n {n} seq_w {w}: entry {i}: {f}");
                    if !k4_case(&b, &p, &ctx) {
                        rejected[rule] += 1;
                    }
                }
            }
            // Rule 5 and the parameters.
            let mut params = vec![
                (
                    "kheap_len + 1",
                    GroupCheck {
                        kheap_len: s.check.kheap_len.wrapping_add(1),
                        ..s.check
                    },
                ),
                (
                    "cp_len + 1",
                    GroupCheck {
                        cp_len: s.check.cp_len.wrapping_add(1),
                        ..s.check
                    },
                ),
                (
                    "seq_span + 1",
                    GroupCheck {
                        seq_span: s.check.seq_span.wrapping_add(1),
                        ..s.check
                    },
                ),
                ("n = 0", GroupCheck { n: 0, ..s.check }),
                ("n = 257", GroupCheck { n: 257, ..s.check }),
                (
                    "n = u16::MAX",
                    GroupCheck {
                        n: u16::MAX,
                        ..s.check
                    },
                ),
                (
                    "seq_w = 3",
                    GroupCheck {
                        seq_w: 3,
                        ..s.check
                    },
                ),
                (
                    "seq_w = 16",
                    GroupCheck {
                        seq_w: 16,
                        ..s.check
                    },
                ),
                (
                    "seq_off past the payload",
                    GroupCheck {
                        seq_off: u16::MAX,
                        seq_w: w.max(1) as u8,
                        ..s.check
                    },
                ),
                (
                    "seq column ends one past 0xFE8",
                    GroupCheck {
                        seq_off: (PAYLOAD_END - n * w.max(1) + 1) as u16,
                        seq_w: w.max(1) as u8,
                        ..s.check
                    },
                ),
            ];
            if n > 1 {
                params.push((
                    "n - 1",
                    GroupCheck {
                        n: s.check.n - 1,
                        ..s.check
                    },
                ));
            }
            if n < 256 {
                params.push((
                    "n + 1",
                    GroupCheck {
                        n: s.check.n + 1,
                        ..s.check
                    },
                ));
            }
            for (what, p) in params {
                let ctx = || format!("seed {seed} n {n} seq_w {w}: params {what}");
                if !k4_case(&s.page, &p, &ctx) {
                    rejected[5] += 1;
                }
            }
        }
    }
    // Test-bug guards: every rule rejected something.
    for (rule, &count) in rejected.iter().enumerate() {
        assert!(
            count > 0,
            "test bug: no K4 case was rejected under rule {rule}"
        );
    }
}

fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

// ───────────────────────────── K10 ─────────────────────────────

/// K10 against its oracle at every level: random and edge head bytes
/// (`00`, `FF`, `80`, `7F`), every valid count 0 to 4 and above, every
/// lane count 0 to 16 and above, garbage past the valid bytes.
pub fn k10_matches_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x10);
        for case in 0..2000 {
            let mut raw = [0u8; 64];
            rng.fill(&mut raw);
            for b in raw.iter_mut() {
                match rng.below(8) {
                    0 => *b = 0,
                    1 => *b = 0xFF,
                    2 => *b = 0x80,
                    3 => *b = 0x7F,
                    _ => {}
                }
            }
            let mut valid = [4u8; 16];
            for v in valid.iter_mut() {
                *v = match rng.below(10) {
                    0..=5 => 4,
                    6 => rng.below(4) as u8,
                    7 => 0,
                    8 => 5 + rng.below(3) as u8,
                    _ => rng.below(5) as u8,
                };
            }
            let lanes = match rng.below(6) {
                0..=2 => 16,
                3 => 17 + rng.below(100) as usize,
                _ => rng.below(17) as usize,
            };
            let want = o_heads16(&raw, &valid, lanes);
            let ctx = || format!("seed {seed} case {case}: lanes {lanes} valid {valid:?}");
            all_levels(
                &want.to_vec(),
                || page::heads16(&raw, &valid, lanes).to_vec(),
                |k| k.heads16(&raw, &valid, lanes).to_vec(),
                &ctx,
            );
        }
    }
}

// ───────────────────────────── K11 ─────────────────────────────

fn lens_u16(rng: &mut Rng, n: usize) -> Vec<u16> {
    let big = rng.chance(1, 4);
    (0..n)
        .map(|_| {
            if big {
                rng.next_u64() as u16
            } else {
                rng.below(1100) as u16
            }
        })
        .collect()
}

fn lens_u32(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mode = rng.below(4);
    (0..n)
        .map(|_| match mode {
            0 => rng.next_u64() as u32,
            1 => {
                if rng.chance(1, 3) {
                    0
                } else {
                    rng.range(1, 65_536) as u32
                }
            }
            _ => rng.below(5000) as u32,
        })
        .collect()
}

/// K11's prefix sums against their oracle at every level: `u16` (`kend`,
/// `vend`) and `u32` (`rend`), lengths 0 to 300 (every count of a page and
/// past it), starts of 0 and random, sums that wrap, and output slices at
/// every alignment.
pub fn k11_prefix_sums_match_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x11);
        let mut ns: Vec<usize> = (0..=40).collect();
        ns.extend([63, 64, 65, 127, 128, 129, 255, 256, 257, 300]);
        for &n in &ns {
            for _ in 0..4 {
                let off = rng.below(8) as usize;
                let l16 = lens_u16(&mut rng, n);
                let s16 = if rng.chance(1, 2) {
                    0
                } else {
                    rng.next_u64() as u16
                };
                let want16 = o_prefix_u16(&l16, s16);
                let ctx = || format!("seed {seed} n {n} offset {off}: prefix_sum_u16 start {s16}");
                all_levels(
                    &want16,
                    || {
                        let mut out = vec![0xAAAAu16; n];
                        page::prefix_sum_u16(&l16, s16, &mut out);
                        out
                    },
                    |k| {
                        let mut buf = vec![0xAAAAu16; n + 8];
                        k.prefix_sum_u16(&l16, s16, &mut buf[off..off + n]);
                        buf[off..off + n].to_vec()
                    },
                    &ctx,
                );
                let l32 = lens_u32(&mut rng, n);
                let s32 = if rng.chance(1, 2) {
                    0
                } else {
                    rng.next_u64() as u32
                };
                let want32 = o_prefix_u32(&l32, s32);
                let ctx = || format!("seed {seed} n {n} offset {off}: prefix_sum_u32 start {s32}");
                all_levels(
                    &want32,
                    || {
                        let mut out = vec![0xAAAA_AAAAu32; n];
                        page::prefix_sum_u32(&l32, s32, &mut out);
                        out
                    },
                    |k| {
                        let mut buf = vec![0xAAAA_AAAAu32; n + 8];
                        k.prefix_sum_u32(&l32, s32, &mut buf[off..off + n]);
                        buf[off..off + n].to_vec()
                    },
                    &ctx,
                );
            }
        }
    }
}

/// K11's leaf position sum against its oracle at every level: run bytes of
/// 0 to 64 (valid) and up to 255, every `k` from 0 to 20.
pub fn k11_leaf_sum_matches_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x1F);
        for case in 0..500 {
            let mut run = [0u8; 16];
            let max = if rng.chance(1, 4) { 255 } else { 64 };
            for r in run.iter_mut() {
                *r = rng.range(0, max) as u8;
            }
            if case == 0 {
                run = [64; 16];
            } else if case == 1 {
                run = [255; 16];
            }
            for k in 0..=20usize {
                let want = o_leaf_sum(&run, k);
                let ctx = || format!("seed {seed} case {case}: run {run:?} k {k}");
                all_levels(
                    &want,
                    || page::leaf_position_sum(&run, k),
                    |kk| kk.leaf_position_sum(&run, k),
                    &ctx,
                );
            }
            let want = o_leaf_sum(&run, usize::MAX);
            let ctx = || format!("seed {seed} case {case}: k = usize::MAX");
            all_levels(
                &want,
                || page::leaf_position_sum(&run, usize::MAX),
                |kk| kk.leaf_position_sum(&run, usize::MAX),
                &ctx,
            );
        }
    }
}

// ───────────────────────────── K12 ─────────────────────────────

/// K12 against its oracle at every level: every width, counts 0 to 260,
/// deltas at the width's edges, a base above some seqs (wrapping) and
/// output slices at every alignment.
pub fn k12_matches_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x12);
        let ns = [
            0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 100, 255, 256, 260,
        ];
        for &n in &ns {
            for width in [0usize, 1, 2, 4, 8] {
                for _ in 0..3 {
                    let base = match rng.below(3) {
                        0 => 0,
                        1 => rng.next_u64() >> 8,
                        _ => (1 << 56) - 1 - rng.below(1 << 20),
                    };
                    let max_delta: u64 = match width {
                        0 => 0,
                        1 => 0xFF,
                        2 => 0xFFFF,
                        4 => 0xFFFF_FFFF,
                        _ => u64::MAX,
                    };
                    let seqs: Vec<u64> = (0..n)
                        .map(|_| match rng.below(6) {
                            0 => base,
                            1 => base.wrapping_add(max_delta),
                            2 => base.wrapping_sub(1 + rng.below(100)),
                            _ => base.wrapping_add(rng.next_u64() & max_delta),
                        })
                        .collect();
                    let off = rng.below(8) as usize;
                    let want = o_seq_column(&seqs, base, width);
                    let ctx =
                        || format!("seed {seed} n {n} width {width} base {base:#x} offset {off}");
                    all_levels(
                        &want,
                        || {
                            let mut out = vec![0xA5u8; n * width];
                            page::seq_column(&seqs, base, width, &mut out);
                            out
                        },
                        |k| {
                            let mut buf = vec![0xA5u8; n * width + 8];
                            k.seq_column(&seqs, base, width, &mut buf[off..off + n * width]);
                            buf[off..off + n * width].to_vec()
                        },
                        &ctx,
                    );
                }
            }
        }
    }
}

// ───────────────────────────── K13 ─────────────────────────────

/// Checks one K13 copy against the documented contract: the prefix and
/// everything 32 bytes past the copy unchanged, the copy exact.
fn k13_check(k: Option<&Kernels>, dst0: &[u8], at: usize, src: &[u8], ctx: &dyn Fn() -> String) {
    let mut dst = dst0.to_vec();
    match k {
        Some(k) => k.copy_slack(&mut dst, at, src),
        None => page::copy_slack(&mut dst, at, src),
    }
    let level = k.map_or("scalar reference".to_string(), |k| k.level().to_string());
    let end = at + src.len();
    assert_eq!(dst.len(), dst0.len(), "{}: {level}: dst length", ctx());
    assert!(
        dst[..at] == dst0[..at],
        "{}: {level}: bytes before the copy changed",
        ctx()
    );
    if let Some(i) = dst[at..end].iter().zip(src).position(|(a, b)| a != b) {
        panic!(
            "{}: {level}: copied byte {i} of {} is wrong",
            ctx(),
            src.len()
        );
    }
    let slack_end = (end + COPY_SLACK).min(dst.len());
    assert!(
        dst[slack_end..] == dst0[slack_end..],
        "{}: {level}: bytes more than 32 past the copy changed",
        ctx()
    );
}

/// K13 against its contract at every level: lengths 0 to 1,100 (short,
/// exactly 16, 32 and 64, and long), every offset alignment, with 32 bytes
/// of slack, with less, and with none; then a stitch of several pieces
/// equals their concatenation.
pub fn k13_matches_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x13);
        let mut lens: Vec<usize> = (0..=70).collect();
        lens.extend([95, 96, 97, 127, 128, 129, 255, 256, 511, 1023, 1024, 1100]);
        for &len in &lens {
            for _ in 0..3 {
                let at = rng.below(80) as usize;
                let room = match rng.below(4) {
                    0 => 0,
                    1 => rng.below(32) as usize,
                    2 => 32,
                    _ => 32 + rng.below(200) as usize,
                };
                let src = rng.bytes(len);
                // A destination whose bytes all differ from the source's.
                let dst0: Vec<u8> = (0..at + len + room)
                    .map(|i| {
                        if i >= at && i < at + len {
                            !src[i - at]
                        } else {
                            rng.next_u64() as u8
                        }
                    })
                    .collect();
                let ctx = || format!("seed {seed}: len {len} at {at} room {room}");
                k13_check(None, &dst0, at, &src, &ctx);
                for k in levels() {
                    k13_check(Some(k), &dst0, at, &src, &ctx);
                }
            }
        }
        // A key stitch: prefix, head bytes, suffix, then a value, each
        // written after the previous one into a buffer with slack.
        for case in 0..200 {
            let pieces: Vec<Vec<u8>> = (0..1 + rng.below(5))
                .map(|_| {
                    let l = rng.pick(&[0usize, 1, 3, 4, 15, 16, 17, 31, 32, 33, 100, 1020]);
                    rng.bytes(l)
                })
                .collect();
            let want: Vec<u8> = pieces.concat();
            for k in levels() {
                let mut dst = vec![0xEEu8; want.len() + COPY_SLACK];
                let mut at = 0;
                for p in &pieces {
                    k.copy_slack(&mut dst, at, p);
                    at += p.len();
                }
                assert!(
                    dst[..want.len()] == want[..],
                    "seed {seed} stitch {case}: level {}: pieces {:?}",
                    k.level(),
                    pieces.iter().map(|p| p.len()).collect::<Vec<_>>()
                );
            }
        }
    }
}

// ───────────────────────────── K15 ─────────────────────────────

/// A valid `rend` column of `n` entries: run values of 1 to 65,536 bytes,
/// zero steps for entries that are not `RunValue`s, ends that land on page
/// boundaries, and a total of at most 262,144 bytes.
pub fn k15_rend(rng: &mut Rng, n: usize) -> Vec<u32> {
    let mut rend = Vec::with_capacity(n);
    let mut at = 0u32;
    let budget = 262_144u32;
    let mode = rng.below(4);
    for _ in 0..n {
        let left = budget - at;
        let step = if left == 0 || rng.chance(1, 3) {
            0
        } else {
            let want = match mode {
                0 => rng.range(1, 2000) as u32,
                1 => {
                    // End on the next page boundary.
                    let to = 4096 - at % 4096;
                    if to == 0 { 4096 } else { to }
                }
                2 => rng.range(1, 65_536) as u32,
                _ => rng.pick(&[1u32, 4095, 4096, 4097, 8192, 100]),
            };
            want.min(left).min(65_536)
        };
        at += step;
        rend.push(at);
    }
    rend
}

/// Selection masks: none, all, alternating (128 stretches at 256 entries),
/// a contiguous slice, single bits at the edges, and random.
pub fn k15_masks(rng: &mut Rng, n: usize) -> Vec<[u64; 4]> {
    let mut out = vec![
        [0; 4],
        [u64::MAX; 4],
        [0x5555_5555_5555_5555; 4],
        [0xAAAA_AAAA_AAAA_AAAA; 4],
        [1, 0, 0, 0],
        [0, 0, 0, 1 << 63],
        [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
        ],
    ];
    let a = rng.below(n.max(1) as u64) as usize;
    let b = a + rng.below((n - a).max(1) as u64) as usize;
    let mut slice = [0u64; 4];
    for i in a..=b.min(255) {
        slice[i / 64] |= 1 << (i % 64);
    }
    out.push(slice);
    out
}

/// K15 against its oracle at every level: random valid columns of 1 to 256
/// entries, values ending exactly on page boundaries, empty steps, a
/// 64-page run, and the masks of [`k15_masks`].
pub fn k15_matches_oracle() {
    for seed in seeds(4) {
        let mut rng = Rng::new(seed ^ 0x15);
        let mut columns: Vec<Vec<u32>> = Vec::new();
        for n in [1usize, 2, 15, 16, 17, 63, 64, 65, 128, 200, 255, 256] {
            for _ in 0..4 {
                columns.push(k15_rend(&mut rng, n));
            }
        }
        // Exactly 64 pages: four 65,536-byte values, then empty steps.
        columns.push(vec![65_536, 131_072, 196_608, 262_144, 262_144]);
        // 256 entries of exactly one page each would pass 64 pages; 64 of
        // them, each ending on a boundary, interleaved with empty steps.
        columns.push((0..128).map(|i| 4096 * (i as u32 / 2 + 1)).collect());
        // Every entry a one-byte value (256 stretches of one byte).
        columns.push((1..=256).collect());
        for (ci, rend) in columns.iter().enumerate() {
            let bytes = rend_bytes(rend);
            for (mi, mask) in k15_masks(&mut rng, rend.len()).iter().enumerate() {
                let want = o_wanted_pages(mask, rend);
                let ctx = || {
                    format!(
                        "seed {seed} column {ci} (n {}) mask {mi} {mask:x?}",
                        rend.len()
                    )
                };
                all_levels(
                    &want,
                    || page::wanted_pages(mask, &bytes),
                    |k| k.wanted_pages(mask, &bytes),
                    &ctx,
                );
            }
        }
    }
}
