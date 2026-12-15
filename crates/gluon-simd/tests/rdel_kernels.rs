//! Slice 049b, acceptance §4.5: the range-tombstone kernels at every
//! available level against `scalar`, and `scalar` against a plain model.
//!
//! - `rank16_u64(heads, n, needle) -> (lt, le)`: how many of `heads[..n]`
//!   are `< needle` and `<= needle`, **unsigned**; lanes `n..16` ignored,
//!   whatever they hold. Heads are big-endian key prefixes, so they use the
//!   top bit: a signed compare (`pcmpgtq`) is wrong there.
//! - `first_le_u64(seqs, snapshot)`: how many elements are `> snapshot`.
//!
//! Every test here is named `rdel_diff_*`: the linux-gate filter of the
//! slice's §7 (`scripts/linux-gate --arch amd64 --quick rdel_diff`).
//!
//! Cases per property: `PROPTEST_CASES` (default 4,096).
//!
//! Run: `scripts/heavy cargo test -p gluon-simd --release --test rdel_kernels`.

use gluon_simd::{Kernels, SimdLevel, scalar};
use proptest::prelude::*;

fn backends() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).expect("available level has a table"))
        .collect()
}

fn cases() -> u32 {
    std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096)
}

const TOP: u64 = 1 << 63;

/// Values on comparison edges: 0, `u64::MAX`, at and around `1 << 63`,
/// small values, and anything.
fn edgy_u64() -> impl Strategy<Value = u64> {
    prop_oneof![
        Just(0u64),
        Just(1),
        Just(u64::MAX),
        Just(u64::MAX - 1),
        Just(TOP),
        Just(TOP - 1),
        Just(TOP + 1),
        (TOP - 4)..(TOP + 4),
        0u64..8,
        (u64::MAX - 8)..=u64::MAX,
        // The top bit set and clear with the same low bits.
        any::<u32>().prop_map(|x| TOP | u64::from(x)),
        any::<u32>().prop_map(u64::from),
        any::<u64>(),
    ]
}

/// The model: plain unsigned compares over `heads[..n]`.
fn rank_model(heads: &[u64; 16], n: usize, needle: u64) -> (u32, u32) {
    let h = &heads[..n];
    (
        h.iter().filter(|&&x| x < needle).count() as u32,
        h.iter().filter(|&&x| x <= needle).count() as u32,
    )
}

fn first_le_model(seqs: &[u64], snapshot: u64) -> usize {
    seqs.iter().filter(|&&s| s > snapshot).count()
}

fn check_rank(heads: &[u64; 16], n: usize, needle: u64) -> Result<(), TestCaseError> {
    let want = rank_model(heads, n, needle);
    prop_assert_eq!(
        scalar::rank16_u64(heads, n, needle),
        want,
        "scalar, n {}",
        n
    );
    for k in backends() {
        prop_assert_eq!(
            k.rank16_u64(heads, n, needle),
            want,
            "level {}, n {}, needle {:#x}, heads {:x?}",
            k.level(),
            n,
            needle,
            heads
        );
    }
    Ok(())
}

fn check_first_le(seqs: &[u64], snapshot: u64) -> Result<(), TestCaseError> {
    let want = first_le_model(seqs, snapshot);
    prop_assert_eq!(
        scalar::first_le_u64(seqs, snapshot),
        want,
        "scalar, len {}",
        seqs.len()
    );
    for k in backends() {
        prop_assert_eq!(
            k.first_le_u64(seqs, snapshot),
            want,
            "level {}, len {}, snapshot {:#x}, seqs {:x?}",
            k.level(),
            seqs.len(),
            snapshot,
            seqs
        );
    }
    Ok(())
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(cases()))]

    /// Random heads and needles, `n` 0 to 16, garbage in lanes `n..16`,
    /// equal lanes, `0` and `u64::MAX`, values at and around `1 << 63`;
    /// sorted (the real use) and unsorted.
    #[test]
    fn rdel_diff_rank16_u64(
        mut heads in prop::array::uniform16(edgy_u64()),
        n in 0usize..=16,
        needle in edgy_u64(),
        sorted: bool,
        needle_from_lane in prop::option::of(0usize..16),
        dup in prop::option::of((0usize..16, 0usize..16)),
    ) {
        if let Some((a, b)) = dup {
            heads[a] = heads[b];
        }
        if sorted {
            heads[..n].sort_unstable();
        }
        let needle = needle_from_lane.map_or(needle, |i| heads[i]);
        check_rank(&heads, n, needle)?;
    }

    /// Lengths 0 to 64, so every tail size is hit; descending, equal and
    /// unsorted inputs; snapshots at, between, above and below the
    /// elements; values above `1 << 63`.
    #[test]
    fn rdel_diff_first_le_u64(
        mut seqs in prop::collection::vec(edgy_u64(), 0..=64),
        shape in 0u8..4,
        snapshot in edgy_u64(),
        snap_shape in 0u8..5,
        pick in any::<prop::sample::Index>(),
    ) {
        match shape {
            // Strictly descending (the real use).
            0 => {
                seqs.sort_unstable_by(|a, b| b.cmp(a));
                seqs.dedup();
            }
            // Descending with repeats.
            1 => seqs.sort_unstable_by(|a, b| b.cmp(a)),
            // All equal.
            2 => {
                if let Some(&x) = seqs.first() {
                    seqs.fill(x);
                }
            }
            // Unsorted.
            _ => {}
        }
        let snapshot = if seqs.is_empty() {
            snapshot
        } else {
            let x = seqs[pick.index(seqs.len())];
            match snap_shape {
                0 => x,
                1 => x.saturating_sub(1),
                2 => x.saturating_add(1),
                3 => *seqs.iter().max().expect("non-empty"),
                _ => snapshot,
            }
        };
        check_first_le(&seqs, snapshot)?;
    }
}

/// `rank16_u64` on every `n` and every needle position over sorted heads
/// that straddle `1 << 63`, with garbage (every lane `u64::MAX` or 0)
/// past `n`.
#[test]
fn rdel_diff_rank16_u64_sweep() {
    let mut base = [0u64; 16];
    for (i, h) in base.iter_mut().enumerate() {
        // 8 heads below the top bit, 8 at or above it; pairs equal.
        let x = (i / 2) as u64;
        *h = if i < 8 { TOP - 8 + x } else { TOP + x - 4 };
    }
    for n in 0..=16 {
        for garbage in [0u64, u64::MAX, TOP] {
            let mut heads = base;
            for h in &mut heads[n..] {
                *h = garbage;
            }
            let mut needles: Vec<u64> = vec![0, 1, TOP - 1, TOP, TOP + 1, u64::MAX];
            for &h in &base {
                needles.extend([h.wrapping_sub(1), h, h.wrapping_add(1)]);
            }
            for needle in needles {
                let want = rank_model(&heads, n, needle);
                assert_eq!(
                    scalar::rank16_u64(&heads, n, needle),
                    want,
                    "scalar n {n} {needle:#x}"
                );
                for k in backends() {
                    assert_eq!(
                        k.rank16_u64(&heads, n, needle),
                        want,
                        "level {} n {n} needle {needle:#x} garbage {garbage:#x}",
                        k.level()
                    );
                }
            }
        }
    }
}

/// §5 bench ruling B2 (`rank16_u64` without the fixed 8-pair loop for
/// small `n`): every `n` from 0 to 16 at every level, over head sets that
/// are all equal, that tie in runs, that differ only in the top bit, and
/// unsorted ones; needles at, around and top-bit-flipped from every head;
/// lanes `n..16` filled with values that would change the answer if read
/// (the needle, one below it, 0, `u64::MAX`, the top bit), so an odd `n`
/// handled as a pair, or a scalar cutoff off by one, shows.
#[test]
fn rdel_diff_rank16_u64_every_n() {
    let mut shapes: Vec<(&str, [u64; 16])> = Vec::new();
    for v in [0u64, 1, TOP - 1, TOP, TOP + 1, u64::MAX] {
        shapes.push(("all equal", [v; 16]));
    }
    // Sorted lows `c`, then the same values with the top bit set.
    let mut split = [0u64; 16];
    for (i, h) in split.iter_mut().enumerate() {
        let c = (i % 8) as u64 * 3 + 1;
        *h = if i < 8 { c } else { c | TOP };
    }
    shapes.push(("differ in the top bit", split));
    // Pairs that differ only in the top bit, interleaved (unsorted).
    let mut pairs = [0u64; 16];
    for (i, h) in pairs.iter_mut().enumerate() {
        let c = (i / 2) as u64 * 5 + 2;
        *h = if i % 2 == 0 { c } else { c | TOP };
    }
    shapes.push(("top-bit pairs, unsorted", pairs));
    // Tie runs of 1, 2, 3, 4 and 6 lanes, straddling the top bit.
    let mut runs = [0u64; 16];
    let mut lane = 0;
    for (r, len) in [1usize, 2, 3, 4, 6].into_iter().enumerate() {
        let v = [5, TOP - 1, TOP, TOP + 7, u64::MAX - 1][r];
        for h in &mut runs[lane..lane + len] {
            *h = v;
        }
        lane += len;
    }
    shapes.push(("tie runs", runs));
    // Descending (unsorted for a rank), with the top bit on the first half.
    let mut desc = [0u64; 16];
    for (i, h) in desc.iter_mut().enumerate() {
        *h = u64::MAX - i as u64 * (1 << 60);
    }
    shapes.push(("descending", desc));
    for (name, base) in &shapes {
        let mut needles: Vec<u64> = vec![0, 1, TOP - 1, TOP, TOP + 1, u64::MAX - 1, u64::MAX];
        for &h in base {
            needles.extend([h.wrapping_sub(1), h, h.wrapping_add(1), h ^ TOP]);
        }
        needles.sort_unstable();
        needles.dedup();
        for n in 0..=16usize {
            for &needle in &needles {
                for garbage in [needle, needle.wrapping_sub(1), 0, u64::MAX, TOP] {
                    let mut heads = *base;
                    for h in &mut heads[n..] {
                        *h = garbage;
                    }
                    let want = rank_model(&heads, n, needle);
                    assert_eq!(
                        scalar::rank16_u64(&heads, n, needle),
                        want,
                        "scalar: {name}, n {n}, needle {needle:#x}, garbage {garbage:#x}"
                    );
                    for k in backends() {
                        assert_eq!(
                            k.rank16_u64(&heads, n, needle),
                            want,
                            "level {}: {name}, n {n}, needle {needle:#x}, garbage {garbage:#x}, \
                             heads {heads:x?}",
                            k.level()
                        );
                    }
                }
            }
        }
    }
}

/// `first_le_u64` on every length 0 to 64 and every answer position, over
/// strictly descending lists above and below `1 << 63`.
#[test]
fn rdel_diff_first_le_u64_sweep() {
    for base in [0u64, 1 << 40, TOP - 32, TOP + 100, u64::MAX - 200] {
        for len in 0..=64usize {
            // Strictly descending: base + 2·(len − 1 − i) + 1.
            let seqs: Vec<u64> = (0..len as u64).rev().map(|i| base + 2 * i + 1).collect();
            let mut snaps: Vec<u64> = vec![0, base, u64::MAX, TOP - 1, TOP];
            for &s in &seqs {
                snaps.extend([s - 1, s, s + 1]);
            }
            for snapshot in snaps {
                let want = first_le_model(&seqs, snapshot);
                assert_eq!(
                    scalar::first_le_u64(&seqs, snapshot),
                    want,
                    "scalar len {len}"
                );
                for k in backends() {
                    assert_eq!(
                        k.first_le_u64(&seqs, snapshot),
                        want,
                        "level {} len {len} snapshot {snapshot:#x} base {base:#x}",
                        k.level()
                    );
                }
            }
            // Every offset of the slice in a larger buffer (unaligned loads).
            let buf: Vec<u64> = (0..len as u64 + 8)
                .rev()
                .map(|i| base + 2 * i + 1)
                .collect();
            for off in 0..8.min(buf.len() - len + 1) {
                let s = &buf[off..off + len];
                let snapshot = s.get(len / 2).copied().unwrap_or(base);
                let want = first_le_model(s, snapshot);
                for k in backends() {
                    assert_eq!(
                        k.first_le_u64(s, snapshot),
                        want,
                        "level {} len {len} offset {off}",
                        k.level()
                    );
                }
            }
        }
    }
}
