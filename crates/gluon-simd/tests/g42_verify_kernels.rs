//! The verification kernels K16 (`order_heads`) and K17 (`value_rules`),
//! against their scalar references at every level this CPU supports (scalar,
//! NEON here; SSE4.2, AVX2 on x86-64), and the scalar references against
//! oracles written here from the documented semantics (`gluon_simd::page`), in
//! the shape of `g42_kernels.rs`'s harness.
//!
//! Inputs: every entry count 0 to 257 (so every tail of a 16-lane group and
//! of an 8-lane half, and the out-of-range counts), pages placed at every
//! start alignment 0 to 63, column offsets of every alignment (odd ones
//! included) and at the edges of the payload, valid columns and columns
//! with one rule broken at a random position, ties, sign-bit heads, `FF`
//! bytes and garbage in the unused lanes.
//!
//! Seeds: `GLUON_G2_SEEDS` (default 1) or `GLUON_G2_SEED`, as `g2_util`.

mod g2_util;

use std::fmt::Debug;

use g2_util::{Rng, kinds_at, levels, seeds};
use gluon_simd::Kernels;
use gluon_simd::page::{self, HeadOrder, PAGE_LEN, PAYLOAD_END, ValueCheck};

/// Checks one kernel on `inputs`: the scalar reference against `oracle`,
/// then every level against the scalar reference.
#[track_caller]
fn check_kernel<I, O: PartialEq + Debug>(
    name: &str,
    inputs: &[(String, I)],
    reference: impl Fn(&I) -> O,
    oracle: &dyn Fn(&I) -> O,
    at_level: impl Fn(&'static Kernels, &I) -> O,
) {
    assert!(!inputs.is_empty(), "{name}: test bug: no inputs");
    for (what, x) in inputs {
        let want = reference(x);
        assert_eq!(
            want,
            oracle(x),
            "{name}: {what}: the scalar reference against the oracle"
        );
        for k in levels() {
            assert_eq!(
                at_level(k, x),
                want,
                "{name}: {what}: level {} against the scalar reference",
                k.level()
            );
        }
    }
}

/// A page placed `off` bytes past a 64-byte boundary.
struct PlacedPage {
    buf: Vec<u8>,
    at: usize,
}

impl PlacedPage {
    fn new(page: &[u8; PAGE_LEN], off: usize) -> PlacedPage {
        let mut buf = vec![0u8; PAGE_LEN + 128];
        let at = (64 - buf.as_ptr() as usize % 64) % 64 + off % 64;
        buf[at..at + PAGE_LEN].copy_from_slice(page);
        PlacedPage { buf, at }
    }

    fn get(&self) -> &[u8; PAGE_LEN] {
        self.buf[self.at..]
            .first_chunk()
            .expect("test bug: placement")
    }
}

fn head_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 4 * (i % 16)
}

// ───────────────────────────── K16 ─────────────────────────────

/// K16 from its documented semantics.
fn o_order_heads(b: &[u8; PAGE_LEN], n: usize) -> HeadOrder {
    if !(1..=256).contains(&n) {
        return HeadOrder {
            ok: false,
            ties: [0; 4],
        };
    }
    let h = |i: usize| {
        let at = head_at(i);
        i32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
    };
    let mut ok = true;
    let mut ties = [0u64; 4];
    for i in 1..n {
        let same = b[kinds_at(i)] >> 7 == 1;
        match h(i).cmp(&h(i - 1)) {
            std::cmp::Ordering::Less => ok = false,
            std::cmp::Ordering::Greater => ok &= !same,
            std::cmp::Ordering::Equal => ties[i / 64] |= 1 << (i % 64),
        }
    }
    HeadOrder { ok, ties }
}

/// A head column of `n` entries (garbage around it) under one of several
/// shapes: sorted with ties, strictly sorted, all equal, sign-bit edges,
/// random, sorted but for one drop; `SAME_KEY` on ties, random, or wrong
/// at one position.
fn order_page(rng: &mut Rng, n: usize, shape: usize) -> [u8; PAGE_LEN] {
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let n_live = n.min(256);
    let alphabet = [i32::MIN, i32::MIN + 1, -1, 0, 1, 0x7FFF_FFFE, i32::MAX];
    let mut hs: Vec<i32> = (0..n_live)
        .map(|_| match shape {
            0 | 5 => rng.below(8) as i32 - 4,
            1 => rng.next_u64() as i32,
            2 => 77,
            3 => rng.pick(&alphabet),
            _ => rng.next_u64() as i32,
        })
        .collect();
    if matches!(shape, 0 | 1 | 3 | 5) {
        hs.sort_unstable();
    }
    if shape == 1 {
        hs.dedup();
        while hs.len() < n_live {
            hs.push(i32::MAX);
        }
    }
    if shape == 5 && n_live >= 2 {
        let i = 1 + rng.below(n_live as u64 - 1) as usize;
        hs[i] = hs[i - 1].wrapping_sub(1 + rng.below(3) as i32);
    }
    for (i, h) in hs.iter().enumerate() {
        b[head_at(i)..head_at(i) + 4].copy_from_slice(&h.to_le_bytes());
    }
    let same_mode = rng.below(3);
    for i in 0..n_live {
        let tie = i > 0 && hs[i] == hs[i - 1];
        let same = match same_mode {
            0 => tie,
            1 => rng.chance(1, 2),
            _ => tie ^ (rng.chance(1, n_live as u64 + 1)),
        };
        let k = &mut b[kinds_at(i)];
        *k = (*k & 0x7F) | if same { 0x80 } else { 0 };
    }
    b
}

#[test]
fn k16_order_heads_matches_scalar_and_oracle() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0016);
        let mut inputs = Vec::new();
        for n in 0..=257usize {
            for shape in 0..6 {
                let off = (n * 7 + shape) % 64;
                let b = order_page(&mut rng, n, shape);
                inputs.push((
                    format!("n {n} shape {shape} offset {off}"),
                    (PlacedPage::new(&b, off), n),
                ));
            }
        }
        let mut oks = 0;
        let mut ties = 0;
        for (_, (p, n)) in &inputs {
            let r = page::order_heads(p.get(), *n);
            oks += usize::from(r.ok);
            ties += usize::from(r.ties != [0; 4]);
        }
        assert!(
            oks > 100 && oks < inputs.len() - 100 && ties > 100,
            "test bug: {oks} ok and {ties} with ties of {}",
            inputs.len()
        );
        check_kernel(
            &format!("seed {seed}: order_heads"),
            &inputs,
            |(p, n)| page::order_heads(p.get(), *n),
            &|(p, n)| o_order_heads(p.get(), *n),
            |k, (p, n)| k.order_heads(p.get(), *n),
        );
    }
}

// ───────────────────────────── K17 ─────────────────────────────

fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

/// K17 from its documented semantics.
fn o_value_rules(b: &[u8; PAGE_LEN], p: &ValueCheck) -> bool {
    let (n, vo) = (usize::from(p.n), usize::from(p.vend_off));
    if !(1..=256).contains(&n) || vo + 2 * n > PAYLOAD_END {
        return false;
    }
    let ends: Vec<i64> = (0..n).map(|i| rd16(b, vo + 2 * i).into()).collect();
    let starts = [0].iter().chain(&ends);
    ends.iter()
        .zip(starts)
        .all(|(e, s)| (0..=i64::from(p.limit)).contains(&(e - s)))
        && ends[n - 1] == i64::from(p.vheap_len)
}

/// A K17 case: a page and its parameters.
struct ValueCase {
    page: PlacedPage,
    p: ValueCheck,
}

fn w16(b: &mut [u8; PAGE_LEN], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

/// A page whose value column is valid for `limit` (when it fits), then with one rule
/// broken at a random position when `break_one`.
fn value_page(
    rng: &mut Rng,
    n: usize,
    limit: u16,
    edge: bool,
    break_one: bool,
) -> ([u8; PAGE_LEN], ValueCheck) {
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let live = n.min(256);
    // The column after the groups, at any alignment, or ending at the payload edge
    // (and one byte past it).
    let vend_off = if edge {
        (PAYLOAD_END + rng.below(3) as usize).saturating_sub(1 + 2 * live)
    } else {
        0x80 + 128 * live.div_ceil(16) + rng.below(40) as usize
    };
    // No sum passes a `u16`.
    let most = limit.min(u16::MAX / 256);
    let mut vends = vec![0u16; live];
    let mut v = 0u16;
    for end in &mut vends {
        v += match rng.below(4) {
            0 => most,
            1 => 0,
            _ => rng.below(u64::from(most) + 1) as u16,
        };
        *end = v;
    }
    let mut vheap_len = v;
    if break_one && live > 0 {
        let i = rng.below(live as u64) as usize;
        match rng.below(5) {
            0 => vends[i] = vends[i].wrapping_add(1),
            1 => vends[i] = vends[i].wrapping_sub(1),
            // Lengths of `limit` + 1 and more, at one entry alone.
            2 => vends[i..]
                .iter_mut()
                .for_each(|x| *x = x.wrapping_add(limit)),
            3 => vheap_len = vheap_len.wrapping_add(rng.pick(&[1, u16::MAX])),
            _ => vends[i] = rng.pick(&[0, 0x7FFF, 0x8000, u16::MAX]),
        }
        if rng.chance(1, 2) {
            vheap_len = vends[live - 1];
        }
    }
    if vend_off + 2 * live <= PAGE_LEN {
        for (i, v) in vends.iter().enumerate() {
            w16(&mut b, vend_off + 2 * i, *v);
        }
    }
    let p = ValueCheck {
        n: n as u16,
        vend_off: vend_off as u16,
        vheap_len,
        limit,
    };
    (b, p)
}

#[test]
fn k17_value_rules_matches_scalar_and_oracle() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0017);
        let mut inputs = Vec::new();
        for n in 0..=257usize {
            for limit in [0u16, 1, 5, 22, 255, 0x7FFF, 0x8000, u16::MAX] {
                for case in 0..4 {
                    let edge = case == 3;
                    let break_one = case >= 1 && rng.chance(2, 3);
                    let (b, p) = value_page(&mut rng, n, limit, edge, break_one);
                    let off = (n * 13 + case) % 64;
                    inputs.push((
                        format!("n {n} edge {edge} broken {break_one} offset {off} {p:?}"),
                        ValueCase {
                            page: PlacedPage::new(&b, off),
                            p,
                        },
                    ));
                }
            }
        }
        let oks = inputs
            .iter()
            .filter(|(_, c)| page::value_rules(c.page.get(), &c.p))
            .count();
        assert!(
            oks > 500 && oks < inputs.len() - 500,
            "test bug: {oks} of {} accepted",
            inputs.len()
        );
        check_kernel(
            &format!("seed {seed}: value_rules"),
            &inputs,
            |c| page::value_rules(c.page.get(), &c.p),
            &|c| o_value_rules(c.page.get(), &c.p),
            |k, c| k.value_rules(c.page.get(), &c.p),
        );
    }
}

/// Every parameter edge: the column ending exactly at the payload end, one and two
/// bytes past it, and the counts 0, 1, 256, 257.
#[test]
fn k17_parameter_edges() {
    let mut rng = Rng::new(0x0042_0170);
    let mut inputs = Vec::new();
    for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 255, 256, 257] {
        for d in [0usize, 1, 2] {
            let mut b = [0u8; PAGE_LEN];
            rng.fill(&mut b);
            let p = ValueCheck {
                n: n as u16,
                vend_off: (PAYLOAD_END + d).saturating_sub(2 * n) as u16,
                vheap_len: rng.below(1 << 16) as u16,
                limit: rng.below(1 << 16) as u16,
            };
            inputs.push((
                format!("n {n} d {d} {p:?}"),
                ValueCase {
                    page: PlacedPage::new(&b, d * 5),
                    p,
                },
            ));
        }
    }
    check_kernel(
        "value_rules parameter edges",
        &inputs,
        |c| page::value_rules(c.page.get(), &c.p),
        &|c| o_value_rules(c.page.get(), &c.p),
        |k, c| k.value_rules(c.page.get(), &c.p),
    );
}
