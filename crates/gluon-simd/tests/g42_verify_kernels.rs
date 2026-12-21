//! Slice 042, acceptance 3: the verification kernels the slice adds, K16
//! (`order_heads`) and K17 (`value_rules`), against their scalar
//! references at every level this CPU supports (scalar, NEON here; SSE4.2,
//! AVX2 on x86-64), and the scalar references against oracles written here
//! from the documented semantics (`gluon_simd::page`), in the shape of
//! `g42_kernels.rs`'s harness.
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
use gluon_simd::page::{
    self, FLAG_ALL_PLAIN, FLAG_HAS_LARGE, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS,
    HeadOrder, PAGE_LEN, PAYLOAD_END, ValueCheck, ValueRole, ValueSummary,
};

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

fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// K17 from its documented semantics, with design 06 §3.1's codes (slice
/// CB, C3): code 2 (`PackedValue`, inline) takes code 0's class rule with
/// F5's floor (`2 ≤ vlen ≤ lim`) and a `rend` step of 0; code 5
/// (`PackedRun`) takes code 4's (`vlen = 0`, step above `lim`) with a
/// `rend` step in `2..=65,535` (F5), sets `HAS_RUN`, and counts as a run
/// for `all_run` (`code & 6 == 4`).
fn o_value_rules(b: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    let fail = ValueSummary {
        ok: false,
        flags: 0,
        all_run: false,
        run_len: 0,
        large: [0; 4],
    };
    let n = usize::from(p.n);
    let (vo, ro, ho) = (
        usize::from(p.vend_off),
        usize::from(p.rend_off),
        usize::from(p.vheap_off),
    );
    if !(1..=256).contains(&n)
        || vo + 2 * n > PAYLOAD_END
        || (ro != 0 && ro + 4 * n > PAYLOAD_END)
        || (p.role == ValueRole::Index0 && ho + 2 * n > PAYLOAD_END)
    {
        return fail;
    }
    let vend = |i: isize| -> u32 {
        if i < 0 {
            0
        } else {
            u32::from(rd16(b, vo + 2 * i as usize))
        }
    };
    let rend = |i: isize| -> u64 {
        if i < 0 || ro == 0 {
            0
        } else {
            u64::from(rd32(b, ro + 4 * i as usize))
        }
    };
    let mut ok = true;
    let mut out = ValueSummary {
        ok: true,
        flags: 0,
        all_run: true,
        run_len: rend(n as isize - 1) as u32,
        large: [0; 4],
    };
    let (mut same_later, mut fancy, mut tomb, mut big, mut run) =
        (false, false, false, false, false);
    for i in 0..n {
        let ii = i as isize;
        let k = b[kinds_at(i)];
        let code = k & 7;
        let same = k & 0x80 != 0;
        let (v, vp) = (vend(ii), vend(ii - 1));
        ok &= vp <= v && v <= u32::from(p.vheap_len);
        let vlen = i64::from(v) - i64::from(vp);
        let (r, rp) = (rend(ii), rend(ii - 1));
        let step = r as i64 - rp as i64;
        if ro != 0 {
            ok &= rp <= r && r <= 262_144;
            // Slice CB (C3, F5): a kind 5 step is in `2..=65,535`.
            ok &= match code {
                4 => (1..=65_536).contains(&step),
                5 => (2..=65_535).contains(&step),
                _ => step == 0,
            };
        }
        ok &= match p.role {
            ValueRole::Key {
                inline_max,
                old_inline_max,
            } => {
                let lim = i64::from(if same { old_inline_max } else { inline_max }.min(2048));
                match code {
                    0 => vlen <= lim,
                    1 => vlen == 0,
                    // Slice CB (C3): code 2 is code 0 with F5's floor.
                    2 => (2..=lim).contains(&vlen),
                    3 => vlen == 16,
                    4 | 5 => vlen == 0 && step > lim,
                    _ => false,
                }
            }
            ValueRole::Index0 => {
                let (run, front) = (b[ho + 2 * i], b[ho + 2 * i + 1]);
                code == 0 && v == 2 * (i as u32 + 1) && run <= 64 && (1..=64).contains(&front)
            }
            ValueRole::IndexUpper => code == 0 && v == 0,
        };
        same_later |= i > 0 && same;
        fancy |= k & 0x3F != 0;
        tomb |= code == 1;
        big |= code == 3;
        run |= code == 4 || code == 5;
        out.all_run &= code & 6 == 4;
        if code == 3 {
            out.large[i / 64] |= 1 << (i % 64);
        }
    }
    ok &= vend(n as isize - 1) == u32::from(p.vheap_len);
    out.ok = ok;
    for (bit, on) in [
        (FLAG_UNIQUE_KEYS, !same_later),
        (FLAG_ALL_PLAIN, !fancy),
        (FLAG_HAS_TOMBSTONE, tomb),
        (FLAG_HAS_LARGE, big),
        (FLAG_HAS_RUN, run),
    ] {
        if on {
            out.flags |= bit;
        }
    }
    out
}

/// A K17 case: a page and its parameters.
struct ValueCase {
    page: PlacedPage,
    p: ValueCheck,
}

fn w16(b: &mut [u8; PAGE_LEN], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}

fn w32(b: &mut [u8; PAGE_LEN], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}

/// A page whose value columns are valid for `role` (when they fit), then
/// with one rule broken at a random position when `break_one`.
fn value_page(
    rng: &mut Rng,
    n: usize,
    role: ValueRole,
    with_rend: bool,
    edge: bool,
    break_one: bool,
) -> ([u8; PAGE_LEN], ValueCheck) {
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let live = n.min(256);
    // Columns after the groups, at any alignment, or ending at the payload
    // edge (and one byte past it).
    let groups_end = 0x80 + 128 * live.div_ceil(16);
    let vend_off = if edge {
        (PAYLOAD_END + rng.below(3) as usize).saturating_sub(1 + 2 * live)
    } else {
        groups_end + rng.below(40) as usize
    };
    let rend_off = if !with_rend {
        0
    } else if edge && rng.chance(1, 2) {
        (PAYLOAD_END + rng.below(3) as usize).saturating_sub(1 + 4 * live)
    } else {
        (vend_off + 2 * live + rng.below(9) as usize).min(PAYLOAD_END - 4 * live.min(1))
    };
    let vheap_off = if edge && rng.chance(1, 2) {
        (PAYLOAD_END + rng.below(3) as usize).saturating_sub(1 + 2 * live)
    } else {
        (vend_off + 2 * live + 4 * live * usize::from(with_rend) + rng.below(9) as usize)
            .min(PAYLOAD_END)
    };
    let (c, o) = match role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => (inline_max.min(2048), old_inline_max.min(2048)),
        _ => (0, 0),
    };
    let mut kinds = vec![0u8; live];
    let mut vends = vec![0u16; live];
    let mut rends = vec![0u32; live];
    let mut pairs = vec![(0u8, 0u8); live];
    let (mut v, mut r) = (0u16, 0u32);
    for i in 0..live {
        let same = i > 0 && rng.chance(1, 3);
        let code = match role {
            ValueRole::Key { .. } => {
                if with_rend {
                    rng.pick(&[0u8, 0, 1, 3, 4, 4, 4])
                } else {
                    rng.pick(&[0u8, 0, 0, 1, 3])
                }
            }
            _ => 0,
        };
        let hc = if rng.chance(1, 4) {
            rng.below(5) as u8
        } else {
            0
        };
        kinds[i] = code | (hc << 3) | if same { 0x80 } else { 0 };
        let lim = if same { o } else { c };
        let (vlen, step) = match (role, code) {
            (ValueRole::Key { .. }, 0) => {
                let l = match rng.below(4) {
                    0 => lim,
                    1 => 0,
                    _ => rng.below(u64::from(lim) + 1) as u16,
                };
                (l.min(40), 0u32)
            }
            (ValueRole::Key { .. }, 3) => (16, 0),
            (ValueRole::Key { .. }, 4) => {
                let s = match rng.below(4) {
                    0 => u32::from(lim) + 1,
                    1 => 65_536,
                    _ => rng.range(u64::from(lim) + 1, 65_536) as u32,
                };
                (0, s.min(262_144 / live as u32).max(u32::from(lim) + 1))
            }
            (ValueRole::Index0, _) => (2, 0),
            _ => (0, 0),
        };
        v = v.wrapping_add(vlen);
        r = r.wrapping_add(step);
        vends[i] = v;
        rends[i] = r;
        pairs[i] = (rng.below(65) as u8, 1 + rng.below(64) as u8);
    }
    let mut vheap_len = v;
    if break_one && live > 0 {
        let i = rng.below(live as u64) as usize;
        match rng.below(9) {
            0 => vends[i] = vends[i].wrapping_add(1),
            1 => vends[i] = vends[i].wrapping_sub(1),
            2 => rends[i] = rends[i].wrapping_add(rng.pick(&[1, 4096, 65_536])),
            3 => rends[i] = rends[i].wrapping_sub(1),
            4 => kinds[i] = (kinds[i] & !7) | rng.pick(&[0u8, 1, 2, 3, 4, 5, 6, 7]),
            5 => kinds[i] ^= 0x80,
            6 => vheap_len = vheap_len.wrapping_add(rng.pick(&[1, u16::MAX])),
            7 => pairs[i] = (rng.pick(&[64, 65, 255]), rng.pick(&[0, 1, 64, 65])),
            _ => kinds[i] ^= 0x40,
        }
    }
    for i in 0..live {
        b[kinds_at(i)] = kinds[i];
    }
    let fits = |off: usize, w: usize| off + w * live <= PAGE_LEN;
    if fits(vend_off, 2) {
        for (i, &x) in vends.iter().enumerate() {
            w16(&mut b, vend_off + 2 * i, x);
        }
    }
    if with_rend && fits(rend_off, 4) {
        for (i, &x) in rends.iter().enumerate() {
            w32(&mut b, rend_off + 4 * i, x);
        }
    }
    if role == ValueRole::Index0 && fits(vheap_off, 2) {
        for (i, &(run, front)) in pairs.iter().enumerate() {
            b[vheap_off + 2 * i] = run;
            b[vheap_off + 2 * i + 1] = front;
        }
    }
    let p = ValueCheck {
        n: n as u16,
        vend_off: vend_off as u16,
        vheap_off: vheap_off as u16,
        vheap_len,
        rend_off: rend_off as u16,
        role,
    };
    (b, p)
}

fn roles(rng: &mut Rng) -> Vec<ValueRole> {
    let c = rng.pick(&[0u16, 1, 16, 100, 512, 2048, 3000, u16::MAX]);
    let o = rng.pick(&[0u16, 1, c / 2, c]);
    vec![
        ValueRole::Key {
            inline_max: c,
            old_inline_max: o,
        },
        ValueRole::Index0,
        ValueRole::IndexUpper,
    ]
}

#[test]
fn k17_value_rules_matches_scalar_and_oracle() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0017);
        let mut inputs = Vec::new();
        for n in 0..=257usize {
            for role in roles(&mut rng) {
                for case in 0..6 {
                    let with_rend = case % 2 == 1;
                    let edge = case == 4 || (n % 16 == 0 && case == 5);
                    let break_one = case >= 2 && rng.chance(2, 3);
                    let (b, p) = value_page(&mut rng, n, role, with_rend, edge, break_one);
                    let off = (n * 13 + case) % 64;
                    inputs.push((
                        format!(
                            "n {n} {role:?} rend {with_rend} edge {edge} broken {break_one} \
                             offset {off} {p:?}"
                        ),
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
            .filter(|(_, c)| page::value_rules(c.page.get(), &c.p).ok)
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

/// Every parameter edge: each column ending exactly at the payload end, one
/// byte past it, and the counts 0, 1, 256, 257.
#[test]
fn k17_parameter_edges() {
    let mut rng = Rng::new(0x0042_0170);
    let mut inputs = Vec::new();
    for n in [0usize, 1, 7, 8, 9, 15, 16, 17, 255, 256, 257] {
        for role in roles(&mut rng) {
            for d in [0usize, 1, 2] {
                let mut b = [0u8; PAGE_LEN];
                rng.fill(&mut b);
                for (vo, ro, ho) in [
                    ((PAYLOAD_END + d).saturating_sub(2 * n), 0, 0x100),
                    (0x100, (PAYLOAD_END + d).saturating_sub(4 * n), 0x100),
                    (0x100, 0, (PAYLOAD_END + d).saturating_sub(2 * n)),
                ] {
                    let p = ValueCheck {
                        n: n as u16,
                        vend_off: vo as u16,
                        vheap_off: ho as u16,
                        vheap_len: rng.below(1 << 16) as u16,
                        rend_off: ro as u16,
                        role,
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
