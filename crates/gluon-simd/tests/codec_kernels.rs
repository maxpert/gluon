//! Slice CB, part C3 (design 06 §3.1 "Kind codes 2 and 5", §3.2 rules F3,
//! F5 and F8, §8.3 C3, §I.8 amendments): the kernels K4
//! (`validate_groups`) and K17 (`value_rules`) accept kind 2
//! (`PackedValue`, inline in the value heap) and kind 5 (`PackedRun`, out
//! of line: in the group's run, or on an ILV table in the value stream; the
//! kernel sees only the `rend` steps either way) at every SIMD level.
//!
//! | Clause (slice CB, C3) | Test |
//! |---|---|
//! | scalar / NEON / SSE4.2 differential on kind-2 and kind-5 lanes (AVX2 and AVX-512 by review) | `k4_differential_with_kinds_2_and_5`, `k17_differential_with_kinds_2_and_5` |
//! | K4 rule 1 accepts codes 2 and 5 (codes 6 and 7 and bit 6 still rejected) | `k4_accepts_kinds_2_and_5_at_every_lane`, `k4_still_rejects_codes_6_7_and_bit_6` |
//! | An unused lane with kind 2 or 5 is rejected (F3, K4 rule 6) | `k4_rejects_kinds_2_and_5_on_an_unused_lane` |
//! | Step ranges (F5): kind 5 `rend` step in `2..=65,535`, kind 2 `vend` step in `2..=lim`; kind 2 has `rend` step 0, kind 5 `vend` step 0 | `k17_step_ranges_f5` |
//! | Rule 8 (F8): a kind 2 step above `lim` and a kind 5 step at or under it are rejected; `lim` is `O` for a `SAME_KEY` entry | `k17_class_rule_f8` |
//! | Flags: a kind 2 lane clears `ALL_PLAIN`, a kind 5 lane sets `HAS_RUN` | `k17_flags_of_packed_lanes` |
//! | Index pages take no packed kind | `k17_index_roles_reject_kinds_2_and_5` |
//!
//! **The oracles** ([`o_k4`], [`o_k17`]) are written from the documented
//! rules of `gluon_simd::page::validate_groups` and `value_rules` with
//! design 06 §3.1's changes: K4 rule 1 accepts codes `{0, 1, 2, 3, 4, 5}`;
//! K17 rule 2 takes a `rend` step in `1..=65,536` for code 4, in
//! `2..=65,535` for code 5 and 0 for every other code; K17 rule 3 gives
//! code 2 code 0's class rule plus F5's floor (`2 ≤ vlen ≤ lim`) and code 5
//! code 4's (`vlen = 0`, step above `lim`); `FLAG_HAS_RUN` when some code
//! is 4 or 5 (a page with a kind 5 entry has a `rend` column, which the
//! parser ties to `HAS_RUN`). `ValueSummary::all_run` on a page with kind 5
//! lanes is **not** settled by the spec ("every entry's code is 4" is its
//! documented meaning; design 06 §3.1 lists only the inline fast paths),
//! so the oracle does not pin it: every level must still equal the scalar
//! reference on it (see the slice report, ambiguity 1).
//!
//! Every failure message names its seed, `n`, the entry and the level.
//! Seeds: `GLUON_G2_SEED` replays one; otherwise `0..GLUON_G2_SEEDS`
//! (default per test), as `g2_util`.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-simd --release --test codec_kernels
//! ```

mod g2_util;

use g2_util::{GROUP, GROUPS, Rng, kinds_at, levels, seeds, synth};
use gluon_simd::page::{
    self, FLAG_ALL_PLAIN, FLAG_HAS_LARGE, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS,
    GroupCheck, PAGE_LEN, PAYLOAD_END, ValueCheck, ValueRole, ValueSummary,
};

/// The spec's numbers, written out so a changed constant fails here too.
const INLINE_LIMIT: u32 = 2048;
const RUN_VALUE_MAX: u32 = 65_536;
const MAX_RUN_BYTES: u32 = 262_144;
/// F5: a kind 5 step is at most 65,535 (a packed value is smaller than its
/// raw length, which is at most 65,536).
const PACKED_RUN_MAX: u32 = 65_535;
/// F5: the floor of a packed step (a varint byte and at least one block
/// byte; the decode rejects anything under 10, F6).
const PACKED_MIN: u32 = 2;

/// Where the K17 pages here put their columns: after the groups of 256
/// entries (`0x80 + 16 × 128 = 0x880`).
const VEND_AT: usize = 0x880;
const REND_AT: usize = VEND_AT + 2 * 256;
/// An index level 0 page's value heap (the index tests use at most 64
/// entries; a key page's heap is never read by K17).
const VHEAP_AT: usize = REND_AT + 4 * 256;
const _: () = assert!(VHEAP_AT + 2 * 64 <= PAYLOAD_END);

// ───────────────────────────── oracles ─────────────────────────────

/// K4 with design 06 §3.1's rule 1: `k & 7 ∈ {0..=5}`, bit 6 clear, `hc ≤
/// 4`; every other rule as `g2_util::o_validate_groups` (which this slice
/// amends the same way).
fn o_k4(b: &[u8; PAGE_LEN], p: &GroupCheck) -> bool {
    g2_util::o_validate_groups(b, p)
}

fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// K17 from its documented rules with design 06 §3.1 and §3.2 (F5, F8):
/// see the module doc. `all_run` is returned as the scalar reference's, so
/// a comparison against this oracle does not pin it.
fn o_k17(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    let n = usize::from(p.n);
    if n == 0 || n > 256 || usize::from(p.vend_off) + 2 * n > PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    if p.rend_off != 0 && usize::from(p.rend_off) + 4 * n > PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    if p.role == ValueRole::Index0 && usize::from(p.vheap_off) + 2 * n > PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    let (c, o) = match p.role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => (
            u32::from(inline_max).min(INLINE_LIMIT),
            u32::from(old_inline_max).min(INLINE_LIMIT),
        ),
        _ => (0, 0),
    };
    let vend = |i: usize| -> u32 {
        if p.vend_off == 0 {
            0
        } else {
            u32::from(rd16(page, usize::from(p.vend_off) + 2 * i))
        }
    };
    let mut out = ValueSummary {
        ok: true,
        flags: FLAG_UNIQUE_KEYS | FLAG_ALL_PLAIN,
        all_run: page::value_rules(page, p).all_run,
        run_len: 0,
        large: [0; 4],
    };
    let (mut vprev, mut rprev) = (0u32, 0u32);
    for i in 0..n {
        let k = page[kinds_at(i)];
        let code = k & 7;
        let same = k & 0x80 != 0;
        let v = vend(i);
        let mut ok = vprev <= v && v <= u32::from(p.vheap_len);
        let vlen = v.wrapping_sub(vprev);
        let step = if p.rend_off != 0 {
            let r = rd32(page, usize::from(p.rend_off) + 4 * i);
            let step = r.wrapping_sub(rprev);
            ok &= rprev <= r && r <= MAX_RUN_BYTES;
            ok &= match code {
                4 => (1..=RUN_VALUE_MAX).contains(&step),
                5 => (PACKED_MIN..=PACKED_RUN_MAX).contains(&step),
                _ => step == 0,
            };
            rprev = r;
            out.run_len = r;
            step
        } else {
            0
        };
        ok &= match p.role {
            ValueRole::Key { .. } => {
                let lim = if same { o } else { c };
                match code {
                    0 => vlen <= lim,
                    1 => vlen == 0,
                    2 => (PACKED_MIN..=lim).contains(&vlen),
                    3 => vlen == 16,
                    4 | 5 => vlen == 0 && step > lim,
                    _ => false,
                }
            }
            ValueRole::Index0 => {
                let at = usize::from(p.vheap_off) + 2 * i;
                let (run, front) = (page[at], page[at + 1]);
                code == 0 && v as usize == 2 * (i + 1) && run <= 64 && (1..=64).contains(&front)
            }
            ValueRole::IndexUpper => code == 0 && v == 0,
        };
        out.ok &= ok;
        if i > 0 && same {
            out.flags &= !FLAG_UNIQUE_KEYS;
        }
        if k & 0x3F != 0 {
            out.flags &= !FLAG_ALL_PLAIN;
        }
        match code {
            1 => out.flags |= FLAG_HAS_TOMBSTONE,
            3 => {
                out.flags |= FLAG_HAS_LARGE;
                out.large[i / 64] |= 1 << (i % 64);
            }
            4 | 5 => out.flags |= FLAG_HAS_RUN,
            _ => {}
        }
        vprev = v;
    }
    out.ok &= vprev == u32::from(p.vheap_len);
    out
}

/// The scalar reference against the oracle, then every level against the
/// scalar reference (all fields, `all_run` included). Returns the verdict.
#[track_caller]
fn k17_case(page: &[u8; PAGE_LEN], p: &ValueCheck, what: &dyn Fn() -> String) -> ValueSummary {
    let want = o_k17(page, p);
    let scalar = page::value_rules(page, p);
    assert_eq!(
        scalar,
        want,
        "{}: scalar K17 against the spec oracle (codes 2 and 5 of design 06 §3.1)",
        what()
    );
    for k in levels() {
        assert_eq!(
            k.value_rules(page, p),
            scalar,
            "{}: level {} against scalar K17",
            what(),
            k.level()
        );
    }
    want
}

#[track_caller]
fn k4_case(page: &[u8; PAGE_LEN], p: &GroupCheck, what: &dyn Fn() -> String) -> bool {
    let want = o_k4(page, p);
    assert_eq!(
        page::validate_groups(page, p),
        want,
        "{}: scalar K4 against the spec oracle (codes 2 and 5 of design 06 §3.1)",
        what()
    );
    for k in levels() {
        assert_eq!(
            k.validate_groups(page, p),
            want,
            "{}: level {} against the spec oracle",
            what(),
            k.level()
        );
    }
    want
}

// ───────────────────────────── K17 pages ─────────────────────────────

/// One entry of a K17 page: its code, `SAME_KEY`, head-count field, value
/// heap slot length and `rend` step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct E {
    code: u8,
    same: bool,
    hc: u8,
    vlen: u32,
    step: u32,
}

impl E {
    fn new(code: u8, vlen: u32, step: u32) -> E {
        E {
            code,
            same: false,
            hc: 0,
            vlen,
            step,
        }
    }
}

/// A key page's value columns from `es` (`vend` at [`VEND_AT`], `rend` at
/// [`REND_AT`] when `with_rend`), every other byte `noise`.
fn k17_page(es: &[E], role: ValueRole, with_rend: bool, noise: u8) -> ([u8; PAGE_LEN], ValueCheck) {
    let mut b = [noise; PAGE_LEN];
    let n = es.len();
    assert!((1..=256).contains(&n), "test bug: n {n}");
    let (mut v, mut r) = (0u32, 0u32);
    for (i, e) in es.iter().enumerate() {
        b[kinds_at(i)] = e.code | (e.hc << 3) | if e.same { 0x80 } else { 0 };
        v = v.wrapping_add(e.vlen);
        r = r.wrapping_add(e.step);
        b[VEND_AT + 2 * i..VEND_AT + 2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes());
        b[REND_AT + 4 * i..REND_AT + 4 * i + 4].copy_from_slice(&r.to_le_bytes());
    }
    // Unused lanes: K17 reads only n entries; their kinds stay noise.
    let check = ValueCheck {
        n: n as u16,
        vend_off: VEND_AT as u16,
        vheap_off: VHEAP_AT as u16,
        vheap_len: v as u16,
        rend_off: if with_rend { REND_AT as u16 } else { 0 },
        role,
    };
    (b, check)
}

fn key(c: u16, o: u16) -> ValueRole {
    ValueRole::Key {
        inline_max: c,
        old_inline_max: o,
    }
}

/// A valid entry of a random code in `codes` under `(c, o)`, taking run
/// bytes from `budget`. Falls back to a tombstone when nothing else fits.
fn valid_entry(rng: &mut Rng, codes: &[u8], c: u32, o: u32, same: bool, budget: &mut u32) -> E {
    let lim = if same { o } else { c };
    for _ in 0..8 {
        let code = rng.pick(codes);
        let hc = rng.below(5) as u8;
        let mk = |vlen: u32, step: u32| E {
            code,
            same,
            hc,
            vlen,
            step,
        };
        let pick_len = |rng: &mut Rng, lo: u32, hi: u32| -> u32 {
            // The bounds themselves now and then.
            match rng.below(4) {
                0 => lo,
                1 => hi,
                _ => lo + rng.below(u64::from(hi - lo + 1)) as u32,
            }
        };
        match code {
            0 => return mk(pick_len(rng, 0, lim.min(300)), 0),
            1 => return mk(0, 0),
            2 if lim >= PACKED_MIN => return mk(pick_len(rng, PACKED_MIN, lim.min(300)), 0),
            3 => return mk(16, 0),
            4 | 5 => {
                let lo = (lim + 1).max(if code == 5 { PACKED_MIN } else { 1 });
                let hi = if code == 5 {
                    PACKED_RUN_MAX
                } else {
                    RUN_VALUE_MAX
                };
                let hi = hi.min(lo + 3000).min(*budget);
                if hi < lo {
                    continue;
                }
                // The exact caps, rarely (they cost a quarter of a group).
                let step = if rng.chance(1, 40) && *budget >= RUN_VALUE_MAX {
                    if code == 5 {
                        PACKED_RUN_MAX
                    } else {
                        RUN_VALUE_MAX
                    }
                } else {
                    pick_len(rng, lo, hi)
                };
                *budget -= step;
                return mk(0, step);
            }
            _ => {}
        }
    }
    E {
        code: 1,
        same,
        hc: 0,
        vlen: 0,
        step: 0,
    }
}

/// A valid page of `n` entries over `codes` under `(c, o)`.
fn valid_page(rng: &mut Rng, n: usize, codes: &[u8], c: u32, o: u32) -> Vec<E> {
    let mut budget = MAX_RUN_BYTES;
    (0..n)
        .map(|i| {
            let same = i > 0 && rng.chance(1, 5);
            valid_entry(rng, codes, c, o, same, &mut budget)
        })
        .collect()
}

/// The `(C, O)` pairs the K17 tests run under: 0, small, the default 512,
/// 1,024 with `O`, the 2,048 limit, and one above it (clamped to 2,048).
const CUTOFFS: [(u16, u16); 6] = [
    (0, 0),
    (5, 2),
    (512, 0),
    (1024, 512),
    (2048, 2048),
    (4000, 100),
];

/// Entry counts: one, group edges, a 4- and 8-lane `u32` edge, full.
const NS: [usize; 10] = [1, 2, 15, 16, 17, 31, 32, 33, 129, 256];

/// Entry positions a targeted case puts its entry at, for `n` entries.
fn positions(n: usize) -> Vec<usize> {
    let mut p: Vec<usize> = [
        0usize, 1, 3, 4, 7, 8, 14, 15, 16, 17, 31, 32, 63, 64, 127, 128,
    ]
    .into_iter()
    .filter(|&i| i < n)
    .collect();
    p.push(n - 1);
    p.sort_unstable();
    p.dedup();
    p
}

// ───────────────────────────── K4 ─────────────────────────────

#[test]
fn k4_accepts_kinds_2_and_5_at_every_lane() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0xCB03_0001);
        for n in NS {
            let s = synth(&mut rng, n, 0);
            for i in positions(n) {
                for code in [2u8, 5] {
                    let mut b = s.page;
                    b[kinds_at(i)] = (b[kinds_at(i)] & !7) | code;
                    let what = || format!("seed {seed} n {n}: entry {i} kind {code}");
                    assert!(k4_case(&b, &s.check, &what), "{}: must be accepted", what());
                }
            }
            // Every entry packed, both codes, with SAME_KEY and head counts
            // kept: the whole vector of kinds, no other code.
            for code in [2u8, 5] {
                let mut b = s.page;
                for i in 0..n {
                    b[kinds_at(i)] = (b[kinds_at(i)] & !7) | code;
                }
                let what = || format!("seed {seed} n {n}: every entry kind {code}");
                assert!(k4_case(&b, &s.check, &what), "{}: must be accepted", what());
            }
        }
    }
}

#[test]
fn k4_still_rejects_codes_6_7_and_bit_6() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0xCB03_0002);
        for n in NS {
            let s = synth(&mut rng, n, 0);
            for i in positions(n) {
                for (what_k, f) in [
                    ("code 6", 6u8),
                    ("code 7", 7),
                    ("code 2 with bit 6", 2 | 0x40),
                    ("code 5 with bit 6", 5 | 0x40),
                ] {
                    let mut b = s.page;
                    let keep = b[kinds_at(i)] & 0xB8;
                    b[kinds_at(i)] = keep | f;
                    let what = || format!("seed {seed} n {n}: entry {i} {what_k}");
                    assert!(!k4_case(&b, &s.check, &what), "{}: must fail", what());
                }
            }
        }
    }
}

#[test]
fn k4_rejects_kinds_2_and_5_on_an_unused_lane() {
    // F3 (K4 rule 6): an unused lane's kinds byte is 0, so a packed kind
    // there is rejected even when every used lane is packed.
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0xCB03_0003);
        for n in [1usize, 2, 15, 17, 31, 33, 100, 255] {
            let s = synth(&mut rng, n, 0);
            let g = n.div_ceil(16);
            for lane in n..16 * g {
                for code in [2u8, 5, 2 | 0x80, 5 | 0x18] {
                    let mut b = s.page;
                    // Used lanes packed too, so only the unused lane is wrong.
                    for i in 0..n {
                        b[kinds_at(i)] = (b[kinds_at(i)] & !7) | 2;
                    }
                    b[kinds_at(lane)] = code;
                    let what =
                        || format!("seed {seed} n {n}: unused lane {lane} kinds {code:#04x}");
                    assert!(!k4_case(&b, &s.check, &what), "{}: must fail", what());
                }
            }
        }
    }
}

#[test]
fn k4_differential_with_kinds_2_and_5() {
    // Random kinds bytes (every code 0-7, bit 6, SAME_KEY, head counts) on
    // valid column regions of every shape: scalar = oracle = every level.
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for seed in seeds(2) {
        let mut rng = Rng::new(seed ^ 0xCB03_0004);
        for (n, w) in g2_util::k4_shapes() {
            let s = synth(&mut rng, n, w);
            for m in 0..24 {
                let mut b = s.page;
                let k = rng.below(n as u64 + 1) as usize;
                for _ in 0..k {
                    let i = rng.below(n as u64) as usize;
                    let at = kinds_at(i);
                    b[at] = match rng.below(6) {
                        0 => (b[at] & !7) | rng.pick(&[2u8, 5]),
                        1 => (b[at] & !7) | rng.below(8) as u8,
                        2 => b[at] ^ 0x40,
                        3 => (b[at] & !7) | 5,
                        4 => (b[at] & !7) | 2,
                        _ => rng.next_u64() as u8,
                    };
                }
                let what = || format!("seed {seed} n {n} seq_w {w} mutation {m} ({k} kinds)");
                if k4_case(&b, &s.check, &what) {
                    accepted += 1;
                } else {
                    rejected += 1;
                }
            }
            // An unused group lane, after the last entry, at the edge.
            if n % 16 != 0 {
                let mut b = s.page;
                b[kinds_at(n)] = 5;
                let what = || format!("seed {seed} n {n} seq_w {w}: lane {n} kind 5");
                assert!(!k4_case(&b, &s.check, &what), "{}: must fail", what());
            }
        }
    }
    assert!(
        accepted > 0 && rejected > 0,
        "test bug: one-sided ({accepted} accepted, {rejected} rejected)"
    );
}

// ───────────────────────────── K17 ─────────────────────────────

#[test]
fn k17_differential_with_kinds_2_and_5() {
    let codes_all: [u8; 6] = [0, 1, 2, 3, 4, 5];
    let mut accepted = 0usize;
    let mut rejected = 0usize;
    for seed in seeds(2) {
        let mut rng = Rng::new(seed ^ 0xCB03_0005);
        for (c, o) in CUTOFFS {
            let role = key(c, o);
            let (cc, oo) = (u32::from(c).min(2048), u32::from(o).min(2048));
            for n in NS {
                let sets: [&[u8]; 6] = [&codes_all, &[2, 5], &[2], &[5], &[0, 2], &[4, 5]];
                for codes in sets {
                    let es = valid_page(&mut rng, n, codes, cc, oo);
                    let with_rend = es.iter().any(|e| matches!(e.code, 4 | 5));
                    let noise = rng.below(256) as u8;
                    let (b, p) = k17_page(&es, role, with_rend, noise);
                    let what =
                        || format!("seed {seed} (C, O) = ({c}, {o}) n {n} codes {codes:?}: valid");
                    let got = k17_case(&b, &p, &what);
                    assert!(got.ok, "{}: a valid page must be accepted", what());
                    accepted += 1;
                    // One random change: a code swap, a length off by one or
                    // to a bound, a step moved, a SAME_KEY flip.
                    for m in 0..6 {
                        let mut es2 = es.clone();
                        let i = rng.below(n as u64) as usize;
                        let e = &mut es2[i];
                        match rng.below(7) {
                            0 => e.code = rng.below(8) as u8,
                            1 => e.vlen = e.vlen.wrapping_add(1),
                            2 => e.vlen = e.vlen.wrapping_sub(1),
                            3 => e.step = e.step.wrapping_add(1),
                            4 => e.step = e.step.wrapping_sub(1),
                            5 => e.same = !e.same && i > 0,
                            _ => {
                                e.step = rng.pick(&[0u32, 1, 2, cc, cc + 1, 65_535, 65_536]);
                                e.vlen = rng.pick(&[0u32, 1, 2, cc, cc + 1, oo, oo + 1]);
                            }
                        }
                        let with_rend2 = with_rend || rng.chance(1, 3);
                        let (b, p) = k17_page(&es2, role, with_rend2, noise);
                        let what = || {
                            format!(
                                "seed {seed} (C, O) = ({c}, {o}) n {n} codes {codes:?}: \
                                 change {m} at entry {i}: {:?}",
                                es2[i]
                            )
                        };
                        if k17_case(&b, &p, &what).ok {
                            accepted += 1;
                        } else {
                            rejected += 1;
                        }
                    }
                }
            }
        }
    }
    assert!(
        accepted > 0 && rejected > 0,
        "test bug: one-sided ({accepted} accepted, {rejected} rejected)"
    );
}

/// A page of `n` plain entries (code 0, `vlen` 1, so `lim` ≥ 1 is needed)
/// or tombstones, with `target` at entry `i`.
fn with_target(n: usize, i: usize, target: E, filler: E) -> Vec<E> {
    (0..n)
        .map(|j| if j == i { target } else { filler })
        .collect()
}

/// Checks `target` at every position of every count, under `role`: the
/// oracle must give `want`, the scalar the oracle, every level the scalar.
#[track_caller]
fn targeted(role: ValueRole, target: E, with_rend: bool, want: bool, what: &str) {
    let filler = E::new(1, 0, 0);
    for n in NS {
        for i in positions(n) {
            let es = with_target(n, i, target, filler);
            for noise in [0x00u8, 0xFF] {
                let (b, p) = k17_page(&es, role, with_rend, noise);
                let ctx = || format!("{what}: {role:?} n {n} entry {i} noise {noise:#04x}");
                assert_eq!(
                    o_k17(&b, &p).ok,
                    want,
                    "test bug: {}: the oracle's verdict",
                    ctx()
                );
                let got = k17_case(&b, &p, &ctx);
                assert_eq!(got.ok, want, "{}", ctx());
            }
        }
    }
}

#[test]
fn k17_step_ranges_f5() {
    let role = key(512, 0);
    // Kind 5: the rend step in 2..=65,535 (and above lim = 512).
    targeted(role, E::new(5, 0, 513), true, true, "kind 5 step 513");
    targeted(role, E::new(5, 0, 65_535), true, true, "kind 5 step 65,535");
    targeted(
        role,
        E::new(5, 0, 65_536),
        true,
        false,
        "kind 5 step 65,536",
    );
    targeted(role, E::new(5, 0, 0), true, false, "kind 5 step 0");
    // At C = 0 (every value out of line), the floor of 2 decides.
    let c0 = key(0, 0);
    targeted(c0, E::new(5, 0, 2), true, true, "kind 5 step 2 at C = 0");
    targeted(c0, E::new(5, 0, 1), true, false, "kind 5 step 1 at C = 0");
    targeted(
        c0,
        E::new(4, 0, 1),
        true,
        true,
        "kind 4 step 1 at C = 0 (unchanged)",
    );
    // A kind 5 entry needs the rend column.
    targeted(role, E::new(5, 0, 600), false, false, "kind 5 without rend");
    // A kind 5 entry has no value-heap slot.
    targeted(
        role,
        E::new(5, 2, 600),
        true,
        false,
        "kind 5 with vend step 2",
    );
    // Kind 2: the vend step in 2..=lim, and no run bytes.
    targeted(role, E::new(2, 2, 0), false, true, "kind 2 vend step 2");
    targeted(
        role,
        E::new(2, 512, 0),
        false,
        true,
        "kind 2 vend step 512 = C",
    );
    targeted(role, E::new(2, 1, 0), false, false, "kind 2 vend step 1");
    targeted(role, E::new(2, 0, 0), false, false, "kind 2 vend step 0");
    targeted(
        role,
        E::new(2, 100, 0),
        true,
        true,
        "kind 2 with a rend column, step 0",
    );
    targeted(
        role,
        E::new(2, 100, 1),
        true,
        false,
        "kind 2 with rend step 1",
    );
    targeted(
        role,
        E::new(2, 100, 600),
        true,
        false,
        "kind 2 with rend step 600",
    );
}

#[test]
fn k17_class_rule_f8() {
    // Rule 8: the class follows the stored length (steps are stored
    // lengths). Kind 2 at or under lim, kind 5 above it.
    for (c, o) in [
        (512u16, 0u16),
        (1024, 300),
        (2048, 2048),
        (3000, 2500),
        (2, 2),
    ] {
        let role = key(c, o);
        let (cl, ol) = (u32::from(c).min(2048), u32::from(o).min(2048));
        if cl >= 2 {
            targeted(role, E::new(2, cl, 0), false, true, "kind 2 at C");
        }
        targeted(role, E::new(2, cl + 1, 0), false, false, "kind 2 at C + 1");
        targeted(role, E::new(5, 0, cl), true, false, "kind 5 at C");
        targeted(role, E::new(5, 0, cl + 1), true, true, "kind 5 at C + 1");
        // SAME_KEY: lim is O. Entry 0 is never SAME_KEY on these pages, so
        // the target goes after a plain entry.
        for n in [2usize, 16, 17, 256] {
            for i in [1usize, 15, 16, n - 1] {
                if i >= n {
                    continue;
                }
                for (e, want, what) in [
                    (
                        E {
                            same: true,
                            ..E::new(2, ol.max(2), 0)
                        },
                        ol >= 2,
                        "SAME_KEY kind 2 at max(O, 2)",
                    ),
                    (
                        E {
                            same: true,
                            ..E::new(2, ol + 1, 0)
                        },
                        false,
                        "SAME_KEY kind 2 at O + 1",
                    ),
                    (
                        E {
                            same: true,
                            ..E::new(5, 0, ol.max(1))
                        },
                        false,
                        "SAME_KEY kind 5 at max(O, 1)",
                    ),
                    (
                        E {
                            same: true,
                            ..E::new(5, 0, ol + 1)
                        },
                        ol + 1 >= PACKED_MIN,
                        "SAME_KEY kind 5 at O + 1",
                    ),
                ] {
                    let es = with_target(n, i, e, E::new(1, 0, 0));
                    let with_rend = e.code == 5;
                    let (b, p) = k17_page(&es, role, with_rend, 0x5A);
                    let ctx = || format!("(C, O) = ({c}, {o}) n {n} entry {i}: {what}");
                    assert_eq!(o_k17(&b, &p).ok, want, "test bug: {}", ctx());
                    assert_eq!(k17_case(&b, &p, &ctx).ok, want, "{}", ctx());
                }
            }
        }
    }
}

#[test]
fn k17_flags_of_packed_lanes() {
    let role = key(1024, 0);
    for n in NS {
        for i in positions(n) {
            // A page of plain entries (code 0, hc 0, vlen 3) but one kind 2
            // lane with hc 0: ALL_PLAIN is clear (the inline fast path must
            // not take a packed lane), and the page is valid.
            let es = with_target(n, i, E::new(2, 40, 0), E::new(0, 3, 0));
            let (b, p) = k17_page(&es, role, false, 0x11);
            let ctx = || format!("n {n}: kind 2 at entry {i}");
            let s = k17_case(&b, &p, &ctx);
            assert!(s.ok, "{}: valid", ctx());
            assert_eq!(
                s.flags & FLAG_ALL_PLAIN,
                0,
                "{}: ALL_PLAIN with a kind 2 lane",
                ctx()
            );
            assert_eq!(s.flags & FLAG_HAS_RUN, 0, "{}: HAS_RUN", ctx());
            // One kind 5 lane among plain ones: HAS_RUN, run_len its step.
            let es = with_target(n, i, E::new(5, 0, 1500), E::new(0, 3, 0));
            let (b, p) = k17_page(&es, role, true, 0x22);
            let ctx = || format!("n {n}: kind 5 at entry {i}");
            let s = k17_case(&b, &p, &ctx);
            assert!(s.ok, "{}: valid", ctx());
            assert_ne!(s.flags & FLAG_HAS_RUN, 0, "{}: HAS_RUN", ctx());
            assert_eq!(s.flags & FLAG_ALL_PLAIN, 0, "{}: ALL_PLAIN", ctx());
            assert_eq!(s.run_len, 1500, "{}: run_len", ctx());
            assert_eq!(s.large, [0; 4], "{}: large", ctx());
        }
    }
    // Every entry plain (code 0, hc 0): ALL_PLAIN, as before the slice.
    let es = vec![E::new(0, 3, 0); 40];
    let (b, p) = k17_page(&es, role, false, 0);
    let s = k17_case(&b, &p, &|| "all plain".into());
    assert!(s.ok && s.flags & FLAG_ALL_PLAIN != 0, "all plain: {s:?}");
}

/// Index pages hold no packed value: a kind 2 or 5 lane fails K17 under
/// both index roles. The whole summary is compared with the oracle, so
/// this is red at the red commit for kind 5 (today's scalar does not
/// derive `HAS_RUN` from code 5; C3 does, whatever the role).
#[test]
fn k17_index_roles_reject_kinds_2_and_5() {
    for n in [1usize, 16, 17, 64] {
        for i in positions(n) {
            for code in [2u8, 5] {
                // Index level 0: every value is [run, front], vend = 2(i+1).
                let mut es: Vec<E> = (0..n).map(|_| E::new(0, 2, 0)).collect();
                es[i].code = code;
                let (mut b, p) = k17_page(&es, ValueRole::Index0, false, 0);
                for j in 0..n {
                    b[VHEAP_AT + 2 * j] = 1;
                    b[VHEAP_AT + 2 * j + 1] = 1;
                }
                let ctx = || format!("Index0 n {n}: entry {i} kind {code}");
                assert!(!k17_case(&b, &p, &ctx).ok, "{}: must fail", ctx());
                let es: Vec<E> = (0..n)
                    .map(|j| E::new(if j == i { code } else { 0 }, 0, 0))
                    .collect();
                let (b, p) = k17_page(&es, ValueRole::IndexUpper, false, 0);
                let ctx = || format!("IndexUpper n {n}: entry {i} kind {code}");
                assert!(!k17_case(&b, &p, &ctx).ok, "{}: must fail", ctx());
            }
        }
    }
}

#[test]
fn the_page_helpers_place_columns_where_k17_reads_them() {
    // Green at the red commit: a test-bug guard on today's codes.
    let es = vec![E::new(0, 5, 0), E::new(4, 0, 900), E::new(3, 16, 0)];
    let (b, p) = k17_page(&es, key(512, 0), true, 0xAB);
    let s = page::value_rules(&b, &p);
    assert!(s.ok, "test bug: {s:?}");
    assert_eq!(s.run_len, 900);
    assert_eq!(o_k17(&b, &p), s, "test bug: oracle on today's codes");
    assert_eq!(
        GROUPS + GROUP * 16,
        VEND_AT,
        "test bug: columns overlap the groups"
    );
}
