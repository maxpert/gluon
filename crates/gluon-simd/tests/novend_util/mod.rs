//! Slice 060 §3 and §4.4 (`the design notes`):
//! K17 (`value_rules`) on a page without a `vend` column.
//!
//! **The rule.** `ValueCheck::vend_off` = 0 means "no column, every `vend`
//! is 0" (a `NO_VEND` key page). The kernel must not read `page[0..2n]`,
//! which is the header, as the column; it reads zeros. Every other rule of
//! K17 is unchanged.
//!
//! The oracle here ([`spec_value_rules`]) is written from K17's documented
//! rules (`gluon_simd::page::value_rules`) with `vend[i]` = 0 when
//! `vend_off` is 0. The scalar reference must equal it, and every level
//! this CPU has must equal the scalar reference (SIMD changes speed, never
//! verdicts). The header bytes `page[0..512]` are random non-zero bytes
//! (the kinds lanes then written over them), so a kernel that reads them
//! as the column fails.
//!
//! Shared by `gluon-simd/tests/novend_kernels.rs` and, through `#[path]`,
//! by `gluon-storage/tests/seq0_canary.rs` (the `NoVendKernelReadsHeader`
//! canary). It depends on `gluon_simd` only.
//!
//! Seeds: `GLUON_NOVEND_SEEDS` (default 6), `GLUON_NOVEND_SEED=n` replays
//! one. Every failure names its seed, role and `n`.

#![allow(dead_code)]

use gluon_simd::page::{
    self, FLAG_ALL_PLAIN, FLAG_HAS_LARGE, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS,
    PAGE_LEN, ValueCheck, ValueRole, ValueSummary,
};
use gluon_simd::{Kernels, SimdLevel};

/// The entry counts §4.4 names.
pub const NS: [usize; 6] = [1, 15, 16, 17, 255, 256];

/// Where the `rend` column goes (after the groups of 256 entries).
const REND_AT: usize = 0x880;
/// Where an index level 0 page's value heap goes (after `rend`).
const VHEAP_AT: usize = REND_AT + 4 * 256;

pub fn seeds() -> Vec<u64> {
    if let Some(s) = std::env::var("GLUON_NOVEND_SEED")
        .ok()
        .and_then(|s| s.trim().parse().ok())
    {
        return vec![s];
    }
    let n = std::env::var("GLUON_NOVEND_SEEDS")
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(6u64);
    (0..n).collect()
}

/// splitmix64.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x060_0060_0060)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// A random non-zero byte.
    pub fn nz(&mut self) -> u8 {
        1 + self.below(255) as u8
    }
}

/// Offset of entry `i`'s `kinds` byte (design 04 §1.3).
pub fn kinds_at(i: usize) -> usize {
    0x80 + 128 * (i / 16) + 0x70 + i % 16
}

fn rd16(p: &[u8; PAGE_LEN], at: usize) -> u16 {
    u16::from_le_bytes([p[at], p[at + 1]])
}

fn rd32(p: &[u8; PAGE_LEN], at: usize) -> u32 {
    u32::from_le_bytes([p[at], p[at + 1], p[at + 2], p[at + 3]])
}

/// Every level this CPU has, scalar first.
pub fn levels() -> Vec<&'static Kernels> {
    SimdLevel::available()
        .into_iter()
        .map(|l| Kernels::for_level(l).unwrap_or_else(|e| panic!("level {l}: {e}")))
        .collect()
}

/// K17 from its documented rules, with `vend[i]` = 0 when `vend_off` is 0
/// (slice 060). The parameter checks are the kernel's.
pub fn spec_value_rules(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
    let n = usize::from(p.n);
    if n == 0 || n > 256 || usize::from(p.vend_off) + 2 * n > page::PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    if p.rend_off != 0 && usize::from(p.rend_off) + 4 * n > page::PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    if p.role == ValueRole::Index0 && usize::from(p.vheap_off) + 2 * n > page::PAYLOAD_END {
        return ValueSummary::FAIL;
    }
    let (c, o) = match p.role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => (inline_max.min(2048), old_inline_max.min(2048)),
        _ => (0, 0),
    };
    let vend = |i: usize| -> u16 {
        if p.vend_off == 0 {
            0
        } else {
            rd16(page, usize::from(p.vend_off) + 2 * i)
        }
    };
    let mut out = ValueSummary {
        ok: true,
        flags: FLAG_UNIQUE_KEYS | FLAG_ALL_PLAIN,
        all_run: true,
        run_len: 0,
        large: [0; 4],
    };
    let (mut vprev, mut rprev) = (0u16, 0u32);
    for i in 0..n {
        let k = page[kinds_at(i)];
        let code = k & 7;
        let same = k & 0x80 != 0;
        let v = vend(i);
        let mut ok = vprev <= v && v <= p.vheap_len;
        let vlen = v.wrapping_sub(vprev);
        let step = if p.rend_off != 0 {
            let r = rd32(page, usize::from(p.rend_off) + 4 * i);
            let step = r.wrapping_sub(rprev);
            ok &= rprev <= r && r <= 64 * PAGE_LEN as u32;
            // Slice CB (C3, design 06 §3.1 and F5): a kind 5 step is in
            // `2..=65,535`.
            ok &= match code {
                4 => (1..=65_536).contains(&step),
                5 => (2..=65_535).contains(&step),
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
                    // Slice CB (C3): code 2 takes code 0's rule with F5's
                    // floor of 2, code 5 takes code 4's.
                    2 => (2..=lim).contains(&vlen),
                    3 => vlen == 16,
                    4 | 5 => vlen == 0 && step > u32::from(lim),
                    _ => false,
                }
            }
            ValueRole::Index0 => {
                let at = usize::from(p.vheap_off) + 2 * i;
                let (run, front) = (page[at], page[at + 1]);
                code == 0 && usize::from(v) == 2 * (i + 1) && run <= 64 && (1..=64).contains(&front)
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
        // Slice CB: a kind 5 entry is a run too (`code & 6 == 4`).
        out.all_run &= code & 6 == 4;
        vprev = v;
    }
    out.ok &= vprev == p.vheap_len;
    out
}

/// One input: a page with no `vend` column, its parameters, and how it
/// was made (for messages).
pub struct Case {
    pub what: String,
    pub page: Box<[u8; PAGE_LEN]>,
    pub check: ValueCheck,
}

/// The roles §4.4 covers: key pages at several `(C, O)`, index level 0,
/// index above level 0.
pub fn roles() -> Vec<ValueRole> {
    vec![
        ValueRole::Key {
            inline_max: 0,
            old_inline_max: 0,
        },
        ValueRole::Key {
            inline_max: 512,
            old_inline_max: 0,
        },
        ValueRole::Key {
            inline_max: 2048,
            old_inline_max: 2048,
        },
        ValueRole::Index0,
        ValueRole::IndexUpper,
    ]
}

/// A page of `n` entries for `role` with no `vend` column, header bytes
/// `0..512` random and non-zero. `valid` keeps every rule a page without
/// a column can keep (codes whose `vlen` is 0, `vheap_len` 0); otherwise
/// one rule is broken at random (a large code, `vheap_len` > 0, a bad
/// `rend` step).
pub fn case(rng: &mut Rng, seed: u64, role: ValueRole, n: usize, valid: bool) -> Case {
    let mut page = Box::new([0u8; PAGE_LEN]);
    for b in page[..512].iter_mut() {
        *b = rng.nz();
    }
    // Bytes past 512 that no column uses: noise as well.
    for b in page[512..REND_AT].iter_mut() {
        *b = rng.nz();
    }
    let lim = match role {
        ValueRole::Key { inline_max, .. } => u32::from(inline_max),
        _ => 0,
    };
    let mut codes = Vec::with_capacity(n);
    for i in 0..n {
        let code: u8 = match role {
            ValueRole::Key { .. } => match rng.below(3) {
                0 => 1,
                1 => 0,
                _ => 4,
            },
            _ => 0,
        };
        let same = matches!(role, ValueRole::Key { .. }) && i > 0 && rng.below(4) == 0;
        let head = (rng.below(5) as u8) << 3;
        page[kinds_at(i)] = code | head | if same { 0x80 } else { 0 };
        codes.push(code);
    }
    let has_run = codes.contains(&4);
    let mut r = 0u32;
    if has_run {
        for (i, &c) in codes.iter().enumerate() {
            if c == 4 {
                r += lim + 1 + rng.below(100) as u32;
            }
            let at = REND_AT + 4 * i;
            page[at..at + 4].copy_from_slice(&r.to_le_bytes());
        }
    }
    let mut check = ValueCheck {
        n: n as u16,
        vend_off: 0,
        vheap_off: VHEAP_AT as u16,
        vheap_len: 0,
        rend_off: if has_run { REND_AT as u16 } else { 0 },
        role,
    };
    if role == ValueRole::Index0 {
        for i in 0..n {
            page[VHEAP_AT + 2 * i] = rng.below(65) as u8;
            page[VHEAP_AT + 2 * i + 1] = 1 + rng.below(64) as u8;
        }
    }
    let mut what = format!("seed {seed}, {role:?}, n {n}");
    if !valid {
        match rng.below(3) {
            0 if matches!(role, ValueRole::Key { .. }) => {
                let i = rng.below(n as u64) as usize;
                page[kinds_at(i)] = (page[kinds_at(i)] & !7) | 3;
                if has_run {
                    // Keep rend's step 0 for it.
                    let prev = if i == 0 {
                        0
                    } else {
                        rd32(&page, REND_AT + 4 * (i - 1))
                    };
                    let after: Vec<u32> = (i..n).map(|j| rd32(&page, REND_AT + 4 * j)).collect();
                    let cut = after[0] - prev;
                    for (j, v) in (i..n).zip(after) {
                        let w = v - cut;
                        page[REND_AT + 4 * j..REND_AT + 4 * j + 4]
                            .copy_from_slice(&w.to_le_bytes());
                    }
                }
                what += &format!(", entry {i} LargeValue");
            }
            1 => {
                check.vheap_len = 1 + rng.below(64) as u16;
                what += &format!(", vheap_len {}", check.vheap_len);
            }
            _ => {
                if has_run {
                    let i = rng.below(n as u64) as usize;
                    let at = REND_AT + 4 * i;
                    let v = rd32(&page, at) ^ 0x40;
                    page[at..at + 4].copy_from_slice(&v.to_le_bytes());
                    what += &format!(", rend[{i}] broken");
                } else {
                    check.vheap_len = 2;
                    what += ", vheap_len 2";
                }
            }
        }
    } else {
        what += ", valid";
    }
    Case { what, page, check }
}

/// Every case of one seed: each role, each `n` of [`NS`], valid and broken.
pub fn cases(seed: u64) -> Vec<Case> {
    let mut rng = Rng::new(seed);
    let mut out = Vec::new();
    for role in roles() {
        for n in NS {
            out.push(case(&mut rng, seed, role, n, true));
            out.push(case(&mut rng, seed, role, n, false));
        }
    }
    out
}

/// The check `novend_kernels` runs (and the `NoVendKernelReadsHeader`
/// canary must fail): for every seed and case, the scalar reference equals
/// the spec oracle, and every level equals the scalar reference.
pub fn k17_without_a_column_matches_the_spec() {
    // Test-bug guard first, over every case (green before the slice): the
    // spec oracle on a page without a column equals today's scalar on its
    // twin with a zero column.
    for seed in seeds() {
        for c in cases(seed) {
            let (twin, with) = zero_column_twin(&c);
            assert_eq!(
                page::value_rules(&twin, &with),
                spec_value_rules(&c.page, &c.check),
                "test bug: {}: the oracle differs from scalar K17 over a zero column",
                c.what
            );
        }
    }
    let mut valid_ok = 0usize;
    for seed in seeds() {
        for c in cases(seed) {
            let want = spec_value_rules(&c.page, &c.check);
            let scalar = page::value_rules(&c.page, &c.check);
            assert_eq!(
                scalar, want,
                "{}: the scalar K17 differs from the spec (vend_off 0 = no column, every vend 0)",
                c.what
            );
            for k in levels() {
                let got = k.value_rules(&c.page, &c.check);
                assert_eq!(
                    got,
                    scalar,
                    "{}: level {} differs from scalar",
                    c.what,
                    k.level()
                );
            }
            if c.what.ends_with("valid") && !matches!(c.check.role, ValueRole::Index0) {
                assert!(
                    want.ok,
                    "test bug: {}: a valid case the spec rejects",
                    c.what
                );
                valid_ok += 1;
            }
        }
    }
    assert!(valid_ok > 0, "test bug: no accepted case");
}

/// The column absent (`vend_off` 0) and a zero column present give the
/// same summary, at every level: the column's absence changes no verdict.
pub fn absent_column_equals_a_zero_column() {
    for seed in seeds() {
        for c in cases(seed) {
            let (page, with) = zero_column_twin(&c);
            for k in levels() {
                assert_eq!(
                    k.value_rules(&page, &c.check),
                    k.value_rules(&page, &with),
                    "{}: level {}: absent column and zero column differ",
                    c.what,
                    k.level()
                );
            }
        }
    }
}

/// `c`'s page with a zero `vend` column at a free place, and the
/// parameters that name it.
fn zero_column_twin(c: &Case) -> (Box<[u8; PAGE_LEN]>, ValueCheck) {
    let n = usize::from(c.check.n);
    // Where no column of this case lies: `rend`'s place when the page has
    // no `rend`, else the index value heap's place (a key page has none).
    let col = if c.check.rend_off == 0 {
        REND_AT
    } else {
        assert_ne!(c.check.role, ValueRole::Index0, "test bug: index with rend");
        VHEAP_AT
    };
    assert!(
        col + 2 * n <= page::PAYLOAD_END,
        "test bug: no room for a column"
    );
    let mut page = c.page.clone();
    page[col..col + 2 * n].fill(0);
    (
        page,
        ValueCheck {
            vend_off: col as u16,
            ..c.check
        },
    )
}
