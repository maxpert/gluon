//! Slice 042 review gap: the two caps of K17 (`value_rules`) that the
//! random columns of `g42_verify_kernels.rs` never reach.
//!
//! - Rule 2's bound `rend[i] ≤ MAX_RUN_BYTES` (262,144): `rend` exactly at
//!   the cap (accept) and one above it (reject).
//! - Rule 2's run step `1..=RUN_VALUE_MAX` (65,536): a step of exactly
//!   65,536 (accept) and 65,537 (reject).
//!
//! Each boundary is placed at a set of entry positions (0, 15, 16, every
//! 4- and 8-lane `u32` edge up to 128, the middle and the last entry) for
//! every count `n` from 1 to 256, so it lands in every lane of a 16-lane
//! group, of an 8-lane half and of a 4-lane `u32` vector, with counts that
//! end mid-group. Every other entry is valid (plain, tombstone, large or
//! run, with garbage in the unused lanes and bytes), so the boundary is
//! the only thing that decides the verdict. Each case checks the scalar
//! reference against the expected verdict (and `run_len`), then every level
//! this CPU supports against the scalar reference.
//!
//! The `rend` cap is reachable only at entry 4 or later: `rend[−1] = 0` and
//! each step is at most 65,536, so `rend[i] ≤ 65,536 (i + 1)`, and a `rend`
//! of 262,144 or more at entries 0 to 3 also breaks the step cap.
//!
//! Seeds: `GLUON_G2_SEEDS` (default 1) or `GLUON_G2_SEED`, as `g2_util`.

mod g2_util;

use g2_util::{Rng, kinds_at, levels, seeds};
use gluon_simd::page::{
    self, MAX_RUN_BYTES, PAGE_LEN, PAYLOAD_END, RUN_VALUE_MAX, ValueCheck, ValueRole, ValueSummary,
};

/// The caps as design 04 §1.1 and §1.3 state them, written out so a
/// changed constant fails here too.
const CAP_RUN_BYTES: u32 = 262_144;
const CAP_STEP: u32 = 65_536;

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

/// The boundary a case puts at entry `t`.
#[derive(Debug, Clone, Copy)]
enum Target {
    /// Entry `t` is a run of this step.
    Step(u32),
    /// Entries `t − 4 ..= t` are runs that bring `rend[t]` to this value;
    /// every later entry has step 0.
    Rend(u32),
}

impl Target {
    /// The verdict the spec gives.
    fn ok(self) -> bool {
        match self {
            Target::Step(s) => (1..=CAP_STEP).contains(&s),
            Target::Rend(r) => r <= CAP_RUN_BYTES,
        }
    }
}

/// One entry of a planned page.
#[derive(Debug, Clone, Copy)]
struct Entry {
    kind: u8,
    vlen: u16,
    step: u32,
}

/// The largest `lim` any role here gives (`INLINE_LIMIT`).
const LIM_MAX: u32 = 2048;

/// The roles the cases run under; `inline_max` above 2048 is clamped.
const ROLES: [ValueRole; 4] = [
    ValueRole::Key {
        inline_max: 0,
        old_inline_max: 0,
    },
    ValueRole::Key {
        inline_max: 16,
        old_inline_max: 1,
    },
    ValueRole::Key {
        inline_max: 2048,
        old_inline_max: 0,
    },
    ValueRole::Key {
        inline_max: u16::MAX,
        old_inline_max: 100,
    },
];

/// `lim` of an entry under `role`.
fn lim_of(role: ValueRole, same: bool) -> u32 {
    match role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => u32::from(if same { old_inline_max } else { inline_max }).min(LIM_MAX),
        _ => 0,
    }
}

/// A valid filler entry: plain (`vlen ≤ lim`), tombstone, large reference
/// or, while `budget` allows, a run of a small step above `lim`. `run_ok`
/// false keeps the step 0.
fn filler(rng: &mut Rng, role: ValueRole, i: usize, run_ok: bool, budget: &mut u32) -> Entry {
    let same = i > 0 && rng.chance(1, 3);
    let lim = lim_of(role, same);
    // Bits 3 to 6 only feed the flags.
    let high = if rng.chance(1, 4) {
        (rng.below(16) as u8) << 3
    } else {
        0
    };
    let s = if same { 0x80 } else { 0 };
    let run_step = lim + 1 + rng.below(3) as u32;
    let code = match rng.below(4) {
        3 if run_ok && run_step <= *budget => 4,
        c => [0u8, 1, 3][c as usize % 3],
    };
    let (vlen, step) = match code {
        0 => (rng.below(u64::from(lim.min(40)) + 1) as u16, 0),
        3 => (16, 0),
        4 => {
            *budget -= run_step;
            (0, run_step)
        }
        _ => (0, 0),
    };
    Entry {
        kind: code | high | s,
        vlen,
        step,
    }
}

/// The entries of a page of `n` entries with `target` at entry `t`.
fn plan(rng: &mut Rng, n: usize, t: usize, role: ValueRole, target: Target) -> Vec<Entry> {
    let mut es = Vec::with_capacity(n);
    match target {
        Target::Step(s) => {
            // Fillers never bring `rend` near the cap.
            let mut budget = CAP_RUN_BYTES - CAP_STEP - 1;
            for i in 0..n {
                es.push(if i == t {
                    let same = i > 0 && rng.chance(1, 2);
                    Entry {
                        kind: 4 | if same { 0x80 } else { 0 },
                        vlen: 0,
                        step: s,
                    }
                } else {
                    filler(rng, role, i, true, &mut budget)
                });
            }
        }
        Target::Rend(r) => {
            assert!(t >= 4, "test bug: rend cap at entry {t}");
            // Fillers before the climb leave room for five steps in
            // `LIM_MAX + 1 ..= 65,536`.
            let mut budget = 100_000;
            for i in 0..t - 4 {
                es.push(filler(rng, role, i, true, &mut budget));
            }
            let before: u32 = es.iter().map(|e| e.step).sum();
            let left = r - before;
            assert!(
                (5 * (LIM_MAX + 1)..=5 * CAP_STEP).contains(&left),
                "test bug: climb of {left}"
            );
            for j in 0..5 {
                let step = left / 5 + u32::from(j < (left % 5) as usize);
                let same = t - 4 + j > 0 && rng.chance(1, 2);
                es.push(Entry {
                    kind: 4 | if same { 0x80 } else { 0 },
                    vlen: 0,
                    step,
                });
            }
            for i in t + 1..n {
                let mut none = 0;
                es.push(filler(rng, role, i, false, &mut none));
            }
        }
    }
    es
}

/// A page (garbage everywhere the entries do not reach) and its
/// parameters, with the columns after the groups at random alignments.
fn build(rng: &mut Rng, es: &[Entry], role: ValueRole) -> ([u8; PAGE_LEN], ValueCheck, u32) {
    let n = es.len();
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let groups_end = 0x80 + 128 * n.div_ceil(16);
    let vend_off = groups_end + rng.below(41) as usize;
    let rend_off = vend_off + 2 * n + rng.below(41) as usize;
    assert!(rend_off + 4 * n <= PAYLOAD_END, "test bug: layout");
    let (mut v, mut r) = (0u16, 0u32);
    for (i, e) in es.iter().enumerate() {
        v += e.vlen;
        r += e.step;
        b[kinds_at(i)] = e.kind;
        b[vend_off + 2 * i..][..2].copy_from_slice(&v.to_le_bytes());
        b[rend_off + 4 * i..][..4].copy_from_slice(&r.to_le_bytes());
    }
    let p = ValueCheck {
        n: n as u16,
        vend_off: vend_off as u16,
        vheap_off: rng.below(PAYLOAD_END as u64) as u16,
        vheap_len: v,
        rend_off: rend_off as u16,
        role,
    };
    (b, p, r)
}

/// Entry positions: 0, every 4-lane edge to 17, 31 to 33, 63, 64, 127,
/// 128, 255, the middle and the last.
fn positions(n: usize) -> Vec<usize> {
    let mut ts = vec![
        0,
        1,
        3,
        4,
        5,
        7,
        8,
        9,
        11,
        12,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        127,
        128,
        255,
        n / 2,
        n - 1,
    ];
    ts.retain(|&t| t < n);
    ts.sort_unstable();
    ts.dedup();
    ts
}

/// Checks one case: the scalar reference against the expected verdict and
/// `run_len`, then every level against the scalar reference.
#[track_caller]
fn check(what: &str, page: &[u8; PAGE_LEN], p: &ValueCheck, want_ok: bool, run_len: u32) {
    let want: ValueSummary = page::value_rules(page, p);
    assert_eq!(
        want.ok, want_ok,
        "{what}: the scalar reference's verdict ({want:?})"
    );
    assert_eq!(want.run_len, run_len, "{what}: the scalar run_len");
    for k in levels() {
        assert_eq!(
            k.value_rules(page, p),
            want,
            "{what}: level {} against the scalar reference",
            k.level()
        );
    }
}

/// Runs every `(n, t)` for each of `targets`; returns the case count.
fn run_cases(seed: u64, salt: u64, targets: &[Target], min_t: usize) -> usize {
    let mut rng = Rng::new(seed ^ salt);
    let mut cases = 0;
    for n in 1..=256usize {
        for t in positions(n) {
            if t < min_t {
                continue;
            }
            for &target in targets {
                let role = rng.pick(&ROLES);
                let es = plan(&mut rng, n, t, role, target);
                let (b, p, r) = build(&mut rng, &es, role);
                let off = (n * 7 + t) % 64;
                let placed = PlacedPage::new(&b, off);
                check(
                    &format!("seed {seed}: n {n} entry {t} {target:?} offset {off} {p:?}"),
                    placed.get(),
                    &p,
                    target.ok(),
                    r,
                );
                cases += 1;
            }
        }
    }
    cases
}

#[test]
fn k17_cap_constants() {
    assert_eq!(MAX_RUN_BYTES, CAP_RUN_BYTES);
    assert_eq!(RUN_VALUE_MAX, CAP_STEP);
}

/// A run step of exactly 65,536 passes; 65,537 fails, at every position.
#[test]
fn k17_run_step_cap_at_every_lane() {
    for seed in seeds(1) {
        let cases = run_cases(
            seed,
            0x0042_0C17_0001,
            &[Target::Step(CAP_STEP), Target::Step(CAP_STEP + 1)],
            0,
        );
        assert!(cases > 4000, "test bug: {cases} cases");
    }
}

/// `rend` exactly at 262,144 passes; 262,145 fails, at every position
/// from entry 4 (the first that can reach the cap with valid steps).
#[test]
fn k17_rend_cap_at_every_lane() {
    for seed in seeds(1) {
        let cases = run_cases(
            seed,
            0x0042_0C17_0002,
            &[Target::Rend(CAP_RUN_BYTES), Target::Rend(CAP_RUN_BYTES + 1)],
            4,
        );
        assert!(cases > 4000, "test bug: {cases} cases");
    }
}

/// The two boundaries on the last entry alone, for every count: the case
/// where no later entry repeats the broken `rend`, so the lane that holds
/// the boundary is the only one that can fail the page.
#[test]
fn k17_caps_on_the_last_entry_only() {
    for seed in seeds(1) {
        let mut rng = Rng::new(seed ^ 0x0042_0C17_0003);
        for n in 1..=256usize {
            let t = n - 1;
            let mut targets = vec![Target::Step(CAP_STEP), Target::Step(CAP_STEP + 1)];
            if t >= 4 {
                targets.extend([Target::Rend(CAP_RUN_BYTES), Target::Rend(CAP_RUN_BYTES + 1)]);
            }
            for target in targets {
                for role in ROLES {
                    let es = plan(&mut rng, n, t, role, target);
                    let (b, p, r) = build(&mut rng, &es, role);
                    let off = rng.below(64) as usize;
                    let placed = PlacedPage::new(&b, off);
                    check(
                        &format!("seed {seed}: n {n} last entry {target:?} offset {off} {p:?}"),
                        placed.get(),
                        &p,
                        target.ok(),
                        r,
                    );
                }
            }
        }
    }
}
