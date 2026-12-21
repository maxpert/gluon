//! Slice CB speed fix (maintainer's ruling: "branch once per page on the
//! codec"): K17 split by the page's trailer codec, at every level.
//!
//! - `page::value_rules_plain` (codec 0, every index page) is K17 as it
//!   was before slice CB: codes 2 and 5 are no value class. Checked
//!   against [`o_plain`], an oracle written from those rules (codes 0, 1,
//!   3 and 4 only; `all_run` when every code is 4), and against
//!   `value_rules`: equal, field for field, when no live lane has code 2
//!   or 5, else `ok` false.
//! - `Kernels::value_rules_codec(page, p, packed)` at every level equals
//!   the scalar `value_rules_plain` (`packed` false) or `value_rules`
//!   (`packed` true).
//! - `Kernels::value_rules` at every level still equals the scalar
//!   `value_rules` (the vector levels now run the plain loop, look for a
//!   packed code in the groups they read, and rerun the packed loop when
//!   they find one). The pages here put codes 2 and 5 on live lanes, on
//!   unused lanes of the last group only (a found code with no live packed
//!   lane), and nowhere.
//!
//! Seeds: `GLUON_G2_SEED` replays one; otherwise `0..GLUON_G2_SEEDS`
//! (default 3,000), as `g2_util`.
//!
//! ```sh
//! scripts/heavy cargo test -p gluon-simd --release --test cb_plain_kernels
//! ```

mod g2_util;

use g2_util::{Rng, kinds_at, levels, seeds};
use gluon_simd::page::{
    self, FLAG_ALL_PLAIN, FLAG_HAS_LARGE, FLAG_HAS_RUN, FLAG_HAS_TOMBSTONE, FLAG_UNIQUE_KEYS,
    PAGE_LEN, PAYLOAD_END, ValueCheck, ValueRole, ValueSummary,
};

const INLINE_LIMIT: u32 = 2048;
const RUN_VALUE_MAX: u32 = 65_536;
const MAX_RUN_BYTES: u32 = 262_144;

const VEND_AT: usize = 0x880;
const REND_AT: usize = VEND_AT + 2 * 256;
const VHEAP_AT: usize = REND_AT + 4 * 256;
/// An index level 0 page here has at most this many entries (its value
/// heap follows the `rend` column).
const INDEX0_MAX: usize = 64;
const _: () = assert!(VHEAP_AT + 2 * INDEX0_MAX <= PAYLOAD_END);

fn rd16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

fn rd32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

/// K17 before slice CB, from its documented rules: rule 2 takes a step in
/// `1..=65,536` for code 4 and 0 for every other code; rule 3 knows codes
/// 0, 1, 3 and 4 only; `FLAG_HAS_RUN` when some code is 4; `all_run` when
/// every code is 4.
fn o_plain(page: &[u8; PAGE_LEN], p: &ValueCheck) -> ValueSummary {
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
        all_run: true,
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
            ok &= if code == 4 {
                (1..=RUN_VALUE_MAX).contains(&step)
            } else {
                step == 0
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
                    3 => vlen == 16,
                    4 => vlen == 0 && step > lim,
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
            4 => out.flags |= FLAG_HAS_RUN,
            _ => {}
        }
        out.all_run &= code == 4;
        vprev = v;
    }
    out.ok &= vprev == u32::from(p.vheap_len);
    out
}

/// Where the page's codes 2 and 5 go.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Packed {
    /// Nowhere in the groups read.
    None,
    /// On live lanes.
    Live,
    /// On unused lanes of the last group only.
    Unused,
}

/// A random K17 page: mostly valid value columns, under a random role,
/// with or without `rend` and `vend`, codes 2 and 5 placed by `packed`,
/// and now and then one corrupted byte or a code 6 or 7.
fn gen_page(rng: &mut Rng, packed: Packed) -> ([u8; PAGE_LEN], ValueCheck) {
    let mut b = [0u8; PAGE_LEN];
    rng.fill(&mut b);
    let role = match rng.below(8) {
        0 => ValueRole::Index0,
        1 => ValueRole::IndexUpper,
        _ => ValueRole::Key {
            inline_max: rng.pick(&[0u16, 1, 2, 3, 100, 512, 2048, 3000]),
            old_inline_max: rng.pick(&[0u16, 1, 2, 64, 512, 2048]),
        },
    };
    let (c, o) = match role {
        ValueRole::Key {
            inline_max,
            old_inline_max,
        } => (
            u32::from(inline_max).min(INLINE_LIMIT),
            u32::from(old_inline_max).min(INLINE_LIMIT),
        ),
        _ => (0, 0),
    };
    let index = !matches!(role, ValueRole::Key { .. });
    let n = match rng.below(4) {
        0 => rng.range(1, 17) as usize,
        1 => rng.pick(&[15usize, 16, 17, 31, 32, 33, 150, 255, 256]),
        _ => rng.range(1, 256) as usize,
    };
    let n = if matches!(role, ValueRole::Index0) {
        n.min(INDEX0_MAX)
    } else {
        n
    };
    let with_rend = !index && rng.chance(3, 4);
    let no_vend = matches!(role, ValueRole::IndexUpper) || (!index && rng.chance(1, 16));
    let plain_codes: &[u8] = if with_rend { &[0, 1, 3, 4] } else { &[0, 1, 3] };
    let (mut v, mut r) = (0u32, 0u32);
    for i in 0..n {
        let same = !index && rng.chance(1, 4);
        let lim = if same { o } else { c };
        let mut code = if index {
            0
        } else if packed == Packed::Live && rng.chance(1, 3) {
            if with_rend && rng.chance(1, 2) { 5 } else { 2 }
        } else {
            rng.pick(plain_codes)
        };
        if no_vend && code != 1 && code != 4 && code != 5 && !index {
            code = if with_rend { 4 } else { 1 };
        }
        let (vlen, step) = match code {
            0 => (rng.range(0, u64::from(lim.min(200))) as u32, 0),
            1 => (0, 0),
            2 if lim >= 2 => (rng.range(2, u64::from(lim.min(200))) as u32, 0),
            2 => (2, 0),
            3 => (16, 0),
            // Steps just above the floor, so 256 of them fit 256 KiB.
            4 => (0, rng.range(u64::from(lim) + 1, u64::from(lim) + 64) as u32),
            _ => (
                0,
                rng.range(u64::from(lim.max(1)) + 1, u64::from(lim.max(1)) + 64) as u32,
            ),
        };
        let hc = if index { 0 } else { rng.below(5) as u8 };
        b[kinds_at(i)] = code | (hc << 3) | if same { 0x80 } else { 0 };
        v = if index && !no_vend {
            2 * (i as u32 + 1)
        } else {
            v.wrapping_add(vlen)
        };
        r = r.wrapping_add(step);
        b[VEND_AT + 2 * i..VEND_AT + 2 * i + 2].copy_from_slice(&(v as u16).to_le_bytes());
        b[REND_AT + 4 * i..REND_AT + 4 * i + 4].copy_from_slice(&r.to_le_bytes());
        if matches!(role, ValueRole::Index0) {
            b[VHEAP_AT + 2 * i] = rng.range(0, 64) as u8;
            b[VHEAP_AT + 2 * i + 1] = rng.range(1, 64) as u8;
        }
    }
    if no_vend {
        v = 0;
    }
    // The last group's unused lanes: no packed code unless `Unused` asks
    // for one (and there is an unused lane).
    let end = n.div_ceil(16) * 16;
    for i in n..end {
        b[kinds_at(i)] &= !7;
    }
    if packed == Packed::Unused && n < end {
        let i = rng.range(n as u64, end as u64 - 1) as usize;
        b[kinds_at(i)] = (b[kinds_at(i)] & !7) | rng.pick(&[2u8, 5]);
    }
    // Now and then one byte broken, or a code 6 or 7 on a live lane.
    match rng.below(10) {
        0 => {
            let (e, w) = (rng.below(n as u64) as usize, rng.below(3) as usize);
            let at = rng.pick(&[VEND_AT + 2 * e, REND_AT + 4 * e + w, kinds_at(e)]);
            b[at] ^= 1 << rng.below(8);
        }
        1 => {
            let i = rng.below(n as u64) as usize;
            b[kinds_at(i)] = (b[kinds_at(i)] & !7) | rng.pick(&[6u8, 7]);
        }
        _ => {}
    }
    let check = ValueCheck {
        n: n as u16,
        vend_off: if no_vend { 0 } else { VEND_AT as u16 },
        vheap_off: VHEAP_AT as u16,
        vheap_len: v as u16,
        rend_off: if with_rend { REND_AT as u16 } else { 0 },
        role,
    };
    (b, check)
}

fn live_packed(page: &[u8; PAGE_LEN], p: &ValueCheck) -> bool {
    (0..usize::from(p.n)).any(|i| matches!(page[kinds_at(i)] & 7, 2 | 5))
}

#[test]
fn k17_plain_and_codec_split_at_every_level() {
    let (mut accepted, mut plain_ok, mut found) = (0u64, 0u64, [0u64; 3]);
    for seed in seeds(3_000) {
        let mut rng = Rng::new(seed ^ 0xCB_F1);
        let packed = rng.pick(&[Packed::None, Packed::Live, Packed::Unused]);
        let (b, p) = gen_page(&mut rng, packed);
        let what = format!("seed {seed} ({packed:?}, n {}, role {:?})", p.n, p.role);
        let full = page::value_rules(&b, &p);
        let plain = page::value_rules_plain(&b, &p);
        assert_eq!(
            plain,
            o_plain(&b, &p),
            "{what}: scalar plain K17 against the oracle"
        );
        if live_packed(&b, &p) {
            assert!(!plain.ok, "{what}: plain K17 accepted a live kind 2 or 5");
        } else {
            assert_eq!(
                plain, full,
                "{what}: plain K17 differs with no live packed lane"
            );
        }
        for k in levels() {
            let lv = k.level();
            assert_eq!(
                k.value_rules(&b, &p),
                full,
                "{what}: level {lv} value_rules"
            );
            assert_eq!(
                k.value_rules_codec(&b, &p, false),
                plain,
                "{what}: level {lv} value_rules_codec(false)"
            );
            assert_eq!(
                k.value_rules_codec(&b, &p, true),
                full,
                "{what}: level {lv} value_rules_codec(true)"
            );
        }
        accepted += u64::from(full.ok);
        plain_ok += u64::from(plain.ok);
        found[packed as usize] += u64::from(full.ok);
    }
    // The generator is not vacuous (at the default seed count).
    if seeds(3_000).len() >= 1_000 {
        assert!(accepted > 300, "only {accepted} pages accepted");
        assert!(
            plain_ok > 100,
            "only {plain_ok} pages accepted by plain K17"
        );
        assert!(
            found.iter().all(|&x| x > 50),
            "accepted per placement {found:?}"
        );
    }
}
