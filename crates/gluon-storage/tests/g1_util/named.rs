//! The bodies of the tests that §1.9's canaries name (slice 034,
//! acceptance 5). Each is a plain function that panics on failure; the test
//! files call it from a `#[test]`, and `g1_canary.rs` calls it with each
//! planted bug and requires it to fail.
//!
//! | Planted bug (`page::canary::Canary`) | Named test |
//! |---|---|
//! | `PadRunValues` | [`space_v1_bound`] (`g1_space`) |
//! | `SkipRhash` | [`run_page_flipped_value_byte`] (`g1_hostile`) |
//! | `TrustRefRun` | [`ref_run_and_front_must_match_the_header`] (`g1_hostile`) |
//! | `OldVersionInline` | [`kinds_agree_with_lengths`] (`g1_differential`) |
//! | `TieNeverGates`, `TieAlwaysGates` | [`tie_min_fill_partitions`] (`g1_close`) |
//! | `DropFillPayload`, `DropFillRun`, `DropFillCount` | [`fill_share_alone`] (`g1_close`) |
//! | `RunCapOnMixed`, `RunCapIgnored` | [`run_cap_partitions`] (`g1_close`) |

use super::*;

// ───────────────────────────── fixtures ─────────────────────────────

/// One key page at `(C, O)` = (1,024, 0) with inline values, two run pages
/// and a tombstone: a 100 B, b run 1,500, c tombstone, d run 3,000, e run
/// 2,000, f 50 B. `rend` = [0, 1500, 1500, 4500, 6500, 6500]; the last run
/// page is zero from 2,404.
pub fn t_mix() -> (Model, BuilderConfig, GroupRegion) {
    let mut rng = SimRng::new(1);
    let mut m = Model::default();
    m.put(b"a", 10, Kind::Value, &value_bytes(&mut rng, 100));
    m.put(b"b", 11, Kind::Value, &value_bytes(&mut rng, 1500));
    m.put(b"c", 12, Kind::Tombstone, &[]);
    m.put(b"d", 13, Kind::Value, &value_bytes(&mut rng, 3000));
    m.put(b"e", 14, Kind::Value, &value_bytes(&mut rng, 2000));
    m.put(b"f", 15, Kind::Value, &value_bytes(&mut rng, 50));
    let c = cfg_co(1024, 0);
    let r = build(&m, &c, "t_mix");
    assert_eq!(r.group_pages, 3, "t_mix: group_pages");
    assert_eq!(hdr(&r.pages[0]).run_pages, 2, "t_mix: run_pages");
    (m, c, r)
}

// ───────────────────────────── space (PadRunValues) ─────────────────────────────

/// Useful bytes (keys plus values) over stored bytes (group and large
/// pages) of a region.
pub fn useful_share(m: &Model, r: &GroupRegion) -> f64 {
    let useful: usize = m
        .entries()
        .iter()
        .map(|e| e.key.len() + e.value.len())
        .sum();
    useful as f64 / ((r.group_pages + r.large_pages) as usize * PAGE_SIZE) as f64
}

/// V1's bound (design 04 §8): groups store values of 1.1 to 4.5 KiB at 95%
/// useful bytes or more (P3 measured 97.7% to 98.7% at `C` = 0, K1), and
/// 8,000 B at 90% or more (V1's kill line). Random 16 B and sequential
/// keys, 1,200 entries per cell, `C` = 0, tie 75, `S` = 128, `R` = 2.
pub fn space_v1_bound() {
    for (len, floor) in [(1100usize, 0.95), (1536, 0.95), (4500, 0.95), (8000, 0.90)] {
        for shape in [Shape::Random16, Shape::Sequential] {
            let mut rng = SimRng::new(0x5BACE + len as u64);
            let mut m = Model::default();
            let mut i = 0u64;
            while m.0.len() < 1200 {
                let k = match shape {
                    Shape::Random16 => random_bytes(&mut rng, 16),
                    _ => shape_key(shape, &mut rng, i),
                };
                i += 1;
                if !m.0.contains_key(&k) {
                    let v = value_bytes(&mut rng, len);
                    m.put(&k, 1_000_000 + i, Kind::Value, &v);
                }
            }
            let c = cfg(0, 0, 75, 128, 2);
            let ctx = format!("space: {len} B, {shape:?}");
            let r = build(&m, &c, &ctx);
            let share = useful_share(&m, &r);
            assert!(
                share >= floor,
                "{ctx}: useful share {:.1}% is below {:.0}% (V1)",
                100.0 * share,
                100.0 * floor
            );
            let back = read_scan(&r.pages, meta_of(&r, &c, ID))
                .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
            assert_eq!(back.len(), m.len(), "{ctx}: entries");
        }
    }
}

// ───────────────────────────── run pages (SkipRhash) ─────────────────────────────

/// A flipped value byte in a run page is `Corruption` (§1.8 "Run page":
/// `rhash`). The flips are inside the run's bytes, not its zero padding,
/// so only the hash can catch them.
pub fn run_page_flipped_value_byte() {
    let (_, c, base) = t_mix();
    let meta = meta_of(&base, &c, ID);
    let got = read_all(&base.pages, meta, &base.refs);
    assert!(got.is_ok(), "control t_mix: must read, got {got:?}");
    for (page, at) in [(1usize, 0usize), (1, 4095), (2, 100), (2, 2403)] {
        let mut pages = base.pages.clone();
        pages[page][at] ^= 0x04;
        let got = read_all(&pages, meta, &base.refs);
        assert!(
            is_corruption(&got),
            "fixed case \"run page {page} byte {at} flipped\": want Corruption, got {got:?}"
        );
        // The same through the page-level API alone.
        let kp = parse_key_page(&pages[0], 0, &meta.context())
            .unwrap_or_else(|e| panic!("t_mix: parse: {e}"));
        let got = kp.verify_run_page(page as u32 - 1, &pages[page]);
        assert!(
            is_corruption(&got),
            "fixed case \"run page {page} byte {at} flipped\": verify_run_page: want Corruption, got {got:?}"
        );
    }
}

// ───────────────────────────── refs (TrustRefRun) ─────────────────────────────

/// A ref (index level 0 or fence entry) whose `run` or `front` byte
/// disagrees with the key page's header is `Corruption` (§1.8 "Group
/// position").
pub fn ref_run_and_front_must_match_the_header() {
    let (_, c, t) = t_mix();
    let meta = meta_of(&t, &c, ID);
    let w = Walk::open(&t.pages, meta).expect("t_mix: open");
    let good = t.refs[0].clone();
    assert!(w.group_at(&good).is_ok(), "control: group_at(refs[0])");
    let kp = parse_key_page(&t.pages[0], 0, &meta.context()).expect("t_mix: parse");
    kp.check_ref(&good).expect("control: check_ref(refs[0])");
    let mut bad = Vec::new();
    for d in [1i32, -1] {
        let mut f = good.clone();
        f.run = (f.run as i32 + d) as u8;
        bad.push((f, format!("ref run {d:+}")));
        let mut f = good.clone();
        f.front = (f.front as i32 + d) as u8;
        bad.push((f, format!("ref front {d:+}")));
    }
    for (f, what) in bad {
        let got = kp.check_ref(&f);
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": check_ref: want Corruption, got {got:?}"
        );
        let got = w.group_at(&f);
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": group_at: want Corruption, got {got:?}"
        );
        let got = w.get(std::slice::from_ref(&f), b"b", MAX_SEQ);
        assert!(
            is_corruption(&got),
            "fixed case \"{what}\": get: want Corruption, got {got:?}"
        );
    }
}

// ───────────────────────────── kinds (OldVersionInline) ─────────────────────────────

/// Every entry's kind is the one §1.1 gives its length and `SAME_KEY` bit
/// under `(C, O)`, old versions included, and the bytes equal the oracle's.
/// Keys with 1 to 40 versions of 1 to 600 B values at `C` = 512 and at
/// `C` = 1,024, each with `O` = 0 and `O` = `C`.
pub fn kinds_agree_with_lengths() {
    let mut rng = SimRng::new(0x0C1A55);
    let mut m = Model::default();
    let mut seq = 100;
    for k in 0..60u64 {
        let versions = 1 + (k % 7) * (1 + k % 6);
        for _ in 0..versions {
            seq += 1;
            let len = match rng.below(6) {
                0 => 0,
                1 => 1,
                2 => 128,
                3 => 512,
                4 => 513,
                _ => 1 + rng.below(600) as usize,
            };
            m.put(
                format!("key-{k:04}").as_bytes(),
                seq,
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
        }
    }
    for (cc, o) in [(512usize, 0usize), (512, 512), (1024, 0), (1024, 1024)] {
        let c = cfg_co(cc, o);
        let ctx = format!("kinds agree (C, O) = ({cc}, {o})");
        let r = build(&m, &c, &ctx);
        assert_region_eq(&r, &oracle_region(&m, &c, ID), &ctx);
        let mut rng = SimRng::new(cc as u64 + o as u64);
        check_against_model(&m, &c, &r, &ctx, &mut rng);
    }
}

// ───────────────────────────── close rules ─────────────────────────────

/// Checks G1's partition of `m` under `c` against the greedy oracle, and
/// that the region reads back. Returns the partition.
#[track_caller]
pub fn partition_matches(m: &Model, c: &BuilderConfig, ctx: &str) -> Vec<usize> {
    let r = build(m, c, ctx);
    let want = oracle_region(m, c, ID);
    assert_region_eq(&r, &want, ctx);
    let back =
        read_scan(&r.pages, meta_of(&r, c, ID)).unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_eq!(back.len(), m.len(), "{ctx}: entries read back");
    partition_of(&r)
}

/// `tie_min_fill` in {0, 50, 75, 100} on shape 3 at 4, 16, 32, 64 and 150
/// keys per entity (§1.9): the partition equals the greedy oracle and the
/// region reads back. Values: 100 B at `C` = 0 (run values), 1,536 B at
/// `C` = 1,024 (run values) and 30 B at `C` = 1,024 (inline); `S` = 0 (no
/// cap) and `(S, R)` = (128, 2). (A guard checks that the data exercise the
/// rule: tie 0 closes more pages than tie 100 at 16 keys per entity.)
pub fn tie_min_fill_partitions() {
    for (len, cc) in [(100usize, 0usize), (1536, 1024), (30, 1024)] {
        for per in [4u64, 16, 32, 64, 150] {
            for (s, r) in [(0usize, 2usize), (128, 2)] {
                let entities = (600 / per).max(4);
                let m = entity_model(per, entities, len);
                let mut counts = Vec::new();
                for tie in [0u8, 50, 75, 100] {
                    let c = cfg(cc, 0, tie, s, r);
                    let ctx = format!(
                        "tie: {per}/entity, {len} B, C={cc}, tie {tie}, (S, R) = ({s}, {r})"
                    );
                    counts.push(partition_matches(&m, &c, &ctx).len());
                }
                if per == 16 && len == 100 {
                    assert!(
                        counts[0] > counts[3],
                        "test bug: 16/entity 100 B (S, R) = ({s}, {r}): tie 0 must close more pages than tie 100: {counts:?}"
                    );
                }
            }
        }
    }
}

/// Which shares held at each close that the gated tie rule made on its own
/// (no other rule would have closed), under the oracle.
pub fn gated_closes(m: &Model, c: &BuilderConfig) -> Vec<[bool; 3]> {
    let es = oracle_entries(m, c);
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        let open = &es[start..i];
        let why = close_reason(open, &es[i], c);
        if why == Some("rule 3: the tie rule at tie_min_fill") {
            // Rule 3 is checked before rules 4 and 5: make sure neither would
            // have closed the page on its own.
            let mut no_tie = *c;
            no_tie.tie_min_fill = 101;
            if close_reason(open, &es[i], &no_tie).is_none() {
                out.push(fill_shares(open, c));
            }
        }
        if why.is_some() {
            start = i;
        }
    }
    out
}

/// The oracle's partition with share `drop` (0 payload, 1 run, 2 n) left out
/// of the fill: what a builder that drops it would make.
pub fn mutated_sizes(m: &Model, c: &BuilderConfig, drop: usize) -> Vec<usize> {
    let es = oracle_entries(m, c);
    let mut out = Vec::new();
    let mut start = 0usize;
    for i in 1..es.len() {
        let open = &es[start..i];
        let mut close = close_reason(open, &es[i], c).is_some();
        if close_reason(open, &es[i], c) == Some("rule 3: the tie rule at tie_min_fill") {
            let mut sh = fill_shares(open, c);
            sh[drop] = false;
            if !sh.iter().any(|&x| x) {
                let mut no_tie = *c;
                no_tie.tie_min_fill = 101;
                close = close_reason(open, &es[i], &no_tie).is_some();
            }
        }
        if close {
            out.push(i - start);
            start = i;
        }
    }
    out.push(es.len() - start);
    out
}

/// One case per fill share in which that share alone decides a gated close
/// (§1.9, "one case per fill share, each caught by mutation"): G1's
/// partition equals the oracle's, and the oracle with that share dropped
/// differs, so a builder that drops it fails here.
pub fn fill_share_alone(share: usize) {
    let names = ["payload", "run", "n"];
    let cases: Vec<(Model, BuilderConfig, &str)> = match share {
        // 30 B inline values: the payload passes 50% long before n does.
        0 => vec![(
            entity_model(200, 6, 30),
            cfg(1024, 0, 50, 0, 2),
            "200/entity 30 B C=1,024 tie 50",
        )],
        // 4,500 B run values: the run passes 75% of 64 pages first; and the
        // run share over R × 4,096 with small values under rule 5.
        1 => vec![
            (
                entity_model(150, 6, 4500),
                cfg(1024, 0, 75, 0, 2),
                "150/entity 4,500 B C=1,024 tie 75 S=0",
            ),
            (
                entity_model(40, 6, 4500),
                cfg(0, 0, 50, 0, 2),
                "40/entity 4,500 B C=0 tie 50 S=0",
            ),
            (
                entity_model(160, 6, 100),
                cfg(0, 0, 75, 128, 5),
                "160/entity 100 B C=0 tie 75 (S, R) = (128, 5): the share over R x 4,096",
            ),
        ],
        // Empty values: a few payload bytes per entry, n passes 50% first.
        _ => vec![(
            entity_model(140, 6, 0),
            cfg(1024, 0, 50, 0, 2),
            "140/entity 0 B C=1,024 tie 50",
        )],
    };
    for (m, c, ctx) in cases {
        let ctx = format!("fill share {}: {ctx}", names[share]);
        let mut want = [false; 3];
        want[share] = true;
        let closes = gated_closes(&m, &c);
        assert!(
            closes.contains(&want),
            "{ctx}: test bug: no gated close by the {} share alone; closes {closes:?}",
            names[share]
        );
        let got = partition_matches(&m, &c, &ctx);
        let mutated = mutated_sizes(&m, &c, share);
        assert_ne!(
            got, mutated,
            "{ctx}: test bug: dropping the share does not change the partition"
        );
    }
}

/// `n` values of `len` bytes under random 16 B keys.
pub fn small_model(len: usize, n: usize, seed: u64) -> Model {
    let mut rng = SimRng::new(seed);
    let mut m = Model::default();
    let mut i = 0u64;
    while m.0.len() < n {
        let k = random_bytes(&mut rng, 16);
        i += 1;
        if !m.0.contains_key(&k) {
            m.put(&k, 10 + i, Kind::Value, &value_bytes(&mut rng, len));
        }
    }
    m
}

/// Rule 5 (§1.9): `S` in {0, 128, 4,096} and `R` in {1, 2, 5, 64}; a run
/// that ends exactly at `R` pages; values of `S` and `S + 1` bytes arriving
/// at the cap; a group that becomes mixed at the cap and runs on to 64
/// pages. Each partition equals the oracle and reads back.
pub fn run_cap_partitions() {
    // The grid, over small, mixed and old-version data.
    for len in [16usize, 64, 100, 128, 129, 1000] {
        let m = small_model(len, 400, 0xCA9 + len as u64);
        for s in [0usize, 128, 4096] {
            for r in [1usize, 2, 5, 64] {
                let c = cfg(0, 0, 75, s, r);
                partition_matches(&m, &c, &format!("cap grid: {len} B, S={s}, R={r}"));
            }
        }
    }
    // With S = 128 and R = 2, 100 B values close at 81 entries (§1.4's model).
    let m = small_model(100, 400, 0xCA9);
    let sizes = partition_matches(&m, &cfg(0, 0, 75, 128, 2), "cap: 100 B at (128, 2)");
    assert_eq!(sizes[0], 81, "cap: 100 B at (128, 2): {sizes:?}");

    // A run that ends exactly at R pages: 4 x 2,048 B = 2 pages, then one
    // more small value must close the group.
    for (s, r) in [(4096usize, 2usize), (2048, 2)] {
        let m = lens_model(&[2048, 2048, 2048, 2048, 100], 0xE1);
        let sizes = partition_matches(
            &m,
            &cfg(0, 0, 75, s, r),
            &format!("cap: exactly R pages (S, R) = ({s}, {r})"),
        );
        assert_eq!(sizes, vec![4, 1], "cap: exactly {r} pages then one more");
    }
    let m = lens_model(&[1024; 8], 0xE2);
    let sizes = partition_matches(&m, &cfg(0, 0, 75, 1024, 1), "cap: exactly 1 page");
    assert_eq!(sizes, vec![4, 4], "cap: R = 1 with 1,024 B values");

    // A value of S and of S + 1 bytes arriving at the cap: 64 values of 128
    // B fill 2 pages exactly; the next value of 128 B closes the group, one
    // of 129 B does not (it makes the group mixed).
    let mut lens = vec![128usize; 64];
    lens.push(128);
    let m = lens_model(&lens, 0xE3);
    let sizes = partition_matches(&m, &cfg(0, 0, 75, 128, 2), "cap: S arrives at the cap");
    assert_eq!(sizes, vec![64, 1], "cap: a value of S bytes at the cap");
    let mut lens = vec![128usize; 64];
    lens.push(129);
    lens.push(128);
    let m = lens_model(&lens, 0xE4);
    let sizes = partition_matches(&m, &cfg(0, 0, 75, 128, 2), "cap: S + 1 arrives at the cap");
    assert_eq!(
        sizes,
        vec![66],
        "cap: a value of S + 1 bytes at the cap makes the group mixed, and it runs on"
    );

    // A group that becomes mixed at the cap runs on to 64 pages: 64 x 128 B,
    // one 129 B value, then 4,000 B values until rule 4 (64 pages) closes
    // it.
    let mut lens = vec![128usize; 64];
    lens.push(129);
    lens.extend(std::iter::repeat_n(4000, 70));
    let m = lens_model(&lens, 0xE5);
    let c = cfg(0, 0, 0, 128, 2);
    let r = build(&m, &c, "cap: mixed group runs on");
    assert_region_eq(&r, &oracle_region(&m, &c, ID), "cap: mixed group runs on");
    let first = hdr(&r.pages[0]);
    assert_eq!(
        first.run_pages, 64,
        "cap: a mixed group runs on to 64 run pages (rule 4)"
    );
}
