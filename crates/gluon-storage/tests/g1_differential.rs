//! Slice 034 (G1), acceptance 1: the `GB2` group builder and parser against
//! a `BTreeMap` model (design 04 §1.9 "Differential"), and the builder's
//! input rules (§1.1, §1.4).
//!
//! # The API these tests call (`gluon_storage::page`)
//!
//! Designed from design 04 §1 and the lab oracle (`gluon-lab/src/groups`),
//! mirroring the lab where it fits:
//!
//! ```text
//! BuilderConfig { inline_max (C), old_inline_max (O), tie_min_fill,
//!                 small_value_max (S), run_cap_pages (R) }
//!   Default = (512, 0, 75, 128, 2); DEFAULT_* constants; validate(); cutoffs()
//! Cutoffs::new(C, O) -> Result<Cutoffs>; inline_max(); old_inline_max();
//!   class(len, same_key) -> Result<ValueKind>
//! ObjectIdentity { store_uuid, origin_shard, object_id, nonce }; seed()
//! GroupBuilder::new(BuilderConfig, ObjectIdentity) -> Result<GroupBuilder>
//!   add(key, seq, Kind, value) -> Result<()>; finish() -> Result<GroupRegion>
//! GroupRegion { pages: Vec<[u8; 4096]>, key_pages, group_pages, large_pages,
//!               refs: Vec<GroupRef> }
//! GroupRef { page, run, front, last_key, last_seq }
//! TableContext { object_id, seed, cutoffs, group_pages, large_pages }
//! parse_key_page(&page, page_no, &TableContext) -> Result<KeyPage>
//! KeyPage: page_no, flags, cont_prev, cont_next, run_pages, run_len, front,
//!   entries() -> &[PageEntry { key, seq, kind, same_key, value: ValueLoc }],
//!   verify_run_page(j, &page), check_first, check_last, check_after(&prev),
//!   check_ref(&GroupRef)
//! ValueLoc::{None, Inline { start, end }, Run { start, end }, Large(LargeRef)}
//! read_large(&LargeRef, large_region: &[[u8; 4096]], &TableContext) -> Result<Vec<u8>>
//! page::canary (only under --cfg gluon_canary): plant(Some(Canary::..)), planted()
//! ```
//!
//! The walk in `g1_util/walk.rs` composes these into a table reader shaped
//! like the lab's `Reader`. Every build is also compared byte for byte with
//! the spec oracle in `g1_util` (`oracle_region`), which applies all five
//! close rules of §1.4.
//!
//! Seeds: `GLUON_G1_SEEDS` (default 3) or `GLUON_G1_SEED` to replay one.

mod g1_util;

use g1_util::named;
use g1_util::*;

/// A bad `add`: key, seq, kind, value, and what is wrong with it.
type BadEntry<'a> = (&'a [u8], Seq, Kind, &'a [u8], &'static str);

/// The `(C, O)` grid of the slice: `C` in {0, 1, 512, 1,024, 2,048} and `O`
/// in {0, `C`}.
fn grid() -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    for c in [0usize, 1, 512, 1024, 2048] {
        for o in [0, c] {
            if !out.contains(&(c, o)) {
                out.push((c, o));
            }
        }
    }
    out
}

#[track_caller]
fn build_and_check(m: &Model, c: &BuilderConfig, ctx: &str, rng: &mut SimRng) -> GroupRegion {
    let r = build(m, c, ctx);
    assert_region_eq(&r, &oracle_region(m, c, ID), ctx);
    check_against_model(m, c, &r, ctx, rng);
    r
}

// ───────────────────────────── configuration and identity ─────────────────────────────

#[test]
fn defaults_are_the_decided_writer_numbers() {
    let d = BuilderConfig::default();
    assert_eq!(
        (
            d.inline_max,
            d.old_inline_max,
            d.tie_min_fill,
            d.small_value_max,
            d.run_cap_pages
        ),
        (512, 0, 75, 128, 2),
        "defaults: C = 512 (decision \"Inline cutoff default 512 B\"), O = 0, tie 75, S = 128, R = 2"
    );
    assert_eq!(BuilderConfig::DEFAULT_INLINE_MAX, 512);
    assert_eq!(BuilderConfig::DEFAULT_OLD_INLINE_MAX, 0);
    assert_eq!(BuilderConfig::DEFAULT_TIE_MIN_FILL, 75);
    assert_eq!(BuilderConfig::DEFAULT_SMALL_VALUE_MAX, 128);
    assert_eq!(BuilderConfig::DEFAULT_RUN_CAP_PAGES, 2);
    d.validate().expect("the defaults are valid");
    let cu = d.cutoffs().expect("default cutoffs");
    assert_eq!((cu.inline_max(), cu.old_inline_max()), (512, 0));
}

#[test]
fn config_ranges_are_checked() {
    for c in [
        cfg(0, 0, 0, 0, 1),
        cfg(2048, 2048, 100, 4096, 64),
        cfg(1, 1, 50, 1, 5),
        cfg(1024, 0, 75, 128, 2),
    ] {
        c.validate()
            .unwrap_or_else(|e| panic!("{c:?} must be valid: {e}"));
        GroupBuilder::new(c, ID).unwrap_or_else(|e| panic!("new({c:?}): {e}"));
    }
    for (c, what) in [
        (cfg(2049, 0, 75, 128, 2), "C = 2,049"),
        (cfg(0, 1, 75, 128, 2), "O > C"),
        (cfg(100, 101, 75, 128, 2), "O > C"),
        (cfg(512, 0, 101, 128, 2), "tie_min_fill 101"),
        (cfg(512, 0, 255, 128, 2), "tie_min_fill 255"),
        (cfg(512, 0, 75, 4097, 2), "S = 4,097"),
        (cfg(512, 0, 75, 128, 0), "R = 0"),
        (cfg(512, 0, 75, 128, 65), "R = 65"),
    ] {
        let got = c.validate();
        assert!(
            is_invalid_argument(&got),
            "validate {what}: want InvalidArgument, got {got:?}"
        );
        let got = GroupBuilder::new(c, ID);
        assert!(
            is_invalid_argument(&got),
            "GroupBuilder::new {what}: want InvalidArgument, got {got:?}"
        );
    }
}

#[test]
fn cutoffs_range_and_class_table() {
    for (c, o) in [(0, 0), (1, 0), (1, 1), (512, 0), (2048, 2048), (2048, 0)] {
        let got = Cutoffs::new(c, o).unwrap_or_else(|e| panic!("Cutoffs::new({c}, {o}): {e}"));
        assert_eq!((got.inline_max(), got.old_inline_max()), (c, o));
    }
    for (c, o) in [(2049, 0), (4096, 0), (0, 1), (100, 101), (2048, 2049)] {
        let got = Cutoffs::new(c, o);
        assert!(
            is_invalid_argument(&got),
            "Cutoffs::new({c}, {o}): want InvalidArgument, got {got:?}"
        );
    }
    let mut g = grid();
    g.extend([(100, 99), (512, 128)]);
    for (c, o) in g {
        let cu = cut(c, o);
        for len in [
            0usize,
            1,
            o.saturating_sub(1),
            o,
            o + 1,
            c.saturating_sub(1),
            c,
            c + 1,
            2048,
            2049,
            4096,
            65_536,
            65_537,
            67_108_864,
        ] {
            for same in [false, true] {
                let got = cu
                    .class(len, same)
                    .unwrap_or_else(|e| panic!("class({len}, {same}): {e}"));
                assert_eq!(
                    got,
                    class(c, o, Kind::Value, len, same),
                    "(C, O) = ({c}, {o}): class of {len} B, same_key {same} (§1.1)"
                );
            }
        }
        let got = cu.class(67_108_865, false);
        assert!(
            is_invalid_argument(&got),
            "class of 64 MiB + 1: want InvalidArgument, got {got:?}"
        );
    }
}

#[test]
fn object_seed_is_design_03s() {
    assert_eq!(ID.seed(), seed_of(&ID), "object seed (design 03 §1.2)");
    let zero = ObjectIdentity {
        store_uuid: [0; 16],
        origin_shard: 0,
        object_id: 5,
        nonce: 9,
    };
    assert_eq!(zero.seed(), seed_of(&zero), "object seed, zero uuid");
    let mut other = ID;
    other.origin_shard ^= 1;
    assert_ne!(other.seed(), ID.seed(), "the shard is in the seed");
}

// ───────────────────────────── bad input ─────────────────────────────

#[test]
fn bad_input_is_invalid_argument_and_leaves_the_builder_unchanged() {
    let mut rng = SimRng::new(77);
    let c = cfg_co(512, 0);
    let good: Vec<(Vec<u8>, Seq, Kind, Vec<u8>)> = vec![
        (b"b".to_vec(), 20, Kind::Value, value_bytes(&mut rng, 600)),
        (b"b".to_vec(), 19, Kind::Value, value_bytes(&mut rng, 10)),
        (b"c".to_vec(), 30, Kind::Tombstone, vec![]),
        (
            b"d".to_vec(),
            40,
            Kind::Value,
            value_bytes(&mut rng, 70_000),
        ),
        (b"e".to_vec(), 41, Kind::Value, value_bytes(&mut rng, 100)),
    ];
    // Bad entries tried after each good one: none may change the builder.
    let big = vec![0u8; LARGE_VALUE_MAX + 1];
    let long_key = vec![b'z'; 1025];
    let mut b = GroupBuilder::new(c, ID).expect("new");
    let mut m = Model::default();
    for (i, (k, s, kind, v)) in good.iter().enumerate() {
        b.add(k, *s, *kind, v)
            .unwrap_or_else(|e| panic!("good entry {i}: {e}"));
        m.put(k, *s, *kind, v);
        let bad: Vec<BadEntry> = vec![
            (&long_key, 1, Kind::Value, b"v", "a key of 1,025 bytes"),
            (b"zz", 50, Kind::Value, &big, "a value of 64 MiB + 1"),
            (b"zz", 50, Kind::Tombstone, b"x", "a tombstone with a value"),
            (b"zz", MAX_SEQ + 1, Kind::Value, b"v", "seq above MAX_SEQ"),
            (k, *s, Kind::Value, b"v", "the same (key, seq) again"),
            (k, *s + 1, Kind::Value, b"v", "the same key, a newer seq"),
            (b"a", 99, Kind::Value, b"v", "a smaller key"),
        ];
        for (bk, bs, bkind, bv, what) in bad {
            let got = b.add(bk, bs, bkind, bv);
            assert!(
                is_invalid_argument(&got),
                "after good entry {i}: {what}: want InvalidArgument, got {got:?}"
            );
        }
    }
    let got = b.finish().expect("finish");
    let want = build(&m, &c, "without the bad entries");
    assert_eq!(
        got.pages, want.pages,
        "rejected adds must leave the builder unchanged"
    );
    assert_eq!(got.refs, want.refs, "refs");

    let empty = GroupBuilder::new(c, ID).expect("new").finish();
    assert!(
        is_invalid_argument(&empty),
        "finish with no entries: want InvalidArgument, got {:?}",
        empty.map(|r| r.pages.len())
    );
}

#[test]
fn any_single_entry_fits_a_fresh_group() {
    // §1.4: inline up to 3,344 B of page, run up to 16 run pages, large.
    let key = vec![0xFFu8; 1024];
    let mut rng = SimRng::new(3);
    for (c, len, kind) in [
        (2048usize, 2048usize, ValueKind::Inline),
        (2048, 2049, ValueKind::Run),
        (0, 65_536, ValueKind::Run),
        (0, 65_537, ValueKind::Large),
        (0, 0, ValueKind::Inline),
    ] {
        let mut m = Model::default();
        m.put(&key, MAX_SEQ, Kind::Value, &value_bytes(&mut rng, len));
        let co = cfg_co(c, 0);
        let ctx = format!("a 1,024 B key of 0xFF with a {len} B value at C = {c}");
        let r = build_and_check(&m, &co, &ctx, &mut rng);
        assert_eq!(r.key_pages, 1, "{ctx}: one key page");
        let kp = parse_key_page(&r.pages[0], 0, &ctx_of(&r, &co, ID))
            .unwrap_or_else(|e| panic!("{ctx}: parse: {e}"));
        assert_eq!(kp.entries()[0].kind, kind, "{ctx}: kind");
    }
    // A run of 1,024 B keys, each with the largest inline value: one per page.
    let mut m = Model::default();
    for i in 0..4u8 {
        let mut k = vec![0xFFu8; 1024];
        k[1023] = i;
        m.put(
            &k,
            10 + u64::from(i),
            Kind::Value,
            &value_bytes(&mut rng, 2048),
        );
    }
    let r = build_and_check(
        &m,
        &cfg_co(2048, 0),
        "4 x (1,024 B key, 2,048 B inline)",
        &mut rng,
    );
    assert_eq!(r.key_pages, 4, "one entry per key page");
}

// ───────────────────────────── differential ─────────────────────────────

#[test]
fn differential_random_models_every_cutoff_and_shape() {
    for seed in seeds(3) {
        for shape in SHAPES {
            for (c, o) in grid() {
                let m = random_model(seed, shape, 40, c, o, true);
                let co = cfg_co(c, o);
                let ctx = format!("seed {seed} {shape:?} (C, O) = ({c}, {o})");
                let mut rng = SimRng::new(seed ^ 0xD1FF);
                build_and_check(&m, &co, &ctx, &mut rng);
            }
        }
    }
}

#[test]
fn differential_random_writer_numbers() {
    // Every one of the five numbers drawn at random, small values weighted
    // so that rule 5 and the tie rule both bind.
    for seed in seeds(3) {
        let mut rng = SimRng::new(seed ^ 0x5EED_0005);
        for case in 0..12 {
            let c = [0usize, 1, 64, 512, 1024, 2048][rng.below(6) as usize];
            let o = if rng.chance(1, 2) { 0 } else { c };
            let tie = [0u8, 1, 50, 75, 99, 100][rng.below(6) as usize];
            let s = [0usize, 1, 64, 128, 256, 4096][rng.below(6) as usize];
            let r = [1usize, 2, 3, 5, 64][rng.below(5) as usize];
            let co = cfg(c, o, tie, s, r);
            let shape = SHAPES[rng.below(3) as usize];
            let mut m = random_model(seed * 100 + case, shape, 30, c, o, false);
            // Plus runs of small values.
            let mut seq = 1 << 40;
            for i in 0..rng.below(300) {
                seq += 1;
                let len = rng.below(200) as usize;
                m.put(
                    format!("small/{i:06}").as_bytes(),
                    seq,
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
            let ctx = format!("seed {seed} case {case}: {co:?} {shape:?}");
            build_and_check(&m, &co, &ctx, &mut rng);
        }
    }
}

/// D03 §1.8's edge keys: empty, `FF` bytes of many lengths up to 1,024,
/// zero bytes, shared prefixes, keys of 1 to 6 bytes (every head-count).
fn edge_keys() -> Vec<Vec<u8>> {
    let mut ks: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00; 4],
        vec![0x00; 5],
        vec![0x01],
        vec![0x7F, 0xFF],
        vec![0x80],
    ];
    for n in [1usize, 2, 3, 4, 5, 8, 16, 17, 255, 1023, 1024] {
        ks.push(vec![0xFF; n]);
    }
    let mut k = vec![0xFF; 1023];
    k.push(0xFE);
    ks.push(k);
    for n in 1..=6 {
        ks.push(b"edge/abcdef"[..5 + n].to_vec());
    }
    for tail in [
        &b"a"[..],
        b"ab",
        b"abc",
        b"abcd",
        b"abcde",
        b"\xFF\xFF\xFF\xFF\xFF",
    ] {
        let mut k = b"shared/prefix/".to_vec();
        k.extend_from_slice(tail);
        ks.push(k);
    }
    for last in [0u8, 1, 0xFE, 0xFF] {
        let mut k = vec![b'L'; 1023];
        k.push(last);
        ks.push(k);
    }
    ks.sort();
    ks.dedup();
    ks
}

/// §1.9's lengths for `C`: 0, 1, `C`, `C + 1`, 2,048, 2,049, 4,095, 4,096,
/// 4,097, 65,536 and 65,537.
fn edge_lengths(c: usize) -> Vec<usize> {
    let mut v = vec![0, 1, c, c + 1, 2048, 2049, 4095, 4096, 4097, 65_536, 65_537];
    v.sort();
    v.dedup();
    v
}

#[test]
fn differential_edge_keys_and_lengths() {
    let keys = edge_keys();
    for (c, o) in grid() {
        let lens = edge_lengths(c);
        let mut rng = SimRng::new(0xED6E + c as u64 + o as u64);
        let mut m = Model::default();
        let mut seq = 1_000;
        for (i, k) in keys.iter().enumerate() {
            // A newest version and an older one, each of an edge length, so
            // both columns of §1.1's table are exercised; now and then a
            // tombstone in between.
            let newest = lens[i % lens.len()];
            let older = lens[(i * 7 + 3) % lens.len()];
            seq += 3;
            m.put(k, seq, Kind::Value, &value_bytes(&mut rng, newest));
            if i % 5 == 0 {
                m.put(k, seq - 1, Kind::Tombstone, &[]);
            }
            m.put(k, seq - 2, Kind::Value, &value_bytes(&mut rng, older));
        }
        let ctx = format!("edge keys (C, O) = ({c}, {o})");
        build_and_check(&m, &cfg_co(c, o), &ctx, &mut rng);
    }
}

#[test]
fn differential_every_edge_length_new_and_old_version() {
    for (c, o) in grid() {
        let mut rng = SimRng::new(0x0E1D + c as u64);
        let mut m = Model::default();
        for (i, len) in edge_lengths(c).into_iter().enumerate() {
            let k = format!("len-{i:02}");
            m.put(k.as_bytes(), 50, Kind::Value, &value_bytes(&mut rng, len));
            m.put(k.as_bytes(), 49, Kind::Value, &value_bytes(&mut rng, len));
        }
        let ctx = format!("every edge length (C, O) = ({c}, {o})");
        build_and_check(&m, &cfg_co(c, o), &ctx, &mut rng);
    }
}

#[test]
fn differential_300_versions_of_one_key_across_groups() {
    for (c, o) in [
        (0usize, 0usize),
        (512, 0),
        (512, 512),
        (1024, 0),
        (2048, 2048),
    ] {
        let mut rng = SimRng::new(300 + c as u64);
        let mut m = Model::default();
        for k in [b"aaa".as_slice(), b"zzz"] {
            for v in 0..3u64 {
                m.put(k, 10 + v, Kind::Value, &value_bytes(&mut rng, 40));
            }
        }
        for v in 0..300u64 {
            let len = [0usize, 1, 100, 512, 513, 1500, 3000][(v % 7) as usize];
            if v % 29 == 0 {
                m.put(b"hot", 1_000 + v, Kind::Tombstone, &[]);
            } else {
                m.put(b"hot", 1_000 + v, Kind::Value, &value_bytes(&mut rng, len));
            }
        }
        let co = cfg_co(c, o);
        let ctx = format!("300 versions (C, O) = ({c}, {o})");
        let r = build_and_check(&m, &co, &ctx, &mut rng);
        // Where rule 1 closes the first page early (at `O` = 0 with `C` in
        // {0, 512, 1,024}) the oracle gives two key pages; at (512, 512) and
        // (2,048, 2,048) it gives at least three.
        let strong = matches!((c, o), (512, 512) | (2048, 2048));
        let (min_pages, min_joins) = if strong { (3, 2) } else { (2, 1) };
        assert_eq!(
            partition_of(&r),
            oracle_sizes(&m, &co),
            "{ctx}: partition against the §1.4 oracle"
        );
        assert!(
            r.key_pages >= min_pages,
            "{ctx}: 300 versions must span several groups, want at least {min_pages} key pages, got {}",
            r.key_pages
        );
        // Every version reads back through the refs at its own snapshot.
        let w = Walk::open(&r.pages, meta_of(&r, &co, ID)).expect("open");
        for v in 0..300u64 {
            let got = w
                .get(&r.refs, b"hot", 1_000 + v)
                .unwrap_or_else(|e| panic!("{ctx}: get at {}: {e}", 1_000 + v));
            assert_eq!(
                got.as_ref().map(own),
                m.get(b"hot", 1_000 + v),
                "{ctx}: get at {}",
                1_000 + v
            );
        }
        // Pages joined by CONT_NEXT / CONT_PREV.
        let kps = key_page_numbers(&r.pages, r.group_pages);
        let joined = kps
            .windows(2)
            .filter(|w| {
                hdr(&r.pages[w[0] as usize]).flags & CONT_NEXT != 0
                    && hdr(&r.pages[w[1] as usize]).flags & CONT_PREV != 0
            })
            .count();
        assert!(
            joined >= min_joins,
            "{ctx}: CONT_NEXT joins, want at least {min_joins}, got {joined}"
        );
    }
}

#[test]
fn differential_group_of_exactly_64_run_pages() {
    let mut rng = SimRng::new(64);
    for c in [0usize, 512] {
        // The trailing value is `C + 1` bytes, a run value at every tested
        // `C` (§1.1), so only the 64-page cap (§1.4 rule 4) closes the
        // first group: 4 x 65,536 B is exactly 64 run pages.
        let m = lens_model(&[65_536, 65_536, 65_536, 65_536, c + 1], 64);
        let co = cfg_co(c, 0);
        let ctx = format!("4 x 65,536 B then {} B (C = {c})", c + 1);
        let r = build_and_check(&m, &co, &ctx, &mut rng);
        let h = hdr(&r.pages[0]);
        assert_eq!(h.run_pages, 64, "{ctx}: a group of exactly 64 run pages");
        assert_eq!(h.n, 4, "{ctx}: the 5th entry starts a new group");
        assert_eq!(r.key_pages, 2, "{ctx}: key pages");
    }
}

#[test]
fn differential_values_ending_on_run_page_boundaries() {
    let mut rng = SimRng::new(4096);
    for lens in [
        vec![4096usize, 4096, 4096],
        vec![1000, 3096, 100, 3996, 8192],
        vec![2048, 2048],
    ] {
        let m = lens_model(&lens, 9);
        let co = cfg_co(0, 0);
        let ctx = format!("boundary run {lens:?}");
        let r = build_and_check(&m, &co, &ctx, &mut rng);
        let h = hdr(&r.pages[0]);
        let total: usize = lens.iter().sum();
        assert_eq!(total % PAGE_SIZE, 0, "test bug");
        assert_eq!(h.run_pages, total / PAGE_SIZE, "{ctx}: run_pages");
        assert_eq!(
            rend(&r.pages[0], &h, h.n - 1) as usize,
            total,
            "{ctx}: rend[n-1]"
        );
    }
}

#[test]
fn differential_large_values() {
    let mut rng = SimRng::new(0x1A26E);
    let mut m = Model::default();
    let lens = [65_537usize, 70_000, 131_072, 131_073, 200_000, 65_536];
    for (i, &len) in lens.iter().enumerate() {
        m.put(
            format!("big-{i}").as_bytes(),
            5 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
        m.put(
            format!("big-{i}").as_bytes(),
            1 + i as u64,
            Kind::Value,
            &value_bytes(&mut rng, len),
        );
    }
    for (c, o) in [(0usize, 0usize), (512, 512), (2048, 0)] {
        let ctx = format!("large values (C, O) = ({c}, {o})");
        let r = build_and_check(&m, &cfg_co(c, o), &ctx, &mut rng);
        assert!(r.large_pages > 0, "{ctx}: a large region");
    }
}

#[test]
fn differential_large_value_with_two_directory_pages() {
    // 33 MiB + 1: 529 segments, so two directory pages (509 entries each).
    let mut rng = SimRng::new(0x33);
    let len = 33 * 1024 * 1024 + 1;
    let mut m = Model::default();
    m.put(b"a", 1, Kind::Value, b"small");
    m.put(b"huge", 2, Kind::Value, &value_bytes(&mut rng, len));
    m.put(b"z", 3, Kind::Value, &value_bytes(&mut rng, 70_000));
    let co = cfg_co(0, 0);
    let r = build_and_check(&m, &co, "33 MiB + 1", &mut rng);
    let segments = len.div_ceil(SEGMENT_SIZE);
    let want = 2 + len.div_ceil(PAGE_SIZE) + 1 + 70_000usize.div_ceil(PAGE_SIZE);
    assert_eq!(segments, 529, "test bug");
    assert_eq!(r.large_pages as usize, want, "large pages");
}

#[test]
fn kinds_agree_with_lengths() {
    named::kinds_agree_with_lengths();
}

#[test]
fn empty_values_are_inline_and_all_plain_only_for_plain_pages() {
    // At C = 0 only a page of empty values with 4 valid head bytes has
    // ALL_PLAIN (§1.3).
    let mut m = Model::default();
    for i in 0..20u32 {
        m.put(format!("{i:02}-plain-key").as_bytes(), 9, Kind::Value, &[]);
    }
    let co = cfg_co(0, 0);
    let r = build(&m, &co, "empty values");
    let h = hdr(&r.pages[0]);
    assert_eq!(h.flags & ALL_PLAIN, ALL_PLAIN, "ALL_PLAIN on empty values");
    assert_eq!(h.flags & HAS_RUN, 0, "no run");
    assert_eq!(h.vheap_len, 0, "empty value heap");
    let kp = parse_key_page(&r.pages[0], 0, &ctx_of(&r, &co, ID)).expect("parse");
    assert!(
        kp.entries().iter().all(|e| e.kind == ValueKind::Inline),
        "an empty value is kind 0"
    );
    let mut m2 = m.clone();
    m2.put(b"99-plain-key", 9, Kind::Value, b"x");
    let r = build(&m2, &co, "one run value");
    assert_eq!(
        hdr(&r.pages[0]).flags & ALL_PLAIN,
        0,
        "no ALL_PLAIN with a run"
    );
}

#[test]
fn all_plain_with_exactly_4_key_bytes_past_cp() {
    // §1.3: ALL_PLAIN means every entry is an inline Value with 4 valid
    // head bytes. "k0000" and "k1111" share cp_len 1, so each key has
    // exactly 4 bytes past the prefix (all head bytes, no suffix): the
    // flag is set. With "k000" (3 bytes past the prefix) it is not.
    let co = cfg_co(1024, 0);
    for (first, plain) in [(b"k0000".as_slice(), true), (b"k000".as_slice(), false)] {
        let mut m = Model::default();
        m.put(first, 5, Kind::Value, b"v1");
        m.put(b"k1111", 6, Kind::Value, b"v2");
        let what = format!("ALL_PLAIN with {:?}", String::from_utf8_lossy(first));
        let r = build(&m, &co, &what);
        let h = hdr(&r.pages[0]);
        assert_eq!(h.cp, 1, "{what}: test bug: cp_len");
        assert_eq!(h.flags & ALL_PLAIN != 0, plain, "{what}: the flag");
        assert_region_eq(&r, &oracle_region(&m, &co, ID), &what);
        let back = read_scan(&r.pages, meta_of(&r, &co, ID))
            .unwrap_or_else(|e| panic!("{what}: scan: {e}"));
        assert_eq!(back.len(), 2, "{what}: entries read back");
    }
}
