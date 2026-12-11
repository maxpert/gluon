//! Slice 027: the builder rules of design 04 §1.1 and §1.4.
//!
//! - `Cutoffs`: the range `O ≤ C ≤ 2,048`, and the class table of §1.1.
//! - **Placement by kind**: every entry's kind code is the one §1.1 gives
//!   its length and `SAME_KEY` bit under `(C, O)`, including entry 0 of a
//!   page with `CONT_PREV` (`SAME_KEY` is object-wide).
//! - **The close rules**: the partition into key pages is exactly the greedy
//!   one of §1.4 (size with `rend` and `rhash`, `n ≤ 256`, the tie rule,
//!   the 64-page run cap), checked against the oracle in `groups_util`.
//! - **The run cap**: 8,000-byte values give 32 entries and 63 run pages per
//!   group (§1.4's density table); 65,536-byte values give a group of
//!   exactly 64 run pages; 4,096-byte values end exactly on page boundaries.
//! - **Any single entry fits a fresh group**: 1,024-byte keys with the
//!   largest inline, run and large values.
//! - **Space (the canary "a builder that pads each run value to a page")**:
//!   useful bytes are at least 90% of the group region at 1,100 to 8,000-byte
//!   values. 90% is V1's kill line (§8); V1 itself measures the share.
//! - Bad input is `InvalidArgument`.

mod groups_util;

use groups_util::*;

#[test]
fn cutoffs_range() {
    for (c, o) in [(0, 0), (1, 0), (1, 1), (1024, 0), (2048, 2048), (2048, 0)] {
        let got = Cutoffs::new(c, o);
        assert!(got.is_ok(), "Cutoffs::new({c}, {o}): {got:?}");
        let got = got.unwrap();
        assert_eq!((got.inline_max(), got.old_inline_max()), (c, o));
    }
    for (c, o) in [(2049, 0), (4096, 0), (0, 1), (100, 101), (2048, 2049)] {
        let got = Cutoffs::new(c, o);
        assert!(
            is_invalid_argument(&got),
            "Cutoffs::new({c}, {o}) must be InvalidArgument, got {got:?}"
        );
    }
}

#[test]
fn class_table_of_section_1_1() {
    let mut grid = cutoff_grid();
    grid.extend([(1, 0), (1, 1), (100, 99)]);
    for (c, o) in grid {
        let cu = cut(c, o);
        let lens = [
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
            65_535,
            65_536,
            65_537,
            67_108_864,
        ];
        for len in lens {
            for same in [false, true] {
                let want = class(c, o, Kind::Value, len, same);
                let got = cu.class(len, same);
                assert!(
                    matches!(got, Ok(k) if k == want),
                    "C={c} O={o}: class({len}, same_key={same}) = {got:?}, want {want:?}"
                );
            }
        }
        let got = cu.class(67_108_865, false);
        assert!(
            is_invalid_argument(&got),
            "C={c} O={o}: a value of 64 MiB + 1 must be InvalidArgument, got {got:?}"
        );
    }
}

/// Kind codes of every entry, from the raw key pages, in table order.
fn kinds_in_table(t: &GroupTable) -> Vec<(u8, bool)> {
    let mut out = Vec::new();
    for p in key_page_numbers(t) {
        let b = t.pages[p as usize].bytes();
        let h = hdr(b);
        for i in 0..h.n {
            let kb = b[kinds_at(i)];
            out.push((kb & 0x07, kb & SAME_KEY != 0));
        }
    }
    out
}

fn assert_placement(m: &Model, c: usize, o: usize, t: &GroupTable, ctx: &str) {
    let entries = m.entries();
    let got = kinds_in_table(t);
    assert_eq!(got.len(), entries.len(), "{ctx}: entry count in key pages");
    for (i, (e, (code, same))) in entries.iter().zip(&got).enumerate() {
        let want = class(c, o, e.kind, e.value.len(), e.same_key);
        assert_eq!(
            *same, e.same_key,
            "{ctx}: entry {i} (key {:02x?} seq {}): SAME_KEY",
            e.key, e.seq
        );
        assert_eq!(
            *code,
            want as u8,
            "{ctx}: entry {i} (key {:02x?} seq {}, {} B, SAME_KEY {}): kind code {code}, want {want:?}",
            e.key,
            e.seq,
            e.value.len(),
            e.same_key
        );
    }
}

#[test]
fn placement_by_kind_newest_and_older_versions() {
    let mut grid = cutoff_grid();
    grid.extend([(1, 0), (1, 1)]);
    for (c, o) in grid {
        let lens = [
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
            4095,
            4096,
            4097,
            65_536,
            65_537,
        ];
        let mut rng = SimRng::new(41);
        let mut m = Model::default();
        for (i, &len) in lens.iter().enumerate() {
            let key = format!("key{i:03}").into_bytes();
            // Newest, two older versions, and an older tombstone.
            m.put(&key, 400, Kind::Value, &value_bytes(&mut rng, len));
            m.put(&key, 300, Kind::Value, &value_bytes(&mut rng, len));
            m.put(&key, 200, Kind::Tombstone, &[]);
            m.put(&key, 100, Kind::Value, &value_bytes(&mut rng, len));
        }
        // A newest tombstone over older values.
        m.put(b"zz-dead", 900, Kind::Tombstone, &[]);
        m.put(b"zz-dead", 800, Kind::Value, &value_bytes(&mut rng, c + 1));
        let ctx = format!("fixed placement C={c} O={o}");
        let t = build(&m, c, o, &ctx);
        assert_placement(&m, c, o, &t, &ctx);
    }
}

#[test]
fn old_versions_at_page_starts_follow_cont_prev() {
    // 300 versions of 100-byte values: with O = 0 every version but the
    // newest is a RunValue, including entry 0 of every continuing page.
    for (c, o) in [(1024usize, 0usize), (1024, 1024), (1024, 64)] {
        let mut rng = SimRng::new(3);
        let mut m = Model::default();
        for v in 0..300u64 {
            m.put(b"k", 10_000 - v, Kind::Value, &value_bytes(&mut rng, 100));
        }
        let ctx = format!("fixed 300 versions C={c} O={o}");
        let t = build(&m, c, o, &ctx);
        assert_placement(&m, c, o, &t, &ctx);
        let kps = key_page_numbers(&t);
        assert!(
            kps.len() >= 2,
            "{ctx}: want several key pages, got {}",
            kps.len()
        );
        for (k, &p) in kps.iter().enumerate() {
            let b = t.pages[p as usize].bytes();
            let h = hdr(b);
            let kb0 = b[kinds_at(0)];
            assert_eq!(
                h.flags & CONT_PREV != 0,
                k > 0,
                "{ctx}: key page {k}: CONT_PREV"
            );
            assert_eq!(
                kb0 & SAME_KEY != 0,
                k > 0,
                "{ctx}: key page {k}: SAME_KEY on entry 0"
            );
            let want = if k == 0 {
                ValueKind::Inline
            } else {
                class(c, o, Kind::Value, 100, true)
            };
            assert_eq!(kb0 & 7, want as u8, "{ctx}: key page {k}: kind of entry 0");
        }
    }
}

/// The partition into key pages is exactly §1.4's greedy one.
fn assert_partition(m: &Model, c: usize, o: usize, t: &GroupTable, ctx: &str) {
    let want = oracle_table(m, c, o, OBJECT_ID, NONCE);
    let kps = key_page_numbers(t);
    let got_n: Vec<usize> = kps
        .iter()
        .map(|&p| hdr(t.pages[p as usize].bytes()).n)
        .collect();
    let want_n: Vec<usize> = want.partition.iter().map(|r| r.len()).collect();
    if got_n != want_n {
        let k = got_n
            .iter()
            .zip(&want_n)
            .position(|(a, b)| a != b)
            .unwrap_or(got_n.len().min(want_n.len()));
        let why = want.closed_by.get(k).copied().unwrap_or("end of input");
        panic!(
            "{ctx}: key page {k} holds {:?} entries, want {:?} (the oracle closes it by: {why}); \
             {} key pages, want {}",
            got_n.get(k),
            want_n.get(k),
            got_n.len(),
            want_n.len()
        );
    }
    let got_runs: Vec<usize> = kps
        .iter()
        .map(|&p| hdr(t.pages[p as usize].bytes()).run_pages)
        .collect();
    let want_runs: Vec<usize> = want.fence.iter().map(|f| f.run as usize).collect();
    assert_eq!(got_runs, want_runs, "{ctx}: run_pages per key page");
}

#[test]
fn close_rules_partition_matches_greedy_oracle() {
    for seed in seeds() {
        for (c, o) in cutoff_grid() {
            for shape in SHAPES {
                let ctx = format!("seed {seed} C={c} O={o} shape {shape:?}");
                let m = random_model(seed * 77 + c as u64 + o as u64, shape, 50, c, o, true);
                let t = build(&m, c, o, &ctx);
                assert_partition(&m, c, o, &t, &ctx);
            }
        }
    }
}

#[test]
fn close_rules_on_fixed_sets() {
    // Long keys with run values: pages close by size, rhash included.
    let mut rng = SimRng::new(11);
    let mut m = Model::default();
    for i in 0..24u64 {
        let mut key = vec![b'a' + (i % 26) as u8; 700 + (i as usize * 13) % 300];
        key[0] = i as u8;
        m.put(
            &key,
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 3000 + 1100 * (i as usize % 5)),
        );
    }
    let t = build(&m, 1024, 0, "fixed long keys");
    assert_partition(&m, 1024, 0, &t, "fixed long keys");

    // Many tiny entries: pages close at n = 256.
    let mut m = Model::default();
    for i in 0..700u64 {
        m.put(&(i as u32).to_be_bytes(), 1, Kind::Value, &[]);
    }
    let t = build(&m, 1024, 0, "fixed 700 tiny entries");
    assert_partition(&m, 1024, 0, &t, "fixed 700 tiny entries");
    assert_eq!(
        hdr(t.pages[0].bytes()).n,
        256,
        "fixed 700 tiny entries: n of page 0"
    );

    // Keys whose common prefix collapses after 16 entries: the tie rule.
    let mut m = Model::default();
    for i in 0..40u64 {
        let key = if i < 20 {
            format!("common-prefix-long/{i:04}").into_bytes()
        } else {
            format!("d{i:04}").into_bytes()
        };
        m.put(&key, 1, Kind::Value, b"v");
    }
    let t = build(&m, 1024, 0, "fixed tie rule");
    assert_partition(&m, 1024, 0, &t, "fixed tie rule");
    assert_eq!(hdr(t.pages[0].bytes()).n, 20, "fixed tie rule: n of page 0");
}

/// `n`, `run_pages` and the run length of each key page.
fn groups_shape(t: &GroupTable) -> Vec<(usize, usize, u32)> {
    key_page_numbers(t)
        .into_iter()
        .map(|p| {
            let b = t.pages[p as usize].bytes();
            let h = hdr(b);
            let len = if h.rend_off != 0 {
                rend(b, &h, h.n - 1)
            } else {
                0
            };
            (h.n, h.run_pages, len)
        })
        .collect()
}

fn key24(i: u64) -> Vec<u8> {
    format!("user:{i:019}").into_bytes()
}

#[test]
fn run_cap_8000_byte_values_give_32_entries_and_63_pages() {
    let mut rng = SimRng::new(8000);
    let mut m = Model::default();
    for i in 0..100u64 {
        m.put(&key24(i), 1 + i, Kind::Value, &value_bytes(&mut rng, 8000));
    }
    let t = build(&m, 1024, 0, "fixed 8,000 B");
    let shape = groups_shape(&t);
    for (k, &(n, run, len)) in shape.iter().enumerate().take(shape.len() - 1) {
        assert_eq!(
            (n, run, len),
            (32, 63, 256_000),
            "fixed 8,000 B: key page {k}: (n, run_pages, run length)"
        );
    }
    let (n, run, len) = *shape.last().unwrap();
    assert_eq!(
        (n, run, len),
        (4, 8, 32_000),
        "fixed 8,000 B: last key page"
    );
}

#[test]
fn run_cap_group_of_exactly_64_run_pages() {
    let mut rng = SimRng::new(64);
    let mut m = Model::default();
    for i in 0..9u64 {
        m.put(
            &key24(i),
            1 + i,
            Kind::Value,
            &value_bytes(&mut rng, 65_536),
        );
    }
    let t = build(&m, 2048, 0, "fixed 65,536 B");
    assert_eq!(
        groups_shape(&t),
        vec![(4, 64, 262_144), (4, 64, 262_144), (1, 16, 65_536)],
        "fixed 65,536 B: (n, run_pages, run length) per key page"
    );
    assert_eq!(
        t.meta.group_pages,
        3 + 64 + 64 + 16,
        "fixed 65,536 B: group_pages"
    );
    assert_eq!(t.meta.large_pages, 0, "fixed 65,536 B: large_pages");
}

#[test]
fn run_values_ending_on_page_boundaries() {
    let mut rng = SimRng::new(4096);
    let mut m = Model::default();
    for i in 0..70u64 {
        m.put(&key24(i), 1 + i, Kind::Value, &value_bytes(&mut rng, 4096));
    }
    let t = build(&m, 1024, 0, "fixed 4,096 B");
    assert_eq!(
        groups_shape(&t),
        vec![(64, 64, 262_144), (6, 6, 24_576)],
        "fixed 4,096 B: (n, run_pages, run length) per key page"
    );
    let r = Reader::open(&t.pages, t.meta).expect("fixed 4,096 B: open");
    assert_eq!(r.scan().expect("fixed 4,096 B: scan").len(), 70);
}

#[test]
fn any_single_entry_fits_a_fresh_group() {
    let mut rng = SimRng::new(1);
    let cases: [(&str, usize, usize); 4] = [
        ("inline 2,048 B at C = 2,048", 2048, 2048),
        ("run 65,536 B", 1024, 65_536),
        ("large 65,537 B", 1024, 65_537),
        ("run 2,049 B at C = 0", 0, 2049),
    ];
    for (name, c, len) in cases {
        let mut m = Model::default();
        for i in 0..6u8 {
            let mut key = vec![0xFF; 1024];
            key[0] = i;
            key[1023] = i;
            m.put(
                &key,
                1 + u64::from(i),
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
        }
        let ctx = format!("fixed 1,024-byte keys, {name}");
        let t = build(&m, c, 0, &ctx);
        assert_partition(&m, c, 0, &t, &ctx);
        let r = Reader::open(&t.pages, t.meta).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
        let got = r.scan().unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
        assert_eq!(got.len(), 6, "{ctx}: entries");
        for (g, e) in got.iter().zip(m.entries()) {
            assert!(
                g.key == e.key && g.value == e.value,
                "{ctx}: entry {:02x?}",
                &e.key[..2]
            );
        }
    }
}

#[test]
fn space_run_values_are_packed() {
    // Useful bytes (keys and values) over the group region. V1's kill line
    // is 90% (§8). A builder that pads each run value to a page stores a
    // 1,536-byte value in 4,096 bytes (37%).
    for len in [1100usize, 1536, 2000, 4500, 8000] {
        for shape in SHAPES {
            let mut rng = SimRng::new(len as u64);
            let mut m = Model::default();
            let mut i = 0u64;
            let mut useful = 0usize;
            let target = 2_000_000usize;
            while useful < target {
                let key = shape_key(shape, &mut rng, i);
                i += 1;
                if m.0.contains_key(&key) {
                    continue;
                }
                useful += key.len() + len;
                m.put(&key, i, Kind::Value, &value_bytes(&mut rng, len));
            }
            let ctx = format!("fixed space {len} B shape {shape:?}");
            let t = build(&m, 1024, 0, &ctx);
            assert_eq!(t.meta.large_pages, 0, "{ctx}: large_pages");
            let stored = t.meta.group_pages as usize * PAGE_SIZE;
            let share = useful as f64 / stored as f64;
            assert!(
                share >= 0.90,
                "{ctx}: useful bytes {useful} over {stored} stored = {:.1}%, want at least 90%",
                share * 100.0
            );
        }
    }
}

#[test]
fn bad_input_is_invalid_argument() {
    // Each case on a fresh builder: what a failed `add` leaves behind is not
    // specified.
    let cu = cut(1024, 0);
    let fresh = || GroupBuilder::new(cu, OBJECT_ID, NONCE);
    let r = fresh().add(&[0u8; 1025], 1, Kind::Value, b"v");
    assert!(is_invalid_argument(&r), "key of 1,025 bytes: {r:?}");
    let r = fresh().add(&[0u8; 1024], 1, Kind::Value, b"v");
    assert!(r.is_ok(), "key of 1,024 bytes: {r:?}");
    let r = fresh().add(b"k", 1, Kind::Tombstone, b"v");
    assert!(is_invalid_argument(&r), "tombstone with a value: {r:?}");
    let r = fresh().add(b"k", MAX_SEQ + 1, Kind::Value, b"v");
    assert!(is_invalid_argument(&r), "seq above MAX_SEQ: {r:?}");
    let big = vec![0u8; 67_108_865];
    let r = fresh().add(b"k", 1, Kind::Value, &big);
    assert!(is_invalid_argument(&r), "value of 64 MiB + 1: {r:?}");
    drop(big);

    let with_m = || {
        let mut b = fresh();
        b.add(b"m", 10, Kind::Value, b"v").expect("first entry");
        b
    };
    let r = with_m().add(b"a", 11, Kind::Value, b"v");
    assert!(
        is_invalid_argument(&r),
        "smaller key after a larger one: {r:?}"
    );
    let r = with_m().add(b"m", 10, Kind::Value, b"v");
    assert!(is_invalid_argument(&r), "repeated (key, seq): {r:?}");
    let r = with_m().add(b"m", 12, Kind::Value, b"v");
    assert!(is_invalid_argument(&r), "same key with a higher seq: {r:?}");
    let r = with_m().add(b"m", 9, Kind::Value, b"older");
    assert!(r.is_ok(), "older version of the same key: {r:?}");

    let r = fresh().finish();
    assert!(
        is_invalid_argument(&r),
        "finish with no entries: {:?}",
        r.map(|_| ())
    );
}
