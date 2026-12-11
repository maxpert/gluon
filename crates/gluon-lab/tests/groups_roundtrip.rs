//! Slice 027, acceptance 1: the differential round trip (design 04 §1.9,
//! "Differential").
//!
//! Every key and version goes through `GroupBuilder` and comes back through
//! `Reader` (`scan`, `group`, `get`) equal to a `BTreeMap` model, across:
//!
//! - `C` in {0, 512, 1,024, 2,048} and `O` in {0, 64, 256, `C`};
//! - value lengths from 0 B to 64 KiB, weighted to the class and page
//!   boundaries, plus large values over 64 KiB;
//! - the three key shapes of design 03 (P1's numbering);
//! - multi-version keys, tombstones, and 300 versions of one key;
//! - §1.9's edge list: lengths 0, 1, `C`, `C + 1`, 2,048, 2,049, 4,095,
//!   4,096, 4,097, 65,536 and 65,537, with `C` in {0, 1, 1,024, 2,048} and
//!   `O` in {0, `C`}, over design 03 §1.8's edge keys.
//!
//! Seeds: `GLUON_P3_SEEDS` (default 2) or `GLUON_P3_SEED` to replay one.
//! Every failure names its seed, or says the data set is fixed.

mod groups_util;

use groups_util::*;

/// Checks one built table against its model, through every read path.
fn check_roundtrip(model: &Model, c: usize, o: usize, t: &GroupTable, ctx: &str, rng: &mut SimRng) {
    let entries = model.entries();

    // Meta: what the footer would record.
    assert_eq!(t.meta.object_id, OBJECT_ID, "{ctx}: meta.object_id");
    assert_eq!(t.meta.nonce, NONCE, "{ctx}: meta.nonce");
    assert_eq!(t.meta.cutoffs, cut(c, o), "{ctx}: meta.cutoffs");
    assert_eq!(
        t.pages.len(),
        (t.meta.group_pages + t.meta.large_pages) as usize,
        "{ctx}: pages = group_pages + large_pages"
    );
    assert_eq!(
        t.fence.len(),
        t.meta.key_pages as usize,
        "{ctx}: one fence entry per key page"
    );

    let r = Reader::open(&t.pages, t.meta).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));

    // Scan: every entry, in internal order, with the class §1.1 gives it.
    let got = r.scan().unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
    assert_eq!(
        got.len(),
        entries.len(),
        "{ctx}: scan returned {} of {} entries",
        got.len(),
        entries.len()
    );
    for (i, (g, m)) in got.iter().zip(&entries).enumerate() {
        let want_kind = class(c, o, m.kind, m.value.len(), m.same_key);
        assert!(
            g.key == m.key && g.seq == m.seq && g.value == m.value && g.kind == want_kind,
            "{ctx}: entry {i}: got key {:02x?} seq {} kind {:?} value {} B; want key {:02x?} seq {} kind {:?} value {} B",
            g.key,
            g.seq,
            g.kind,
            g.value.len(),
            m.key,
            m.seq,
            want_kind,
            m.value.len()
        );
    }

    // Groups: the key pages tile the group region and hold the entries in order.
    let kps = r.key_page_numbers();
    assert_eq!(kps.len(), t.meta.key_pages as usize, "{ctx}: key pages");
    let mut via_groups = Vec::new();
    for (k, &p) in kps.iter().enumerate() {
        let g = r
            .group(p)
            .unwrap_or_else(|e| panic!("{ctx}: group({p}): {e}"));
        assert_eq!(g.page, p, "{ctx}: group {k} page");
        assert_eq!(t.fence[k].page, p, "{ctx}: fence[{k}].page");
        assert_eq!(t.fence[k].run as u32, g.run_pages, "{ctx}: fence[{k}].run");
        let g2 = r
            .group_at(&t.fence[k])
            .unwrap_or_else(|e| panic!("{ctx}: group_at(fence[{k}]): {e}"));
        assert_eq!(g, g2, "{ctx}: group and group_at disagree for key page {k}");
        let next = kps.get(k + 1).copied().unwrap_or(t.meta.group_pages);
        assert_eq!(
            p + 1 + g.run_pages,
            next,
            "{ctx}: key page {k} at {p} with {} run pages, next key page at {next}",
            g.run_pages
        );
        via_groups.extend(g.entries);
    }
    assert_eq!(
        via_groups, got,
        "{ctx}: groups concatenated differ from scan"
    );

    // Point reads at the latest snapshot, at each version, between versions,
    // below the oldest, and for keys that are not stored.
    let mut probes: Vec<(Vec<u8>, Seq)> = Vec::new();
    for (k, vs) in &model.0 {
        probes.push((k.clone(), MAX_SEQ));
        for std::cmp::Reverse(s) in vs.keys() {
            probes.push((k.clone(), *s));
            probes.push((k.clone(), s - 1));
        }
    }
    // Bound the cost in debug builds: every latest-snapshot probe, and a
    // seeded sample of the others.
    if probes.len() > 160 {
        let (latest, mut rest): (Vec<_>, Vec<_>) = probes.into_iter().partition(|p| p.1 == MAX_SEQ);
        let mut kept = latest;
        while kept.len() < 160 && !rest.is_empty() {
            let i = rng.below(rest.len() as u64) as usize;
            kept.push(rest.swap_remove(i));
        }
        probes = kept;
    }
    for _ in 0..32 {
        let mut k = model
            .0
            .keys()
            .nth(rng.below(model.0.len() as u64) as usize)
            .unwrap()
            .clone();
        match rng.below(3) {
            0 => k.push(0),
            1 => {
                if let Some(last) = k.last_mut() {
                    *last = last.wrapping_add(1);
                }
            }
            _ => {
                let len = 1 + rng.below(40) as usize;
                k = random_bytes(rng, len);
            }
        }
        probes.push((k, MAX_SEQ));
    }
    for (key, snap) in probes {
        let want = model.get(&key, snap);
        let got = r
            .get(&t.fence, &key, snap)
            .unwrap_or_else(|e| panic!("{ctx}: get({key:02x?}, {snap}): {e}"));
        let got = got.as_ref().map(own);
        assert!(
            got == want,
            "{ctx}: get({key:02x?}, snapshot {snap}): got {:?}, want {:?}",
            got.as_ref().map(|g| (g.0, g.1, g.2.len())),
            want.as_ref().map(|w| (w.0, w.1, w.2.len()))
        );
    }
}

#[test]
fn differential_every_cutoff_shape_and_value_size() {
    for seed in seeds() {
        for (c, o) in cutoff_grid() {
            for shape in SHAPES {
                let ctx = format!("seed {seed} C={c} O={o} shape {shape:?}");
                let model = random_model(seed * 1000 + c as u64 + o as u64, shape, 40, c, o, true);
                let t = build(&model, c, o, &ctx);
                let mut rng = SimRng::new(seed ^ 0xD1FF);
                check_roundtrip(&model, c, o, &t, &ctx, &mut rng);
            }
        }
    }
}

/// Design 03 §1.8's edge keys with §1.9's edge lengths.
fn edge_model(c: usize) -> Model {
    let lens = [
        0usize,
        1,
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
    let mut keys: Vec<Vec<u8>> = vec![
        vec![],
        vec![0x00],
        vec![0x00, 0x00],
        vec![0x7F],
        vec![0x80],
        vec![0xFF],
        vec![0xFF; 4],
        vec![0xFF; 5],
        vec![0xFF; 16],
        vec![0xFF; 1024],
        b"shared/prefix/".to_vec(),
        b"shared/prefix/a".to_vec(),
        b"shared/prefix/ab".to_vec(),
        b"shared/prefix/abcd".to_vec(),
        b"shared/prefix/abcde".to_vec(),
    ];
    let mut long = vec![b'x'; 1023];
    long.push(0x00);
    keys.push(long.clone());
    *long.last_mut().unwrap() = 0xFF;
    keys.push(long);
    keys.sort();
    keys.dedup();

    let mut rng = SimRng::new(0xED6E);
    let mut m = Model::default();
    let mut seq = 10_000;
    for (i, k) in keys.iter().enumerate() {
        // Newest version, then an older version, of different lengths.
        let a = lens[i % lens.len()];
        let b = lens[(i * 7 + 3) % lens.len()];
        seq += 10;
        m.put(k, seq, Kind::Value, &value_bytes(&mut rng, b));
        seq += 10;
        m.put(k, seq, Kind::Value, &value_bytes(&mut rng, a));
        if i % 3 == 0 {
            seq += 10;
            m.put(k, seq, Kind::Tombstone, &[]);
        }
    }
    m
}

#[test]
fn differential_edge_keys_and_lengths() {
    for c in [0usize, 1, 1024, 2048] {
        for o in [0usize, c] {
            let ctx = format!("fixed edge set C={c} O={o}");
            let model = edge_model(c);
            let t = build(&model, c, o, &ctx);
            let mut rng = SimRng::new(7);
            check_roundtrip(&model, c, o, &t, &ctx, &mut rng);
        }
    }
}

#[test]
fn differential_every_edge_length_new_and_old_version() {
    // One key per (length, position): the length as the newest version and
    // as an older one, so both columns of §1.1 are exercised for each.
    for c in [0usize, 1, 1024, 2048] {
        for o in [0usize, c] {
            let lens = [
                0usize,
                1,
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
            let mut rng = SimRng::new(c as u64 * 31 + o as u64);
            let mut m = Model::default();
            for (i, &len) in lens.iter().enumerate() {
                let key = format!("len{i:02}").into_bytes();
                m.put(&key, 100, Kind::Value, &value_bytes(&mut rng, len));
                m.put(&key, 200, Kind::Value, &value_bytes(&mut rng, len));
            }
            let ctx = format!("fixed edge lengths C={c} O={o}");
            let t = build(&m, c, o, &ctx);
            check_roundtrip(&m, c, o, &t, &ctx, &mut rng);
        }
    }
}

#[test]
fn differential_300_versions_of_one_key_across_groups() {
    for (c, o) in [(1024usize, 0usize), (1024, 1024), (0, 0), (2048, 256)] {
        let mut rng = SimRng::new(300);
        let mut m = Model::default();
        m.put(b"a-before", 1, Kind::Value, b"before");
        for v in 0..300u64 {
            let len = match v % 5 {
                0 => 100,
                1 => 1500,
                2 => 0,
                3 => 3000,
                _ => 40,
            };
            if v % 17 == 16 {
                m.put(b"hot-key", 1000 + v, Kind::Tombstone, &[]);
            } else {
                m.put(
                    b"hot-key",
                    1000 + v,
                    Kind::Value,
                    &value_bytes(&mut rng, len),
                );
            }
        }
        m.put(b"z-after", 5, Kind::Value, b"after");
        let ctx = format!("fixed 300 versions C={c} O={o}");
        let t = build(&m, c, o, &ctx);
        assert!(
            t.meta.key_pages >= 3,
            "{ctx}: 300 versions should span several groups, got {} key pages",
            t.meta.key_pages
        );
        check_roundtrip(&m, c, o, &t, &ctx, &mut rng);
    }
}

#[test]
fn differential_large_values() {
    let lens = [65_537usize, 65_536, 131_072, 131_073, 200_000, 1, 0, 70_000];
    for (c, o) in [(1024usize, 0usize), (0, 0), (2048, 2048)] {
        let mut rng = SimRng::new(0x1A2CE);
        let mut m = Model::default();
        for (i, &len) in lens.iter().enumerate() {
            let key = format!("large{i}").into_bytes();
            m.put(
                &key,
                50 + i as u64,
                Kind::Value,
                &value_bytes(&mut rng, len),
            );
            // An older large version too: large whatever SAME_KEY says.
            m.put(
                &key,
                10 + i as u64,
                Kind::Value,
                &value_bytes(&mut rng, 65_537 + i),
            );
        }
        let ctx = format!("fixed large values C={c} O={o}");
        let t = build(&m, c, o, &ctx);
        assert!(t.meta.large_pages > 0, "{ctx}: no large region");
        check_roundtrip(&m, c, o, &t, &ctx, &mut rng);
    }
}

#[test]
fn differential_many_versions_per_key_random() {
    for seed in seeds() {
        for (c, o) in [(1024usize, 0usize), (512, 64), (2048, 2048)] {
            let mut rng = SimRng::new(seed ^ 0x3E25);
            let mut m = Model::default();
            let mut seq = 1;
            for k in 0..12u64 {
                let key = shape_key(Shape::TenantEntityId, &mut rng, k);
                if m.0.contains_key(&key) {
                    continue;
                }
                for _ in 0..(1 + rng.below(40)) {
                    seq += 1 + rng.below(5);
                    if rng.chance(1, 8) {
                        m.put(&key, seq, Kind::Tombstone, &[]);
                    } else {
                        let len = value_len(&mut rng, c, o, false);
                        m.put(&key, seq, Kind::Value, &value_bytes(&mut rng, len));
                    }
                }
            }
            let ctx = format!("seed {seed} many versions C={c} O={o}");
            let t = build(&m, c, o, &ctx);
            check_roundtrip(&m, c, o, &t, &ctx, &mut rng);
        }
    }
}
