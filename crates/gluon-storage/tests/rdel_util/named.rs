//! The fixed cases of slice 049b §4.1 and §4.3, by name. Each panics on a
//! failure. `tests/rdel_frag_oracle.rs` and `tests/rdel_frag_mem.rs` run
//! them as tests; `tests/rdel_frag_canary.rs` runs them with a bug
//! planted. Everything here runs on the calling thread (a planted bug
//! applies to the planting thread).

use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{self, MemFrags, Seq};

use super::oracle::{Frag, Raw, Tomb, show};
use super::{assert_frags_eq, build, build_by_insert, check_list, frags_of, mem_by_insert};

fn tomb(start: &[u8], end: Option<&[u8]>, seq: Seq) -> Tomb {
    Tomb {
        start: start.to_vec(),
        end: end.map(<[u8]>::to_vec),
        seq,
    }
}

fn frag(start: &[u8], end: Option<&[u8]>, seqs: &[Seq]) -> Frag {
    Frag {
        start: start.to_vec(),
        end: end.map(<[u8]>::to_vec),
        seqs: seqs.to_vec(),
    }
}

/// Checks `cover` of the flat list (built by `insert`), the same list
/// built by the builder, and the `MemFrags` built by `MemFrags::insert`,
/// against `want` at each `(key, snapshot)`.
fn check_covers(ctx: &str, tombs: &[Tomb], cases: &[(&[u8], Seq, Seq)]) {
    let flat = build_by_insert(tombs);
    check_list(&flat, ctx);
    let built = build(&frags_of(&flat));
    let mem = mem_by_insert(tombs);
    for &(k, s, want) in cases {
        let got = flat.cover(k, s);
        assert_eq!(got, want, "{ctx}: insert-built cover({}, {s})", show(k));
        let got = built.cover(k, s);
        assert_eq!(got, want, "{ctx}: builder-built cover({}, {s})", show(k));
        let got = mem.cover(k, s);
        assert_eq!(got, want, "{ctx}: MemFrags cover({}, {s})", show(k));
    }
}

fn nested() -> Vec<Tomb> {
    vec![tomb(b"a", Some(b"z"), 10), tomb(b"c", Some(b"f"), 20)]
}

/// §1.3: `[a, z) @ 10` and `[c, f) @ 20` give `[a, c) {10}`,
/// `[c, f) {20, 10}`, `[f, z) {10}`. `cover(d, 15) = 10`,
/// `cover(d, MAX_SEQ) = 20`, `cover(d, 9) = 0`.
pub fn snapshot_reads_nested_tombstones() {
    let ctx = "snapshot_reads_nested_tombstones";
    let tombs = nested();
    let want = vec![
        frag(b"a", Some(b"c"), &[10]),
        frag(b"c", Some(b"f"), &[20, 10]),
        frag(b"f", Some(b"z"), &[10]),
    ];
    let flat = build_by_insert(&tombs);
    assert_frags_eq(ctx, &frags_of(&flat), &want);
    let mem = mem_by_insert(&tombs);
    assert_frags_eq(
        &format!("{ctx} (MemFrags)"),
        &frags_of(&mem.to_list().expect("to_list")),
        &want,
    );
    check_covers(
        ctx,
        &tombs,
        &[
            (b"d", 15, 10),
            (b"d", MAX_SEQ, 20),
            (b"d", 9, 0),
            (b"d", 20, 20),
            (b"d", 19, 10),
            (b"d", 10, 10),
            (b"c", 15, 10),
            (b"e\xFF", 15, 10),
            (b"b", 15, 10),
            (b"b", MAX_SEQ, 10),
        ],
    );
}

/// `cover(z, MAX_SEQ) = 0`; `cover(a, MAX_SEQ) = 10`; `cover("", MAX_SEQ)
/// = 0`; and every fragment's end is outside it, on the small-list path
/// (12 fragments) and on the fence path (20).
pub fn cover_at_end_is_zero() {
    let ctx = "cover_at_end_is_zero";
    check_covers(
        ctx,
        &nested(),
        &[
            (b"z", MAX_SEQ, 0),
            (b"a", MAX_SEQ, 10),
            (b"", MAX_SEQ, 0),
            (b"f", MAX_SEQ, 10),
            (b"c", MAX_SEQ, 20),
            (b"y\xFF", MAX_SEQ, 10),
            (b"z\x00", MAX_SEQ, 0),
        ],
    );
    // A gap between two fragments: the first one's end is in it.
    let gap = [tomb(b"a", Some(b"c"), 1), tomb(b"d", Some(b"e"), 2)];
    check_covers(
        &format!("{ctx} (gap)"),
        &gap,
        &[
            (b"c", MAX_SEQ, 0),
            (b"c\x00", MAX_SEQ, 0),
            (b"d", MAX_SEQ, 2),
            (b"e", MAX_SEQ, 0),
        ],
    );
    // Disjoint single-key-ish ranges: 12 fragments (rank path) and 20
    // (fence path). Each end is the next key up, outside the fragment.
    for n in [12u8, 20] {
        let tombs: Vec<Tomb> = (0..n)
            .map(|i| tomb(&[b'a', 2 * i], Some(&[b'a', 2 * i + 1]), Seq::from(i) + 1))
            .collect();
        let mut cases: Vec<(Vec<u8>, Seq, Seq)> = Vec::new();
        for (i, t) in tombs.iter().enumerate() {
            cases.push((t.start.clone(), MAX_SEQ, i as Seq + 1));
            cases.push((t.end.clone().expect("bounded"), MAX_SEQ, 0));
        }
        let cases: Vec<(&[u8], Seq, Seq)> = cases
            .iter()
            .map(|(k, s, w)| (k.as_slice(), *s, *w))
            .collect();
        check_covers(&format!("{ctx} ({n} fragments)"), &tombs, &cases);
    }
}

/// `["", b) @ 3` covers `""`; `[m, ∞) @ 5` covers `0xFF × 1,024`.
pub fn unbounded_and_empty_start() {
    let ctx = "unbounded_and_empty_start";
    let tombs = [tomb(b"", Some(b"b"), 3), tomb(b"m", None, 5)];
    let flat = build_by_insert(&tombs);
    assert_frags_eq(
        ctx,
        &frags_of(&flat),
        &[frag(b"", Some(b"b"), &[3]), frag(b"m", None, &[5])],
    );
    let ff = vec![0xFF; 1024];
    check_covers(
        ctx,
        &tombs,
        &[
            (b"", MAX_SEQ, 3),
            (b"", 3, 3),
            (b"", 2, 0),
            (b"a", MAX_SEQ, 3),
            (b"b", MAX_SEQ, 0),
            (b"l\xFF", MAX_SEQ, 0),
            (b"m", MAX_SEQ, 5),
            (b"m", 4, 0),
            (&ff, MAX_SEQ, 5),
            (&ff, 5, 5),
            (&ff, 4, 0),
        ],
    );
}

/// `[a, c) @ 1` then `[c, e) @ 2` stay two fragments.
pub fn touching_lists_stay_apart() {
    let ctx = "touching_lists_stay_apart";
    let tombs = [tomb(b"a", Some(b"c"), 1), tomb(b"c", Some(b"e"), 2)];
    let want = [frag(b"a", Some(b"c"), &[1]), frag(b"c", Some(b"e"), &[2])];
    let flat = build_by_insert(&tombs);
    assert_frags_eq(ctx, &frags_of(&flat), &want);
    assert!(flat.is_canonical(), "{ctx}: is_canonical");
    assert_frags_eq(ctx, &frags_of(&range_del::canonical(&flat)), &want);
    let mem = mem_by_insert(&tombs);
    assert_frags_eq(
        &format!("{ctx} (MemFrags)"),
        &frags_of(&mem.to_list().expect("to_list")),
        &want,
    );
    check_covers(
        ctx,
        &tombs,
        &[
            (b"b", MAX_SEQ, 1),
            (b"c", MAX_SEQ, 2),
            (b"c", 1, 0),
            (b"d", MAX_SEQ, 2),
            (b"e", MAX_SEQ, 0),
        ],
    );
}

/// 10 nested tombstones over one key give a list of 10; every snapshot
/// between them answers correctly (the `first_le_u64` path).
pub fn long_list_uses_first_le() {
    let ctx = "long_list_uses_first_le";
    // [a, z) @ 10, [b, y) @ 20, ..., [j, q) @ 100: all hold "m".
    let tombs: Vec<Tomb> = (0..10u8)
        .map(|i| tomb(&[b'a' + i], Some(&[b'z' - i]), 10 * (Seq::from(i) + 1)))
        .collect();
    let flat = build_by_insert(&tombs);
    check_list(&flat, ctx);
    let i = flat
        .locate(b"m")
        .unwrap_or_else(|g| panic!("{ctx}: \"m\" in the gap before {g}"));
    let want: Vec<Seq> = (1..=10).rev().map(|i| 10 * i).collect();
    assert_eq!(flat.seqs(i), want.as_slice(), "{ctx}: the list at \"m\"");
    let raw = Raw::new(tombs.clone());
    let mem = mem_by_insert(&tombs);
    let built = build(&frags_of(&flat));
    let snaps: Vec<Seq> = (0..=111).chain([MAX_SEQ - 1, MAX_SEQ]).collect();
    for k in [&b"m"[..], b"j", b"p\xFF", b"q", b"a", b"i\xFF"] {
        for &s in &snaps {
            let w = raw.cover(k, s);
            assert_eq!(flat.cover(k, s), w, "{ctx}: cover({}, {s})", show(k));
            assert_eq!(
                built.cover(k, s),
                w,
                "{ctx}: builder cover({}, {s})",
                show(k)
            );
            assert_eq!(
                mem.cover(k, s),
                w,
                "{ctx}: MemFrags cover({}, {s})",
                show(k)
            );
        }
    }
}

/// `n` disjoint fragments whose starts share their first 8 bytes (the
/// head's top bit set): `[P ‖ 2i, P ‖ 2i ‖ 0x80) @ i + 1`, then every
/// third one again at a higher sequence (lists of 2). `n` fragments, gaps
/// between them, built by `insert`.
fn tie_tombs(n: u8) -> Vec<Tomb> {
    const P: [u8; 8] = [0xC1, 0xC1, 0, 0, 0xFF, 0x7F, 0x80, 0x01];
    let key = |tail: &[u8]| -> Vec<u8> { P.iter().chain(tail).copied().collect() };
    let mut v: Vec<Tomb> = (0..n)
        .map(|i| Tomb {
            start: key(&[2 * i]),
            end: Some(key(&[2 * i, 0x80])),
            seq: Seq::from(i) + 1,
        })
        .collect();
    for (seq, i) in (Seq::from(n) + 1..).zip((0..n).step_by(3)) {
        v.push(Tomb {
            start: key(&[2 * i]),
            end: Some(key(&[2 * i, 0x80])),
            seq,
        });
    }
    v
}

/// 20 fragments whose starts share their first 8 bytes: `cover` falls
/// back to full compares and agrees with the oracle (fence path); the
/// same with 12 fragments (`rank16_u64` path).
pub fn head_ties() {
    let ctx = "head_ties";
    for n in [12u8, 20, 16, 17, 1, 2] {
        let tombs = tie_tombs(n);
        let raw = Raw::new(tombs.clone());
        let flat = build_by_insert(&tombs);
        check_list(&flat, ctx);
        assert_eq!(flat.len(), usize::from(n), "{ctx}: fragments");
        assert_frags_eq(&format!("{ctx} ({n})"), &frags_of(&flat), &raw.fragments());
        let built = build(&frags_of(&flat));
        let mem = mem_by_insert(&tombs);
        let mut probes: Vec<Vec<u8>> = vec![
            Vec::new(),
            tombs[0].start[..8].to_vec(),
            tombs[0].start[..7].to_vec(),
            vec![0xC1, 0xC1, 0, 1],
            vec![0xFF; 1024],
        ];
        for t in &tombs {
            probes.extend(super::gens::near(&[], &t.start));
            probes.extend(super::gens::near(&[], t.end.as_ref().expect("bounded")));
            let mut x = t.start.clone();
            x.push(0x7F);
            probes.push(x);
            let mut x = t.start.clone();
            *x.last_mut().expect("16 bytes") = x[x.len() - 1].wrapping_sub(1);
            probes.push(x);
        }
        let snaps: Vec<Seq> = (0..=2 * Seq::from(n) + 2).chain([MAX_SEQ]).collect();
        let tag = format!("{ctx} ({n} fragments)");
        super::sweep_raw(&tag, &raw, &probes, &snaps, |k, s| flat.cover(k, s));
        super::sweep_raw(&format!("{tag}, builder"), &raw, &probes, &snaps, |k, s| {
            built.cover(k, s)
        });
        super::sweep_raw(
            &format!("{tag}, MemFrags"),
            &raw,
            &probes,
            &snaps,
            |k, s| mem.cover(k, s),
        );
    }
}

fn mk(i: u64) -> Vec<u8> {
    format!("k{i:04}").into_bytes()
}

/// §4.3: a `MemFrags` captured before 100 further inserts answers exactly
/// as it did, at every snapshot; and every later value answers an old
/// reader (a snapshot at or below the captured value's `max_seq`) as the
/// captured value did (§1.3: "a reader that loaded an older `visible` may
/// load the list after a later write").
pub fn old_reader_keeps_its_answer() {
    let ctx = "old_reader_keeps_its_answer";
    // A wide tombstone, then 60 narrow ones inside it: about 120
    // fragments, lists of 2 inside the narrow ones.
    let mut tombs = vec![tomb(&mk(0), Some(&mk(9999)), 1)];
    for i in 0..60 {
        tombs.push(tomb(&mk(i * 10), Some(&mk(i * 10 + 5)), 2 + i));
    }
    let m0 = mem_by_insert(&tombs);
    let old_max = m0.max_seq();
    assert_eq!(old_max, 61, "{ctx}: max_seq");
    assert!(
        m0.leaves().len() >= 4,
        "{ctx}: {} leaves",
        m0.leaves().len()
    );
    let mut probes: Vec<Vec<u8>> = (0..610).map(mk).collect();
    probes.push(Vec::new());
    probes.push(mk(9999));
    let snaps: Vec<Seq> = (0..=old_max + 1).chain([MAX_SEQ]).collect();
    let raw0 = Raw::new(tombs.clone());
    let answers: Vec<Vec<Seq>> = probes
        .iter()
        .map(|k| snaps.iter().map(|&s| m0.cover(k, s)).collect())
        .collect();
    for (k, row) in probes.iter().zip(&answers) {
        for (&s, &a) in snaps.iter().zip(row) {
            assert_eq!(
                a,
                raw0.cover(k, s),
                "{ctx}: captured cover({}, {s})",
                show(k)
            );
        }
    }
    let leaves0: Vec<_> = m0.leaves().to_vec();
    let flat0 = frags_of(&m0.to_list().expect("to_list"));
    // 100 further inserts, each overlapping fragments of the captured
    // value (so the leaves holding them are rewritten).
    let mut latest: Option<MemFrags> = None;
    let mut seq = old_max;
    for j in 0..100u64 {
        seq += 1;
        let i = (j * 7) % 60;
        let t = tomb(&mk(i * 10 + 2), Some(&mk(i * 10 + 3 + j % 5)), seq);
        let base = latest.as_ref().unwrap_or(&m0);
        let m = base
            .insert(&t.start, t.end.as_deref(), t.seq)
            .unwrap_or_else(|e| panic!("{ctx}: insert {j} refused: {e:?}"));
        tombs.push(t);
        // An old reader on the newest value.
        for (k, row) in probes.iter().zip(&answers) {
            for (&s, &a) in snaps.iter().zip(row) {
                if s > old_max {
                    continue;
                }
                let got = m.cover(k, s);
                assert_eq!(
                    got,
                    a,
                    "{ctx}: after insert {j}, old reader at snapshot {s}: cover({}) = {got}, \
                     was {a}",
                    show(k)
                );
            }
        }
        latest = Some(m);
    }
    let m = latest.expect("100 inserts");
    // The captured value itself is untouched.
    assert_eq!(m0.max_seq(), old_max, "{ctx}: captured max_seq");
    assert_eq!(
        m0.leaves().len(),
        leaves0.len(),
        "{ctx}: captured leaf count"
    );
    for (a, b) in m0.leaves().iter().zip(&leaves0) {
        assert!(
            std::sync::Arc::ptr_eq(a, b),
            "{ctx}: a captured leaf was replaced"
        );
    }
    assert_frags_eq(ctx, &frags_of(&m0.to_list().expect("to_list")), &flat0);
    for (k, row) in probes.iter().zip(&answers) {
        for (&s, &a) in snaps.iter().zip(row) {
            let got = m0.cover(k, s);
            assert_eq!(
                got,
                a,
                "{ctx}: captured value now answers cover({}, {s}) = {got}, was {a}",
                show(k)
            );
        }
    }
    // And the newest value agrees with the oracle at every snapshot.
    let raw = Raw::new(tombs);
    let snaps: Vec<Seq> = (0..=seq + 1).chain([MAX_SEQ]).collect();
    super::sweep_raw(&format!("{ctx}: newest"), &raw, &probes, &snaps, |k, s| {
        m.cover(k, s)
    });
}

/// §5 bench ruling B1 (heads and fences past the starts' common prefix
/// `cp`): starts sharing `ab`, the first of them `ab` itself, the last
/// `abz` and unbounded; 3 fragments (one leaf, `rank16_u64`), 20 (a
/// fence) and 40 (two `MemFrags` leaves). A key shorter than `cp` that is
/// a prefix of it (`a`) is below every start; a key equal to it (`ab`) is
/// in the first fragment; a key diverging inside it below (`aa…`) is
/// below every start, and above (`ac`, `b`, `FF`) is at or after the last
/// start, so the unbounded last fragment covers it. Checked on the list
/// built by `insert`, by the builder and by `MemFrags::insert`, through
/// `cover` and through `cover_with` at every available level.
pub fn prefix_divergence() {
    let ctx = "prefix_divergence";
    for n in [3u64, 20, 40] {
        // [ab, ab‖00) @ 1, [abc{i:03}, abc{i:03}‖00) @ i + 1, [abz, ∞) @ n.
        let mut tombs = vec![tomb(b"ab", Some(b"ab\x00"), 1)];
        for i in 1..n - 1 {
            let s = format!("abc{i:03}").into_bytes();
            let mut e = s.clone();
            e.push(0);
            tombs.push(tomb(&s, Some(&e), i + 1));
        }
        tombs.push(tomb(b"abz", None, n));
        let flat = build_by_insert(&tombs);
        check_list(&flat, ctx);
        assert_eq!(flat.len() as u64, n, "{ctx}: fragments");
        let built = build(&frags_of(&flat));
        let mem = mem_by_insert(&tombs);
        if n == 40 {
            assert!(
                mem.leaves().len() >= 2,
                "{ctx}: {} leaves",
                mem.leaves().len()
            );
        }
        let cases: Vec<(&[u8], Seq)> = vec![
            (b"", 0),
            (b"a", 0),
            (b"aa", 0),
            (b"aa\xFF\xFF", 0),
            (b"a\x00", 0),
            (b"ab", 1),
            (b"ab\x00", 0),
            (b"abc", 0),
            (b"abc001", 2),
            (b"aby", 0),
            (b"abz", n),
            (b"abz\x00", n),
            (b"ac", n),
            (b"ac\x00", n),
            (b"b", n),
            (b"\xFF", n),
        ];
        let kernels: Vec<&'static gluon_simd::Kernels> = gluon_simd::SimdLevel::available()
            .into_iter()
            .map(|l| gluon_simd::Kernels::for_level(l).expect("available level has a table"))
            .collect();
        for &(k, want) in &cases {
            for (s, w) in [(MAX_SEQ, want), (want, want), (want.saturating_sub(1), 0)] {
                let tag = format!("{ctx} ({n} fragments): cover({}, {s})", show(k));
                assert_eq!(flat.cover(k, s), w, "{tag}, insert-built");
                assert_eq!(built.cover(k, s), w, "{tag}, builder-built");
                assert_eq!(mem.cover(k, s), w, "{tag}, MemFrags");
                for kern in &kernels {
                    let lv = kern.level();
                    assert_eq!(flat.cover_with(kern, k, s), w, "{tag}, level {lv}");
                    assert_eq!(mem.cover_with(kern, k, s), w, "{tag}, MemFrags level {lv}");
                }
            }
            let loc = flat.locate(k);
            assert_eq!(
                loc,
                super::locate_brute(&frags_of(&flat), k),
                "{ctx}: locate({})",
                show(k)
            );
        }
    }
}
