//! Slice 049b, acceptance §4.1 and §4.2: `FragList`, its builder, and the
//! fragmenter (`insert`, `merge`, `prune`, `clip`, `canonical`) against the
//! brute-force oracle `rdel_util::oracle::Raw`.
//!
//! **How "after every call" is checked.** After every call the output is
//! checked structurally (`rdel_util::check_list`) and compared with the
//! oracle's canonical fragment list (`Raw::fragments`). For a canonical
//! output that compare is the same as `cover = Raw::cover` at every key and
//! every snapshot (the canonical list of a cover function is unique). On
//! top, `cover` itself is swept against the oracle: after each `insert` at
//! every snapshot for the probes around the new tombstone, and after each
//! sequence of calls for every probe and every snapshot (all snapshots at
//! or above the `oldest` used so far). Outputs that need not be canonical
//! (`prune`) are compared after joining touching equal lists on both
//! sides.
//!
//! **Review 1, M1** (`merge` is bounded): `merged_totals` equals the
//! merged list's totals; `merge` at exactly its limit succeeds and one
//! byte under returns `TooLarge`; the blow-up case (one fragment of 2,000
//! sequences merged with 2,000 single-key fragments inside it) is counted
//! exactly and refused. The `u32`-offset refusal needs the unit-test hook
//! and is in `src/range_del/guard_tests.rs`; the "allocates nothing" half
//! is in `tests/rdel_frag_alloc.rs`.
//!
//! Seeds: `GLUON_RDEL_SEEDS` (default 50), `GLUON_RDEL_SEED=n` replays one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_frag_oracle`.

mod rdel_util;

use gluon_storage::Error;
use gluon_storage::fence::{FenceIndex, FenceKeys};
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{
    self, FENCE_ABOVE, FIRST_LE_ABOVE, FragError, FragList, FragListBuilder, LEAF_FRAGMENTS, Seq,
    Totals,
};

use rdel_util::oracle::{Frag, Raw, Tomb, canon, contains, show};
use rdel_util::{
    assert_frags_eq, build, build_by_insert, check_list, for_each_seed, frags_of, gens, is_canon,
    locate_brute, named, probes_near, seeds, sweep, sweep_raw,
};

// ---------------------------------------------------------------------------
// Constants and the empty list

#[test]
fn constants_match_the_spec() {
    assert_eq!(LEAF_FRAGMENTS, 32);
    assert_eq!(FENCE_ABOVE, 16);
    assert_eq!(FIRST_LE_ABOVE, 4);
}

#[test]
fn types_are_send_and_sync() {
    fn check<T: Send + Sync>() {}
    check::<FragList>();
    check::<range_del::MemFrags>();
}

#[test]
fn empty_list() {
    let e = FragList::empty();
    assert_eq!(e.len(), 0);
    assert!(e.is_empty());
    assert_eq!(e.min_seq(), 0);
    assert_eq!(e.max_seq(), 0);
    assert_eq!(e.seq_count(), 0);
    assert_eq!(e.key_bytes(), 0);
    assert!(e.is_canonical());
    for k in [&b""[..], b"a", &[0xFF; 1024]] {
        assert_eq!(e.locate(k), Err(0), "locate({})", show(k));
        for s in [0, 1, MAX_SEQ] {
            assert_eq!(e.cover(k, s), 0, "cover({}, {s})", show(k));
        }
    }
    check_list(&e, "empty");
    let b = FragListBuilder::with_capacity(0, 0, 0).finish();
    check_list(&b, "empty builder");
    assert_eq!(b, e, "an empty builder gives the empty list");
    assert_eq!(
        range_del::merge(&[], u64::MAX).expect("merge").len(),
        0,
        "merge of nothing"
    );
    assert_eq!(
        range_del::merge(&[&e, &e], u64::MAX).expect("merge").len(),
        0,
        "merge of empties"
    );
    assert_eq!(range_del::canonical(&e).len(), 0);
    assert_eq!(range_del::clip(&e, Some(b"a"), Some(b"b")).len(), 0);
    assert_eq!(range_del::prune(&e, 5, |_, _| true).len(), 0);
}

// ---------------------------------------------------------------------------
// The fixed cases (rdel_util/named.rs)

#[test]
fn snapshot_reads_nested_tombstones() {
    named::snapshot_reads_nested_tombstones();
}

#[test]
fn cover_at_end_is_zero() {
    named::cover_at_end_is_zero();
}

#[test]
fn unbounded_and_empty_start() {
    named::unbounded_and_empty_start();
}

#[test]
fn touching_lists_stay_apart() {
    named::touching_lists_stay_apart();
}

#[test]
fn long_list_uses_first_le() {
    named::long_list_uses_first_le();
}

#[test]
fn head_ties() {
    named::head_ties();
}

// ---------------------------------------------------------------------------
// The builder

fn push_one(start: &[u8], end: Option<&[u8]>, seqs: &[Seq]) -> Result<(), FragError> {
    FragListBuilder::with_capacity(1, seqs.len(), start.len() + end.map_or(0, <[u8]>::len))
        .push(start, end, seqs)
}

fn push_two(
    first: (&[u8], Option<&[u8]>, &[Seq]),
    second: (&[u8], Option<&[u8]>, &[Seq]),
) -> Result<(), FragError> {
    let mut b = FragListBuilder::with_capacity(2, 4, 64);
    b.push(first.0, first.1, first.2)
        .unwrap_or_else(|e| panic!("first push refused: {e:?}"));
    b.push(second.0, second.1, second.2)
}

/// §4.1: each structural violation is its `FragError`, never a panic.
#[test]
fn builder_rejects_each_violation() {
    let long = vec![b'a'; 1025];
    let long_hi = vec![0xFF; 1025];
    assert_eq!(
        push_one(&long, None, &[1]),
        Err(FragError::KeyTooLong),
        "1,025-byte start"
    );
    assert_eq!(
        push_one(b"a", Some(&long_hi), &[1]),
        Err(FragError::KeyTooLong),
        "1,025-byte end"
    );
    assert_eq!(
        push_one(b"b", Some(b"b"), &[1]),
        Err(FragError::EmptyRange),
        "start = end"
    );
    assert_eq!(
        push_one(b"c", Some(b"b"), &[1]),
        Err(FragError::EmptyRange),
        "start > end"
    );
    assert_eq!(
        push_one(b"", Some(b""), &[1]),
        Err(FragError::EmptyRange),
        "[\"\", \"\")"
    );
    assert_eq!(
        push_two((b"a", Some(b"c"), &[1]), (b"b", Some(b"d"), &[2])),
        Err(FragError::Unsorted),
        "start below the previous end"
    );
    assert_eq!(
        push_two((b"c", Some(b"d"), &[1]), (b"a", Some(b"b"), &[2])),
        Err(FragError::Unsorted),
        "start below the previous start"
    );
    assert_eq!(
        push_two((b"a", None, &[1]), (b"b", Some(b"c"), &[2])),
        Err(FragError::UnboundedNotLast),
        "an unbounded fragment followed by another"
    );
    assert_eq!(
        push_two((b"a", None, &[1]), (b"b", None, &[2])),
        Err(FragError::UnboundedNotLast),
        "two unbounded fragments"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[]),
        Err(FragError::NoSeqs),
        "an empty list"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[1, 2]),
        Err(FragError::SeqsNotDescending),
        "ascending"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[3, 3]),
        Err(FragError::SeqsNotDescending),
        "repeated"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[9, 5, 7]),
        Err(FragError::SeqsNotDescending),
        "unsorted"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[0]),
        Err(FragError::SeqOutOfRange),
        "sequence 0"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[5, 0]),
        Err(FragError::SeqOutOfRange),
        "a trailing 0"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[MAX_SEQ + 1]),
        Err(FragError::SeqOutOfRange),
        "above MAX_SEQ"
    );
    assert_eq!(
        push_one(b"a", Some(b"b"), &[u64::MAX, 3]),
        Err(FragError::SeqOutOfRange),
        "u64::MAX"
    );
}

/// The builder accepts the edges of every rule: 1,024-byte keys, an empty
/// start, touching fragments (with equal lists too), `MAX_SEQ` and 1, an
/// unbounded last fragment.
#[test]
fn builder_accepts_the_edges() {
    let k1024 = vec![0xFF; 1024];
    let mut k1023 = vec![0xFF; 1023];
    k1023.push(0xFE);
    let frags = vec![
        Frag {
            start: b"".to_vec(),
            end: Some(b"a".to_vec()),
            seqs: vec![MAX_SEQ, 1],
        },
        Frag {
            start: b"a".to_vec(),
            end: Some(b"b".to_vec()),
            seqs: vec![7],
        },
        // Touching with an equal list: allowed here, not canonical.
        Frag {
            start: b"b".to_vec(),
            end: Some(b"c".to_vec()),
            seqs: vec![7],
        },
        Frag {
            start: k1023.clone(),
            end: Some(k1024.clone()),
            seqs: vec![3, 2],
        },
        Frag {
            start: k1024.clone(),
            end: None,
            seqs: vec![MAX_SEQ],
        },
    ];
    let l = build(&frags);
    check_list(&l, "edges");
    assert_frags_eq("edges", &frags_of(&l), &frags);
    assert!(!l.is_canonical(), "touching equal lists are not canonical");
    assert_eq!(l.min_seq(), 1);
    assert_eq!(l.max_seq(), MAX_SEQ);
    assert_eq!(l.seq_count(), 7);
    assert_eq!(
        l.key_bytes(),
        // ["", a): 1; [a, b): 2; [b, c): 2; [k1023, k1024): 2,048; [k1024, inf): 1,024.
        (1 + 2 + 2 + 2048 + 1024) as u64
    );
    assert_eq!(l.cover(b"", MAX_SEQ), MAX_SEQ);
    assert_eq!(l.cover(b"", MAX_SEQ - 1), 1);
    assert_eq!(l.cover(b"b", MAX_SEQ), 7);
    assert_eq!(l.cover(b"c", MAX_SEQ), 0);
    assert_eq!(l.cover(&k1024, MAX_SEQ), MAX_SEQ);
    assert_eq!(l.cover(&k1024, MAX_SEQ - 1), 0);
    assert_eq!(l.cover(&k1023, 2), 2);
    assert!(range_del::canonical(&l).is_canonical());
    assert_eq!(range_del::canonical(&l).len(), 4);
}

// ---------------------------------------------------------------------------
// `locate` and the structural invariants over built lists

/// §4.1: `locate` equals a brute-force scan for every probe, over lists
/// built by `insert` and by the builder.
#[test]
fn locate_matches_brute_force() {
    for_each_seed("locate_matches_brute_force", &seeds(), |seed| {
        let c = gens::case(seed);
        let l = build_by_insert(&c.tombs);
        check_list(&l, "insert-built");
        let frags = frags_of(&l);
        let b = build(&frags);
        check_list(&b, "builder-built");
        assert_eq!(b, l, "builder-built vs insert-built");
        for k in &c.probes {
            let want = locate_brute(&frags, k);
            assert_eq!(l.locate(k), want, "locate({})", show(k));
            assert_eq!(b.locate(k), want, "builder: locate({})", show(k));
        }
    });
}

// ---------------------------------------------------------------------------
// `insert`

/// §4.2: a list built by `insert` from empty, tombstone by tombstone in
/// sequence order, gives `cover = Raw::cover`, and is canonical, after
/// every call. The input of every call is unchanged.
#[test]
fn insert_matches_oracle() {
    for_each_seed("insert_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut raw = Raw::default();
        let mut l = FragList::empty();
        for (i, t) in c.tombs.iter().enumerate() {
            let ctx = format!("insert {i} of {t:?}");
            let before = frags_of(&l);
            let clone = l.clone();
            let next = range_del::insert(&l, &t.start, t.end.as_deref(), t.seq)
                .unwrap_or_else(|e| panic!("{ctx}: refused: {e:?}"));
            assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(&l), &before);
            assert_eq!(l, clone, "{ctx}: input differs from its clone");
            raw.t.push(t.clone());
            check_list(&next, &ctx);
            assert_frags_eq(&ctx, &frags_of(&next), &raw.fragments());
            assert!(next.is_canonical(), "{ctx}: output not canonical");
            sweep_raw(&ctx, &raw, &probes_near(&c.pool, t), &c.snaps, |k, s| {
                next.cover(k, s)
            });
            l = next;
        }
        sweep_raw("insert: final list", &raw, &c.probes, &c.snaps, |k, s| {
            l.cover(k, s)
        });
    });
}

/// One refused insert: what, start, end, sequence.
type BadInsert<'a> = (&'a str, &'a [u8], Option<&'a [u8]>, Seq);

/// §2 "Semantics": `insert` needs `1 <= r <= MAX_SEQ`, `r > max_seq()`,
/// bounds of at most 1,024 bytes and `start < end` when bounded; otherwise
/// `InvalidArgument`, and the input is unchanged.
#[test]
fn insert_rejects_invalid_arguments() {
    let l = build_by_insert(&[
        Tomb {
            start: b"a".to_vec(),
            end: Some(b"z".to_vec()),
            seq: 10,
        },
        Tomb {
            start: b"c".to_vec(),
            end: Some(b"f".to_vec()),
            seq: 20,
        },
    ]);
    let before = frags_of(&l);
    let long = vec![b'a'; 1025];
    let cases: Vec<BadInsert<'_>> = vec![
        ("r = max_seq", b"a", Some(b"b"), 20),
        ("r < max_seq", b"a", Some(b"b"), 15),
        ("r = 0", b"a", Some(b"b"), 0),
        ("r > MAX_SEQ", b"a", Some(b"b"), MAX_SEQ + 1),
        ("start = end", b"b", Some(b"b"), 21),
        ("start > end", b"c", Some(b"b"), 21),
        ("end = \"\"", b"", Some(b""), 21),
        ("1,025-byte start", &long, None, 21),
        ("1,025-byte end", b"a", Some(&long), 21),
    ];
    for (what, s, e, r) in cases {
        match range_del::insert(&l, s, e, r) {
            Err(Error::InvalidArgument(_)) => {}
            Err(other) => panic!("{what}: {other:?}, want InvalidArgument"),
            Ok(x) => panic!("{what}: accepted, gave {:?}", frags_of(&x)),
        }
        assert_frags_eq(what, &frags_of(&l), &before);
    }
    // From the empty list, `r = 0` is still refused.
    assert!(matches!(
        range_del::insert(&FragList::empty(), b"a", None, 0),
        Err(Error::InvalidArgument(_))
    ));
    // The edges are accepted.
    let k1024 = vec![0xFF; 1024];
    let ok = range_del::insert(&l, &k1024, None, MAX_SEQ).expect("1,024-byte start, MAX_SEQ");
    check_list(&ok, "edge insert");
    assert_eq!(ok.cover(&k1024, MAX_SEQ), MAX_SEQ);
    let ok = range_del::insert(&l, b"", Some(&k1024), 21).expect("empty start, 1,024-byte end");
    check_list(&ok, "edge insert 2");
    assert_eq!(ok.cover(b"", MAX_SEQ), 21);
    assert_eq!(ok.cover(&k1024, MAX_SEQ), 0);
}

// ---------------------------------------------------------------------------
// `merge`

/// Splits `tombs` at random into 1 to 8 groups (each in sequence order).
fn split_groups(rng: &mut SimRng, tombs: &[Tomb]) -> Vec<Vec<Tomb>> {
    let k = 1 + rng.below(8) as usize;
    let mut groups: Vec<Vec<Tomb>> = vec![Vec::new(); k];
    for t in tombs {
        groups[rng.below(k as u64) as usize].push(t.clone());
    }
    groups
}

fn shuffle<T>(rng: &mut SimRng, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        let j = rng.below(i as u64 + 1) as usize;
        v.swap(i, j);
    }
}

/// §4.2: the tombstones split at random into 1 to 8 lists, each built by
/// `insert`; `merge` of those equals the oracle of the union, and equals
/// the list built from all of them by `insert`. The inputs are unchanged.
#[test]
fn merge_matches_oracle() {
    for_each_seed("merge_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut rng = SimRng::new(seed ^ 0x4D45_5247);
        let raw = Raw::new(c.tombs.clone());
        let full = build_by_insert(&c.tombs);
        let mut lists: Vec<FragList> = split_groups(&mut rng, &c.tombs)
            .iter()
            .map(|g| build_by_insert(g))
            .collect();
        shuffle(&mut rng, &mut lists);
        let before: Vec<Vec<Frag>> = lists.iter().map(frags_of).collect();
        let clones: Vec<FragList> = lists.clone();
        let refs: Vec<&FragList> = lists.iter().collect();
        let merged = range_del::merge(&refs, u64::MAX).expect("merge");
        for (i, l) in lists.iter().enumerate() {
            assert_frags_eq(
                &format!("merge: input {i} changed"),
                &frags_of(l),
                &before[i],
            );
            assert_eq!(*l, clones[i], "merge: input {i} differs from its clone");
        }
        let ctx = format!("merge of {} lists", lists.len());
        check_list(&merged, &ctx);
        assert_frags_eq(&ctx, &frags_of(&merged), &raw.fragments());
        assert_frags_eq(
            &format!("{ctx} vs insert"),
            &frags_of(&merged),
            &frags_of(&full),
        );
        assert_eq!(merged, full, "{ctx}: vs the list built by insert");
        sweep_raw(&ctx, &raw, &c.probes, &c.snaps, |k, s| merged.cover(k, s));
        // One input, and an empty input beside it.
        let empty = FragList::empty();
        let one = range_del::merge(&[&full], u64::MAX).expect("merge");
        assert_frags_eq("merge of one", &frags_of(&one), &frags_of(&full));
        let two = range_del::merge(&[&empty, &full, &empty], u64::MAX).expect("merge");
        assert_frags_eq("merge with empties", &frags_of(&two), &frags_of(&full));
    });
}

/// `merge` splits at every boundary of every input, also where the inputs
/// overlap partly, and unions the lists descending.
#[test]
fn merge_fixed_overlaps() {
    let a = build_by_insert(&[
        Tomb {
            start: b"a".to_vec(),
            end: Some(b"m".to_vec()),
            seq: 3,
        },
        Tomb {
            start: b"p".to_vec(),
            end: None,
            seq: 8,
        },
    ]);
    let b = build_by_insert(&[
        Tomb {
            start: b"f".to_vec(),
            end: Some(b"q".to_vec()),
            seq: 5,
        },
        Tomb {
            start: b"g".to_vec(),
            end: Some(b"h".to_vec()),
            seq: 9,
        },
    ]);
    let m = range_del::merge(&[&b, &a], u64::MAX).expect("merge");
    check_list(&m, "merge_fixed_overlaps");
    let f = |s: &[u8], e: Option<&[u8]>, q: &[Seq]| Frag {
        start: s.to_vec(),
        end: e.map(<[u8]>::to_vec),
        seqs: q.to_vec(),
    };
    assert_frags_eq(
        "merge_fixed_overlaps",
        &frags_of(&m),
        &[
            f(b"a", Some(b"f"), &[3]),
            f(b"f", Some(b"g"), &[5, 3]),
            f(b"g", Some(b"h"), &[9, 5, 3]),
            f(b"h", Some(b"m"), &[5, 3]),
            f(b"m", Some(b"p"), &[5]),
            f(b"p", Some(b"q"), &[8, 5]),
            f(b"q", None, &[8]),
        ],
    );
}

// ---------------------------------------------------------------------------
// `prune`

/// A random `oldest` for `tombs`: 0, `MAX_SEQ`, a tombstone's sequence or
/// one below it, or anything between.
fn pick_oldest(rng: &mut SimRng, tombs: &[Tomb]) -> Seq {
    let t = &tombs[rng.below(tombs.len() as u64) as usize];
    match rng.below(6) {
        0 => 0,
        1 => MAX_SEQ,
        2 => t.seq,
        3 => t.seq - 1,
        _ => rng.below(tombs.last().map_or(1, |t| t.seq) + 2),
    }
}

/// A deterministic drop predicate of a fragment's bounds, salted by `salt`.
fn pred(salt: u64) -> impl Fn(&[u8], Option<&[u8]>) -> bool + Copy {
    move |s: &[u8], e: Option<&[u8]>| {
        let mut h = salt ^ 0xCBF2_9CE4_8422_2325;
        for &b in s
            .iter()
            .chain([0x5Au8].iter())
            .chain(e.unwrap_or(b"\x01inf"))
        {
            h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
        }
        h & 4 != 0
    }
}

/// The plain result of `prune`: per fragment, the sequences above
/// `oldest`, plus the newest at or below it unless `drop(start, end)`;
/// fragments left empty dropped.
fn prune_plain(
    frags: &[Frag],
    oldest: Seq,
    drop: impl Fn(&[u8], Option<&[u8]>) -> bool,
) -> Vec<Frag> {
    let mut out = Vec::new();
    for f in frags {
        let mut seqs: Vec<Seq> = f.seqs.iter().copied().filter(|&s| s > oldest).collect();
        if let Some(&floor) = f.seqs.iter().find(|&&s| s <= oldest)
            && !drop(&f.start, f.end.as_deref())
        {
            seqs.push(floor);
        }
        if !seqs.is_empty() {
            out.push(Frag {
                start: f.start.clone(),
                end: f.end.clone(),
                seqs,
            });
        }
    }
    out
}

fn check_pruned(ctx: &str, l: &FragList, oldest: Seq) {
    check_list(l, ctx);
    for i in 0..l.len() {
        let low = l.seqs(i).iter().filter(|&&s| s <= oldest).count();
        assert!(
            low <= 1,
            "{ctx}: fragment {i} keeps {low} sequences at or below oldest {oldest}"
        );
    }
}

/// §4.2 `prune` at a random `oldest`:
/// - with `|_, _| false`, `cover` is unchanged for every snapshot `>= oldest`;
/// - with a random predicate, fragments where it holds answer `c` when
///   `c > oldest` and 0 otherwise (`c` the oracle's answer);
/// - no fragment is left with an empty list; every list holds at most one
///   sequence at or below `oldest`;
/// - the inputs are unchanged; a second prune at a higher `oldest` keeps
///   the property for snapshots at or above it.
#[test]
fn prune_matches_oracle() {
    for_each_seed("prune_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut rng = SimRng::new(seed ^ 0x5052_554E);
        let raw = Raw::new(c.tombs.clone());
        let full = build_by_insert(&c.tombs);
        let frags = frags_of(&full);
        let clone = full.clone();
        let oldest = pick_oldest(&mut rng, &c.tombs);
        let snaps: Vec<Seq> = c.snaps.iter().copied().filter(|&s| s >= oldest).collect();

        // A flush: nothing dropped beyond the rule.
        let ctx = format!("prune(oldest {oldest}, false)");
        let p = range_del::prune(&full, oldest, |_, _| false);
        assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(&full), &frags);
        assert_eq!(full, clone, "{ctx}: input differs from its clone");
        check_pruned(&ctx, &p, oldest);
        assert_frags_eq(
            &ctx,
            &canon(frags_of(&p)),
            &canon(prune_plain(&frags, oldest, |_, _| false)),
        );
        sweep_raw(&ctx, &raw, &c.probes, &snaps, |k, s| p.cover(k, s));

        // A per-fragment drop of the floor.
        let salt = rng.next_u64();
        let drop = pred(salt);
        let ctx = format!("prune(oldest {oldest}, pred {salt:#x})");
        let q = range_del::prune(&full, oldest, drop);
        assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(&full), &frags);
        check_pruned(&ctx, &q, oldest);
        assert_frags_eq(
            &ctx,
            &canon(frags_of(&q)),
            &canon(prune_plain(&frags, oldest, drop)),
        );
        sweep(
            &ctx,
            &c.probes,
            &snaps,
            |k, s| q.cover(k, s),
            |k, s| {
                let want = raw.cover(k, s);
                let held = match locate_brute(&frags, k) {
                    Ok(i) => drop(&frags[i].start, frags[i].end.as_deref()),
                    Err(_) => false,
                };
                if held && want <= oldest { 0 } else { want }
            },
        );

        // A second prune of the first, at a higher oldest.
        let oldest2 = oldest.max(pick_oldest(&mut rng, &c.tombs));
        let snaps2: Vec<Seq> = snaps.iter().copied().filter(|&s| s >= oldest2).collect();
        let ctx = format!("prune(prune(oldest {oldest}), oldest {oldest2}, false)");
        let pfrags = frags_of(&p);
        let p2 = range_del::prune(&p, oldest2, |_, _| false);
        assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(&p), &pfrags);
        check_pruned(&ctx, &p2, oldest2);
        sweep_raw(&ctx, &raw, &c.probes, &snaps2, |k, s| p2.cover(k, s));
    });
}

/// `prune` on the §1.3 example.
#[test]
fn prune_fixed() {
    let l = build_by_insert(&[
        Tomb {
            start: b"a".to_vec(),
            end: Some(b"z".to_vec()),
            seq: 10,
        },
        Tomb {
            start: b"c".to_vec(),
            end: Some(b"f".to_vec()),
            seq: 20,
        },
        Tomb {
            start: b"d".to_vec(),
            end: Some(b"e".to_vec()),
            seq: 30,
        },
    ]);
    // oldest 25: [d, e) keeps {30, 20}, drops 10; the rest keep their lists.
    let p = range_del::prune(&l, 25, |_, _| false);
    check_pruned("prune_fixed", &p, 25);
    let i = p.locate(b"d").expect("d inside");
    assert_eq!(p.seqs(i), &[30, 20]);
    let i = p.locate(b"c").expect("c inside");
    assert_eq!(p.seqs(i), &[20]);
    let i = p.locate(b"b").expect("b inside");
    assert_eq!(p.seqs(i), &[10]);
    // With the floor dropped everywhere, only [d, e) {30} is left.
    let q = range_del::prune(&l, 25, |_, _| true);
    check_pruned("prune_fixed (drop)", &q, 25);
    assert_frags_eq(
        "prune_fixed (drop)",
        &frags_of(&q),
        &[Frag {
            start: b"d".to_vec(),
            end: Some(b"e".to_vec()),
            seqs: vec![30],
        }],
    );
    // oldest 0 keeps everything.
    let r = range_del::prune(&l, 0, |_, _| true);
    assert_frags_eq("prune(0)", &frags_of(&r), &frags_of(&l));
}

// ---------------------------------------------------------------------------
// `clip`

fn clip_plain(frags: &[Frag], lo: Option<&[u8]>, hi: Option<&[u8]>) -> Vec<Frag> {
    let mut out = Vec::new();
    for f in frags {
        let start = match lo {
            Some(lo) if lo > f.start.as_slice() => lo.to_vec(),
            _ => f.start.clone(),
        };
        let end = match (f.end.as_deref(), hi) {
            (None, None) => None,
            (Some(e), None) => Some(e.to_vec()),
            (None, Some(h)) => Some(h.to_vec()),
            (Some(e), Some(h)) => Some(e.min(h).to_vec()),
        };
        if end.as_ref().is_none_or(|e| start < *e) {
            out.push(Frag {
                start,
                end,
                seqs: f.seqs.clone(),
            });
        }
    }
    out
}

fn pick_bound(rng: &mut SimRng, c: &gens::Case) -> Option<Vec<u8>> {
    if rng.chance(1, 4) {
        None
    } else if rng.chance(1, 2) {
        Some(c.probes[rng.below(c.probes.len() as u64) as usize].clone())
    } else {
        let t = &c.tombs[rng.below(c.tombs.len() as u64) as usize];
        Some(t.end.clone().unwrap_or_else(|| t.start.clone()))
    }
}

/// §4.2 `clip` at random `lo` and `hi` (each `None` sometimes): `cover`
/// equals the oracle inside `[lo, hi)` and is 0 outside; a fragment that
/// spanned a bound appears as its piece, with the whole list. Also over a
/// pruned (not necessarily canonical) list, and clip of a clip.
#[test]
fn clip_matches_oracle() {
    for_each_seed("clip_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut rng = SimRng::new(seed ^ 0x434C_4950);
        let raw = Raw::new(c.tombs.clone());
        let full = build_by_insert(&c.tombs);
        let frags = frags_of(&full);
        for round in 0..4 {
            let lo = pick_bound(&mut rng, &c);
            let hi = pick_bound(&mut rng, &c);
            let ctx = format!(
                "clip round {round} [{}, {})",
                lo.as_deref().map_or_else(|| "None".to_owned(), show),
                hi.as_deref().map_or_else(|| "None".to_owned(), show)
            );
            let x = range_del::clip(&full, lo.as_deref(), hi.as_deref());
            assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(&full), &frags);
            check_list(&x, &ctx);
            assert_frags_eq(
                &ctx,
                &frags_of(&x),
                &clip_plain(&frags, lo.as_deref(), hi.as_deref()),
            );
            let inside = |k: &[u8]| contains(lo.as_deref().unwrap_or(b""), hi.as_deref(), k);
            sweep(
                &ctx,
                &c.probes,
                &c.snaps,
                |k, s| x.cover(k, s),
                |k, s| {
                    if inside(k) { raw.cover(k, s) } else { 0 }
                },
            );
            // Clip of the clip, at bounds inside it.
            let lo2 = pick_bound(&mut rng, &c);
            let hi2 = pick_bound(&mut rng, &c);
            let xf = frags_of(&x);
            let y = range_del::clip(&x, lo2.as_deref(), hi2.as_deref());
            assert_frags_eq(&format!("{ctx}: clip input changed"), &frags_of(&x), &xf);
            check_list(&y, &ctx);
            assert_frags_eq(
                &format!("{ctx}, then clip"),
                &frags_of(&y),
                &clip_plain(&xf, lo2.as_deref(), hi2.as_deref()),
            );
        }
        // A pruned list (touching equal lists possible).
        let oldest = pick_oldest(&mut rng, &c.tombs);
        let p = range_del::prune(&full, oldest, |_, _| false);
        let pf = frags_of(&p);
        let lo = pick_bound(&mut rng, &c);
        let hi = pick_bound(&mut rng, &c);
        let x = range_del::clip(&p, lo.as_deref(), hi.as_deref());
        check_list(&x, "clip of a pruned list");
        assert_frags_eq(
            "clip of a pruned list",
            &frags_of(&x),
            &clip_plain(&pf, lo.as_deref(), hi.as_deref()),
        );
    });
}

/// `clip` splits a spanning fragment at each bound, each piece with the
/// whole list; `Some("")` is the same as `None` below; `lo >= hi` is empty.
#[test]
fn clip_fixed() {
    let l = build_by_insert(&[
        Tomb {
            start: b"a".to_vec(),
            end: None,
            seq: 4,
        },
        Tomb {
            start: b"c".to_vec(),
            end: Some(b"f".to_vec()),
            seq: 6,
        },
    ]);
    let f = |s: &[u8], e: Option<&[u8]>, q: &[Seq]| Frag {
        start: s.to_vec(),
        end: e.map(<[u8]>::to_vec),
        seqs: q.to_vec(),
    };
    assert_frags_eq(
        "clip [b, d)",
        &frags_of(&range_del::clip(&l, Some(b"b"), Some(b"d"))),
        &[f(b"b", Some(b"c"), &[4]), f(b"c", Some(b"d"), &[6, 4])],
    );
    assert_frags_eq(
        "clip [e, None)",
        &frags_of(&range_del::clip(&l, Some(b"e"), None)),
        &[f(b"e", Some(b"f"), &[6, 4]), f(b"f", None, &[4])],
    );
    assert_frags_eq(
        "clip [\"\", c)",
        &frags_of(&range_del::clip(&l, Some(b""), Some(b"c"))),
        &frags_of(&range_del::clip(&l, None, Some(b"c"))),
    );
    assert_eq!(
        range_del::clip(&l, Some(b"d"), Some(b"d")).len(),
        0,
        "lo = hi"
    );
    assert_eq!(
        range_del::clip(&l, Some(b"e"), Some(b"d")).len(),
        0,
        "lo > hi"
    );
    assert_frags_eq(
        "clip(None, None)",
        &frags_of(&range_del::clip(&l, None, None)),
        &frags_of(&l),
    );
}

// ---------------------------------------------------------------------------
// `canonical`

/// Splits some fragments of a list at an interior key (`start ‖ 0x00`),
/// giving touching fragments with equal lists: the same cover, not
/// canonical.
fn split_plain(rng: &mut SimRng, frags: &[Frag]) -> Vec<Frag> {
    let mut out = Vec::new();
    for f in frags {
        let mut mid = f.start.clone();
        mid.push(0);
        let fits = mid.len() <= gens::MAX_KEY && f.end.as_ref().is_none_or(|e| mid < *e);
        if fits && rng.chance(1, 2) {
            out.push(Frag {
                start: f.start.clone(),
                end: Some(mid.clone()),
                seqs: f.seqs.clone(),
            });
            out.push(Frag {
                start: mid,
                end: f.end.clone(),
                seqs: f.seqs.clone(),
            });
        } else {
            out.push(f.clone());
        }
    }
    out
}

fn check_canonical_of(
    ctx: &str,
    x: &FragList,
    raw_cover: &dyn Fn(&[u8], Seq) -> Seq,
    c: &gens::Case,
) {
    let xf = frags_of(x);
    let y = range_del::canonical(x);
    assert_frags_eq(&format!("{ctx}: input changed"), &frags_of(x), &xf);
    check_list(&y, ctx);
    assert!(y.is_canonical(), "{ctx}: output not canonical");
    assert_frags_eq(ctx, &frags_of(&y), &canon(xf));
    let z = range_del::canonical(&y);
    assert_frags_eq(
        &format!("{ctx}: not idempotent"),
        &frags_of(&z),
        &frags_of(&y),
    );
    assert_eq!(z, y, "{ctx}: canonical(canonical(x)) != canonical(x)");
    sweep(
        ctx,
        &c.probes,
        &c.snaps,
        |k, s| y.cover(k, s),
        |k, s| x.cover(k, s),
    );
    sweep(ctx, &c.probes, &c.snaps, |k, s| y.cover(k, s), raw_cover);
}

/// §4.2 `canonical`: `cover` unchanged; `is_canonical()`; idempotent. Over
/// a canonical list, a split (non-canonical) one, and pruned ones.
#[test]
fn canonical_matches_oracle() {
    for_each_seed("canonical_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut rng = SimRng::new(seed ^ 0x4341_4E4F);
        let raw = Raw::new(c.tombs.clone());
        let full = build_by_insert(&c.tombs);
        let frags = frags_of(&full);
        check_canonical_of(
            "canonical(insert-built)",
            &full,
            &|k, s| raw.cover(k, s),
            &c,
        );
        assert_frags_eq(
            "canonical(canonical list)",
            &frags_of(&range_del::canonical(&full)),
            &frags,
        );

        let split = build(&split_plain(&mut rng, &frags));
        check_list(&split, "split");
        check_canonical_of("canonical(split)", &split, &|k, s| raw.cover(k, s), &c);
        assert_frags_eq(
            "canonical(split)",
            &frags_of(&range_del::canonical(&split)),
            &frags,
        );

        let oldest = pick_oldest(&mut rng, &c.tombs);
        let p = range_del::prune(&full, oldest, |_, _| false);
        let pc = frags_of(&p);
        let y = range_del::canonical(&p);
        check_list(&y, "canonical(pruned)");
        assert!(y.is_canonical());
        assert_frags_eq("canonical(pruned)", &frags_of(&y), &canon(pc));
        let snaps: Vec<Seq> = c.snaps.iter().copied().filter(|&s| s >= oldest).collect();
        sweep_raw("canonical(pruned)", &raw, &c.probes, &snaps, |k, s| {
            y.cover(k, s)
        });
    });
}

/// §4.2 uniqueness (§2.2, "a function of the set of facts"): the same
/// tombstones split into lists in two random ways (one list of each way
/// split further into touching equal pieces), merged in two random orders,
/// give byte-equal `canonical` outputs, equal to the oracle's.
#[test]
fn canonical_is_unique() {
    for_each_seed("canonical_is_unique", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut rng = SimRng::new(seed ^ 0x554E_4951);
        let raw = Raw::new(c.tombs.clone());
        let mut outs: Vec<Vec<Frag>> = Vec::new();
        for way in 0..2 {
            let mut lists: Vec<FragList> = split_groups(&mut rng, &c.tombs)
                .iter()
                .map(|g| build_by_insert(g))
                .collect();
            let j = rng.below(lists.len() as u64) as usize;
            lists[j] = build(&split_plain(&mut rng, &frags_of(&lists[j])));
            shuffle(&mut rng, &mut lists);
            let refs: Vec<&FragList> = lists.iter().collect();
            let m = range_del::merge(&refs, u64::MAX).expect("merge");
            check_list(&m, &format!("way {way}: merge"));
            let y = range_del::canonical(&m);
            check_list(&y, &format!("way {way}: canonical"));
            outs.push(frags_of(&y));
        }
        assert_frags_eq("two ways", &outs[0], &outs[1]);
        assert_frags_eq("vs the oracle", &outs[0], &raw.fragments());
        assert!(is_canon(&outs[0]));
    });
}

// ---------------------------------------------------------------------------
// Review 1, M1: `merge` is bounded

/// Fence keys over a list's starts from byte `.1` on, to price its fence
/// from outside.
struct Starts<'a>(&'a FragList, usize);

impl FenceKeys for Starts<'_> {
    fn count(&self) -> usize {
        self.0.len()
    }
    fn key(&self, i: usize) -> &[u8] {
        &self.0.start(i)[self.1..]
    }
    fn seq(&self, _: usize) -> Seq {
        0
    }
}

/// Heap bytes of a list's fence: `FenceIndex::build` over its starts when
/// it has more than 16 fragments, else none. §5 bench ruling B1 builds the
/// fence over the starts past their common prefix `cp` instead: when the
/// list's heap beyond its columns is that fence's, that is the price.
fn fence_bytes(l: &FragList) -> u64 {
    if l.len() <= FENCE_ABOVE {
        return 0;
    }
    let cp = rdel_util::list_cp(l);
    let full = FenceIndex::build(&Starts(l, 0)).memory_bytes() as u64;
    let past = FenceIndex::build(&Starts(l, cp)).memory_bytes() as u64;
    let cols = FragList::column_bytes(l.len() as u64, l.seq_count(), l.key_bytes());
    if l.memory_bytes().checked_sub(cols) == Some(past) {
        past
    } else {
        full
    }
}

/// A list's own totals.
fn totals_of(l: &FragList) -> Totals {
    Totals {
        frags: l.len(),
        seqs: l.seq_count() as usize,
        key_bytes: l.key_bytes() as usize,
    }
}

/// What `merge`'s `limit_bytes` is compared with: the output's columns,
/// without the fence.
fn column_bytes(t: &Totals) -> u64 {
    FragList::column_bytes(t.frags as u64, t.seqs as u64, t.key_bytes as u64)
}

/// The inputs of `merge_matches_oracle` for `seed`: the tombstones split
/// at random into 1 to 8 lists, shuffled; and the list of all of them.
fn merge_inputs(seed: u64) -> (Vec<FragList>, FragList) {
    let c = gens::case(seed);
    let mut rng = SimRng::new(seed ^ 0x4D45_5247);
    let full = build_by_insert(&c.tombs);
    let mut lists: Vec<FragList> = split_groups(&mut rng, &c.tombs)
        .iter()
        .map(|g| build_by_insert(g))
        .collect();
    shuffle(&mut rng, &mut lists);
    (lists, full)
}

/// M1: `merged_totals` is exactly the merged list's totals (fragments,
/// sequences, key bytes), and its column bytes plus the fence are the
/// merged list's `memory_bytes`. Also for no input, empty inputs and one
/// input.
#[test]
fn merged_totals_match_merge() {
    assert_eq!(range_del::merged_totals(&[]), Totals::default(), "no input");
    let e = FragList::empty();
    assert_eq!(
        range_del::merged_totals(&[&e, &e]),
        Totals::default(),
        "empty inputs"
    );
    for_each_seed("merged_totals_match_merge", &seeds(), |seed| {
        let (lists, full) = merge_inputs(seed);
        let refs: Vec<&FragList> = lists.iter().collect();
        let t = range_del::merged_totals(&refs);
        let m = range_del::merge(&refs, u64::MAX).expect("merge");
        let ctx = format!("merged_totals of {} lists", lists.len());
        assert_eq!(t, totals_of(&m), "{ctx}: vs the merged list");
        assert!(t.fits(), "{ctx}: {t:?} does not fit");
        assert_eq!(
            column_bytes(&t) + fence_bytes(&m),
            m.memory_bytes(),
            "{ctx}: column bytes {} + fence {} vs memory_bytes",
            column_bytes(&t),
            fence_bytes(&m)
        );
        assert_eq!(
            range_del::merged_totals(&[&full]),
            totals_of(&full),
            "merged_totals of one list"
        );
        assert_eq!(
            range_del::merged_totals(&[&e, &full, &e]),
            totals_of(&full),
            "merged_totals with empties"
        );
    });
}

/// M1: the limit is exact. `merge` with `limit_bytes` equal to the
/// output's column bytes succeeds and gives the merged list; one byte
/// under, it returns `TooLarge` and leaves its inputs as they were. The
/// same for one input (the output is a copy of it) and for no input (an
/// empty output fits a limit of 0).
#[test]
fn merge_limit_is_exact() {
    assert_eq!(
        range_del::merge(&[], 0).map(|l| l.len()),
        Ok(0),
        "merge of nothing at limit 0"
    );
    let e = FragList::empty();
    assert_eq!(
        range_del::merge(&[&e, &e], 0).map(|l| l.len()),
        Ok(0),
        "merge of empties at limit 0"
    );
    for_each_seed("merge_limit_is_exact", &seeds(), |seed| {
        let (lists, full) = merge_inputs(seed);
        let refs: Vec<&FragList> = lists.iter().collect();
        let before: Vec<Vec<Frag>> = lists.iter().map(frags_of).collect();
        let cb = column_bytes(&range_del::merged_totals(&refs));
        let ctx = format!("merge of {} lists, {cb} column bytes", lists.len());
        let at =
            range_del::merge(&refs, cb).unwrap_or_else(|e| panic!("{ctx}: at the limit: {e:?}"));
        assert_eq!(at, full, "{ctx}: at the limit, vs the list built by insert");
        assert!(cb > 0, "{ctx}: a non-empty merge has columns");
        assert_eq!(
            range_del::merge(&refs, cb - 1).map(|l| l.len()),
            Err(FragError::TooLarge),
            "{ctx}: one byte under the limit"
        );
        assert_eq!(
            range_del::merge(&refs, 0).map(|l| l.len()),
            Err(FragError::TooLarge),
            "{ctx}: limit 0"
        );
        for (i, l) in lists.iter().enumerate() {
            assert_frags_eq(
                &format!("{ctx}: input {i} after a refusal"),
                &frags_of(l),
                &before[i],
            );
        }
        // One input: the output is a copy, bounded the same way.
        let one = column_bytes(&totals_of(&full));
        assert_eq!(
            range_del::merge(&[&e, &full], one).as_ref(),
            Ok(&full),
            "one input at the limit"
        );
        assert_eq!(
            range_del::merge(&[&full, &e], one - 1).map(|l| l.len()),
            Err(FragError::TooLarge),
            "one input, one byte under the limit"
        );
    });
}

/// M1, the blow-up (measured in review 1): one fragment `[a, z)` holding
/// 2,000 sequences, merged with 2,000 single-key fragments inside it,
/// gives 4,001 fragments and 8,004,000 sequences. `merged_totals` counts
/// them exactly without building them, and `merge` with a limit far below
/// them (16 times the inputs' heap, or one byte under the output's
/// columns) returns `TooLarge`.
#[test]
fn merge_blowup_is_counted_and_refused() {
    let (a, b) = rdel_util::blowup(2000, 2000);
    let (frags, seqs, key_bytes) = rdel_util::blowup_totals(2000, 2000);
    assert_eq!((frags, seqs, key_bytes), (4001, 8_004_000, 60_002));
    let t = range_del::merged_totals(&[&a, &b]);
    assert_eq!(
        t,
        Totals {
            frags: frags as usize,
            seqs: seqs as usize,
            key_bytes: key_bytes as usize,
        },
        "merged_totals of the blow-up"
    );
    assert!(
        t.fits(),
        "{t:?} fits u32 offsets: the refusal is the limit's"
    );
    assert_eq!(
        range_del::merged_totals(&[&b, &a]),
        t,
        "merged_totals in the other order"
    );
    let inputs = a.memory_bytes() + b.memory_bytes();
    let cb = column_bytes(&t);
    assert!(cb > 100 * inputs, "columns {cb} vs inputs {inputs}");
    for limit in [16 * inputs, cb - 1] {
        assert_eq!(
            range_del::merge(&[&a, &b], limit).map(|l| l.len()),
            Err(FragError::TooLarge),
            "merge of the blow-up at limit {limit} (columns {cb})"
        );
    }
    assert_eq!(a.seq_count(), 2000, "input a unchanged");
    assert_eq!(b.len(), 2000, "input b unchanged");
}
