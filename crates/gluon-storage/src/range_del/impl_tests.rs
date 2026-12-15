//! Implementation tests of slice 049b beyond the acceptance tests in
//! `tests.rs` (added by the implementer): the leaf split and neighbour
//! rules of `MemFrags::insert`, `merge` of repeated sequences, the
//! internal searches `count_start_le`, `count_start_lt` and `count_end_le`
//! against brute force on both search paths (rank and fence), and
//! `merge`'s two cursor kinds (walked, and searched above 32 inputs).

use std::sync::Arc;

use super::*;

fn key(i: u64) -> Vec<u8> {
    format!("k{i:05}").into_bytes()
}

/// `n` disjoint fragments `[key(4j), key(4j + 2))`, inserted in key order.
fn appended(n: u64) -> MemFrags {
    let mut m = MemFrags::new();
    for j in 0..n {
        m = m
            .insert(&key(4 * j), Some(&key(4 * j + 2)), j + 1)
            .expect("insert");
    }
    m
}

fn lens(m: &MemFrags) -> Vec<usize> {
    m.leaves().iter().map(|l| l.len()).collect()
}

/// Appends fill the last leaf to 32; the 33rd fragment splits it evenly
/// into 17 and 16, and the next appends go to the leaf with room.
#[test]
fn full_leaf_splits_evenly() {
    let m = appended(32);
    assert_eq!(lens(&m), vec![32]);
    let m = m.insert(&key(200), Some(&key(201)), 33).expect("insert");
    assert_eq!(lens(&m), vec![17, 16]);
    let m = m.insert(&key(300), Some(&key(301)), 34).expect("insert");
    assert_eq!(lens(&m), vec![17, 17]);
    // A narrow insert inside a fragment of a full leaf splits that leaf only.
    let m = appended(64);
    let before = lens(&m);
    let mut e = key(0);
    e.push(0);
    let next = m.insert(&key(0), Some(&e), 65).expect("insert");
    assert!(
        lens(&next)
            .iter()
            .all(|&n| (1..=LEAF_FRAGMENTS).contains(&n)),
        "{:?}",
        lens(&next)
    );
    assert_eq!(next.fragments(), m.fragments() + 1);
    assert_eq!(
        next.leaves().len(),
        before.len() + usize::from(before[0] == 32)
    );
    for leaf in &next.leaves()[next.leaves().len() - (before.len() - 1)..] {
        assert!(m.leaves().iter().any(|o| Arc::ptr_eq(o, leaf)));
    }
    assert_eq!(next.cover(&key(0), MAX_SEQ), 65);
    assert_eq!(next.cover(&e, MAX_SEQ), 1);
    assert_eq!(next.cover(&e, 0), 0);
}

/// A tombstone that meets no leaf joins one neighbour: the left one when
/// it has room, else the right one when it has.
#[test]
fn gap_insert_joins_a_neighbour() {
    // Leaves [17, 16] after 33 appends; the gap between them is at the
    // end of the first leaf.
    let m = appended(33);
    assert_eq!(lens(&m), vec![17, 16]);
    let first_end = m.leaves()[0].end(16).expect("bounded").to_vec();
    let mut e = first_end.clone();
    e.push(0);
    let next = m.insert(&first_end, Some(&e), 34).expect("insert");
    assert_eq!(lens(&next), vec![18, 16], "the left neighbour has room");
    assert!(Arc::ptr_eq(&next.leaves()[1], &m.leaves()[1]));
    // Below the first leaf: only a right neighbour.
    let next = m.insert(b"a", Some(b"b"), 34).expect("insert");
    assert_eq!(lens(&next), vec![18, 16]);
    assert_eq!(next.leaves()[0].start(0), b"a");
    assert!(Arc::ptr_eq(&next.leaves()[1], &m.leaves()[1]));
    // Above the last leaf: only a left neighbour.
    let next = m.insert(b"z", None, 34).expect("insert");
    assert_eq!(lens(&next), vec![17, 17]);
    assert_eq!(next.cover(&[0xFF; 1024], MAX_SEQ), 34);
}

/// `merge` keeps a repeated sequence once (inputs that share sequences are
/// outside the contract, but the output stays a valid list).
#[test]
fn merge_of_a_list_with_itself() {
    let mut l = FragList::empty();
    l = insert(&l, b"a", Some(b"m"), 1).expect("insert");
    l = insert(&l, b"c", Some(b"f"), 2).expect("insert");
    l = insert(&l, b"x", None, 3).expect("insert");
    let m = merge(&[&l, &l, &FragList::empty()], u64::MAX).expect("merge");
    assert_eq!(m, l);
    assert_eq!(m.memory_bytes(), l.memory_bytes());
}

/// The searches agree with brute force on lists of 1 to 40 fragments
/// (rank path up to 16, fence path above), with tied heads.
#[test]
fn searches_match_brute_force() {
    let k = gluon_simd::kernels();
    for n in [1usize, 2, 15, 16, 17, 40] {
        let mut b = FragListBuilder::with_capacity(n, n, 64 * n);
        let start = |i: usize| -> Vec<u8> {
            let mut s = b"\x80tie_tie".to_vec();
            s.extend_from_slice(format!("{:03}", 3 * i).as_bytes());
            s
        };
        for i in 0..n {
            let mut e = start(i);
            e.push(b'~');
            b.push(&start(i), Some(&e), &[i as Seq + 1]).expect("push");
        }
        let l = b.finish();
        let mut probes: Vec<Vec<u8>> = vec![Vec::new(), b"\x80".to_vec(), vec![0xFF; 9]];
        for i in 0..n {
            let s = start(i);
            probes.push(s.clone());
            let mut x = s.clone();
            x.push(0);
            probes.push(x);
            let mut x = s.clone();
            x.push(b'~');
            probes.push(x);
            probes.push(s[..s.len() - 1].to_vec());
        }
        for p in &probes {
            let le = (0..n).filter(|&i| l.start(i) <= p.as_slice()).count();
            let lt = (0..n).filter(|&i| l.start(i) < p.as_slice()).count();
            let end_le = (0..n)
                .filter(|&i| l.end(i).is_some_and(|e| e <= p.as_slice()))
                .count();
            assert_eq!(l.count_start_le(k, p), le, "{n}: count_start_le({p:02x?})");
            assert_eq!(l.count_start_lt(k, p), lt, "{n}: count_start_lt({p:02x?})");
            assert_eq!(l.count_end_le(k, p), end_le, "{n}: count_end_le({p:02x?})");
        }
    }
}

/// `n` lists of overlapping tombstones with interleaved sequences
/// (sequence `r` goes to list `r % n`), so the covering lists of a piece
/// overlap in sequence range; the last list repeats the first, so some
/// sequences are in two inputs.
fn interleaved(n: u64, per: u64) -> Vec<FragList> {
    let mut lists = vec![FragList::empty(); n as usize];
    let mut x = 0x9E37_79B9_7F4A_7C15u64;
    for r in 1..=n * per {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        let a = (x >> 33) % 200;
        let w = 1 + (x >> 50) % 40;
        let j = (r % n) as usize;
        lists[j] = insert(&lists[j], &key(a), Some(&key(a + w)), r).expect("insert");
    }
    let first = lists[0].clone();
    lists.push(first);
    lists
}

fn walked(lists: &[&FragList]) -> (Totals, FragList) {
    let mut t = Totals::default();
    fragment::merge_into(lists, &mut fragment::Walk([0; 32]), &mut t);
    let mut b = t.builder();
    fragment::merge_into(lists, &mut fragment::Walk([0; 32]), &mut b);
    (t, b.finish())
}

fn searched(lists: &[&FragList]) -> (Totals, FragList) {
    let k = gluon_simd::kernels();
    let mut t = Totals::default();
    fragment::merge_into(lists, &mut fragment::Search(k), &mut t);
    let mut b = t.builder();
    fragment::merge_into(lists, &mut fragment::Search(k), &mut b);
    (t, b.finish())
}

fn totals_of(l: &FragList) -> Totals {
    Totals {
        frags: l.len(),
        seqs: l.seq_count() as usize,
        key_bytes: l.key_bytes() as usize,
    }
}

/// Walked and searched cursors give the same merge, equal to merging one
/// input at a time; above 32 inputs `merge` searches, and `merged_totals`
/// still counts its output exactly.
#[test]
fn merge_cursor_kinds_agree() {
    for n in [2u64, 5, 31] {
        let lists = interleaved(n, 12);
        let refs: Vec<&FragList> = lists.iter().collect();
        let (wt, w) = walked(&refs);
        let (st, s) = searched(&refs);
        assert_eq!(wt, st, "{n} lists: totals");
        assert_eq!(w, s, "{n} lists: lists");
        assert_eq!(totals_of(&w), wt, "{n} lists: totals vs list");
        let mut fold = FragList::empty();
        for l in &lists {
            fold = merge(&[&fold, l], u64::MAX).expect("merge");
        }
        assert_eq!(w, fold, "{n} lists: vs one at a time");
        assert_eq!(
            merge(&refs, u64::MAX).expect("merge"),
            w,
            "{n} lists: merge"
        );
    }
    // 40 inputs (41 with the repeat): `merge` takes the searched path.
    let lists = interleaved(40, 6);
    let refs: Vec<&FragList> = lists.iter().collect();
    assert!(refs.len() > 32);
    let t = merged_totals(&refs);
    let m = merge(&refs, t.column_bytes()).expect("merge at its totals");
    assert_eq!(totals_of(&m), t, "41 lists: merged_totals vs merge");
    let mut fold = FragList::empty();
    for l in &lists {
        fold = merge(&[&fold, l], u64::MAX).expect("merge");
    }
    assert_eq!(m, fold, "41 lists: vs one at a time");
    assert_eq!(
        merge(&refs, t.column_bytes() - 1).map(|l| l.len()),
        Err(FragError::TooLarge),
        "41 lists: one byte under"
    );
}
