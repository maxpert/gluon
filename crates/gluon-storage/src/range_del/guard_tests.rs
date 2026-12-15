//! Slice 049b, review 1: the `TooLarge` guards, reached through the test
//! hook `OFFSET_MAX` (`range_del.rs`), which lowers the bound on a list's
//! key bytes and sequences (`u32::MAX`, its offsets) on this test's thread
//! only. No test here allocates more than a few KiB.
//!
//! - `FragListBuilder::push` refuses a fragment that would take the key
//!   bytes or the sequences past the bound, with `TooLarge`, and changes
//!   nothing; at exactly the bound it accepts.
//! - `insert` and `MemFrags::insert` return `InvalidArgument` when their
//!   output (the rewritten leaves, for `MemFrags`) would pass the bound,
//!   and leave their input as it was; at exactly the bound they succeed.
//! - Review 1, L2: `MemFrags::to_list` returns `TooLarge` when the flat
//!   list would pass the bound, though every leaf fits.
//! - Review 1, M1: `merge` returns `TooLarge` when its output would pass
//!   the bound, whatever `limit_bytes` says; `merged_totals(..).fits()`
//!   says so first.
//!
//! Each bound is tested in both dimensions (key bytes and sequences), at
//! the bound and one under it.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --lib range_del::guard_tests`.

use super::*;

/// The hook lowered to `n` on this thread until dropped.
struct Lowered;

impl Drop for Lowered {
    fn drop(&mut self) {
        OFFSET_MAX.with(|c| c.set(u32::MAX as usize));
    }
}

#[must_use]
fn lowered(n: usize) -> Lowered {
    OFFSET_MAX.with(|c| c.set(n));
    Lowered
}

/// A list as plain data.
type Plain = Vec<(Vec<u8>, Option<Vec<u8>>, Vec<Seq>)>;

fn plain(l: &FragList) -> Plain {
    (0..l.len())
        .map(|i| {
            (
                l.start(i).to_vec(),
                l.end(i).map(<[u8]>::to_vec),
                l.seqs(i).to_vec(),
            )
        })
        .collect()
}

/// A list's (key bytes, sequences).
fn sizes(l: &FragList) -> (usize, usize) {
    (l.key_bytes() as usize, l.seq_count() as usize)
}

fn flat(m: &MemFrags) -> Plain {
    m.leaves().iter().flat_map(|l| plain(l)).collect()
}

fn invalid<T: std::fmt::Debug>(r: Result<T>, ctx: &str) {
    match r {
        Err(Error::InvalidArgument(_)) => {}
        other => panic!("{ctx}: want InvalidArgument, got {other:?}"),
    }
}

#[test]
fn hook_defaults_to_u32() {
    assert_eq!(offset_max(), u32::MAX as usize);
    {
        let _g = lowered(7);
        assert_eq!(offset_max(), 7);
    }
    assert_eq!(offset_max(), u32::MAX as usize);
}

/// `push` refuses the key bytes past the bound, accepts them at it, and a
/// refused push changes nothing.
#[test]
fn push_bounds_key_bytes() {
    let _g = lowered(10);
    let mut b = FragListBuilder::with_capacity(4, 4, 32);
    assert_eq!(b.push(b"ab", Some(b"cd"), &[5]), Ok(()), "4 key bytes");
    assert_eq!(b.push(b"cd", Some(b"fgh"), &[4]), Ok(()), "9 key bytes");
    assert_eq!(
        b.push(b"fgh", Some(b"i"), &[3]),
        Err(FragError::TooLarge),
        "13 key bytes, bound 10"
    );
    assert_eq!(
        b.push(b"fgh", Some(b"ij"), &[3]),
        Err(FragError::TooLarge),
        "14 key bytes, bound 10"
    );
    assert_eq!(b.push(b"i", None, &[2]), Ok(()), "10 key bytes: the bound");
    let l = b.finish();
    assert_eq!(
        plain(&l),
        vec![
            (b"ab".to_vec(), Some(b"cd".to_vec()), vec![5]),
            (b"cd".to_vec(), Some(b"fgh".to_vec()), vec![4]),
            (b"i".to_vec(), None, vec![2]),
        ],
        "the refused pushes left nothing"
    );
    assert_eq!(sizes(&l), (10, 3));
}

/// `push` refuses the sequences past the bound, accepts them at it, and a
/// refused push changes nothing.
#[test]
fn push_bounds_seqs() {
    let _g = lowered(4);
    let mut b = FragListBuilder::with_capacity(3, 8, 8);
    assert_eq!(b.push(b"a", Some(b"b"), &[9, 8, 7]), Ok(()), "3 sequences");
    assert_eq!(
        b.push(b"b", Some(b"c"), &[6, 5]),
        Err(FragError::TooLarge),
        "5 sequences, bound 4"
    );
    assert_eq!(
        b.push(b"b", Some(b"c"), &[6]),
        Ok(()),
        "4 sequences: the bound"
    );
    assert_eq!(
        b.push(b"c", None, &[1]),
        Err(FragError::TooLarge),
        "5 sequences, bound 4"
    );
    let l = b.finish();
    assert_eq!(
        plain(&l),
        vec![
            (b"a".to_vec(), Some(b"b".to_vec()), vec![9, 8, 7]),
            (b"b".to_vec(), Some(b"c".to_vec()), vec![6]),
        ],
        "the refused pushes left nothing"
    );
}

/// `[a, z) @ 1`, `[c, f) @ 2`; inserting `[b, g) @ 3` gives 10 key bytes
/// and 9 sequences (more key bytes than sequences).
fn wide() -> (FragList, (&'static [u8], &'static [u8], Seq)) {
    let mut l = FragList::empty();
    l = insert(&l, b"a", Some(b"z"), 1).expect("insert");
    l = insert(&l, b"c", Some(b"f"), 2).expect("insert");
    (l, (b"b", b"g", 3))
}

/// `[a, b)` at sequences 1 to 6; inserting `[a, b) @ 7` gives 2 key bytes
/// and 7 sequences (more sequences than key bytes).
fn deep() -> (FragList, (&'static [u8], &'static [u8], Seq)) {
    let mut l = FragList::empty();
    for r in 1..=6 {
        l = insert(&l, b"a", Some(b"b"), r).expect("insert");
    }
    (l, (b"a", b"b", 7))
}

/// `insert` returns `InvalidArgument` when its output would pass the
/// bound, in either dimension, and succeeds at exactly the bound.
#[test]
fn insert_bounds_its_output() {
    for (name, (l, (s, e, r))) in [("wide", wide()), ("deep", deep())] {
        let want = insert(&l, s, Some(e), r).expect("insert, bound u32");
        let (kb, sq) = sizes(&want);
        let top = kb.max(sq);
        assert!(kb != sq, "{name}: the case tests one dimension");
        let before = plain(&l);
        {
            let _g = lowered(top);
            let got = insert(&l, s, Some(e), r).expect("insert at the bound");
            assert_eq!(got, want, "{name}: at the bound {top}");
        }
        {
            let _g = lowered(top - 1);
            invalid(
                insert(&l, s, Some(e), r),
                &format!("{name}: {kb} key bytes, {sq} sequences, bound {}", top - 1),
            );
        }
        assert_eq!(plain(&l), before, "{name}: the input changed");
    }
}

/// `MemFrags::insert` returns `InvalidArgument` when the leaves it
/// rewrites would pass the bound, in either dimension, leaves the value as
/// it was, and succeeds at exactly the bound.
#[test]
fn mem_insert_bounds_its_leaves() {
    for name in ["wide", "deep"] {
        let mut m = MemFrags::new();
        let (s, e, r): (&[u8], &[u8], Seq) = if name == "wide" {
            m = m.insert(b"a", Some(b"z"), 1).expect("insert");
            m = m.insert(b"c", Some(b"f"), 2).expect("insert");
            (b"b", b"g", 3)
        } else {
            for q in 1..=6 {
                m = m.insert(b"a", Some(b"b"), q).expect("insert");
            }
            (b"a", b"b", 7)
        };
        assert_eq!(m.leaves().len(), 1, "{name}: one leaf, all rewritten");
        let want = m.insert(s, Some(e), r).expect("insert, bound u32");
        let kb: usize = want.leaves().iter().map(|l| l.key_bytes() as usize).sum();
        let sq: usize = want.leaves().iter().map(|l| l.seq_count() as usize).sum();
        let top = kb.max(sq);
        assert!(kb != sq, "{name}: the case tests one dimension");
        let before = flat(&m);
        {
            let _g = lowered(top);
            let got = m.insert(s, Some(e), r).expect("insert at the bound");
            assert_eq!(flat(&got), flat(&want), "{name}: at the bound {top}");
        }
        {
            let _g = lowered(top - 1);
            invalid(
                m.insert(s, Some(e), r),
                &format!("{name}: {kb} key bytes, {sq} sequences, bound {}", top - 1),
            );
        }
        assert_eq!(flat(&m), before, "{name}: the value changed");
        assert_eq!(m.max_seq(), r - 1, "{name}: max_seq changed");
    }
}

/// 33 touching single-byte fragments `[x, x + 1)` (two leaves), then
/// `layers` inserts over all of them: 66 key bytes and `33 × (layers + 1)`
/// sequences.
fn two_leaves(layers: Seq) -> MemFrags {
    let mut m = MemFrags::new();
    let mut r = 0;
    for x in 0x10u8..0x31 {
        r += 1;
        m = m.insert(&[x], Some(&[x + 1]), r).expect("insert");
    }
    for _ in 0..layers {
        r += 1;
        m = m.insert(&[0x10], Some(&[0x31]), r).expect("insert");
    }
    m
}

/// Review 1, L2: `to_list` returns `TooLarge` when the flat list would
/// pass the bound, in either dimension, though every leaf fits; at exactly
/// the bound it gives the flat list.
#[test]
fn to_list_bounds_the_flat_list() {
    for layers in [0, 4] {
        let m = two_leaves(layers);
        let want = m.to_list().expect("to_list, bound u32");
        let (kb, sq) = sizes(&want);
        let top = kb.max(sq);
        let ctx = format!("{layers} layers: {kb} key bytes, {sq} sequences");
        assert!(kb != sq, "{ctx}: the case tests one dimension");
        assert!(m.leaves().len() >= 2, "{ctx}: {} leaves", m.leaves().len());
        for l in m.leaves() {
            let (lk, ls) = sizes(l);
            assert!(lk.max(ls) < top, "{ctx}: a leaf alone reaches the bound");
        }
        {
            let _g = lowered(top);
            let got = m.to_list().expect("to_list at the bound");
            assert_eq!(got, want, "{ctx}: at the bound {top}");
        }
        let _g = lowered(top - 1);
        assert_eq!(
            m.to_list().map(|l| l.len()),
            Err(FragError::TooLarge),
            "{ctx}: bound {}",
            top - 1
        );
    }
}

/// Review 1, M1: `merge` returns `TooLarge` when its output would pass
/// the bound, in either dimension, however large `limit_bytes` is;
/// `merged_totals` still counts it, and says it does not fit. At exactly
/// the bound it gives the merged list.
#[test]
fn merge_bounds_u32_offsets() {
    for name in ["wide", "deep"] {
        let (a, b) = if name == "wide" {
            let a = insert(&FragList::empty(), b"a", Some(b"z"), 1).expect("insert");
            let b = insert(&FragList::empty(), b"c", Some(b"f"), 2).expect("insert");
            (a, b)
        } else {
            let mut a = FragList::empty();
            for r in 1..=6 {
                a = insert(&a, b"a", Some(b"b"), r).expect("insert");
            }
            let b = insert(&FragList::empty(), b"a", Some(b"b"), 7).expect("insert");
            (a, b)
        };
        let want = merge(&[&a, &b], u64::MAX).expect("merge, bound u32");
        let (kb, sq) = sizes(&want);
        let top = kb.max(sq);
        let ctx = format!("{name}: {kb} key bytes, {sq} sequences");
        assert!(kb != sq, "{ctx}: the case tests one dimension");
        {
            let _g = lowered(top);
            let t = merged_totals(&[&a, &b]);
            assert!(t.fits(), "{ctx}: {t:?} at the bound {top}");
            let got = merge(&[&a, &b], u64::MAX).expect("merge at the bound");
            assert_eq!(got, want, "{ctx}: at the bound {top}");
        }
        let _g = lowered(top - 1);
        let t = merged_totals(&[&a, &b]);
        assert_eq!(
            (t.frags, t.key_bytes, t.seqs),
            (want.len(), kb, sq),
            "{ctx}: merged_totals under a lowered bound"
        );
        assert!(!t.fits(), "{ctx}: {t:?} fits bound {}", top - 1);
        assert_eq!(
            merge(&[&a, &b], u64::MAX).map(|l| l.len()),
            Err(FragError::TooLarge),
            "{ctx}: bound {}",
            top - 1
        );
    }
}
