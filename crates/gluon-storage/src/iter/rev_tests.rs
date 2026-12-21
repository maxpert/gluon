//! Slice 048b, acceptance §4.6: the merge in reverse (R1, R2),
//! `the design notes`. Written before the
//! code; the implementer must not edit them.
//!
//! # The interface under test (this red commit)
//!
//! ```text
//! MergingIter::seek_rev(Option<&[u8]>)  // reverse; each source on its last entry <= key
//! MergingIter::seek_rev_before(&[u8])   // reverse; each source on its last entry < key
//! MergingIter::prev()                   // reverse twin of advance
//! MergingIter::skip_user_key_back()     // reverse twin of skip_user_key
//! current() / source(i)                 // unchanged: the winner under the merge's direction
//! ```
//!
//! Reverse selection orders by the exact reverse of internal order (user
//! key descending, then seq ascending), exhausted sources last. Tests: the
//! linear pass and the loser tree agree in reverse for 1..=13 sources at
//! every SIMD level, over keys that tie on their 8-byte prefix, and the
//! stream is strictly decreasing and equals the forward stream reversed
//! (the mirror of `linear_and_tree_selection_agree`); the reverse skip
//! drains a key from every source; the reverse seeks; a reverse call on a
//! v1 source is `InvalidArgument`, never a panic.

use std::cmp::Ordering;
use std::path::Path;
use std::sync::Arc;

use gluon_simd::Kernels;

use super::{MergingIter, Source};
use crate::block::Entry;
use crate::error::Error;
use crate::fs::{Fs, SimFs, SimRng};
use crate::key::{Kind, cmp_internal};
use crate::memtable::Memtable;

/// `k` memtables holding 400 entries between them over keys that tie on
/// the 7-byte head `abcdefg` (so most compares go past the prefix to
/// `mismatch`), each version in a random memtable.
fn tied(k: usize, rng: &mut SimRng) -> Vec<Arc<Memtable>> {
    let mems: Vec<Arc<Memtable>> = (0..k).map(|_| Arc::new(Memtable::new())).collect();
    for seq in 1..=400u64 {
        let mut key = b"abcdefg".to_vec();
        for _ in 0..rng.below(4) {
            key.push([0u8, 1, 0xFF][rng.below(3) as usize]);
        }
        // Keys longer than the prefix too: the tie goes to `mismatch`.
        if rng.chance(1, 3) {
            key.extend_from_slice(b"\xFF\xFF-tail");
            key.push(rng.below(3) as u8);
        }
        let kind = if rng.chance(1, 4) {
            Kind::Tombstone
        } else {
            Kind::Value
        };
        mems[rng.below(k as u64) as usize].insert(&key, seq, kind, &seq.to_le_bytes());
    }
    mems
}

fn merge(mems: &[Arc<Memtable>], tree: bool, kernels: &'static Kernels) -> MergingIter<'static> {
    let sources = mems.iter().map(Source::mem).collect();
    MergingIter::with_selection(sources, None, kernels, tree).unwrap()
}

fn entry(it: &MergingIter<'_>) -> Option<Entry> {
    let w = it.current()?;
    let s = it.source(w);
    Some(Entry {
        key: s.key().to_vec(),
        seq: s.seq(),
        kind: s.kind(),
        value: s.value().unwrap().to_vec(),
    })
}

fn forward_all(mems: &[Arc<Memtable>], tree: bool, kernels: &'static Kernels) -> Vec<Entry> {
    let mut it = merge(mems, tree, kernels);
    let mut out = Vec::new();
    while let Some(e) = it.next().unwrap() {
        out.push(e);
    }
    out
}

fn reverse_all(mems: &[Arc<Memtable>], tree: bool, kernels: &'static Kernels) -> Vec<Entry> {
    let mut it = merge(mems, tree, kernels);
    it.seek_rev(None).unwrap();
    let mut out = Vec::new();
    while let Some(e) = entry(&it) {
        out.push(e);
        it.prev().unwrap();
    }
    out
}

#[track_caller]
fn assert_decreasing(v: &[Entry], ctx: &str) {
    for (i, w) in v.windows(2).enumerate() {
        assert_eq!(
            cmp_internal(&w[0].key, w[0].seq, &w[1].key, w[1].seq),
            Ordering::Greater,
            "{ctx}: entries {i} and {} not strictly decreasing in internal order",
            i + 1
        );
    }
}

/// The mirror of `linear_and_tree_selection_agree`: in reverse, the linear
/// pass and the loser tree give the same stream, strictly decreasing in
/// internal order, equal to the forward stream reversed, for 1..=13
/// sources at every SIMD level, over keys that tie on their prefix.
#[test]
fn reverse_linear_and_tree_selection_agree() {
    let mut rng = SimRng::new(0x048B_0019);
    for k in 1..=13 {
        let mems = tied(k, &mut rng);
        for level in gluon_simd::SimdLevel::available() {
            let kernels = Kernels::for_level(level).unwrap();
            let ctx = format!("k {k}, {}", level.name());
            let lin = reverse_all(&mems, false, kernels);
            let tree = reverse_all(&mems, true, kernels);
            assert_eq!(lin.len(), 400, "{ctx}: linear reverse length");
            assert!(lin == tree, "{ctx}: linear and tree disagree in reverse");
            assert_decreasing(&lin, &ctx);
            let mut fwd = forward_all(&mems, true, kernels);
            fwd.reverse();
            assert!(lin == fwd, "{ctx}: reverse is not forward reversed");
        }
    }
}

/// A reverse skip drains the winner's key from every source, in either
/// selection mode: key by key, every distinct key once, descending; each
/// landing on the key's oldest version (the first in reverse).
#[test]
fn reverse_skip_user_key_back_drains_every_source() {
    let mut rng = SimRng::new(0x048B_0020);
    for k in [1usize, 2, 6, 13] {
        let mems = tied(k, &mut rng);
        let all = forward_all(&mems, true, gluon_simd::kernels());
        let mut want: Vec<(Vec<u8>, u64)> = Vec::new();
        for e in all.iter().rev() {
            if want.last().is_none_or(|(k, _)| *k != e.key) {
                want.push((e.key.clone(), e.seq));
            }
        }
        for tree in [false, true] {
            let mut it = merge(&mems, tree, gluon_simd::kernels());
            it.seek_rev(None).unwrap();
            let mut got = Vec::new();
            while let Some(e) = entry(&it) {
                got.push((e.key, e.seq));
                it.skip_user_key_back().unwrap();
            }
            assert_eq!(got, want, "k {k}, tree {tree}");
        }
    }
}

/// `seek_rev(Some(key))` lands on the greatest entry with user key
/// `<= key`, `seek_rev_before(key)` on the greatest with `< key`, then
/// walks to the start; `seek_rev(None)` on the last entry. Keys present,
/// between, before all, past all, and `FF` runs; a merge turned to reverse
/// after forward steps; and back to forward with `seek`.
#[test]
fn reverse_seeks_position_every_source() {
    let mut rng = SimRng::new(0x048B_0021);
    let mems = tied(5, &mut rng);
    let all = forward_all(&mems, true, gluon_simd::kernels());
    let mut probes: Vec<Vec<u8>> = all.iter().map(|e| e.key.clone()).step_by(17).collect();
    probes.extend([
        Vec::new(),
        b"abcdefg".to_vec(),
        b"abcdefg\x00\x00".to_vec(),
        b"abcdefg\xFF\xFF\xFF\xFF".to_vec(),
        b"abcdeff".to_vec(),
        b"abcdeg".to_vec(),
        vec![0xFF; 1024],
    ]);
    for tree in [false, true] {
        let mut it = merge(&mems, tree, gluon_simd::kernels());
        // Some forward steps first: the reverse seek turns the merge.
        for _ in 0..30 {
            it.advance().unwrap();
        }
        for p in &probes {
            for strict in [false, true] {
                let want: Vec<&Entry> = all
                    .iter()
                    .filter(|e| if strict { e.key < *p } else { e.key <= *p })
                    .rev()
                    .collect();
                if strict {
                    it.seek_rev_before(p).unwrap();
                } else {
                    it.seek_rev(Some(p)).unwrap();
                }
                let mut got = Vec::new();
                while let Some(e) = entry(&it) {
                    got.push(e);
                    it.prev().unwrap();
                }
                let ctx = format!(
                    "tree {tree}, {} {:?}",
                    if strict {
                        "seek_rev_before"
                    } else {
                        "seek_rev"
                    },
                    p.escape_ascii().to_string()
                );
                assert_eq!(got.len(), want.len(), "{ctx}: length");
                assert!(
                    got.iter().zip(&want).all(|(g, w)| g == *w),
                    "{ctx}: entries differ"
                );
            }
        }
        // Back to forward: `seek` restores the forward stream.
        it.seek(None).unwrap();
        let mut fwd = Vec::new();
        while let Some(e) = it.next().unwrap() {
            fwd.push(e);
        }
        assert!(fwd == all, "tree {tree}: forward after reverse differs");
    }
}

/// A reverse call on a merge.
type ReverseCall = fn(&mut MergingIter<'_>) -> crate::error::Result<()>;

/// `Source::V1` (the `scan_sources` test hook's) is forward-only: a reverse
/// call on a merge holding one is `InvalidArgument`, never a panic.
#[test]
fn a_reverse_call_on_a_v1_source_is_invalid_argument() {
    use crate::table::{Table, TableBuilder, TableOptions, table_path};
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    fs.create_dir_all(Path::new("db")).unwrap();
    let path = table_path(Path::new("db"), 1);
    let mut b = TableBuilder::new(&fs, &path, 1, TableOptions::default()).unwrap();
    for i in 0..10u64 {
        b.add(format!("k{i}").as_bytes(), 100 - i, Kind::Value, b"v")
            .unwrap();
    }
    b.finish().unwrap();
    let t = Table::open_with_kernels(&fs, &path, 1, gluon_simd::kernels()).unwrap();
    let mem = Arc::new(Memtable::new());
    mem.insert(b"k5", 500, Kind::Value, b"m");
    let make = || {
        let sources = vec![Source::mem(&mem), Source::V1(t.iter_with(true))];
        MergingIter::new(sources, None).unwrap()
    };
    let calls: [(&str, ReverseCall); 2] = [
        ("seek_rev(None)", |it| it.seek_rev(None)),
        ("seek_rev_before", |it| it.seek_rev_before(b"k5")),
    ];
    for (what, f) in calls {
        let mut it = make();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(&mut it)))
            .unwrap_or_else(|_| panic!("{what} on a v1 source panicked"));
        assert!(
            matches!(r, Err(Error::InvalidArgument(_))),
            "{what} on a v1 source: {r:?}, want InvalidArgument"
        );
    }
    let mut it = make();
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| it.seek_rev(Some(b"k3"))))
        .unwrap_or_else(|_| panic!("seek_rev(Some) on a v1 source panicked"));
    assert!(
        matches!(r, Err(Error::InvalidArgument(_))),
        "seek_rev(Some) on a v1 source: {r:?}"
    );
}
