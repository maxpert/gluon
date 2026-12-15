//! Slice 049b, acceptance §4.3: `MemFrags`, the memtable's list as leaves
//! of 1 to 32 fragments, against the oracle.
//!
//! - **Sequential:** random tombstones inserted in sequence order. After
//!   each insert: `to_list()` equals the flat list built by `insert` (so
//!   `cover` at every key and snapshot, see `rdel_frag_oracle.rs`); `cover`
//!   equals the oracle at every snapshot, old readers included, for the
//!   probes around the new tombstone (every probe at the middle and the
//!   end); every leaf holds 1 to 32 fragments, leaves are in key order and
//!   disjoint; `fragments()` exact, `bytes()` at least the leaves'
//!   `memory_bytes` (exactness in `rdel_frag_alloc.rs`); the value inserted
//!   into is unchanged.
//! - **Sharing:** a narrow insert into 4,000 fragments shares every leaf it
//!   does not meet.
//! - **Old values are untouched** (`old_reader_keeps_its_answer`).
//! - **Spanning insert:** rewrites every leaf; the oracle still holds.
//! - **Errors:** `InvalidArgument`, value unchanged.
//! - **One writer, concurrent readers** (`writer_and_readers_agree`).
//!
//! Seeds: `GLUON_RDEL_SEEDS` (default 50), `GLUON_RDEL_SEED=n` replays one.
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rdel_frag_mem`.

mod rdel_util;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

use arc_swap::ArcSwap;
use gluon_storage::Error;
use gluon_storage::fs::SimRng;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::range_del::{self, FragList, LEAF_FRAGMENTS, MemFrags, Seq};

use rdel_util::oracle::{Frag, Raw, Tomb, show};
use rdel_util::{
    assert_frags_eq, check_list, for_each_seed, frags_of, gens, named, probes_near, seeds,
    seeds_or, sweep_raw,
};

/// Leaves: 1 to 32 fragments each, in key order, disjoint; their
/// concatenation is `to_list()`; totals agree.
fn check_mem(m: &MemFrags, ctx: &str) -> Vec<Frag> {
    let flat = m.to_list().expect("to_list");
    check_list(&flat, &format!("{ctx}: to_list"));
    let leaves = m.leaves();
    let mut concat: Vec<Frag> = Vec::new();
    let mut leaf_bytes = 0u64;
    for (j, leaf) in leaves.iter().enumerate() {
        let lctx = format!("{ctx}: leaf {j} of {}", leaves.len());
        assert!(
            (1..=LEAF_FRAGMENTS).contains(&leaf.len()),
            "{lctx}: {} fragments",
            leaf.len()
        );
        check_list(leaf, &lctx);
        if let Some(prev) = concat.last() {
            let e = prev
                .end
                .as_ref()
                .unwrap_or_else(|| panic!("{lctx}: an unbounded fragment before this leaf"));
            assert!(
                e.as_slice() <= leaf.start(0),
                "{lctx}: overlaps the previous leaf ({} > {})",
                show(e),
                show(leaf.start(0))
            );
        }
        concat.extend(frags_of(leaf));
        leaf_bytes += leaf.memory_bytes();
    }
    let flat_frags = frags_of(&flat);
    assert_frags_eq(&format!("{ctx}: leaves vs to_list"), &concat, &flat_frags);
    assert_eq!(m.fragments(), flat.len() as u64, "{ctx}: fragments()");
    assert_eq!(m.is_empty(), flat.is_empty(), "{ctx}: is_empty");
    assert_eq!(m.min_seq(), flat.min_seq(), "{ctx}: min_seq");
    assert_eq!(m.max_seq(), flat.max_seq(), "{ctx}: max_seq");
    assert!(
        m.bytes() >= leaf_bytes,
        "{ctx}: bytes() {} below the leaves' {leaf_bytes}",
        m.bytes()
    );
    if !leaves.is_empty() {
        assert!(m.bytes() > leaf_bytes, "{ctx}: bytes() has no top");
    }
    flat_frags
}

#[test]
fn empty_memfrags() {
    let m = MemFrags::new();
    assert!(m.is_empty());
    assert_eq!(m.fragments(), 0);
    assert!(m.leaves().is_empty(), "no leaf in an empty MemFrags");
    assert_eq!(m.min_seq(), 0);
    assert_eq!(m.max_seq(), 0);
    assert_eq!(m.to_list().expect("to_list").len(), 0);
    for k in [&b""[..], b"a", &[0xFF; 1024]] {
        for s in [0, 1, MAX_SEQ] {
            assert_eq!(m.cover(k, s), 0);
        }
    }
    check_mem(&m, "empty");
}

/// §4.3 sequential.
#[test]
fn sequential_matches_oracle() {
    for_each_seed("sequential_matches_oracle", &seeds(), |seed| {
        let c = gens::case(seed);
        let mut raw = Raw::default();
        let mut m = MemFrags::new();
        let mut flat = FragList::empty();
        let n = c.tombs.len();
        for (i, t) in c.tombs.iter().enumerate() {
            let ctx = format!("insert {i} of {t:?}");
            let old_leaves: Vec<Arc<FragList>> = m.leaves().to_vec();
            let old_frags = frags_of(&m.to_list().expect("to_list"));
            let next = m
                .insert(&t.start, t.end.as_deref(), t.seq)
                .unwrap_or_else(|e| panic!("{ctx}: refused: {e:?}"));
            // The value inserted into is unchanged.
            assert_eq!(m.leaves().len(), old_leaves.len(), "{ctx}: old leaf count");
            for (a, b) in m.leaves().iter().zip(&old_leaves) {
                assert!(
                    Arc::ptr_eq(a, b),
                    "{ctx}: an old leaf was replaced in place"
                );
            }
            assert_frags_eq(
                &format!("{ctx}: old value"),
                &frags_of(&m.to_list().expect("to_list")),
                &old_frags,
            );
            raw.t.push(t.clone());
            flat = range_del::insert(&flat, &t.start, t.end.as_deref(), t.seq)
                .unwrap_or_else(|e| panic!("{ctx}: flat insert refused: {e:?}"));
            let got = check_mem(&next, &ctx);
            assert_frags_eq(&format!("{ctx}: to_list vs insert"), &got, &frags_of(&flat));
            assert_eq!(next.max_seq(), t.seq, "{ctx}: max_seq");
            sweep_raw(&ctx, &raw, &probes_near(&c.pool, t), &c.snaps, |k, s| {
                next.cover(k, s)
            });
            if i == n / 2 {
                sweep_raw(
                    &format!("{ctx} (all probes)"),
                    &raw,
                    &c.probes,
                    &c.snaps,
                    |k, s| next.cover(k, s),
                );
            }
            m = next;
        }
        sweep_raw("final", &raw, &c.probes, &c.snaps, |k, s| m.cover(k, s));
    });
}

#[test]
fn old_reader_keeps_its_answer() {
    named::old_reader_keeps_its_answer();
}

fn k6(i: u64) -> Vec<u8> {
    format!("k{i:06}").into_bytes()
}

/// 4,000 disjoint fragments `[k(2i), k(2i+1)) @ ...`, inserted in a
/// shuffled key order.
fn four_thousand(rng: &mut SimRng) -> (MemFrags, Vec<Tomb>) {
    let mut order: Vec<u64> = (0..4000).collect();
    for i in (1..order.len()).rev() {
        order.swap(i, rng.below(i as u64 + 1) as usize);
    }
    let tombs: Vec<Tomb> = order
        .iter()
        .enumerate()
        .map(|(n, &i)| Tomb {
            start: k6(2 * i),
            end: Some(k6(2 * i + 1)),
            seq: n as Seq + 1,
        })
        .collect();
    (rdel_util::mem_by_insert(&tombs), tombs)
}

/// Whether `[s, e)` meets the leaf's span `[first start, last end)`.
fn meets(leaf: &FragList, s: &[u8], e: Option<&[u8]>) -> bool {
    let lo = leaf.start(0);
    let hi = leaf.end(leaf.len() - 1);
    e.is_none_or(|e| lo < e) && hi.is_none_or(|h| s < h)
}

/// §4.3 sharing: a narrow insert into a `MemFrags` of 4,000 fragments
/// (125 or more leaves) leaves every leaf it does not meet `Arc::ptr_eq`
/// to the old one, in order. The old leaves replaced are exactly the ones
/// it meets (one neighbour when it meets none); the new leaves number at
/// most what keeps each met leaf at 32 or fewer after the added fragments.
#[test]
fn narrow_insert_shares_untouched_leaves() {
    let seeds = seeds_or(10);
    for_each_seed("narrow_insert_shares_untouched_leaves", &seeds, |seed| {
        let mut rng = SimRng::new(seed ^ 0x5348_4152);
        let (m, tombs) = four_thousand(&mut rng);
        let ctx = "4,000 fragments";
        check_mem(&m, ctx);
        assert_eq!(m.fragments(), 4000, "{ctx}");
        assert!(
            m.leaves().len() >= 125,
            "{ctx}: {} leaves",
            m.leaves().len()
        );
        let mut raw = Raw::new(tombs);
        let mut cur = m;
        let mut seq = 4000;
        for round in 0..8 {
            let j = rng.below(4000);
            // Inside a fragment, over a whole fragment, in a gap, or across
            // a gap and two fragments.
            let (s, e) = match round % 4 {
                0 => {
                    let mut e = k6(2 * j);
                    e.push(0);
                    (k6(2 * j), Some(e))
                }
                1 => (k6(2 * j), Some(k6(2 * j + 1))),
                2 => {
                    let mut e = k6(2 * j + 1);
                    e.push(0);
                    (k6(2 * j + 1), Some(e))
                }
                _ => (k6(2 * j), Some(k6((2 * j + 3).min(7999)))),
            };
            seq += 1;
            let ctx = format!(
                "round {round}: insert [{}, {:?}) @ {seq}",
                show(&s),
                e.as_deref().map(show)
            );
            let old: Vec<Arc<FragList>> = cur.leaves().to_vec();
            let next = cur
                .insert(&s, e.as_deref(), seq)
                .unwrap_or_else(|err| panic!("{ctx}: refused: {err:?}"));
            raw.t.push(Tomb {
                start: s.clone(),
                end: e.clone(),
                seq,
            });
            check_mem(&next, &ctx);
            let met: Vec<usize> = (0..old.len())
                .filter(|&i| meets(&old[i], &s, e.as_deref()))
                .collect();
            let kept: Vec<usize> = (0..old.len())
                .filter(|&i| next.leaves().iter().any(|n| Arc::ptr_eq(n, &old[i])))
                .collect();
            let replaced: Vec<usize> = (0..old.len()).filter(|i| !kept.contains(i)).collect();
            if met.is_empty() {
                assert!(
                    replaced.len() <= 1,
                    "{ctx}: meets no leaf, replaced {replaced:?}"
                );
            } else {
                assert_eq!(
                    replaced, met,
                    "{ctx}: replaced leaves vs the leaves it meets"
                );
            }
            // Shared leaves keep their order.
            let pos: Vec<usize> = kept
                .iter()
                .map(|&i| {
                    next.leaves()
                        .iter()
                        .position(|n| Arc::ptr_eq(n, &old[i]))
                        .expect("kept")
                })
                .collect();
            assert!(
                pos.windows(2).all(|w| w[0] < w[1]),
                "{ctx}: shared leaves out of order"
            );
            let new_count = next.leaves().len() - kept.len();
            let added = (next.fragments() - cur.fragments()) as usize;
            // Each replaced leaf, with every added fragment, split into
            // leaves of at most 32; a gap insert that replaces nothing may
            // add one leaf.
            let room: usize = if replaced.is_empty() {
                1
            } else {
                replaced
                    .iter()
                    .map(|&i| (old[i].len() + added).div_ceil(LEAF_FRAGMENTS))
                    .sum()
            };
            assert!(
                new_count <= room,
                "{ctx}: {new_count} new leaves, at most {room} (met {met:?}, added {added})"
            );
            // The oracle, around the insert and at the edges of its leaves.
            let mut probes = vec![s.clone(), k6(2 * j + 1), k6(2 * j + 2), Vec::new()];
            probes.extend(gens::near(&[], &s));
            if let Some(e) = &e {
                probes.extend(gens::near(&[], e));
            }
            for leaf in next.leaves() {
                probes.push(leaf.start(0).to_vec());
            }
            let snaps = [0, 1, seq - 1, seq, MAX_SEQ];
            sweep_raw(&ctx, &raw, &probes, &snaps, |k, q| next.cover(k, q));
            cur = next;
        }
    });
}

/// §4.3 spanning insert: a tombstone over all 4,000 fragments rewrites
/// every leaf, and the oracle still holds.
#[test]
fn spanning_insert_rewrites_every_leaf() {
    let seeds = seeds_or(3);
    for_each_seed("spanning_insert_rewrites_every_leaf", &seeds, |seed| {
        let mut rng = SimRng::new(seed ^ 0x5350_414E);
        let (m, tombs) = four_thousand(&mut rng);
        let mut raw = Raw::new(tombs);
        let (s, e): (Vec<u8>, Option<Vec<u8>>) = match seed % 3 {
            0 => (Vec::new(), None),
            1 => (k6(0), Some(k6(8000))),
            _ => (b"k".to_vec(), Some(b"l".to_vec())),
        };
        let ctx = format!("spanning [{}, {:?})", show(&s), e.as_deref().map(show));
        let next = m
            .insert(&s, e.as_deref(), 4001)
            .unwrap_or_else(|err| panic!("{ctx}: {err:?}"));
        raw.t.push(Tomb {
            start: s,
            end: e,
            seq: 4001,
        });
        let got = check_mem(&next, &ctx);
        for (j, leaf) in next.leaves().iter().enumerate() {
            assert!(
                !m.leaves().iter().any(|o| Arc::ptr_eq(o, leaf)),
                "{ctx}: leaf {j} was shared, every leaf must be rewritten"
            );
        }
        assert_frags_eq(&ctx, &got, &raw.fragments());
        let probes: Vec<Vec<u8>> = (0..8001)
            .step_by(7)
            .map(k6)
            .chain([Vec::new(), vec![0xFF; 1024]])
            .collect();
        let snaps = [0, 1, 2000, 3999, 4000, 4001, MAX_SEQ];
        sweep_raw(&ctx, &raw, &probes, &snaps, |k, q| next.cover(k, q));
        // The old value is unchanged.
        assert_eq!(m.max_seq(), 4000, "{ctx}: old value");
        assert_eq!(m.fragments(), 4000, "{ctx}: old value");
        // A gap key: covered by the new value only.
        assert_eq!(m.cover(&k6(1), MAX_SEQ), 0, "{ctx}: old value cover");
        assert_eq!(next.cover(&k6(1), MAX_SEQ), 4001, "{ctx}: new value cover");
    });
}

/// One refused insert: what, start, end, sequence.
type BadInsert<'a> = (&'a str, &'a [u8], Option<&'a [u8]>, Seq);

/// §4.3 errors: `r <= max_seq()`, `r = 0`, `r > MAX_SEQ`, `start >= end`
/// and a 1,025-byte bound each return `InvalidArgument`, and the value is
/// unchanged.
#[test]
fn insert_errors_leave_the_value() {
    let tombs = vec![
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
    ];
    let m = rdel_util::mem_by_insert(&tombs);
    let leaves: Vec<Arc<FragList>> = m.leaves().to_vec();
    let frags = frags_of(&m.to_list().expect("to_list"));
    let long = vec![b'a'; 1025];
    let cases: Vec<BadInsert<'_>> = vec![
        ("r = max_seq", b"a", Some(b"b"), 20),
        ("r < max_seq", b"a", Some(b"b"), 19),
        ("r = 0", b"a", Some(b"b"), 0),
        ("r > MAX_SEQ", b"a", Some(b"b"), MAX_SEQ + 1),
        ("start = end", b"b", Some(b"b"), 21),
        ("start > end", b"c", Some(b"b"), 21),
        ("end = \"\"", b"", Some(b""), 21),
        ("1,025-byte start", &long, None, 21),
        ("1,025-byte end", b"a", Some(&long), 21),
    ];
    for (what, s, e, r) in cases {
        match m.insert(s, e, r) {
            Err(Error::InvalidArgument(_)) => {}
            Err(other) => panic!("{what}: {other:?}, want InvalidArgument"),
            Ok(x) => panic!(
                "{what}: accepted, gave {:?}",
                frags_of(&x.to_list().expect("to_list"))
            ),
        }
        assert_eq!(m.max_seq(), 20, "{what}: max_seq");
        assert_eq!(m.leaves().len(), leaves.len(), "{what}: leaves");
        for (a, b) in m.leaves().iter().zip(&leaves) {
            assert!(Arc::ptr_eq(a, b), "{what}: a leaf changed");
        }
        assert_frags_eq(what, &frags_of(&m.to_list().expect("to_list")), &frags);
    }
    assert!(matches!(
        MemFrags::new().insert(b"a", None, 0),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        MemFrags::new().insert(b"a", None, MAX_SEQ + 1),
        Err(Error::InvalidArgument(_))
    ));
    // The edges are accepted.
    let k1024 = vec![0xFF; 1024];
    let ok = m
        .insert(&k1024, None, MAX_SEQ)
        .expect("1,024-byte start at MAX_SEQ");
    assert_eq!(ok.cover(&k1024, MAX_SEQ), MAX_SEQ);
    let ok = m
        .insert(b"", Some(&k1024), 21)
        .expect("empty start, 1,024-byte end");
    assert_eq!(ok.cover(b"", 21), 21);
}

/// A reader's first pass: its `S`, the `MemFrags` it loaded, and the
/// answers it got.
type FirstPass = (Seq, Arc<MemFrags>, Vec<(Vec<u8>, Seq)>);

/// §4.3 one writer, concurrent readers:
/// - the writer inserts 2,000 tombstones with `r = 1, 2, …`; after each it
///   appends the tombstone to a shared log, swaps an `ArcSwap<MemFrags>`,
///   then stores `visible = r` (`Release`);
/// - 4 readers each load `S = visible` (`Acquire`), then the `MemFrags`;
///   for 16 probes, `cover(k, S)` equals the oracle over the log's first
///   `S` entries; each keeps the `MemFrags` of its first pass and rechecks
///   it at the end;
/// - readers stop on a done flag, after one more full pass. No sleeps.
#[test]
fn writer_and_readers_agree() {
    let all = seeds();
    let seeds: Vec<u64> = all.iter().copied().take((all.len() / 25).max(1)).collect();
    for_each_seed("writer_and_readers_agree", &seeds, |seed| {
        let mut rng = SimRng::new(seed ^ 0x5752_4954);
        let pool = gens::pool(&mut rng);
        let mut tombs: Vec<Tomb> = Vec::with_capacity(2000);
        for r in 1..=2000u64 {
            let (start, end) = gens::range(&mut rng, &pool, &tombs);
            tombs.push(Tomb { start, end, seq: r });
        }
        let log: RwLock<Vec<Tomb>> = RwLock::new(Vec::with_capacity(2000));
        let swap = ArcSwap::from_pointee(MemFrags::new());
        let visible = AtomicU64::new(0);
        let done = AtomicBool::new(false);
        let oracle = |s: Seq, k: &[u8]| -> Seq {
            let log = log.read().unwrap_or_else(|e| e.into_inner());
            Raw::new(log[..s as usize].to_vec()).cover(k, s)
        };
        std::thread::scope(|scope| {
            for reader in 0..4u64 {
                let (pool, swap, visible, done, oracle) = (&pool, &swap, &visible, &done, &oracle);
                scope.spawn(move || {
                    let mut rng = SimRng::new(seed ^ (reader << 32) ^ 0x5245_4144);
                    let mut first: Option<FirstPass> = None;
                    let mut passes = 0u64;
                    loop {
                        let finished = done.load(Ordering::Acquire);
                        let s = visible.load(Ordering::Acquire);
                        let m = swap.load_full();
                        let mut answers = Vec::with_capacity(16);
                        for _ in 0..16 {
                            let k = &pool[rng.below(pool.len() as u64) as usize];
                            let got = m.cover(k, s);
                            let want = oracle(s, k);
                            assert_eq!(
                                got,
                                want,
                                "seed {seed}, reader {reader}, pass {passes}: cover({}, S = {s}) = \
                                 {got}, oracle {want}",
                                show(k)
                            );
                            answers.push((k.clone(), got));
                        }
                        if first.is_none() {
                            first = Some((s, m, answers));
                        }
                        passes += 1;
                        if finished {
                            break;
                        }
                    }
                    let (s0, m0, answers) = first.expect("one pass");
                    for (k, a) in answers {
                        assert_eq!(
                            m0.cover(&k, s0),
                            a,
                            "seed {seed}, reader {reader}: the first MemFrags (S = {s0}) changed \
                             its answer for {}",
                            show(&k)
                        );
                    }
                });
            }
            let mut cur: Arc<MemFrags> = swap.load_full();
            for t in &tombs {
                let next = cur
                    .insert(&t.start, t.end.as_deref(), t.seq)
                    .unwrap_or_else(|e| panic!("seed {seed}: writer insert {t:?}: {e:?}"));
                cur = Arc::new(next);
                log.write()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(t.clone());
                swap.store(Arc::clone(&cur));
                visible.store(t.seq, Ordering::Release);
            }
            done.store(true, Ordering::Release);
        });
    });
}
