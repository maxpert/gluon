//! Named scenarios through `DbIter` that the canaries of `rev_canary.rs`
//! must fail (acceptance §4.8), each also a test of its own file
//! (`rev_walk.rs`). Each panics on a wrong observation and returns on
//! success; none needs anything but `bg_util` and `iter_util`.

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;
use gluon_storage::{Db, IterOptions, Options, Snapshot};

use crate::iter_util::{VModel, open_on, pin_opts};
use crate::rev_util::{ModelCursor, Step, bounded, reversed, walk_rev_all};

/// The block cache sizes every named scenario runs at: off, and 8 MiB.
pub const CACHES: [u64; 2] = [0, 8 << 20];

pub fn opts(cache: u64) -> Options {
    let mut o = pin_opts(Background::Inline);
    o.block_cache_bytes = cache;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o
}

/// Checks, at each `(name, seq, snapshot)`, a reverse walk from
/// `seek_to_last` and `seek_for_prev(k)` for each `k` of `probes`, both
/// followed by `prev` to the start, against the model.
fn check_reads(
    db: &Db,
    vm: &VModel,
    reads: &[(String, u64, Option<&Snapshot>)],
    probes: &[&[u8]],
    ctx: &str,
) {
    for (name, seq, snap) in reads {
        let ctx = format!("{ctx}, {name} (seq {seq})");
        let want = bounded(vm, *seq, None, None);
        let mut io = IterOptions::default();
        if let Some(s) = snap {
            io = io.snapshot(s);
        }
        let mut it = db
            .iter(io)
            .unwrap_or_else(|e| panic!("{ctx}: Db::iter: {e}"));
        let got = walk_rev_all(&mut it).unwrap_or_else(|e| panic!("{ctx}: reverse walk: {e}"));
        crate::iter_util::assert_pairs(&got, &reversed(&want), &format!("{ctx}: reverse walk"));
        for p in probes {
            let mut m = ModelCursor::new(want.clone(), None);
            Step::SeekForPrev(p.to_vec()).apply(&mut it, &mut m, &ctx);
            for _ in 0..want.len() + 1 {
                Step::Prev.apply(&mut it, &mut m, &ctx);
            }
        }
    }
}

/// The newest version at or below the iterator's seq wins in reverse, not
/// the oldest: a key with five versions (each read at a snapshot taken
/// right after it), between neighbours, in the memtable, in one L0 table,
/// and spread over two L0 tables and the memtable. (Canary
/// `RevKeepsOldest`.)
pub fn newest_visible_version_wins() {
    for cache in CACHES {
        for layout in ["memtable", "one table", "spread"] {
            let ctx = format!("newest version wins, cache {cache}, {layout}");
            let sim = SimFs::new();
            let db = open_on(Arc::new(sim.clone()), &opts(cache), &ctx);
            let mut vm = VModel::default();
            for k in [&b"a"[..], b"z"] {
                let s = db.put(k, k).unwrap();
                vm.put(k, k, s);
            }
            let mut snaps = Vec::new();
            for v in 1..=5u32 {
                let val = format!("k-version-{v}").into_bytes();
                let s = db.put(b"k", &val).unwrap();
                vm.put(b"k", &val, s);
                snaps.push(db.snapshot());
                match (layout, v) {
                    ("spread", 2) | ("spread", 3) => db.flush().unwrap(),
                    _ => {}
                }
            }
            if layout == "one table" {
                db.flush().unwrap();
            }
            let mut reads: Vec<(String, u64, Option<&Snapshot>)> = snaps
                .iter()
                .enumerate()
                .map(|(i, s)| {
                    (
                        format!("snapshot after version {}", i + 1),
                        s.seq(),
                        Some(s),
                    )
                })
                .collect();
            let latest = snaps.last().unwrap().seq();
            reads.push(("latest".into(), latest, None));
            check_reads(&db, &vm, &reads, &[b"k", b"m", b"a"], &ctx);
            drop(snaps);
            db.close().unwrap();
        }
    }
}

/// One key with versions in three sources (L1, an L0 table and the
/// memtable), its newest a tombstone in the memtable, read at a snapshot
/// after every version: in reverse the oldest source's versions arrive
/// first, and the key is decided only when all of them are passed.
/// (Canary `RevMergeIgnoresSeq`.)
pub fn versions_in_three_sources() {
    for cache in CACHES {
        let ctx = format!("versions in three sources, cache {cache}");
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(cache), &ctx);
        let mut vm = VModel::default();
        let mut snaps: Vec<(String, Snapshot)> = Vec::new();
        let put = |db: &Db, k: &[u8], v: &[u8], vm: &mut VModel| {
            let s = db.put(k, v).unwrap();
            vm.put(k, v, s);
        };
        // L1: versions 1 and 2, and neighbours.
        put(&db, b"j", b"j-l1", &mut vm);
        put(&db, b"l", b"l-l1", &mut vm);
        for v in 1..=2 {
            put(&db, b"k", format!("k-l1-{v}").as_bytes(), &mut vm);
            snaps.push((format!("after L1 version {v}"), db.snapshot()));
        }
        db.compact_all().unwrap();
        // An L0 table: versions 3 and 4.
        put(&db, b"j", b"j-l0", &mut vm);
        for v in 3..=4 {
            put(&db, b"k", format!("k-l0-{v}").as_bytes(), &mut vm);
            snaps.push((format!("after L0 version {v}"), db.snapshot()));
        }
        put(&db, b"l", b"l-l0", &mut vm);
        db.flush().unwrap();
        // The memtable: versions 5 and 6, then a tombstone.
        for v in 5..=6 {
            put(&db, b"k", format!("k-mem-{v}").as_bytes(), &mut vm);
            snaps.push((format!("after memtable version {v}"), db.snapshot()));
        }
        let s = db.delete(b"k").unwrap();
        vm.del(b"k", s);
        snaps.push(("after the tombstone".into(), db.snapshot()));
        let shape = db.shape();
        assert!(
            shape.tables.first().copied().unwrap_or(0) >= 1
                && shape.tables.iter().skip(1).any(|&n| n > 0),
            "{ctx}: test bug: the key is not in L0 and a deeper level: {:?}",
            shape.tables
        );
        let reads: Vec<(String, u64, Option<&Snapshot>)> = snaps
            .iter()
            .map(|(n, s)| (n.clone(), s.seq(), Some(s)))
            .collect();
        check_reads(&db, &vm, &reads, &[b"k", b"l", b"kz", b"j"], &ctx);
        drop(snaps);
        db.close().unwrap();
    }
}

/// Direction switches move exactly one live key: `prev` after `next`,
/// `next` after `prev`, right after each seek kind, at the first and last
/// key, over keys in three sources with a deleted key and a rewritten one.
/// (Canary `RevSwitchNoSkip`: the current key is returned twice.)
pub fn switch_moves_one_key() {
    for cache in CACHES {
        let ctx = format!("switch moves one key, cache {cache}");
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(cache), &ctx);
        let mut vm = VModel::default();
        let key = |i: u32| format!("k{i:02}").into_bytes();
        let put = |i: u32, tag: &str, vm: &mut VModel| {
            let k = key(i);
            let v = format!("{tag}-{i}").into_bytes();
            let s = db.put(&k, &v).unwrap();
            vm.put(&k, &v, s);
        };
        for i in 0..10 {
            put(i, "l1", &mut vm);
        }
        db.compact_all().unwrap();
        for i in (0..10).step_by(2) {
            put(i, "l0", &mut vm);
        }
        db.flush().unwrap();
        for i in (0..10).step_by(3) {
            put(i, "mem", &mut vm);
        }
        let s = db.delete(&key(4)).unwrap();
        vm.del(&key(4), s);
        let want = bounded(&vm, s, None, None);
        assert_eq!(want.len(), 9, "test bug");
        use Step::*;
        let plans: Vec<(&str, Vec<Step>)> = vec![
            (
                "seek, prev, next",
                vec![Seek(key(5)), Prev, Next, Next, Prev, Prev],
            ),
            (
                "seek_for_prev, next, prev",
                vec![SeekForPrev(key(5)), Next, Prev, Prev, Next, Next],
            ),
            (
                "around the deleted key",
                vec![Seek(key(4)), Prev, Next, SeekForPrev(key(4)), Next, Prev],
            ),
            ("first, prev", vec![SeekToFirst, Prev, Next, Prev]),
            ("first, next, prev", vec![SeekToFirst, Next, Prev, Prev]),
            ("last, next", vec![SeekToLast, Next, Prev, Next]),
            ("last, prev, next", vec![SeekToLast, Prev, Next, Next]),
            (
                "zigzag",
                vec![Seek(key(2)), Next, Prev, Next, Prev, Prev, Next, Prev, Next],
            ),
            (
                "between keys",
                vec![
                    Seek(b"k05x".to_vec()),
                    Prev,
                    SeekForPrev(b"k05x".to_vec()),
                    Next,
                    Prev,
                ],
            ),
        ];
        for (name, steps) in plans {
            let mut it = db.iter(IterOptions::default()).unwrap();
            let mut m = ModelCursor::new(want.clone(), None);
            for (i, s) in steps.iter().enumerate() {
                s.apply(&mut it, &mut m, &format!("{ctx}, {name}, step {i}"));
            }
        }
        db.close().unwrap();
    }
}

/// A memtable-only store, walked back across many reverse refills (8
/// doubling to `REFILL`): 600 keys, every seventh with four versions, the
/// older ones kept by snapshots. Each key once, newest visible version,
/// from `seek_to_last` and from `seek_for_prev` probes, at the latest seq
/// and at each snapshot. (Canary `MemRevInclusive`: a refill that
/// restarts at its position inclusive returns an entry twice.)
pub fn memtable_reverse_walk_across_refills() {
    for cache in CACHES {
        let ctx = format!("memtable reverse refills, cache {cache}");
        let sim = SimFs::new();
        let db = open_on(Arc::new(sim.clone()), &opts(cache), &ctx);
        let mut vm = VModel::default();
        let mut snaps = Vec::new();
        for v in 0..4u32 {
            for i in 0..600u32 {
                if v > 0 && i % 7 != 0 {
                    continue;
                }
                let k = format!("m/{i:05}").into_bytes();
                let val = format!("m/{i:05}/v{v}").into_bytes();
                let s = db.put(&k, &val).unwrap();
                vm.put(&k, &val, s);
            }
            snaps.push(db.snapshot());
        }
        assert_eq!(
            db.shape().tables.iter().sum::<usize>(),
            0,
            "{ctx}: test bug: a table"
        );
        let mut reads: Vec<(String, u64, Option<&Snapshot>)> = snaps
            .iter()
            .enumerate()
            .map(|(i, s)| (format!("snapshot after round {i}"), s.seq(), Some(s)))
            .collect();
        let latest = snaps.last().unwrap().seq();
        reads.push(("latest".into(), latest, None));
        check_reads(
            &db,
            &vm,
            &reads,
            &[b"m/00599", b"m/00300", b"m/00071", b"m/000", b"m/00008"],
            &ctx,
        );
        drop(snaps);
        db.close().unwrap();
    }
}
