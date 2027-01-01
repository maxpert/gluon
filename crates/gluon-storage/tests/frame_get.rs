//! `Db::get` on tables that flushes wrote: the answers, the reads, and
//! what a hit in the cache still does.

mod frame_store_util;

use frame_store_util::*;
use gluon_storage::IterOptions;
use gluon_storage::table_base::counters::page_checks;

const CACHE: u64 = 16 << 20;

/// 300-byte rows, then one value of each larger size.
fn rows(s: &Store) -> Model {
    let mut m = fill(s, 0..3_000, |i| if i % 2 == 1 { 300 } else { 90 });
    for (i, len) in [(5_001, 8_192), (5_003, 60_000), (5_005, 500_000)] {
        m.extend(fill(s, i..i + 1, |_| len));
    }
    // Does not pack.
    m.extend(fill(s, 5_006..5_007, |_| 3 << 20));
    m
}

/// Reads `i` and returns its reads.
fn get(s: &Store, m: &Model, i: u64) -> Vec<std::ops::Range<u64>> {
    s.reads();
    let got = s.db.get(&key(2 * i)).unwrap();
    assert!(got.as_ref() == m.get(&key(2 * i)), "key {i}");
    s.reads()
}

#[test]
fn reads_without_a_cache() {
    let s = Store::new(0);
    let m = rows(&s);
    let s = s.settle();
    for i in (0..3_000).step_by(97) {
        for _ in 0..2 {
            let r = get(&s, &m, i);
            assert_eq!((r.len(), pages(&r)), (1, 1), "a small value: {r:?}");
        }
    }
    // The value's own pages: 8 KiB of text pack below 4 KiB.
    let r = get(&s, &m, 5_001);
    assert!(r.len() == 1 && pages(&r) <= 2, "8 KiB: {r:?}");
    let r = get(&s, &m, 5_003);
    assert!(r.len() == 1 && pages(&r) <= 8, "60 KB: {r:?}");
    let r = get(&s, &m, 5_005);
    assert!(r.len() == 1 && pages(&r) <= 60, "500 KB: {r:?}");
    // Steps of at most 1 MiB.
    let r = get(&s, &m, 5_006);
    assert!(r.len() <= 4 && r.iter().all(|r| r.end - r.start <= 256));
    assert!(pages(&r) <= 768 + 16, "3 MiB: {r:?}");
    // Absent: only what the filter lets through.
    let mut passed = 0;
    for i in 0..3_000 {
        assert_eq!(s.db.get(&key(2 * i + 1)).unwrap(), None);
        let n = s.reads().len();
        assert!(n <= 1);
        passed += n;
    }
    assert!(passed < 60, "{passed} of 3,000 absent keys were read for");
}

#[test]
fn a_hit_reads_and_unpacks_and_checks_nothing() {
    let s = Store::new(CACHE);
    let m = rows(&s);
    let s = s.settle();
    // Even numbers are stored as they are, odd ones packed.
    for i in [100, 101, 1_501, 5_001, 5_003] {
        let (d, c) = (s.decodes(), page_checks());
        let r = get(&s, &m, i);
        assert!(r.len() <= 1, "key {i}: {r:?}");
        if i > 5_000 {
            assert_eq!(r.len(), 1);
            assert!(s.decodes() > d);
        }
        let (d1, c1) = (s.decodes(), page_checks());
        assert!(i > 100 || c1 > c, "a miss checks its frame");
        for _ in 0..3 {
            assert_eq!(get(&s, &m, i), [], "key {i} again");
        }
        assert_eq!(s.decodes(), d1, "key {i} was unpacked again");
        assert_eq!(page_checks(), c1, "key {i}: its frame was checked again");
    }
    // Every row of one block costs one unpack.
    let s = s.settle();
    let d = s.decodes();
    let n = (1_000..1_200)
        .filter(|&i| !get(&s, &m, i).is_empty())
        .count();
    let blocks = s.decodes() - d;
    assert!(n < 20, "{n} frames");
    assert!((10..40).contains(&blocks), "{blocks} blocks unpacked");
    for i in 1_000..1_200 {
        assert_eq!(get(&s, &m, i), []);
    }
    assert_eq!(s.decodes() - d, blocks);
    // A long value is one entry, whatever its length, if it fits in a shard of the
    // cache: here 1 MiB or more.
    let mut o = options(64 << 20);
    o.memory_budget = 1 << 30;
    let s = s.reopen(o);
    assert_eq!(get(&s, &m, 5_005).len(), 1);
    for _ in 0..2 {
        assert_eq!(get(&s, &m, 5_005), []);
    }
}

#[test]
fn every_key_and_every_absent_one() {
    for cache in [0, 1 << 20] {
        let s = Store::new(cache);
        let m = fill(&s, 0..4_000, mixed_len);
        let s = s.settle();
        for round in 0..2 {
            for i in 0..8_010 {
                let k = key(mix(i + round) % 8_010);
                assert!(
                    s.db.get(&k).unwrap().as_ref() == m.get(&k),
                    "{cache}: {k:?}"
                );
            }
        }
    }
}

/// Damage is an error for the keys that need the page, and for no other.
#[test]
fn a_damaged_page_is_an_error_for_its_keys_only() {
    let s = Store::new(0);
    let m = fill(&s, 0..600, mixed_len);
    let s = s.settle();
    let of: Vec<_> = (0..600).map(|i| get(&s, &m, i)).collect();
    let last = of.iter().flatten().map(|r| r.end).max().unwrap();
    for page in (0..last).step_by(last as usize / 25 + 1) {
        s.fault(Some((page, Fault::Damage)));
        let mut errors = 0;
        for i in 0..600 {
            match s.db.get(&key(2 * i)) {
                Ok(v) => assert!(v.as_ref() == m.get(&key(2 * i)), "page {page}, key {i}"),
                Err(_) => {
                    let r = &of[i as usize];
                    assert!(r.iter().any(|r| r.contains(&page)), "page {page}, key {i}");
                    errors += 1;
                }
            }
        }
        assert!(errors < 40, "page {page}: {errors} keys");
        s.fault(None);
    }
}

/// What the cache is charged for an entry of `bytes`, all of its own and what the
/// cache keeps beside it.
fn is_charge(bytes: u64) -> bool {
    // What the allocator gave, a multiple of 256 bytes, for at most 4,096 of values
    // and 768 of the columns of their rows: at most 5,120, a size class of macOS. An
    // entry longer than a page is charged for more of the cache's tables: 158 bytes
    // for each 4,160.
    let beside = 4_318 - 4_096;
    (256..=5_120_u64)
        .step_by(256)
        .any(|held| bytes == held + beside + held.saturating_sub(4_096) * 158 / 4_160)
}

/// A read brings a frame, and one block of it goes to the cache: the next row of
/// the same block costs nothing, a row of another block another read.
#[test]
fn a_get_keeps_the_block_it_needs() {
    for len in [300, 1_360] {
        let s = Store::new(CACHE);
        let m = fill(&s, 0..2_000, |_| len);
        let s = s.settle();
        // The table is loaded and its dictionary there.
        get(&s, &m, 0);
        let (mut all, mut shorter) = (s.db.cache_usage(), 0);
        for f in frames_of(&s).iter().skip(3).step_by(7) {
            for (b, &(_, packed)) in f.blocks.iter().enumerate() {
                let rows = f.rows_of(b);
                let d = s.decodes();
                let r = get(&s, &m, rows.start);
                assert_eq!((r.len(), &r[0]), (1, &(f.page..f.page + 1)), "block {b}");
                assert_eq!(s.decodes() - d, u64::from(packed));
                let took = s.db.cache_usage() - all;
                assert!(is_charge(took), "rows of {len}: {took}");
                shorter += u64::from(took < 4_318);
                all += took;
                for i in rows {
                    assert_eq!(get(&s, &m, i), [], "row {i} of block {b}");
                }
                assert_eq!((s.db.cache_usage(), s.decodes() - d), (all, packed.into()));
            }
        }
        // The last block of a frame has what is left of its page.
        println!("rows of {len}: {shorter} entries charged less than a page");
        assert!(shorter > 0);
    }
}

/// Versions of one key in several blocks and frames, each read at its snapshot,
/// from the file and from the cache.
#[test]
fn versions_over_blocks_with_snapshots() {
    for cache in [0, 1 << 20, CACHE] {
        let s = Store::new(cache);
        let near = fill(&s, 0..200, |_| 300);
        let k = key(2 * 77);
        let mut seen = vec![(s.db.snapshot(), near[&k].clone())];
        for v in 0..150 {
            if v % 20 == 9 {
                s.db.delete(&k).unwrap();
                seen.push((s.db.snapshot(), Vec::new()));
            } else {
                s.db.put(&k, &value(v, 400)).unwrap();
                seen.push((s.db.snapshot(), value(v, 400)));
            }
        }
        s.db.flush().unwrap();
        assert!(frames_of(&s).len() > 4);
        for round in 0..3 {
            s.reads();
            for (at, v) in &seen {
                let got = s.db.get_at(at, &k).unwrap().unwrap_or_default();
                assert!(got == *v, "cache {cache}, round {round}");
                for i in [76, 78] {
                    let got = s.db.get_at(at, &key(2 * i)).unwrap();
                    assert!(got.as_ref() == near.get(&key(2 * i)));
                }
            }
            if cache == CACHE && round > 0 {
                assert_eq!(s.reads(), [], "round {round}");
            }
        }
        // Both ways over the versions, from a place before, at and after them.
        for (at, v) in seen.iter().step_by(13) {
            let opts = || IterOptions::default().snapshot(at);
            for i in [76, 77, 78] {
                let mut it = s.db.iter(opts()).unwrap();
                it.seek(&key(2 * i)).unwrap();
                let first = if i == 77 && v.is_empty() { 78 } else { i };
                assert!(it.key() == Some(&key(2 * first)[..]));
                it.next().unwrap();
                it.prev().unwrap();
                assert!(it.key() == Some(&key(2 * first)[..]));
                if first == 77 {
                    assert!(it.value() == Some(&v[..]));
                }
                it.prev().unwrap();
                let before = if first == 78 && !v.is_empty() {
                    77
                } else {
                    first - 1
                };
                let before = if before == 77 && v.is_empty() {
                    76
                } else {
                    before
                };
                assert!(it.key() == Some(&key(2 * before)[..]), "{first}");
            }
        }
    }
}

/// An iterator reads on in a block that the cache let go while it stood there.
#[test]
fn a_reader_keeps_what_the_cache_lets_go() {
    let s = Store::new(1 << 20);
    let m = fill(&s, 0..20_000, |i| if i < 2_000 { 1_900 } else { 300 });
    let s = s.settle();
    for at in [500, 9_000] {
        // From the cache, so that the iterator holds an entry.
        get(&s, &m, at);
        get(&s, &m, at + 1);
        let mut it = s.db.iter(IterOptions::default()).unwrap();
        it.seek(&key(2 * at)).unwrap();
        assert!(it.value() == Some(&m[&key(2 * at)][..]));
        for i in (3_000..20_000).step_by(5) {
            s.db.get(&key(2 * i)).unwrap();
        }
        assert!(s.db.cache_usage() <= 1 << 20);
        assert!(!get(&s, &m, at).is_empty(), "it is gone");
        for i in at..at + 30 {
            assert!(it.key() == Some(&key(2 * i)[..]));
            assert!(it.value() == Some(&m[&key(2 * i)][..]), "row {i}");
            it.next().unwrap();
        }
    }
}

/// With the entry cache beside the block cache: every read right after overwrites,
/// deletes, flushes and a new open, also at old snapshots.
#[test]
fn the_entry_cache_never_answers_with_an_old_row() {
    let mut o = options(CACHE);
    o.entry_cache_share = 50;
    let mut s = Store::with(o);
    let len = |i: u64| if i % 2 == 1 { 300 } else { 90 };
    let mut now = fill(&s, 0..2_000, len);
    let all = |s: &Store, m: &Model, what: &str| {
        for i in 0..2_050 {
            for k in [2 * i, 2 * i + 1].map(key) {
                assert!(s.db.get(&k).unwrap().as_ref() == m.get(&k), "{what}: {k:?}");
            }
        }
        for i in (0..2_048).step_by(16) {
            let keys: Vec<_> = (i..i + 16).map(|i| key(2 * i)).collect();
            let refs: Vec<_> = keys.iter().map(|k| &k[..]).collect();
            for (k, v) in keys.iter().zip(s.db.multi_get(&refs).unwrap()) {
                assert!(v.as_ref() == m.get(k), "{what}, 16 keys: {k:?}");
            }
        }
        let rows = s.db.scan(b"", None, 5_000).unwrap();
        assert!(
            rows.iter().map(|(k, v)| (k, v)).eq(m.iter()),
            "{what}: scan"
        );
    };
    for round in 1..4 {
        s = s.settle();
        // From the file and the blocks, then the gets from the entry cache alone.
        all(&s, &now, "flushed");
        all(&s, &now, "again");
        let held = |s: &Store, k: &[u8]| s.db.entry_cache_peek(k).is_some();
        // All but those that are most of a small block, which is as good a place.
        let n = now.keys().filter(|k| held(&s, k)).count();
        assert!(
            n * 10 > now.len() * 9,
            "round {round}: {n} of {}",
            now.len()
        );
        assert!(s.db.cache_usage() > 0);
        s.reads();
        for (k, v) in &now {
            assert!(s.db.get(k).unwrap().as_ref() == Some(v), "cached: {k:?}");
        }
        assert_eq!(s.reads(), [], "round {round}");

        let (at, old) = (s.db.snapshot(), now.clone());
        let kills = s.db.entry_cache_stats().unwrap().kills;
        for i in (0..2_040).filter(|i| mix(i + round).is_multiple_of(3)) {
            let k = key(2 * i);
            if mix(i * round).is_multiple_of(4) {
                s.db.delete(&k).unwrap();
                now.remove(&k);
            } else {
                let v = value(i + 10_000 * round, len(i + round));
                s.db.put(&k, &v).unwrap();
                now.insert(k.clone(), v);
            }
            assert!(!held(&s, &k), "a written key is still held");
        }
        assert!(s.db.entry_cache_stats().unwrap().kills > kills + 500);
        for what in ["written", "written and flushed"] {
            all(&s, &now, what);
            for k in (0..2_050).map(|i| key(2 * i)) {
                let got = s.db.get_at(&at, &k).unwrap();
                assert!(got.as_ref() == old.get(&k), "{what}, snapshot: {k:?}");
            }
            all(&s, &now, what);
            s.db.flush().unwrap();
        }
    }
}
