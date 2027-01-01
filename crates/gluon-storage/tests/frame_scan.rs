//! Scans and iterators over tables, against a sorted map.

mod frame_store_util;

use std::ops::{Bound, Range};

use frame_store_util::*;
use gluon_storage::PinnedRows;
use gluon_storage::db::{DbIter, RangeBuf, Snapshot};
use gluon_storage::{Db, IterOptions};

type Rows<'a> = Vec<(&'a [u8], &'a [u8])>;

fn within<'a>(m: &'a Model, lo: &[u8], hi: Option<&[u8]>) -> Rows<'a> {
    if hi.is_some_and(|hi| hi <= lo) {
        return Vec::new();
    }
    let hi = hi.map_or(Bound::Unbounded, Bound::Excluded);
    let rows = m.range::<[u8], _>((Bound::Included(lo), hi));
    rows.map(|(k, v)| (&k[..], &v[..])).collect()
}

/// Not `assert_eq`: the values are long.
fn same(what: &str, at: usize, got: (&[u8], &[u8]), want: Option<&(&[u8], &[u8])>) {
    let Some(want) = want else {
        panic!(
            "{what}: row {at} is one too many: {:?}",
            got.0.escape_ascii().to_string()
        );
    };
    assert_eq!(
        got.0.escape_ascii().to_string(),
        want.0.escape_ascii().to_string(),
        "{what}: key of row {at}"
    );
    assert!(
        got.1 == want.1,
        "{what}: value of row {at}, {} for {} bytes",
        got.1.len(),
        want.1.len()
    );
}

fn here<'a>(it: &'a DbIter<'_>) -> Option<(&'a [u8], &'a [u8])> {
    Some((it.key()?, it.value().expect("a value")))
}

/// The rows of `[lo, hi)` with their values lent: the first time the cache may lack
/// some of them, the second time it has what it keeps.
fn lent(db: &Db, want: &Rows<'_>, lo: &[u8], hi: Option<&[u8]>) {
    let mut rows = PinnedRows::default();
    for limit in [1, 10, want.len() + 1, want.len() + 1] {
        db.scan_pinned(lo, hi, limit, &mut rows).unwrap();
        for i in 0..rows.len() {
            same("scan_pinned", i, rows.get(i).unwrap(), want.get(i));
        }
        assert_eq!(rows.len(), want.len().min(limit));
    }
}

/// Every way to read `[lo, hi)` gives the rows of `m`.
fn range(db: &Db, m: &Model, snap: Option<&Snapshot>, lo: &[u8], hi: Option<&[u8]>) {
    let want = within(m, lo, hi);
    let mut buf = RangeBuf::new();
    for limit in [1, 10, want.len() + 1] {
        match snap {
            Some(s) => db.scan_into_at(s, lo, hi, limit, &mut buf).unwrap(),
            None => db.scan_into(lo, hi, limit, &mut buf).unwrap(),
        }
        let want = &want[..want.len().min(limit)];
        for i in 0..buf.len() {
            same("scan_into", i, buf.get(i).unwrap(), want.get(i));
        }
        assert_eq!(buf.len(), want.len());
        let pairs = match snap {
            Some(s) => db.scan_at(s, lo, hi, limit).unwrap(),
            None => db.scan(lo, hi, limit).unwrap(),
        };
        assert_eq!(pairs.len(), want.len());
        for (i, (k, v)) in pairs.iter().enumerate() {
            same("scan", i, (k, v), want.get(i));
        }
    }
    if snap.is_none() {
        lent(db, &want, lo, hi);
    }
    backwards(db, &want, snap, lo, hi);
    let mut opts = IterOptions::default().lower_bound(lo);
    if let Some(hi) = hi {
        if hi <= lo {
            return;
        }
        opts = opts.upper_bound(hi);
    }
    if let Some(s) = snap {
        opts = opts.snapshot(s);
    }
    for whole in [false, true] {
        opts.whole_range = whole;
        let mut it = db.iter(opts).unwrap();
        it.seek_to_first().unwrap();
        let mut n = 0;
        while let Some(got) = here(&it) {
            same("forward", n, got, want.get(n));
            n += 1;
            it.next().unwrap();
        }
        assert_eq!(n, want.len());
        it.seek_to_last().unwrap();
        while let Some(got) = here(&it) {
            assert!(n > 0, "reverse: a row too many");
            n -= 1;
            same("reverse", n, got, want.get(n));
            it.prev().unwrap();
        }
        assert_eq!(n, 0);
    }
    // Without the values.
    let mut it = db.iter(opts.keys_only()).unwrap();
    it.seek_to_first().unwrap();
    for (k, _) in &want {
        assert_eq!(it.key(), Some(*k));
        it.next().unwrap();
    }
    assert!(!it.valid());
    keys_with_turns(&mut it, &want);
}

/// The rows of `[lo, hi)` from the last on, with their values lent: twice, as in
/// [`lent`].
fn backwards(db: &Db, want: &Rows<'_>, snap: Option<&Snapshot>, lo: &[u8], hi: Option<&[u8]>) {
    let mut rows = PinnedRows::default();
    for limit in [1, 10, want.len() + 1, want.len() + 1, want.len() / 2] {
        match snap {
            Some(s) => db.scan_rev_pinned_at(s, lo, hi, limit, &mut rows).unwrap(),
            None => db.scan_rev_pinned(lo, hi, limit, &mut rows).unwrap(),
        }
        for (i, want) in want.iter().rev().take(limit).enumerate() {
            let got = rows.get(i).expect("a row is missing");
            same("scan_rev_pinned", i, got, Some(want));
        }
        assert_eq!(rows.len(), want.len().min(limit));
    }
}

/// An iterator without values takes many keys at once: turns and seeks from the
/// middle of them.
fn keys_with_turns(it: &mut DbIter<'_>, want: &Rows<'_>) {
    let mut at = 0;
    it.seek_to_first().unwrap();
    for steps in [3i64, -1, 2, -2, 30, -1, 1, -20, 90, -3, 400, -150, 1, 1] {
        for _ in 0..steps.abs() {
            let next = at + steps.signum();
            if next < 0 || next >= want.len() as i64 {
                break;
            }
            at = next;
            if steps > 0 {
                it.next().unwrap();
            } else {
                it.prev().unwrap();
            }
            assert_eq!(it.key(), Some(want[at as usize].0));
            assert!(it.value().is_some());
        }
    }
    for i in [want.len() / 2, 0, want.len() * 3 / 4] {
        let Some((k, _)) = want.get(i) else { return };
        it.seek(k).unwrap();
        for (k, _) in want[i..].iter().take(25) {
            assert_eq!(it.key(), Some(*k));
            it.next().unwrap();
        }
    }
}

fn ranges(db: &Db, m: &Model, n: u64) {
    range(db, m, None, b"", None);
    for (lo, len) in [
        (0, 1),
        (0, 300),
        (7, 40),
        (301, 9),
        (398, 200),
        (2 * n - 5, 50),
    ] {
        range(db, m, None, &key(lo), Some(&key(lo + len)));
    }
    range(db, m, None, &key(n), None);
    range(db, m, None, &key(9), Some(&key(9)));
}

#[test]
fn ranges_of_three_tables_and_a_memtable() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..600, mixed_len);
        let s = s.settle();
        ranges(&s.db, &m, 600);
        // Again, from the cache if there is one.
        ranges(&s.db, &m, 600);

        // Two more tables over parts of it, then rows that are not flushed.
        m.extend(fill(&s, 400..900, |i| mixed_len(i + 5_000)));
        let s = s.settle();
        m.extend(fill(&s, 200..500, |i| mixed_len(i + 9_000)));
        s.db.flush().unwrap();
        assert_eq!(s.db.shape().tables, [3]);
        ranges(&s.db, &m, 900);
        m.extend(fill(&s, 450..470, |_| 30));
        m.extend(fill(&s, 100..110, |_| 6_000));
        ranges(&s.db, &m, 900);
    }
}

/// Walks with turns against a position in the sorted rows.
#[test]
fn turning_anywhere() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..500, mixed_len);
        s.db.flush().unwrap();
        m.extend(fill(&s, 200..300, |i| mixed_len(i + 777)));
        let s = s.settle();
        for (lo, hi) in [(0, 2_000), (111, 700)] {
            let (lo, hi) = (key(lo), key(hi));
            let rows = within(&m, &lo, Some(&hi));
            let opts = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
            let mut it = s.db.iter(opts).unwrap();
            // Few and many steps each way; the values asked for on some only.
            for (n, start) in [0, 1, 15, 16, 17, 100, rows.len() - 1]
                .into_iter()
                .enumerate()
            {
                let mut at = start;
                it.seek(rows[at].0).unwrap();
                for (i, steps) in [1i64, -1, 3, -2, 40, -41, 1, 1, -1, 200, -90, 17, -300]
                    .into_iter()
                    .enumerate()
                {
                    for _ in 0..steps.abs() {
                        let next = if steps > 0 {
                            at + 1
                        } else {
                            at.wrapping_sub(1)
                        };
                        if next >= rows.len() {
                            break;
                        }
                        at = next;
                        if steps > 0 {
                            it.next().unwrap();
                        } else {
                            it.prev().unwrap();
                        }
                        assert_eq!(it.key(), Some(rows[at].0));
                        if (i + n + at).is_multiple_of(3) {
                            same("a turn", at, here(&it).unwrap(), Some(&rows[at]));
                        }
                    }
                    same("a turn", at, here(&it).unwrap(), Some(&rows[at]));
                    same("a turn, again", at, here(&it).unwrap(), Some(&rows[at]));
                }
            }
            // Seeks to keys between two rows, both ways.
            for i in [1, 33, 250, 601, 699] {
                it.seek(&key(i)).unwrap();
                let at = rows.partition_point(|(k, _)| *k < &key(i)[..]);
                assert_eq!(it.key(), rows.get(at).map(|r| r.0));
                it.seek_for_prev(&key(i)).unwrap();
                let at = rows.partition_point(|(k, _)| *k <= &key(i)[..]);
                assert_eq!(it.key(), at.checked_sub(1).map(|at| rows[at].0));
                if it.valid() {
                    same("a seek back", at, here(&it).unwrap(), Some(&rows[at - 1]));
                }
            }
        }
    }
}

/// One key with more versions than a frame has rows, with others around it, and
/// a snapshot for each.
#[test]
fn versions_across_frames() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..40, mixed_len);
        let mut seen = Vec::new();
        for i in 0..700u64 {
            let k = key(if i % 50 == 0 { 21 } else { 20 });
            if i % 9 == 4 {
                s.db.delete(&k).unwrap();
                m.remove(&k);
            } else {
                let len = if i % 31 == 0 {
                    5_000
                } else {
                    60 + i as usize % 9
                };
                let v = value(i, len);
                s.db.put(&k, &v).unwrap();
                m.insert(k, v);
            }
            seen.push((s.db.snapshot(), i));
            if i % 87 == 0 {
                seen.last_mut().unwrap().1 = i;
                range(&s.db, &m, None, &key(15), Some(&key(30)));
            }
        }
        s.db.flush().unwrap();
        assert!(s.db.shape().tables == [1]);
        range(&s.db, &m, None, b"", None);
        // The model as of a snapshot: replayed.
        for (snap, upto) in seen.iter().step_by(61) {
            let mut m: Model = (0..40)
                .map(|i| (key(2 * i), value(i, mixed_len(i))))
                .collect();
            for i in 0..=*upto {
                let k = key(if i % 50 == 0 { 21 } else { 20 });
                if i % 9 == 4 {
                    m.remove(&k);
                } else {
                    let len = if i % 31 == 0 {
                        5_000
                    } else {
                        60 + i as usize % 9
                    };
                    m.insert(k, value(i, len));
                }
            }
            range(&s.db, &m, Some(snap), b"", None);
            range(&s.db, &m, Some(snap), &key(20), Some(&key(22)));
            range(&s.db, &m, Some(snap), &key(21), Some(&key(30)));
        }
    }
}

#[test]
fn deletes_and_range_deletes() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 0..500, mixed_len);
        s.db.flush().unwrap();
        let before = (s.db.snapshot(), m.clone());
        for i in (0..500).filter(|i| i % 7 == 0 || (120..180).contains(i)) {
            s.db.delete(&key(2 * i)).unwrap();
            m.remove(&key(2 * i));
        }
        s.db.flush().unwrap();
        ranges(&s.db, &m, 500);
        s.db.delete_range(&key(400), Some(&key(650))).unwrap();
        m.retain(|k, _| !(key(400)..key(650)).contains(k));
        ranges(&s.db, &m, 500);
        m.extend(fill(&s, 220..240, mixed_len));
        s.db.flush().unwrap();
        ranges(&s.db, &m, 500);
        range(
            &s.db,
            &before.1,
            Some(&before.0),
            &key(300),
            Some(&key(700)),
        );
        drop(before);
        let s = s.settle();
        ranges(&s.db, &m, 500);
    }
}

/// One table with deleted keys far apart and side by side, all of it cached: the
/// rows between them are lent from entry to entry, and nothing is read.
#[test]
fn deletes_in_a_cached_table() {
    let s = Store::new(16 << 20);
    let mut m = fill(&s, 0..3_000, |i| mixed_len(i).min(20_000));
    for i in (0..3_000).filter(|i| i % 97 == 0 || (1_000..1_040).contains(i)) {
        s.db.delete(&key(2 * i)).unwrap();
        m.remove(&key(2 * i));
    }
    let s = s.settle();
    lent(&s.db, &within(&m, b"", None), b"", None);
    s.reads();
    lent(&s.db, &within(&m, b"", None), b"", None);
    for lo in (0..6_000).step_by(501) {
        for hi in [lo + 1, lo + 30, lo + 333, lo + 2_000] {
            let (lo, hi) = (key(lo), key(hi));
            lent(&s.db, &within(&m, &lo, Some(&hi)), &lo, Some(&hi));
        }
    }
    assert!(s.reads().is_empty());
}

/// Keys of 1 KiB, some with values: two or three rows in a frame.
#[test]
fn long_keys() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut m = Model::new();
        for i in 0..120u64 {
            let mut k = vec![b'k'; 1_016];
            k.extend_from_slice(&i.to_be_bytes());
            let v = value(i, [0, 40, 900, 4_096, 9_000][i as usize % 5]);
            s.db.put(&k, &v).unwrap();
            m.insert(k, v);
        }
        let s = s.settle();
        range(&s.db, &m, None, b"", None);
        let keys: Vec<_> = m.keys().cloned().collect();
        for (a, z) in [(0, 1), (3, 9), (50, 111)] {
            range(&s.db, &m, None, &keys[a], Some(&keys[z]));
        }
    }
}

/// End values as the first and the last row of a range, and just outside it;
/// tombstones, empty and end values at the edges of blocks.
#[test]
fn end_values_at_the_borders() {
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let len = |i: u64| match i % 8 {
            0 => 5_000,
            1 => 70_000,
            2 | 3 => 0,
            4 => 300_000 * u64::from(i == 44) as usize + 17_000,
            _ => 700,
        };
        let mut m = fill(&s, 0..80, len);
        for i in [5, 13, 14, 15, 30] {
            s.db.delete(&key(2 * i)).unwrap();
            m.remove(&key(2 * i));
        }
        let s = s.settle();
        for lo in 0..24 {
            for n in [1, 2, 5, 17] {
                range(&s.db, &m, None, &key(2 * lo), Some(&key(2 * (lo + n))));
            }
        }
        range(&s.db, &m, None, b"", None);
    }
}

/// A flush trains a dictionary, and all values are packed with it, long ones piece
/// by piece: ranges and turns over them, and parts.
#[test]
fn long_values_with_a_dictionary() {
    for cache in [0, 8 << 20] {
        // Room for a dictionary beside the cache.
        let mut o = options(cache);
        o.memory_budget = 1 << 30;
        let s = Store::with(o);
        let len = |i: u64| match i % 40 {
            1 if i < 500 => 70_000 + i as usize,
            22 if i < 500 => 300_000,
            23 => 1_100_000 * usize::from(i == 23),
            _ => 400,
        };
        // One of 200 texts of 256 bytes that do not pack, over and over: a
        // block packs only with a dictionary.
        let texts = value(0, 200 * 256);
        let mut m = Model::new();
        for i in 0..4_000 {
            let v: Vec<u8> = (0..len(i) as u64 / 256 + 1)
                .flat_map(|j| &texts[mix(i * 1_000 + j) as usize % 200 * 256..][..256])
                .take(len(i))
                .copied()
                .collect();
            s.db.put(&key(2 * i), &v).unwrap();
            m.insert(key(2 * i), v);
        }
        let s = s.settle();
        // Its values pack only with the dictionary.
        let packed: usize = frames_of(&s)
            .iter()
            .map(|f| f.blocks.iter().filter(|b| b.1).count())
            .sum();
        assert!(packed > 100, "cache {cache}: {packed} packed blocks");
        range(&s.db, &m, None, b"", None);
        for lo in [0, 21, 22, 23, 61] {
            for n in [1, 2, 5, 41] {
                range(&s.db, &m, None, &key(2 * lo), Some(&key(2 * (lo + n))));
            }
        }
        let mut out = Vec::new();
        for i in [1, 22, 23] {
            let v = &m[&key(2 * i)];
            for (at, l) in [(16_380, 10), (30_000, 40_000), (v.len() - 9, 20)] {
                s.db.get_part(&key(2 * i), at, l, &mut out).unwrap();
                assert!(out == cut(v, at, l), "{l} of {} from {at}", v.len());
            }
        }
    }
}

/// Only empty values: frames without value blocks.
#[test]
fn values_without_bytes() {
    let s = Store::new(0);
    let m = fill(&s, 0..900, |i| if i % 100 == 9 { 5_000 } else { 0 });
    let s = s.settle();
    ranges(&s.db, &m, 900);
}

/// A flush turns the memtable that an iterator reads into a table.
#[test]
fn a_flush_under_an_iterator() {
    for cache in [0, 8 << 20] {
        for back in [false, true] {
            for steps in [0, 1, 70, 299] {
                let s = Store::new(cache);
                let m = fill(&s, 0..300, mixed_len);
                let mut rows = within(&m, b"", None);
                if back {
                    rows.reverse();
                }
                let mut it = s.db.iter(IterOptions::default()).unwrap();
                if back {
                    it.seek_to_last().unwrap();
                } else {
                    it.seek_to_first().unwrap();
                }
                for (i, row) in rows.iter().enumerate() {
                    if i == steps {
                        s.db.flush().unwrap();
                        // Newer than the iterator.
                        s.db.put(&key(2 * 299), b"new").unwrap();
                        s.db.delete(&key(100)).unwrap();
                        s.db.flush().unwrap();
                    }
                    same("over a flush", i, here(&it).unwrap(), Some(row));
                    if back {
                        it.prev().unwrap();
                    } else {
                        it.next().unwrap();
                    }
                }
                assert!(!it.valid());
                it.seek(&key(100)).unwrap();
                assert_eq!(it.key(), Some(&key(100)[..]));
            }
        }
    }
}

#[test]
fn both_bounds_hold_over_a_flush_and_a_merge() {
    bounds_over_a_flush_and_a_merge(false);
}

/// A table with several packed blocks, nothing of it cached, and the first rows
/// of the second blocks of some frames, far apart.
fn packed_blocks() -> (Store, Vec<u64>) {
    let s = Store::new(16 << 20);
    for i in 0..4_000 {
        s.db.put(&key(2 * i), &value(2 * i + 1, 300)).unwrap();
    }
    let s = s.settle();
    let two = |f: &&FrameInfo| f.blocks.len() > 1 && f.blocks[0].1 && f.blocks[1].1;
    let frames = frames_of(&s);
    let rows: Vec<u64> = (frames.iter().skip(3).step_by(4))
        .filter(two)
        .map(|f| f.rows_of(1).start)
        .collect();
    assert!(
        rows.len() >= 8,
        "{} frames of two packed blocks",
        rows.len()
    );
    (s, rows)
}

/// A seek to the first row of a block, or to a key in front of it, unpacks the block of
/// the row that it returns, and not the one in front.
#[test]
fn a_seek_unpacks_the_block_of_its_row_alone() {
    let (s, rows) = packed_blocks();
    for (i, &r) in rows.iter().enumerate() {
        let before = s.decodes();
        let from = key(2 * r - i as u64 % 2);
        let got = s.db.scan(&from, None, 1).unwrap();
        assert_eq!(got, [(key(2 * r), value(2 * r + 1, 300))]);
        assert_eq!(s.decodes() - before, 1, "row {r}, seek {i}");
    }
}

/// A range backwards that ends at the first row of a block, by its bound or by its limit,
/// does not unpack the block in front.
#[test]
fn a_range_backwards_unpacks_no_block_in_front() {
    let (s, rows) = packed_blocks();
    let mut out = PinnedRows::new();
    for (i, &r) in rows.iter().enumerate() {
        let (lo, hi) = (key(2 * r), key(2 * r + 1));
        let before = s.decodes();
        match i % 3 {
            0 => s.db.scan_rev_pinned(&lo, Some(&hi), 10, &mut out).unwrap(),
            1 => s.db.scan_rev_pinned(b"", Some(&hi), 1, &mut out).unwrap(),
            _ => {
                let o = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
                let mut it = s.db.iter(o).unwrap();
                it.seek_to_last().unwrap();
                assert_eq!(it.key(), Some(&lo[..]));
                assert!(it.value() == Some(&value(2 * r + 1, 300)[..]));
                it.prev().unwrap();
                assert!(!it.valid());
            }
        }
        if i % 3 < 2 {
            assert!(out.iter().eq([(&lo[..], &value(2 * r + 1, 300)[..])]));
        }
        assert_eq!(s.decodes() - before, 1, "row {r}, way {}", i % 3);
    }
}

/// What such a range needs to find its place is cached at the latest when it is asked for
/// again: from the third time on it reads nothing.
#[test]
fn a_range_beside_a_block_that_is_asked_for_again_is_cached() {
    let (s, rows) = packed_blocks();
    let mut out = PinnedRows::new();
    for (i, &r) in rows.iter().enumerate() {
        for pass in 1..=4 {
            s.reads();
            let (from, to) = (key(2 * r), key(2 * r + 1));
            match i % 4 {
                0 => s.db.scan_pinned(&from, None, 1, &mut out).unwrap(),
                1 => {
                    s.db.scan_pinned(&key(2 * r - 1), None, 1, &mut out)
                        .unwrap()
                }
                2 => s.db.scan_rev_pinned(b"", Some(&to), 1, &mut out).unwrap(),
                _ => s.db.scan_rev_pinned(&from, Some(&to), 9, &mut out).unwrap(),
            }
            assert!(out.iter().eq([(&from[..], &value(2 * r + 1, 300)[..])]));
            let reads = s.reads();
            assert!(
                pass < 3 || reads.is_empty(),
                "way {}, time {pass}: {reads:?}",
                i % 4
            );
        }
    }
}

/// A range backwards whose upper bound is the first key of a block, or lies in front of it,
/// of the first block of a frame and of the second. The first time it unpacks the block of
/// its row alone; from the third time on it reads nothing.
#[test]
fn a_range_backwards_from_the_edge_of_a_block_is_cached() {
    let (s, rows) = packed_blocks();
    let frames = frames_of(&s);
    let mut out = PinnedRows::new();
    for (i, &second) in rows.iter().enumerate() {
        let first = frames.iter().find(|f| f.has(second)).unwrap().first;
        let r = if i % 4 < 2 { second } else { first };
        let hi = key(2 * r - i as u64 % 2);
        // By its limit, or by its lower bound within the block.
        let (lo, limit) = if i < 4 { (0, 1) } else { (r - 2, 9) };
        let want = lo.max(r - if i < 4 { 1 } else { 2 })..r;
        let want: Vec<_> = (want.rev().map(|n| (key(2 * n), value(2 * n + 1, 300)))).collect();
        let mut reads = Vec::new();
        for pass in 1..=4 {
            let before = s.decodes();
            s.reads();
            s.db.scan_rev_pinned(&key(2 * lo), Some(&hi), limit, &mut out)
                .unwrap();
            assert!(out.iter().eq(want.iter().map(|(k, v)| (&k[..], &v[..]))));
            assert!(pass > 1 || s.decodes() - before == 1, "range {i}");
            reads.push(s.reads().len());
        }
        assert_eq!(reads[2..], [0, 0], "range {i}: {reads:?}");
    }
}

/// So is one whose upper bound lies in front of a frame and does not start as the keys of
/// that frame do.
#[test]
fn a_range_backwards_from_another_prefix_is_cached() {
    let s = Store::new(16 << 20);
    for i in 0..30_000 {
        s.db.put(&key(2 * i), &value(2 * i + 1, 300)).unwrap();
    }
    let s = s.settle();
    let shared = |a: &[u8], b: &[u8]| a.iter().zip(b).take_while(|(x, y)| x == y).count();
    let mut out = PinnedRows::new();
    let mut last = |hi: &[u8], row: u64| {
        s.reads();
        s.db.scan_rev_pinned(b"", Some(hi), 1, &mut out).unwrap();
        let want = (key(2 * row), value(2 * row + 1, 300));
        assert!(out.iter().eq([(&want.0[..], &want.1[..])]), "row {row}");
        s.reads().len()
    };
    let mut tried = 0;
    for f in frames_of(&s).iter().skip(1).filter(|f| f.blocks.len() > 2) {
        let r = f.first;
        let hi = key(2 * r - 1);
        let (low, high) = (key(2 * r), key(2 * (r + f.rows - 1)));
        if shared(&hi, &low) >= shared(&low, &high) {
            continue;
        }
        tried += 1;
        let reads = [0; 4].map(|_| last(&hi, r - 1));
        assert_eq!(reads[2..], [0, 0], "row {r}: {reads:?}");
        // The first block alone is cached. A bound in a later one is not in front of it.
        for b in (1..f.blocks.len()).rev() {
            let row = f.rows_of(b).start + 1;
            assert!(last(&key(2 * row + 1), row) > 0, "row {row}");
        }
    }
    assert!(tried > 0, "fixture: no frame starts where a prefix ends");
}

/// The same for a table whose index is not in memory, where only another page of the index
/// may say what lies in front of a frame: one block is unpacked, and it is cached.
#[test]
fn a_range_backwards_from_a_frame_of_a_table_without_its_index() {
    let mut o = options(16 << 20);
    o.metadata_limit = Some(1);
    let s = Store::with(o);
    for i in 0..30_000 {
        s.db.put(&key(2 * i), &value(2 * i + 1, 300)).unwrap();
    }
    s.db.flush().unwrap();
    s.db.compact_all().unwrap();
    let s = s.settle();
    let packed = |f: &&FrameInfo| f.blocks.len() > 1 && f.blocks.iter().all(|b| b.1);
    let frames = frames_of(&s);
    let mut out = PinnedRows::new();
    // Of each frame, the blocks unpacked and the pages read of each time.
    let mut seen = Vec::new();
    for f in frames.iter().skip(1).filter(packed) {
        let r = f.first;
        let want = (key(2 * r - 2), value(2 * r - 1, 300));
        let times = [0; 4].map(|_| {
            let before = s.decodes();
            s.reads();
            s.db.scan_rev_pinned(b"", Some(&key(2 * r)), 1, &mut out)
                .unwrap();
            assert!(out.iter().eq([(&want.0[..], &want.1[..])]), "row {r}");
            (s.decodes() - before, s.reads())
        });
        seen.push((r, times));
    }
    let forms = s.db.table_cache_stats();
    assert!(forms.shell_loads > 0 && forms.full_loads == 0, "{forms:?}");
    assert!(frames.len() > 400, "fixture: {} frames", frames.len());
    // With so little room the table may be opened again each time, from its last pages.
    let reads = seen.iter().flat_map(|(_, times)| times).flat_map(|t| &t.1);
    let end = reads.map(|r| r.end).max().unwrap();
    seen.retain(|(_, times)| {
        let none = |t: &(u64, Vec<_>)| t.0 == 0 && t.1.iter().all(|r: &Range<u64>| r.end == end);
        times[0].0 != 1 || !times[2..].iter().all(none)
    });
    assert!(seen.is_empty(), "{} of them: {seen:?}", seen.len());
}

/// Reads the rows of `m` in `[lo, hi)` from the last on, by a range that ends at its
/// bound or at its limit, or by an iterator with or without values, which then turns and
/// seeks. What is wrong, if anything is.
fn back_to(s: &Store, m: &Model, lo: &[u8], hi: &[u8], way: usize) -> Result<(), String> {
    back_at(s, m, None, lo, hi, way)
}

/// [`back_to`], as of a snapshot if there is one.
fn back_at(
    s: &Store,
    m: &Model,
    snap: Option<&Snapshot>,
    lo: &[u8],
    hi: &[u8],
    way: usize,
) -> Result<(), String> {
    let mut want = within(m, lo, Some(hi));
    want.reverse();
    let err = |e: gluon_storage::Error| format!("way {way}: {e}");
    if way < 2 {
        let limit = if way == 0 { 99 } else { want.len() };
        let mut rows = PinnedRows::new();
        match snap {
            Some(p) => s.db.scan_rev_pinned_at(p, lo, Some(hi), limit, &mut rows),
            None => s.db.scan_rev_pinned(lo, Some(hi), limit, &mut rows),
        }
        .map_err(err)?;
        return match rows.iter().eq(want.iter().copied()) {
            true => Ok(()),
            false => Err(format!("way {way}: {} rows", rows.len())),
        };
    }
    let o = IterOptions::default().lower_bound(lo).upper_bound(hi);
    let keys_only = way == 3;
    let o = if keys_only { o.keys_only() } else { o };
    let o = match snap {
        Some(p) => o.snapshot(p),
        None => o,
    };
    let mut it = s.db.iter(o).unwrap();
    let at = |it: &DbIter<'_>, row: Option<&(&[u8], &[u8])>, what: &str| {
        let value = |r: &(&[u8], &[u8])| keys_only || it.value() == Some(r.1);
        match it.key() == row.map(|r| r.0) && row.is_none_or(value) {
            true => Ok(()),
            false => Err(format!("way {way}, {what}: key {:?}", it.key())),
        }
    };
    it.seek_to_last().map_err(err)?;
    for row in &want {
        at(&it, Some(row), "back")?;
        it.prev().map_err(err)?;
    }
    at(&it, None, "past the bound")?;
    let Some((last, upper)) = want.split_last() else {
        return Ok(());
    };
    // Forward from the bound, after the sources ended there.
    it.seek_to_first().map_err(err)?;
    for row in want.iter().rev() {
        at(&it, Some(row), "forward")?;
        it.next().map_err(err)?;
    }
    at(&it, None, "past the end")?;
    // A turn at the bound.
    it.seek_for_prev(last.0).map_err(err)?;
    at(&it, Some(last), "a seek to the bound")?;
    it.next().map_err(err)?;
    at(&it, upper.last(), "a turn at the bound")?;
    if !upper.is_empty() {
        it.prev().map_err(err)?;
        at(&it, Some(last), "a turn back")?;
    }
    Ok(())
}

/// A table of the store as its file says: its first key, its frames, and its index: the
/// number of levels, and of each page of level 0 its page and that of its first frame.
struct TableInfo {
    first: Vec<u8>,
    frames: Vec<FrameInfo>,
    levels: u8,
    leaves: Vec<(u64, u64)>,
}

/// The tables of the store by their first keys.
fn tables_of(s: &Store) -> Vec<TableInfo> {
    use format::{u16_at, u32_at};
    use gluon_storage::fs::Fs;
    let dir = std::path::Path::new(DIR);
    let mut tables = Vec::new();
    for name in s.fs.inner.list(dir).unwrap() {
        if !name.ends_with(".gtb") {
            continue;
        }
        let file = s.fs.inner.open(&dir.join(name)).unwrap();
        let mut b = vec![0; file.len() as usize];
        file.read_exact_at(0, &mut b).unwrap();
        let raw = u16_at(&b, 10) & 0x7FFF;
        let keys = format::unpack(&b[16..16 + u16_at(&b, 8)], raw, &[]);
        let page = PAGE as usize;
        let foot = b.len() - page;
        let index = u32_at(&b, foot + 0x64)..;
        let leaf = |no: &usize| b[no * page + 9] == 0;
        let leaves = index.take(u32_at(&b, foot + 0x68)).take_while(leaf);
        tables.push(TableInfo {
            first: format::key_block(&keys).0.swap_remove(0).0,
            frames: frames_in(&b),
            levels: b[foot + 0x62],
            leaves: leaves
                .map(|no| (no as u64, u32_at(&b, no * page + 0x28) as u64))
                .collect(),
        });
    }
    tables.sort_by(|a, b| a.first.cmp(&b.first));
    tables
}

/// A range backwards whose last row is the first one of the frame that holds its lower
/// bound reads nothing in front of that frame, cold or cached, and does not fail if the
/// frame in front is damaged. If the bound is the last key in front, that row is there.
#[test]
fn a_range_back_to_the_first_row_of_a_frame_reads_nothing_in_front() {
    let mut wrong = Vec::new();
    for cache in [0, 16 << 20] {
        let s = Store::new(cache);
        let m = fill(&s, 0..8_000, |_| 300);
        let s = s.settle();
        let frames = frames_of(&s);
        s.db.get(&key(0)).unwrap();
        s.reads();
        // Every second frame has a case of its own.
        assert!(frames.len() > 70, "{} frames", frames.len());
        for case in 0..32 {
            let (before, f) = (&frames[2 + 2 * case], &frames[3 + 2 * case]);
            assert!(f.rows > 4);
            let (way, gap, n) = (case % 4, case as u64 / 4 % 2, [1, 3][case / 8 % 2]);
            let (lo, hi) = (key(2 * f.first - gap), key(2 * (f.first + n) - 1));
            let damaged = case >= 16;
            s.fault(damaged.then_some((before.page, Fault::Damage)));
            for pass in 1..=3 {
                let got = back_to(&s, &m, &lo, &hi, way);
                let reads = s.reads();
                if got.is_err() || reads.iter().any(|r| r.start < f.page) {
                    wrong.push(format!(
                        "cache {cache}, way {way}, gap {gap}, {n} rows, damaged {damaged}, \
                         time {pass}, frame {f:?}: reads {reads:?}, {got:?}"
                    ));
                }
            }
            s.fault(None);
            back_to(&s, &m, &key(2 * f.first - 2), &hi, way).unwrap();
            let reads = s.reads();
            assert!(cache > 0 || reads.iter().any(|r| r.start < f.page));
        }
    }
    assert!(
        wrong.is_empty(),
        "{} times:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The same for the first frame of a page of the index, for a table that does not keep
/// its index in memory: with two levels of the index, and with long keys with more. The
/// page of the index in front is read only if there are more, and no cache.
#[test]
fn a_range_back_to_the_first_frame_of_an_index_page_reads_no_frame_in_front() {
    let mut wrong = Vec::new();
    for (cache, long) in [(0, false), (16 << 20, false), (0, true), (16 << 20, true)] {
        let mut o = options(cache);
        o.metadata_limit = Some(1);
        let s = Store::with(o);
        let k = |i: u64| {
            let mut k = key(i);
            if long {
                k.extend(format::noise(i, 900));
            }
            k
        };
        let mut m = Model::new();
        for i in 0..if long { 1_500 } else { 40_000 } {
            let v = value(i, 300);
            s.db.put(&k(2 * i), &v).unwrap();
            m.insert(k(2 * i), v);
        }
        // A table of level 0 would keep its index.
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        let s = s.settle();
        let t = tables_of(&s).swap_remove(0);
        assert!(
            if long { t.levels > 2 } else { t.levels == 2 },
            "{}",
            t.levels
        );
        assert!(t.leaves.len() > 4, "{} pages of the index", t.leaves.len());
        for (case, &(leaf, page)) in t.leaves.iter().enumerate().skip(1).take(40) {
            let no = t.frames.iter().position(|f| f.page == page).unwrap();
            let (before, f) = (&t.frames[no - 1], &t.frames[no]);
            let n = f.rows.min(1 + case as u64 / 2 % 3);
            let lo = k(2 * f.first - case as u64 % 2);
            let hi = k(2 * (f.first + n) - 1);
            s.fault(Some((before.page, Fault::Damage)));
            for way in 0..4 {
                s.reads();
                let got = back_to(&s, &m, &lo, &hi, way);
                let reads = s.reads();
                // A table that is opened again is read from its last pages.
                let end = reads.iter().map(|r| r.end).max().unwrap_or(0);
                let in_front = |r: &Range<u64>| {
                    r.start < f.page
                        || (cache > 0 || !long) && *r == (leaf - 1..leaf) && r.end < end
                };
                if got.is_err() || reads.iter().any(in_front) {
                    wrong.push(format!(
                        "cache {cache}, {} levels, way {way}, frame {f:?}, index page {leaf}: \
                         reads {reads:?}, {got:?}",
                        t.levels
                    ));
                }
            }
            s.fault(None);
            back_to(&s, &m, &k(2 * f.first - 2), &hi, case % 4).unwrap();
        }
        let forms = s.db.table_cache_stats();
        assert!(forms.shell_loads > 0 && forms.full_loads == 0, "{forms:?}");
    }
    assert!(
        wrong.is_empty(),
        "{} times:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The same for the first row of a table of a level: the table in front is not read. Nor
/// is it if the range lies between two tables.
#[test]
fn a_range_back_to_the_first_row_of_a_table_reads_no_other() {
    let mut wrong = Vec::new();
    for cache in [0, 16 << 20] {
        let mut o = options(cache);
        o.table_bytes = 64 << 10;
        o.level_base_bytes = 1 << 30;
        let s = Store::with(o);
        let mut m = fill(&s, 0..6_000, |_| 300);
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        let s = s.settle();
        let tables = tables_of(&s);
        assert!(tables.len() > 9, "{} tables", tables.len());
        for t in &tables {
            s.db.get(&t.first).unwrap();
        }
        let mut row = tables[0].frames.iter().map(|f| f.rows).sum::<u64>();
        for (i, pair) in tables.windows(2).enumerate() {
            let (last, t) = (pair[0].frames.last().unwrap(), &pair[1]);
            assert_eq!(t.first, key(2 * row));
            assert!(last.page > 0 && t.frames[0].rows > 3);
            let hi = key(2 * (row + 1 + i as u64 % 3) - 1);
            // Newer, between the two tables.
            let between = key(2 * row - 1);
            for (what, lo, hi) in [
                ("at the first key", key(2 * row), &hi),
                ("in front of it", between.clone(), &hi),
                ("between the tables", between.clone(), &t.first),
                ("between them, with a row", between.clone(), &t.first),
            ] {
                if what.ends_with("row") {
                    s.db.put(&between, b"between").unwrap();
                    m.insert(between.clone(), b"between".to_vec());
                }
                for (way, damaged) in (0..4).flat_map(|w| [(w, false), (w, true)]) {
                    s.fault(damaged.then_some((last.page, Fault::Damage)));
                    s.reads();
                    let got = back_to(&s, &m, &lo, hi, way);
                    let reads = s.reads();
                    // An iterator that then goes forward looks at the table behind the row.
                    let forward = way >= 2 && what.ends_with("row");
                    let none = what.starts_with("between") && !forward;
                    let other = |r: &Range<u64>| r.start > 0 || none;
                    if got.is_err() || reads.iter().any(other) {
                        wrong.push(format!(
                            "cache {cache}, table {i}, {what}, way {way}, damaged {damaged}: \
                             reads {reads:?}, {got:?}"
                        ));
                    }
                }
            }
            s.fault(None);
            back_to(&s, &m, &key(2 * row - 2), &hi, i % 4).unwrap();
            row += t.frames.iter().map(|f| f.rows).sum::<u64>();
        }
    }
    assert!(
        wrong.is_empty(),
        "{} times:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// A table that ends in front of the lower bound is not read beside another one. One
/// whose last row is the newest version of the key at the bound is.
#[test]
fn a_range_back_does_not_read_a_table_in_front_of_its_bound() {
    let mut wrong = Vec::new();
    for cache in [0, 16 << 20] {
        let s = Store::new(cache);
        let mut m = fill(&s, 2_000..2_300, |_| 300);
        s.db.flush().unwrap();
        // Its last row is a newer version of a key of the first table.
        m.extend(fill(&s, 0..2_000, |_| 300));
        m.extend(fill(&s, 2_150..2_151, |_| 40));
        let s = s.settle();
        let tables = tables_of(&s);
        let [front, other] = &tables[..] else {
            panic!("{} tables", tables.len());
        };
        let last = front.frames.last().unwrap().page;
        assert!(
            last > other.leaves[0].0 + 9,
            "fixture: pages of both tables"
        );
        s.db.get(&key(0)).unwrap();
        s.db.get(&key(2 * 2_200)).unwrap();
        for (lo, hi) in [
            (4_301, 4_305),
            (4_301, 4_302),
            (4_390, 4_397),
            (4_300, 4_305),
        ] {
            // The newest version of the key at this bound.
            let needed = lo == 4_300;
            for (way, damaged) in (0..4).flat_map(|w| [(w, false), (w, !needed)]) {
                s.fault(damaged.then_some((last, Fault::Damage)));
                s.reads();
                let got = back_to(&s, &m, &key(lo), &key(hi), way);
                let reads = s.reads();
                let read = reads.iter().any(|r| r.end > last);
                if got.is_err() || read && !needed || needed && cache == 0 && !read {
                    wrong.push(format!(
                        "cache {cache}, {lo}..{hi}, way {way}, damaged {damaged}: \
                         reads {reads:?}, the table in front ends at {last}, {got:?}"
                    ));
                }
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "{} times:\n{}",
        wrong.len(),
        wrong.join("\n")
    );
}

/// The newer version of a key ends a frame and the older one starts the next. The key is
/// the last row of a range backwards, by its limit or by its bound: only the frame in
/// front tells which version it is.
#[test]
fn a_range_back_to_a_key_with_a_newer_version_in_the_frame_in_front() {
    for cache in [0, 16 << 20] {
        let s = Store::new(cache);
        let old = fill(&s, 0..40, |_| 100);
        let snap = s.db.snapshot();
        let mut now = old.clone();
        // A value this long ends its frame.
        now.extend(fill(&s, 20..21, |_| 70_000));
        s.db.flush().unwrap();
        let ends = |f: &FrameInfo| f.end_row() == Some(20);
        assert!(
            frames_of(&s).iter().any(ends),
            "fixture: no frame ends there"
        );
        let (at, hi) = (key(40), key(41));
        let mut rows = PinnedRows::new();
        for (lo, limit) in [(&b""[..], 1), (&at, 1), (&at, 9), (b"", 3)] {
            for (snap, m) in [(None, &now), (Some(&snap), &old)] {
                match snap {
                    Some(p) => s.db.scan_rev_pinned_at(p, lo, Some(&hi), limit, &mut rows),
                    None => s.db.scan_rev_pinned(lo, Some(&hi), limit, &mut rows),
                }
                .unwrap();
                let want = within(m, lo, Some(&hi));
                assert!(
                    rows.iter().eq(want.into_iter().rev().take(limit)),
                    "cache {cache}, limit {limit}, bound {}, snapshot {}: {} bytes",
                    !lo.is_empty(),
                    snap.is_some(),
                    rows.get(0).map_or(0, |r| r.1.len())
                );
            }
        }
    }
}

/// The same for a table that does not keep its index in memory, at the edges of its frames
/// and of the pages of its index: with two levels of the index, whose root is at hand, and
/// with long keys with more, whose pages between are read or cached.
#[test]
fn a_range_back_to_a_key_with_a_newer_version_in_front_of_an_index_page() {
    const KEYS: u64 = 350;
    // By the kind of the case: how many are wrong, and the first of them.
    let mut wrong = std::collections::BTreeMap::new();
    for (cache, long) in [(0, false), (16 << 20, false), (0, true), (16 << 20, true)] {
        let mut o = options(cache);
        o.metadata_limit = Some(1);
        let s = Store::with(o);
        let k = |i: u64| {
            let mut k = key(i);
            if long {
                k.extend(format::noise(i, 900));
            }
            k
        };
        // Three versions of every key, each seen by a snapshot or by a read now.
        let versions = [0, 1, 2].map(|v| {
            let row = |i| (k(2 * i), value(2 * (v * KEYS + i) + 1, 16_400));
            let m: Model = (0..KEYS).map(row).collect();
            for (k, v) in &m {
                s.db.put(k, v).unwrap();
            }
            (m, (v < 2).then(|| s.db.snapshot()))
        });
        // A table of level 0 would keep its index.
        s.db.flush().unwrap();
        s.db.compact_all().unwrap();
        let full_loads = s.db.table_cache_stats().full_loads;
        let tables = tables_of(&s);
        let [t] = &tables[..] else {
            panic!("{} tables", tables.len());
        };
        let levels = t.levels;
        assert!(if long { levels > 2 } else { levels == 2 }, "{levels}");
        // Values this long end their frames, so every row has its own: of each key the
        // newest version first.
        assert_eq!(t.frames.len() as u64, 3 * KEYS);
        let (mut frames, mut index_pages) = (0, 0);
        for (row, f) in (0..).zip(&t.frames) {
            assert_eq!((f.first, f.rows), (row, 1));
            // The frame in front has a newer version of the key of this one.
            let between = row % 3 > 0;
            let at_page = t.leaves.iter().any(|l| l.1 == f.page);
            match (between, at_page) {
                (true, true) => index_pages += 1,
                (true, false) if row % 10 == 1 => frames += 1,
                _ => continue,
            }
            let i = row / 3;
            let (lo, hi) = (k(2 * i), k(2 * (i + 1 + i % 3) - 1));
            // The second time the pages of the index are cached, if there is a cache.
            for (time, way) in (0..2).flat_map(|t| (0..4).map(move |w| (t, w))) {
                for (v, (m, snap)) in versions.iter().enumerate() {
                    if let Err(e) = back_at(&s, m, snap.as_ref(), &lo, &hi, way) {
                        let kind = format!(
                            "cache {cache}, {levels} levels, edge of an index page: {at_page}, \
                             version {v}, time {time}"
                        );
                        let first = format!("key {i}, frame {f:?}: {e:.80}");
                        wrong.entry(kind).or_insert((0, first)).0 += 1;
                    }
                }
            }
        }
        assert!(
            frames >= 50 && index_pages >= if long { 50 } else { 2 },
            "fixture: {frames} frames and {index_pages} pages of the index start so"
        );
        let forms = s.db.table_cache_stats();
        assert!(
            forms.shell_loads > 0 && forms.full_loads == full_loads,
            "{forms:?}"
        );
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
