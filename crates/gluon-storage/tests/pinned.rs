//! The reads that lend values from the block cache (`get_pinned`, `multi_get_pinned`,
//! `get_part_pinned`, `scan_pinned`): the answers of the copying calls, values that
//! outlive their cache entry, the memory they hold, the place of a long value in a full
//! cache; and the entry cache under `multi_get`.
//!
//! Run: `cargo test -p gluon-storage --release --test pinned`.

mod frame_store_util;

use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use frame_store_util::*;
use gluon_storage::entry_cache::Point;
use gluon_storage::{Db, IterOptions, PinnedRows, PinnedValue, RangeBuf, Snapshot};

const MIB: u64 = 1 << 20;

/// `keys` as `multi_get` takes them.
fn refs(keys: &[Vec<u8>]) -> Vec<&[u8]> {
    keys.iter().map(|k| &k[..]).collect()
}

/// Every pinned call against the model and the copying call, at the newest state or at
/// `at`.
fn same(db: &Db, m: &Model, at: Option<&Snapshot>, n: u64, what: &str) {
    let keys: Vec<_> = (0..2 * n + 2).map(key).collect();
    for (i, k) in keys.iter().enumerate() {
        let want = m.get(k);
        let (lent, copy) = match at {
            None => (db.get_pinned(k).unwrap(), db.get(k).unwrap()),
            Some(s) => (db.get_pinned_at(s, k).unwrap(), db.get_at(s, k).unwrap()),
        };
        assert!(lent.as_deref() == want.map(|v| &v[..]), "{what}: {k:?}");
        assert!(copy.as_ref() == want, "{what}: a copy of {k:?}");
        assert!(lent.map(PinnedValue::into_vec) == copy, "{what}: {k:?}");
        // Inside, over a piece's end, past the end.
        for (from, len) in [(0, 10), (i, 4_096), (16_000, 1_000), (69_990, 50)] {
            let mut out = Vec::new();
            let (lent, whole) = match at {
                None => (
                    db.get_part_pinned(k, from, len).unwrap(),
                    db.get_part(k, from, len, &mut out).unwrap(),
                ),
                Some(s) => (
                    db.get_part_pinned_at(s, k, from, len).unwrap(),
                    db.get_part_at(s, k, from, len, &mut out).unwrap(),
                ),
            };
            assert!(whole == want.map(Vec::len), "{what}: {k:?}");
            assert!(lent.as_ref().map(|v| v.1) == whole, "{what}: {k:?}");
            let want = want.map(|v| cut(v, from, len));
            assert!(lent.as_ref().map(|v| &v.0[..]) == want, "{what}: {k:?}");
            assert!(out == want.unwrap_or_default(), "{what}: {k:?}");
        }
    }
    if at.is_none() {
        // Near keys, and keys all over the store, one of them twice.
        let far = |i: usize| keys[mix(i as u64) as usize % keys.len()].clone();
        let mut lists: Vec<Vec<_>> = keys.chunks(16).map(<[_]>::to_vec).collect();
        lists.extend((0..20).map(|l| (0..16).map(|i| far(l * 16 + i % 15)).collect()));
        for l in lists {
            let lent = db.multi_get_pinned(&refs(&l)).unwrap();
            let copies = db.multi_get(&refs(&l)).unwrap();
            for ((k, lent), copy) in l.iter().zip(lent).zip(copies) {
                assert!(lent.as_deref() == m.get(k).map(|v| &v[..]), "{what}: {k:?}");
                assert!(copy.as_ref() == m.get(k), "{what}: a copy of {k:?}");
            }
        }
    }
    let (mut rows, mut copies) = (PinnedRows::new(), RangeBuf::new());
    for (a, b, limit) in [
        (0, None, usize::MAX),
        (31, Some(2 * n - 40), usize::MAX),
        (100, None, 77),
        (2 * n + 2, None, 5),
    ] {
        let (a, b) = (key(a), b.map(key));
        let b = b.as_deref();
        match at {
            None => {
                db.scan_pinned(&a, b, limit, &mut rows).unwrap();
                db.scan_into(&a, b, limit, &mut copies).unwrap();
            }
            Some(s) => {
                db.scan_pinned_at(s, &a, b, limit, &mut rows).unwrap();
                db.scan_into_at(s, &a, b, limit, &mut copies).unwrap();
            }
        }
        let want = m
            .range(a.clone()..)
            .take_while(|(k, _)| b.is_none_or(|b| &k[..] < b));
        let want: Vec<_> = want.take(limit).map(|(k, v)| (&k[..], &v[..])).collect();
        same_rows(rows.iter().collect(), &want, &format!("{what}: a range"));
        same_rows(
            copies.iter().collect(),
            &want,
            &format!("{what}: a copied range"),
        );
        assert!(rows.get(rows.len()).is_none());

        // From the end, and the keys alone, there and back.
        match at {
            None => db.scan_rev_pinned(&a, b, limit, &mut rows).unwrap(),
            Some(s) => db.scan_rev_pinned_at(s, &a, b, limit, &mut rows).unwrap(),
        }
        let all = m.range(a.clone()..);
        let all = all.take_while(|(k, _)| b.is_none_or(|b| &k[..] < b));
        let all: Vec<_> = all.map(|(k, v)| (&k[..], &v[..])).collect();
        let last = all.iter().rev().take(limit).copied();
        assert!(rows.iter().eq(last), "{what}: a range backwards");
        let mut o = IterOptions::default().lower_bound(&a).keys_only();
        (o.upper_bound, o.snapshot) = (b, at);
        let mut it = db.iter(o).unwrap();
        it.seek_to_first().unwrap();
        for (k, _) in &all {
            assert_eq!(it.key(), Some(*k), "{what}: keys alone");
            it.next().unwrap();
        }
        assert!(!it.valid(), "{what}: a key too many");
        it.seek_to_last().unwrap();
        for (k, _) in all.iter().rev() {
            assert_eq!(it.key(), Some(*k), "{what}: keys alone, backwards");
            it.prev().unwrap();
        }
        assert!(!it.valid(), "{what}: a key too many");
    }
}

/// The first row that differs, by its key and lengths.
fn same_rows(got: Vec<(&[u8], &[u8])>, want: &[(&[u8], &[u8])], what: &str) {
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        let show = |r: &(&[u8], &[u8])| (String::from_utf8_lossy(r.0).into_owned(), r.1.len());
        assert!(g == w, "{what}: row {i}: {:?}, not {:?}", show(g), show(w));
    }
    assert_eq!(got.len(), want.len(), "{what}: rows");
}

/// Memtable, one table, several tables with overwrites, deletes and range deletes, a
/// snapshot below them, all merged to a level of many tables, with the snapshot's
/// versions and without; without a cache, with one that is too small, and with the
/// entry cache.
#[test]
fn the_same_answers_as_the_calls_that_copy() {
    const N: u64 = 700;
    for (cache, share) in [(0, 0), (MIB, 0), (4 * MIB, 25)] {
        let what = |w: &str| format!("cache {cache}, {w}");
        let mut o = options(cache);
        o.entry_cache_share = share;
        o.table_bytes = 256 << 10;
        let s = Store::with(o);
        let mut m = fill(&s, 0..N, mixed_len);
        same(&s.db, &m, None, N, &what("memtable"));
        s.db.flush().unwrap();
        for _ in 0..2 {
            same(&s.db, &m, None, N, &what("one table"));
        }
        let (at, old) = (s.db.snapshot(), m.clone());
        for i in (0..N).filter(|i| mix(i + 9).is_multiple_of(5)) {
            if mix(i).is_multiple_of(3) {
                s.db.delete(&key(2 * i)).unwrap();
                m.remove(&key(2 * i));
            } else {
                m.extend(fill(&s, i..i + 1, |i| mixed_len(i + 1)));
            }
        }
        s.db.flush().unwrap();
        let (a, b) = (key(301), key(420));
        s.db.delete_range(&a, Some(&b)).unwrap();
        m.retain(|k, _| *k < a || *k >= b);
        same(&s.db, &m, None, N, &what("deletes in the memtable"));
        s.db.flush().unwrap();
        m.extend(fill(&s, 190..200, |_| 700));
        same(&s.db, &m, None, N, &what("three tables"));
        same(&s.db, &old, Some(&at), N, &what("the snapshot"));
        s.db.compact_all().unwrap();
        for _ in 0..2 {
            same(&s.db, &m, None, N, &what("merged with versions"));
            same(&s.db, &old, Some(&at), N, &what("the snapshot, merged"));
        }
        drop(at);
        fill(&s, 190..200, |_| 700);
        s.db.compact_all().unwrap();
        let tables = s.db.shape().tables;
        assert!(tables.iter().any(|&n| n > 2), "{tables:?}");
        for _ in 0..2 {
            same(&s.db, &m, None, N, &what("merged"));
        }
    }
}

/// A limit that is reached with the last row of a block ends the range there, also when
/// the block behind it cannot be lent as a whole: here it holds a deleted row. The block
/// in front has fewer rows, so the range asks for more blocks than the limit needs.
#[test]
fn a_limit_at_the_end_of_a_block_ends_the_range() {
    let s = Store::new(16 * MIB);
    let dead = |i: u64| i >= 60 && i % 2 == 1;
    let mut m = Model::new();
    for i in 0..200 {
        if dead(i) {
            s.db.delete(&key(i)).unwrap();
        } else {
            let v = value(2 * i, if i < 20 { 1_000 } else { 100 });
            s.db.put(&key(i), &v).unwrap();
            m.insert(key(i), v);
        }
    }
    let s = s.settle();
    // A block with few rows, live blocks with more rows, then one with a deleted row
    // behind a live one. The range asks for at most 8 blocks at once, and for as many
    // as the limit needs if each had the rows of the first: that must be more than the
    // live ones.
    let frames = frames_of(&s);
    let blocks = frames
        .iter()
        .flat_map(|f| (0..f.blocks.len()).map(|b| f.rows_of(b)));
    let blocks: Vec<Range<u64>> = blocks.collect();
    let live = |r: &Range<u64>| !r.clone().any(dead);
    let place = (0..blocks.len()).find_map(|a| {
        let (first, mut more) = (&blocks[a], 0u64);
        let few = first.end - first.start;
        if few == 0 || !live(first) {
            return None;
        }
        for (n, b) in blocks[a + 1..].iter().enumerate() {
            if !live(b) {
                let fits = !dead(b.start) && more.div_ceil(few).min(8) > n as u64;
                return fits.then(|| (first.start, (few + more) as usize));
            }
            more += b.end - b.start;
        }
        None
    });
    let (from, limit) = place.unwrap_or_else(|| panic!("no such blocks: {blocks:?}"));
    let want = m.range(key(from)..).take(limit);
    let want: Vec<_> = want.map(|(k, v)| (&k[..], &v[..])).collect();
    assert_eq!(want.len(), limit);
    let mut rows = PinnedRows::new();
    // The first read fills the cache.
    s.db.scan_pinned(b"", None, usize::MAX, &mut rows).unwrap();
    for read in ["first", "second"] {
        s.db.scan_pinned(&key(from), None, limit, &mut rows)
            .unwrap();
        same_rows(rows.iter().collect(), &want, &format!("the {read} read"));
    }
}

/// A value that a range delete covers was found first in its table. The next key of the
/// same call, whose value no entry holds, must not get it. Two places see to that: the
/// covered value is dropped, and a long value without an entry says so.
#[test]
fn a_covered_value_is_not_left_for_the_next_key() {
    let s = Store::new(MIB);
    let short = value(1, 300);
    // Longer than the cache.
    let long = value(3, 3 << 20);
    s.db.put(&key(1), &short).unwrap();
    // The snapshot keeps the covered version in the table.
    let at = s.db.snapshot();
    s.db.delete_range(&key(1), Some(&key(2))).unwrap();
    s.db.put(&key(3), &long).unwrap();
    s.db.flush().unwrap();
    assert!(s.db.get_pinned_at(&at, &key(1)).unwrap().as_deref() == Some(&short[..]));
    let got = s.db.multi_get_pinned(&refs(&[key(1), key(3)])).unwrap();
    assert!(got[0].is_none());
    assert!(got[1].as_deref() == Some(&long[..]));
}

/// What a caller holds stays right after its entries were pushed out, its rows were
/// deleted and the store and its table were closed. The cache stays within its size meanwhile, and
/// the memory that is held is the blocks of the rows and no more.
#[test]
fn held_values_outlive_their_entries_their_rows_and_the_store() {
    let s = Store::new(2 * MIB);
    let m = fill(&s, 0..12_000, |i| if i == 77 { 200_000 } else { 300 });
    let s = s.settle();
    let short = s.db.get_pinned(&key(20)).unwrap().unwrap();
    let long = s.db.get_pinned(&key(154)).unwrap().unwrap();
    let (part, whole) =
        s.db.get_part_pinned(&key(154), 5_000, 100)
            .unwrap()
            .unwrap();
    assert_eq!(whole, 200_000);
    let mut rows = PinnedRows::new();
    s.db.scan_pinned(&key(2_000), None, 500, &mut rows).unwrap();

    // The block of a short value has at most 4 KiB of values, and their keys.
    assert!((300..6_000).contains(&short.memory_bytes()));
    assert_eq!(long.memory_bytes(), 200_000);
    let bytes: usize = rows.iter().map(|(k, v)| k.len() + v.len()).sum();
    let held = rows.memory_bytes();
    assert!(held > bytes && held < bytes * 3 / 2, "{held} for {bytes}");

    // Others push the entries out.
    for i in 1_500..12_000 {
        for _ in 0..2 {
            s.db.get(&key(2 * i)).unwrap();
        }
        assert!(s.db.cache_usage() <= 2 * MIB);
    }
    s.reads();
    s.db.get(&key(20)).unwrap();
    assert_eq!(s.reads().len(), 1, "the entry is still cached");
    s.db.delete_range(&key(0), None).unwrap();
    s.db.flush().unwrap();
    assert_eq!(s.db.get_pinned(&key(20)).unwrap().as_deref(), None);
    s.db.close().unwrap();

    assert!(short[..] == m[&key(20)][..]);
    assert!(long[..] == m[&key(154)][..]);
    assert!(part[..] == m[&key(154)][5_000..5_100]);
    let want = m.range(key(2_000)..).take(500);
    assert!(rows.iter().eq(want.map(|(k, v)| (&k[..], &v[..]))));
    rows.clear();
    assert!(rows.is_empty() && rows.memory_bytes() < held / 2);
}

/// Every second row is deleted, so no two rows of the range lie side by side. What the
/// range holds is still about its rows: a block counts once and is held once, and
/// without one in the cache only the rows' own bytes are copied. Without a cache, with
/// one that keeps no entry, and with one that keeps all; with blocks that are packed and
/// not. The second read finds the entries of the first.
#[test]
fn a_range_with_deleted_rows_holds_about_its_rows() {
    let mut wrong = Vec::new();
    let cases = [0, 1, 16 * MIB].map(|c| [(c, 0), (c, 1)]);
    for (cache, packed) in cases.into_iter().flatten() {
        let s = Store::new(cache);
        let mut m = Model::new();
        for i in 0..4_000 {
            let v = value(2 * i + packed, 100);
            s.db.put(&key(i), &v).unwrap();
            if i % 2 == 1 {
                s.db.delete(&key(i)).unwrap();
            } else {
                m.insert(key(i), v);
            }
        }
        let s = s.settle();
        let bytes: usize = m.iter().map(|(k, v)| k.len() + v.len()).sum();
        let mut rows = PinnedRows::new();
        for pass in 1..3 {
            s.db.scan_pinned(b"", None, usize::MAX, &mut rows).unwrap();
            assert!(rows.iter().eq(m.iter().map(|(k, v)| (&k[..], &v[..]))));
            let held = rows.memory_bytes();
            if held >= 2 * bytes {
                wrong.push(format!(
                    "cache {cache}, packed {packed}, read {pass}: {held} for {bytes}"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Three tables and a memtable over the same keys, all in the cache: rows, whole blocks
/// and values that end a frame are replaced or deleted by newer ones. A range that is read
/// again reads nothing from the file, wherever it starts and ends: the walk also keeps the
/// blocks of which it returns no row. The rows are those of the model, at the newest state
/// and at a snapshot, and hold their blocks once each.
#[test]
fn a_range_over_several_tables_reads_nothing_the_second_time() {
    const N: u64 = 3_000;
    // Blocks of many rows, blocks of one row, and values of several pieces.
    let len = |i: u64| match i % 50 {
        7 => 20_000,
        20..24 => 5_000,
        _ => 60 + (i % 90) as usize,
    };
    let s = Store::new(8 * MIB);
    let mut m = fill(&s, 0..N, len);
    s.db.flush().unwrap();
    let (at, old) = (s.db.snapshot(), m.clone());
    for (from, step) in [(0, 5), (3, 41), (11, 400)] {
        for i in 0..N {
            let whole = (400..520).contains(&i) || (1_000..1_003).contains(&i);
            let long = i % 100 == 7 || (20..24).contains(&(i % 100));
            if from == 0 && (900..960).contains(&i) {
                s.db.delete(&key(2 * i)).unwrap();
                m.remove(&key(2 * i));
            } else if i % step == from || from == 0 && (whole || long) {
                m.extend(fill(&s, i..i + 1, |i| 40 + (i % 200) as usize));
            }
        }
        if from < 11 {
            s.db.flush().unwrap();
        }
    }
    let mut rows = PinnedRows::new();
    for pass in 0..2 {
        s.reads();
        for a in (0..2 * N).step_by(37) {
            for (b, limit) in [(None, 1), (None, 100), (Some(key(a + 151)), usize::MAX)] {
                let b = b.as_deref();
                for (m, snap) in [(&m, None), (&old, Some(&at))] {
                    match snap {
                        None => s.db.scan_pinned(&key(a), b, limit, &mut rows),
                        Some(at) => s.db.scan_pinned_at(at, &key(a), b, limit, &mut rows),
                    }
                    .unwrap();
                    let want = m.range(key(a)..);
                    let want = want.take_while(|(k, _)| b.is_none_or(|b| &k[..] < b));
                    let want = want.take(limit).map(|(k, v)| (&k[..], &v[..]));
                    let snap = snap.is_some();
                    assert!(rows.iter().eq(want), "from {a}, {limit}, snapshot {snap}");
                }
            }
        }
        let reads = s.reads();
        assert!(pass == 0 || reads.is_empty(), "{} reads", reads.len());
    }
    s.db.scan_pinned(b"", None, usize::MAX, &mut rows).unwrap();
    assert!(rows.iter().eq(m.iter().map(|(k, v)| (&k[..], &v[..]))));
    let bytes: usize = m.iter().map(|(k, v)| k.len() + v.len()).sum();
    let held = rows.memory_bytes();
    assert!(held < 2 * bytes, "{held} for {bytes}");
    // A range delete that lies in the range.
    s.db.delete_range(&key(2_001), Some(&key(2_400))).unwrap();
    m.retain(|k, _| *k < key(2_001) || *k >= key(2_400));
    s.db.scan_pinned(&key(1_900), None, 1_000, &mut rows)
        .unwrap();
    let want = m.range(key(1_900)..).take(1_000);
    assert!(rows.iter().eq(want.map(|(k, v)| (&k[..], &v[..]))));
}

/// A range from its end, over a level of many tables. What it holds is about its rows,
/// each block once, and stays right without the cache and the store.
#[test]
fn a_range_backwards_lends_its_blocks() {
    let mut o = options(16 * MIB);
    o.table_bytes = 256 << 10;
    let s = Store::with(o);
    let m = fill(&s, 0..6_000, |i| if i % 50 == 3 { 9_000 } else { 200 });
    s.db.flush().unwrap();
    s.db.compact_all().unwrap();
    let tables: Vec<_> = s.db.shape().tables.into_iter().filter(|&n| n > 0).collect();
    assert!(tables.len() == 1 && tables[0] > 1, "{tables:?}");
    let mut rows = PinnedRows::new();
    let bytes: usize = m.iter().map(|(k, v)| k.len() + v.len()).sum();
    for pass in 1..3 {
        s.db.scan_rev_pinned(b"", None, usize::MAX, &mut rows)
            .unwrap();
        assert!(
            rows.iter()
                .eq(m.iter().rev().map(|(k, v)| (&k[..], &v[..])))
        );
        let held = rows.memory_bytes();
        assert!(held < bytes * 3 / 2, "read {pass}: {held} for {bytes}");
    }
    // An iterator's value stays while others push its block out.
    let mut it = s.db.iter(Default::default()).unwrap();
    it.seek_for_prev(&key(6_000)).unwrap();
    it.prev().unwrap();
    for i in 0..6_000 {
        s.db.get(&key(2 * i)).unwrap();
    }
    assert!(it.key() == Some(&key(5_998)[..]));
    assert!(it.value() == Some(&m[&key(5_998)][..]));
    drop(it);
    s.db.close().unwrap();
    assert!(
        rows.iter()
            .eq(m.iter().rev().map(|(k, v)| (&k[..], &v[..])))
    );
}

/// The frames of every table of the store.
fn all_frames(s: &Store) -> Vec<FrameInfo> {
    use gluon_storage::fs::Fs;
    let dir = std::path::Path::new(DIR);
    let names = s.fs.inner.list(dir).unwrap();
    let mut out = Vec::new();
    for n in names.iter().filter(|n| n.ends_with(".gtb")) {
        let file = s.fs.inner.open(&dir.join(n)).unwrap();
        let mut b = vec![0; file.len() as usize];
        file.read_exact_at(0, &mut b).unwrap();
        out.extend(frames_in(&b));
    }
    out
}

/// The rows of `[a, b)` from the last on, at most `limit`, against the model, row by
/// row.
fn backwards(db: &Db, m: &Model, at: Option<&Snapshot>, a: &[u8], b: Option<&[u8]>, limit: usize) {
    let mut rows = PinnedRows::new();
    match at {
        None => db.scan_rev_pinned(a, b, limit, &mut rows).unwrap(),
        Some(s) => db.scan_rev_pinned_at(s, a, b, limit, &mut rows).unwrap(),
    }
    let want = m.range(a.to_vec()..);
    let want: Vec<_> = want
        .take_while(|(k, _)| b.is_none_or(|b| &k[..] < b))
        .collect();
    let what = format!(
        "[{:?}, {:?}), limit {limit}, snapshot {}",
        String::from_utf8_lossy(a),
        b.map(String::from_utf8_lossy),
        at.is_some()
    );
    for (i, (k, v)) in want.iter().rev().take(limit).enumerate() {
        let got = rows.get(i);
        assert!(got.is_some(), "{what}: row {i} is missing");
        let (gk, gv) = got.unwrap();
        assert!(gk == &k[..], "{what}: row {i} has another key");
        assert!(gv == &v[..], "{what}: row {i} has another value");
    }
    assert_eq!(rows.len(), want.len().min(limit), "{what}: rows");
}

/// A level of several tables, a newer table over it and a memtable, with every block in
/// the cache. The newer sources have keys inside the blocks of the level, also in blocks
/// that are not the first of their frame, close to each other in the lower half and far
/// apart in the upper one; they replace and delete rows. A range from its end has the
/// rows of the model, one by one: whole, between bounds that lie inside blocks, with
/// every limit up to several blocks, so that some end exactly with a block, at a
/// snapshot below the newer rows, and beside a range delete. What it holds is about its
/// rows, and stays right without the cache and the store.
#[test]
fn a_range_backwards_over_several_levels_has_the_rows_of_the_model() {
    const N: u64 = 6_000;
    let mut o = options(16 * MIB);
    o.table_bytes = 256 << 10;
    let s = Store::with(o);
    let mut m = fill(&s, 0..N, |i| 150 + (i % 60) as usize);
    s.db.flush().unwrap();
    s.db.compact_all().unwrap();
    let tables: Vec<_> = s.db.shape().tables.into_iter().filter(|&n| n > 0).collect();
    assert!(tables.len() == 1 && tables[0] > 1, "{tables:?}");
    // A newer key comes each 5 rows: it lies inside every block of more rows.
    let frames = all_frames(&s);
    let wide = |f: &&FrameInfo| (1..f.blocks.len()).any(|b| f.rows_of(b).count() > 5);
    let wide = frames.iter().filter(wide).count();
    assert!(wide > 10, "{wide} of {} frames", frames.len());
    let (at, old) = (s.db.snapshot(), m.clone());
    let odd = |m: &mut Model, i: u64| {
        let v = value(i + 7, 90);
        s.db.put(&key(2 * i + 1), &v).unwrap();
        m.insert(key(2 * i + 1), v);
    };
    for i in 0..N {
        let near = i < N / 2;
        if near && i % 5 == 2 || !near && i % 97 == 13 {
            odd(&mut m, i);
        } else if i % 35 == 4 {
            m.extend(fill(&s, i..i + 1, |_| 70));
        } else if i % 45 == 8 || (5_000..5_030).contains(&i) {
            s.db.delete(&key(2 * i)).unwrap();
            m.remove(&key(2 * i));
        }
    }
    s.db.flush().unwrap();
    for i in 0..N {
        if i % 61 == 20 {
            odd(&mut m, i);
        } else if i % 149 == 30 {
            s.db.delete(&key(2 * i)).unwrap();
            m.remove(&key(2 * i));
        }
    }
    // The first read leaves every block in the cache.
    let mut rows = PinnedRows::new();
    s.db.scan_pinned(b"", None, usize::MAX, &mut rows).unwrap();
    assert!(rows.iter().eq(m.iter().map(|(k, v)| (&k[..], &v[..]))));
    for (m, at) in [(&m, None), (&old, Some(&at))] {
        backwards(&s.db, m, at, b"", None, usize::MAX);
        for a in (0..2 * N).step_by(601) {
            let (lo, hi) = (key(a), key(a + 333));
            backwards(&s.db, m, at, &lo, Some(&hi), usize::MAX);
            backwards(&s.db, m, at, &lo, None, 50);
        }
        for hi in [2_001, 9_001] {
            for limit in 1..=150 {
                backwards(&s.db, m, at, b"", Some(&key(hi)), limit);
            }
        }
    }
    s.db.scan_rev_pinned(b"", None, usize::MAX, &mut rows)
        .unwrap();
    let bytes: usize = m.iter().map(|(k, v)| k.len() + v.len()).sum();
    let held = rows.memory_bytes();
    assert!(held < 2 * bytes, "{held} for {bytes}");
    let whole = m.clone();
    // A range delete that lies in the range.
    s.db.delete_range(&key(3_001), Some(&key(3_400))).unwrap();
    m.retain(|k, _| *k < key(3_001) || *k >= key(3_400));
    backwards(&s.db, &m, None, b"", None, usize::MAX);
    backwards(&s.db, &m, None, &key(2_900), Some(&key(3_600)), 300);
    backwards(&s.db, &old, Some(&at), b"", None, usize::MAX);
    // The cache drops the blocks, and the store goes: the rows stay.
    for i in 0..N {
        s.db.get(&key(2 * i)).unwrap();
    }
    drop(at);
    s.db.close().unwrap();
    assert!(
        rows.iter()
            .eq(whole.iter().rev().map(|(k, v)| (&k[..], &v[..])))
    );
}

/// One table in the cache, in which the newer version of a key ends a frame and the
/// older one starts the next, with rows of one version around them. A range from its
/// end returns the key once, with its newer value, and at a snapshot the older one.
#[test]
fn a_range_backwards_over_a_key_whose_versions_lie_in_two_frames() {
    const N: u64 = 3_000;
    let put = |s: &Store, m: &mut Model, i: u64, v: u64| {
        let v = value(2 * v, 100);
        s.db.put(&key(2 * i), &v).unwrap();
        m.insert(key(2 * i), v);
    };
    // The last rows of some frames, in a table of one version each.
    let s = Store::new(16 * MIB);
    let mut m = Model::new();
    (0..N).for_each(|i| put(&s, &mut m, i, i));
    s.db.flush().unwrap();
    let frames = frames_of(&s);
    let ends: Vec<u64> = (frames.iter().skip(2).step_by(3))
        .map(|f| f.first - 1)
        .collect();
    assert!(ends.len() > 3, "{} frames", frames.len());
    s.db.close().unwrap();
    // The same table with an older version of each of them.
    let s = Store::new(16 * MIB);
    let (mut old, mut m) = (Model::new(), Model::new());
    ends.iter().for_each(|&i| put(&s, &mut old, i, i + N));
    let at = s.db.snapshot();
    (0..N).for_each(|i| put(&s, &mut m, i, i));
    s.db.flush().unwrap();
    let frames = frames_of(&s);
    let split = |(j, i): (usize, &u64)| frames.iter().any(|f| f.first == i + 1 + j as u64);
    let split = ends.iter().enumerate().filter(|&e| split(e)).count();
    assert!(split > 0, "no key of {} lies in two frames", ends.len());
    let mut rows = PinnedRows::new();
    s.db.scan_pinned(b"", None, usize::MAX, &mut rows).unwrap();
    assert!(rows.iter().eq(m.iter().map(|(k, v)| (&k[..], &v[..]))));
    for _ in 0..2 {
        for limit in [usize::MAX, 1, 40, 1_000] {
            backwards(&s.db, &m, None, b"", None, limit);
            backwards(&s.db, &old, Some(&at), b"", None, limit);
        }
        for &i in &ends {
            // From the older version down, and down to it.
            backwards(&s.db, &m, None, b"", Some(&key(2 * i + 1)), 30);
            backwards(&s.db, &m, None, &key(2 * i), Some(&key(2 * i + 40)), 30);
            backwards(&s.db, &old, Some(&at), &key(2 * i), None, 30);
        }
    }
}

/// One table holds rows on both sides of a snapshot, between each other in the same
/// blocks. A range at the snapshot lends none that is newer, whether its blocks come
/// from the file or from the cache, and wherever the limit cuts it.
#[test]
fn a_lent_range_has_no_row_newer_than_its_snapshot() {
    let s = Store::new(16 * MIB);
    let m = fill(&s, 0..3_000, |_| 100);
    let at = s.db.snapshot();
    for i in 0..3_000 {
        if i % 7 == 0 {
            s.db.put(&key(2 * i), b"new").unwrap();
        }
        if i % 11 == 0 || (500..600).contains(&i) {
            s.db.put(&key(2 * i + 1), b"later").unwrap();
        }
    }
    s.db.flush().unwrap();
    let mut rows = PinnedRows::new();
    for limit in [usize::MAX, usize::MAX, 1, 37, 2_999] {
        s.db.scan_pinned_at(&at, b"", None, limit, &mut rows)
            .unwrap();
        let want = m.iter().take(limit).map(|(k, v)| (&k[..], &v[..]));
        assert!(rows.iter().eq(want), "limit {limit}");
    }
}

/// In a full cache a long value that is read once pushes out nothing. Read again it gets
/// a place, and one longer than the cache never does.
#[test]
fn a_long_value_enters_a_full_cache_when_it_is_read_again() {
    let s = Store::new(2 * MIB);
    let len = |i| match i {
        9_000 => 400_000,
        9_001 => 3 << 20,
        _ => 300,
    };
    let m = fill(&s, 0..9_002, len);
    let s = s.settle();
    // One lookup and its reads.
    let get = |i: u64| {
        s.reads();
        let v = s.db.get_pinned(&key(2 * i)).unwrap();
        assert!(v.as_deref() == Some(&m[&key(2 * i)][..]), "row {i}");
        s.reads().len()
    };
    // More than fits.
    for _ in 0..2 {
        for i in 0..9_000 {
            get(i);
        }
    }
    let full = s.db.cache_usage();
    assert!(full > 2 * MIB * 9 / 10, "{full}");
    assert!(get(9_000) > 0);
    assert!(s.db.cache_usage().abs_diff(full) < 20_000, "it got a place");
    assert!(get(9_000) > 0, "nothing kept it");
    assert_eq!(get(9_000), 0, "read again, but not kept");
    assert!(s.db.cache_usage() <= 2 * MIB);
    for _ in 0..3 {
        assert!(get(9_001) > 0, "longer than the cache");
    }
}

/// `multi_get` fills the entry cache and answers from it, never with an old row, also if
/// a write comes between its lookup and its fill.
#[test]
fn many_keys_use_the_entry_cache() {
    let mut o = options(4 * MIB);
    o.entry_cache_share = 50;
    let s = Store::with(o);
    let len = |i| if i == 5 { 3_900 } else { 200 };
    let mut m = fill(&s, 0..2_000, len);
    let s = s.settle();
    let held = |k: &[u8]| s.db.entry_cache_peek(k).is_some();
    let keys: Vec<_> = (0..16).map(|i| key(2 * i)).collect();
    let all = |m: &Model, what: &str| {
        let lent = s.db.multi_get_pinned(&refs(&keys)).unwrap();
        let copies = s.db.multi_get(&refs(&keys)).unwrap();
        for ((k, a), b) in keys.iter().zip(lent).zip(copies) {
            assert!(a.as_deref() == m.get(k).map(|v| &v[..]), "{what}: {k:?}");
            assert!(b.as_ref() == m.get(k), "{what}: {k:?}");
        }
    };
    all(&m, "from the table");
    // The long one has a block to itself: the block cache is its only place.
    for k in &keys {
        assert_eq!(held(k), *k != key(10), "{k:?}");
    }
    let fills = s.db.entry_cache_stats().unwrap().fills;
    all(&m, "again");
    assert_eq!(s.db.entry_cache_stats().unwrap().fills, fills);

    // Each kind of write.
    s.db.put(&keys[1], b"new").unwrap();
    m.insert(keys[1].clone(), b"new".to_vec());
    s.db.delete(&keys[2]).unwrap();
    m.remove(&keys[2]);
    s.db.delete_range(&keys[7], Some(&keys[9])).unwrap();
    m.retain(|k, _| *k < keys[7] || *k >= keys[9]);
    for what in ["written", "again", "flushed"] {
        all(&m, what);
        if what == "again" {
            s.db.flush().unwrap();
        }
    }

    // A write after the lookup and before the fill.
    let Store { db, .. } = s;
    let db = Arc::new(db);
    let (writer, once) = (Arc::downgrade(&db), AtomicBool::new(true));
    let k = key(2 * 900);
    db.set_entry_cache_hook(Some(Arc::new(move |p| {
        if p == Point::FillResolved && once.swap(false, Ordering::SeqCst) {
            writer
                .upgrade()
                .unwrap()
                .put(&key(2 * 900), b"later")
                .unwrap();
        }
    })));
    let got = db.multi_get_pinned(&[&k]).unwrap();
    assert!(
        got[0].as_deref() == Some(&m[&k][..]),
        "the state it began with"
    );
    db.set_entry_cache_hook(None);
    let got = db.multi_get_pinned(&[&k]).unwrap();
    assert_eq!(got[0].as_deref(), Some(&b"later"[..]));
}

/// Three tables of one long value each, from the end. The second time their keys are
/// cached and their values, longer than the cache, are not: each is read once and held
/// once all the same.
#[test]
fn a_long_value_is_read_and_held_once_backwards() {
    const LEN: usize = 1_300_000;
    let s = Store::new(MIB);
    let mut m = Model::new();
    for i in 0..3 {
        m.extend(fill(&s, i..i + 1, |_| LEN));
        s.db.flush().unwrap();
    }
    let s = s.settle();
    let mut first = 0;
    for pass in 1..4 {
        s.reads();
        let mut rows = PinnedRows::new();
        s.db.scan_rev_pinned(b"", None, 10, &mut rows).unwrap();
        same_rows(
            rows.iter().collect(),
            &m.iter()
                .rev()
                .map(|(k, v)| (&k[..], &v[..]))
                .collect::<Vec<_>>(),
            &format!("time {pass}"),
        );
        let (read, held) = (pages(&s.reads()), rows.memory_bytes());
        first = if pass == 1 { read } else { first };
        assert!(read <= first, "time {pass}: {read} pages, then {first}");
        // A buffer that grows has at most twice what it needs.
        assert!(held < 3 * LEN * 3 / 2, "time {pass}: {held} bytes");
    }
}

/// The older version of a key is a long value that starts a frame, and the newer one ends
/// the frame before. A range from its end returns the newer one, and does not read the
/// older: it may be damaged.
#[test]
fn a_damaged_old_version_does_not_fail_a_range_backwards() {
    let s = Store::new(16 * MIB);
    let mut m = fill(&s, 0..200, |_| 100);
    fill(&s, 200..201, |_| 40_000);
    let at = s.db.snapshot();
    let new = value(7, 60_000);
    s.db.put(&key(400), &new).unwrap();
    m.insert(key(400), new);
    m.extend(fill(&s, 201..400, |_| 100));
    s.db.flush().unwrap();
    let frames = frames_of(&s);
    let old = frames.iter().find(|f| f.first == 201).unwrap();
    assert!(
        old.rows == 1 && old.value.end - old.value.start > 5,
        "{old:?}"
    );
    s.fault(Some((old.value.start + 3, Fault::Damage)));
    // The second time the keys of all frames are cached.
    for _ in 0..3 {
        backwards(&s.db, &m, None, b"", None, usize::MAX);
        backwards(&s.db, &m, None, b"", Some(&key(401)), 5);
    }
    // At the snapshot it is the one to return.
    let mut rows = PinnedRows::new();
    let got = s.db.scan_rev_pinned_at(&at, b"", None, 10, &mut rows);
    assert!(got.is_err());
}
