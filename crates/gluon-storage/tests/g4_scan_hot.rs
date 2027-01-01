//! Hot rows keep at least 95% of their hits through a scan of ten times the
//! block cache.
//!
//! One table with two regions: rows of 100 and 1,500 bytes in turn,
//! among them the hot ones, and behind them rows of 1,500 bytes that do not pack
//! and take ten times the cache. The hot rows are read until each get is a hit,
//! which reads nothing. Then the region is scanned, in one call or in scans of
//! 100 rows, and the hits of the hot rows are counted again.
//!
//! A cache that treats all entries alike loses all of them: the scan goes round it
//! ten times.

mod frame_store_util;

use frame_store_util::*;
use gluon_storage::IterOptions;

const CACHE: u64 = 2 << 20;
/// Rows of the first region.
const FRONT: u64 = 4_000;
/// Rows of the scanned region: even numbers, so that they do not pack.
const SCANNED: u64 = 10 * CACHE / 1_500 * 21 / 20;

fn len(i: u64) -> usize {
    if i < FRONT && i % 4 < 2 { 100 } else { 1_500 }
}

#[derive(Clone, Copy, Debug)]
enum Scan {
    /// One call for the whole region.
    Whole,
    /// Calls for 100 rows, each from the key behind the last.
    Short,
    /// An iterator from its first row to its last.
    Walk,
}

/// Hot rows whose get reads nothing.
fn hits(s: &Store, m: &Model, hot: &[Vec<u8>]) -> usize {
    let hit = |k: &&Vec<u8>| {
        s.reads();
        assert!(s.db.get(k).unwrap().as_ref() == m.get(*k), "{k:?}");
        s.reads().is_empty()
    };
    hot.iter().filter(hit).count()
}

fn hot_rows_through_a_scan(first: u64, scan: Scan) {
    let s = Store::new(CACHE);
    let mut m = fill(&s, 0..FRONT, len);
    // `value` packs those of odd numbers.
    for i in (0..SCANNED).map(|i| 2 * i + FRONT) {
        m.extend(fill(&s, i..i + 1, len));
    }
    let s = s.settle();
    let hot: Vec<_> = (0..32).map(|i| key(2 * (first + 120 * i))).collect();
    let what = format!("rows of {} bytes, {scan:?}", len(first));
    for _ in 0..2 {
        hits(&s, &m, &hot);
    }
    assert_eq!(hits(&s, &m, &hot), hot.len(), "{what}: before the scan");

    let from = key(2 * FRONT);
    let want: Vec<_> = m.range(from.clone()..).collect();
    s.reads();
    let mut n = 0;
    match scan {
        Scan::Whole => {
            for (k, v) in s.db.scan(&from, None, usize::MAX).unwrap() {
                assert!((&k, &v) == want[n], "{what}: row {n}");
                n += 1;
            }
        }
        Scan::Short => {
            let mut at = from;
            loop {
                let got = s.db.scan(&at, None, 100).unwrap();
                for (k, v) in &got {
                    assert!((k, v) == want[n], "{what}: row {n}");
                    n += 1;
                }
                let Some((k, _)) = got.last() else { break };
                at = [&k[..], b"\0"].concat();
            }
        }
        Scan::Walk => {
            let mut it = s.db.iter(IterOptions::default()).unwrap();
            it.seek(&from).unwrap();
            while let (Some(k), Some(v)) = (it.key(), it.value()) {
                assert!(
                    (k, v) == (&want[n].0[..], &want[n].1[..]),
                    "{what}: row {n}"
                );
                n += 1;
                it.next().unwrap();
            }
        }
    }
    assert_eq!(n, want.len(), "{what}");
    assert!(
        pages(&s.reads()) * PAGE >= 10 * CACHE,
        "{what}: too short a scan"
    );

    let after = hits(&s, &m, &hot);
    println!("{what}: {after} of {} hits kept", hot.len());
    assert!(after * 100 >= hot.len() * 95, "{what}: {after} hits kept");
    assert!(s.db.cache_usage() <= CACHE);
}

#[test]
fn small_hot_rows_through_one_long_scan() {
    hot_rows_through_a_scan(0, Scan::Whole);
}

#[test]
fn small_hot_rows_through_many_short_scans() {
    hot_rows_through_a_scan(0, Scan::Short);
}

#[test]
fn small_hot_rows_through_a_walk() {
    hot_rows_through_a_scan(0, Scan::Walk);
}

#[test]
fn hot_rows_of_1500_bytes_through_one_long_scan() {
    hot_rows_through_a_scan(2, Scan::Whole);
}
