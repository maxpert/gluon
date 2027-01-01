//! Iterators without values over tables: they unpack nothing, and read
//! the pages of end values only to get over a gap of at most 16 pages.

mod frame_store_util;

use std::ops::Range;

use frame_store_util::*;
use gluon_storage::IterOptions;

/// The reads of all `f` for their keys: of at most 64 pages, and over gaps of at
/// most 16.
fn expected(f: &[FrameInfo]) -> Vec<Range<u64>> {
    let mut out: Vec<Range<u64>> = Vec::new();
    for f in f {
        match out.last_mut() {
            Some(r) if f.page + 1 - r.start <= 64 && f.page <= r.end + 16 => r.end = f.page + 1,
            _ => out.push(f.page..f.page + 1),
        }
    }
    out
}

type Len = fn(u64) -> usize;

fn walk(s: &Store, o: IterOptions<'_>, rows: Range<u64>, back: bool, tables_only: bool) {
    let mut it = s.db.iter(o.keys_only()).unwrap();
    let step = |i: u64| {
        if back {
            rows.end - 1 - i
        } else {
            rows.start + i
        }
    };
    if back {
        it.seek_to_last().unwrap();
    } else {
        it.seek_to_first().unwrap();
    }
    for i in 0..rows.end - rows.start {
        assert_eq!(it.key(), Some(&key(2 * step(i))[..]));
        // A memtable has its values at hand; a table gives none.
        if tables_only {
            assert!(it.value() == Some(b""));
        }
        if back {
            it.prev().unwrap();
        } else {
            it.next().unwrap();
        }
    }
    assert!(!it.valid());
}

#[test]
fn no_value_is_read() {
    let lens: [(&str, Len); 3] = [
        ("small", |_| 150),
        ("mixed", |i| if i % 10 == 0 { 8_000 } else { 150 }),
        ("heavy", |i| if i % 5 == 0 { 40_000 } else { 150 }),
    ];
    for (what, len) in lens {
        for cache in [0, 16 << 20] {
            let s = Store::new(cache);
            fill(&s, 0..3_000, len);
            let s = s.settle();
            let f = frames_of(&s);
            s.db.scan(&key(0), None, 0).unwrap();
            s.reads();
            let before = s.decodes();

            let (lo, hi) = (key(0), key(2 * 2_999));
            let mut opts = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
            opts.whole_range = true;
            walk(&s, opts, 0..2_999, false, true);
            let mut reads = s.reads();
            let want = expected(&f);
            // The filter, the index and the footer: the table is loaded first.
            let end = f.last().unwrap().end;
            reads.retain(|r| r.start < end);
            println!(
                "{what}, cache {cache}: {} reads, {} KiB",
                reads.len(),
                4 * pages(&reads)
            );
            assert_eq!(reads, want, "{what}");

            assert_eq!(s.decodes(), before, "{what}");

            // A walk over keys leaves only keys in the cache; blocks that a walk over
            // values left there are used.
            if cache > 0 {
                assert_eq!(s.db.scan(&key(0), None, 3_000).unwrap().len(), 3_000);
                s.reads();
            }
            let before = s.decodes();
            walk(&s, opts, 0..2_999, true, true);
            walk(&s, IterOptions::default(), 0..3_000, false, true);
            let again = s.reads();
            if cache > 0 && what == "small" {
                assert!(again.is_empty(), "{what}: {again:?}");
            }
            assert_eq!(s.decodes(), before, "{what}");
        }
    }
}

/// Tombstones, versions, a memtable on top.
#[test]
fn the_right_keys() {
    let s = Store::new(0);
    fill(&s, 0..500, mixed_len);
    s.db.flush().unwrap();
    for i in 100..200 {
        s.db.delete(&key(2 * i)).unwrap();
    }
    s.db.flush().unwrap();
    fill(&s, 90..150, |_| 5_000);
    let before = s.decodes();
    let lo = key(2 * 150);
    walk(
        &s,
        IterOptions::default().upper_bound(&lo),
        0..150,
        false,
        false,
    );
    walk(
        &s,
        IterOptions::default().upper_bound(&lo),
        0..150,
        true,
        false,
    );
    let lo = key(2 * 199);
    walk(
        &s,
        IterOptions::default().lower_bound(&lo),
        200..500,
        false,
        false,
    );
    assert_eq!(s.decodes(), before);
}

/// The first walk over the keys leaves them in the cache and unpacks no value, and the
/// next ones read nothing: in a store whose values were never read, after lookups of
/// some, which leave some blocks of a frame, and of all, which leave no keys of a frame
/// that has nothing but a long value. Then the values are still read right.
#[test]
fn a_second_walk_reads_nothing() {
    const N: u64 = 2_000;
    for step in [0, 23, 1] {
        for first in [false, true] {
            let what = format!("lookups of each {step}, back {first}");
            let s = Store::new(16 << 20);
            let m = fill(&s, 0..N, |i| match i % 20 {
                7 | 8 => 20_000,
                _ => 150 + 10 * (i % 20) as usize,
            });
            let s = s.settle();
            for i in (0..2 * N).filter(|i| step > 0 && i % step == 0) {
                s.db.get(&key(2 * (i % N))).unwrap();
            }
            s.reads();
            let before = s.decodes();
            walk(&s, IterOptions::default(), 0..N, first, true);
            assert!(!s.reads().is_empty(), "{what}");
            for back in [false, true] {
                walk(&s, IterOptions::default(), 0..N, back, true);
                let (lo, hi) = (key(2 * 700), key(2 * 1_300));
                let o = IterOptions::default().lower_bound(&lo).upper_bound(&hi);
                walk(&s, o, 700..1_300, back, true);
            }
            assert_eq!(s.reads(), [], "{what}");
            assert_eq!(s.decodes(), before, "{what}");
            let rows = s.db.scan(b"", None, usize::MAX).unwrap();
            assert!(rows.into_iter().eq(m), "{what}");
        }
    }
}

/// The memtable that an iterator reads is flushed on the way: the table that takes its
/// place ends at the same bound.
#[test]
fn a_bound_holds_when_the_memtable_is_flushed() {
    for cache in [0, 16 << 20] {
        for end in [500, 1_501, 2_990] {
            let s = Store::new(cache);
            fill(&s, 0..3_000, |_| 100);
            let hi = key(2 * end);
            let o = IterOptions::default().upper_bound(&hi).keys_only();
            let mut it = s.db.iter(o).unwrap();
            it.seek_to_first().unwrap();
            s.db.flush().unwrap();
            for i in 0..end {
                assert_eq!(it.key(), Some(&key(2 * i)[..]));
                it.next().unwrap();
            }
            assert!(!it.valid(), "cache {cache}, bound {end}: {:?}", it.key());
        }
    }
}

#[test]
fn both_bounds_hold_over_a_flush_and_a_merge() {
    bounds_over_a_flush_and_a_merge(true);
}
