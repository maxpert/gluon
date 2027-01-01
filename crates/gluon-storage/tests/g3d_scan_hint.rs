//! What scans over several tables read of them.
//!
//! - [`a_paginated_full_scan_reads_each_table_byte_about_once`]: a store read whole
//!   in pages of 4,096 rows, each from just behind the last key, reads at most 1.05
//!   times the bytes of its tables.
//! - [`a_short_cold_scan_reads_each_level_once`]: a seek and 100 rows make one read
//!   in each table they touch.
//! - [`a_scan_past_dead_rows_reads_them_once`]: 50,000 deleted keys in front of the
//!   100 rows a scan returns. Its limit is spent on the first dead rows; from there
//!   its reads double up to 64 pages, and go on so in the next table of the level.
//! - [`a_walk_keeps_the_size_of_its_reads_from_table_to_table`]: an iterator over a
//!   level of small tables, forward and in reverse, reads each table at once as soon
//!   as its reads have grown.
//! - [`grown_reads_end_at_the_bound_and_a_seek_starts_small`]: the same walk to a
//!   bound in a later table reads no page past it, a seek after it starts with a
//!   small read, and ten rows across the end of a table take two small reads.
//!
//! Every failure message names the cache size and the scan's start.

mod g3c_util;

use std::sync::Arc;

use g3c_util::{IoFs, LiveTable, TableRead};
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs};
use gluon_storage::{Db, IterOptions, Options, WriteBatch};

const PAGE: u64 = 4096;
/// The most pages of one read.
const MOST: u64 = 64;
const CACHES: [u64; 2] = [8 << 20, 0];

/// `2i` as 8 big-endian bytes, zero-padded to 16.
fn key(i: u64) -> Vec<u8> {
    let mut k = vec![0u8; 16];
    k[..8].copy_from_slice(&(2 * i).to_be_bytes());
    k
}

/// 100 bytes that do not pack.
fn value(i: u64) -> Vec<u8> {
    let mut v = vec![0u8; 100];
    let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for b in v.iter_mut() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *b = (x >> 24) as u8;
    }
    v
}

fn write(db: &Db, ops: impl Iterator<Item = (u64, bool)>) {
    let mut b = WriteBatch::new();
    for (i, live) in ops {
        if live {
            b.put(&key(i), &value(i));
        } else {
            b.delete(&key(i));
        }
        if b.len() == 256 {
            db.write(&b, false).unwrap();
            b = WriteBatch::new();
        }
    }
    db.write(&b, false).unwrap();
}

fn opts(table_bytes: u64, cache: u64) -> Options {
    let mut o = Options::plain();
    o.memtable_bytes = 16 << 20;
    o.table_bytes = table_bytes;
    o.level_base_bytes = 2 << 20;
    o.l0_compaction_trigger = 64;
    o.l0_stop_trigger = 64;
    o.block_cache_bytes = cache;
    o.background = Background::Inline;
    o
}

fn build(o: Options, fill: impl FnOnce(&Db)) -> SimFs {
    let sim = SimFs::new();
    let db = Db::open(Arc::new(sim.clone()), g3c_util::dir(), o).expect("open");
    fill(&db);
    db.close().unwrap();
    sim
}

/// The store opened again, its tables loaded and nothing cached.
fn open(sim: &SimFs, o: Options) -> (IoFs, Db) {
    let io = IoFs::logging(Arc::new(sim.clone()));
    let db = Db::open(io.arc(), g3c_util::dir(), o).expect("reopen");
    db.check_table_cache().unwrap();
    io.take_log();
    (io, db)
}

fn tables(sim: &SimFs) -> Vec<LiveTable> {
    let fs: Arc<dyn Fs> = Arc::new(sim.clone());
    let mut ts = g3c_util::assert_store(&fs, "tables");
    ts.sort_by(|a, b| (a.level, &a.meta.smallest).cmp(&(b.level, &b.meta.smallest)));
    ts
}

fn pages(reads: &[TableRead]) -> u64 {
    reads.iter().map(|r| r.len.div_ceil(PAGE)).sum()
}

#[test]
fn a_paginated_full_scan_reads_each_table_byte_about_once() {
    const N: u64 = 1_000_000;
    let mut o = Options::plain();
    o.background = Background::Inline;
    let sim = build(o.clone(), |db| {
        write(db, (0..N).map(|i| (i, true)));
        db.compact_all().unwrap();
        let s = db.shape();
        assert!(
            s.tables[0] == 0 && s.tables.iter().filter(|&&t| t > 0).count() == 1,
            "test bug: one level of tables: {s:?}"
        );
    });
    let total: u64 = tables(&sim).iter().map(|t| t.meta.size).sum();
    for cache in CACHES {
        o.block_cache_bytes = cache;
        let (io, db) = open(&sim, o.clone());
        let (mut start, mut seen) = (Vec::new(), 0u64);
        loop {
            let page = db.scan(&start, None, 4_096).unwrap();
            for (k, v) in &page {
                assert!(
                    *k == key(seen) && *v == value(seen),
                    "cache {cache}: row {seen}"
                );
                seen += 1;
            }
            match page.last() {
                Some((last, _)) if page.len() == 4_096 => start = [&last[..], b"\0"].concat(),
                _ => break,
            }
        }
        assert_eq!(seen, N, "cache {cache}: rows");
        let read: u64 = io.take_log().iter().map(|r| r.len).sum();
        let ratio = read as f64 / total as f64;
        println!("cache {cache}: {read} B read of {total} B of tables: {ratio:.3}");
        assert!(ratio <= 1.05, "cache {cache}: {ratio:.3} times the tables");
        db.close().unwrap();
    }
}

#[test]
fn a_short_cold_scan_reads_each_level_once() {
    const N: u64 = 40_000;
    let o = |cache| opts(512 << 10, cache);
    // Half of the keys in the deepest level, a quarter in L1 and a quarter in L0:
    // every scan meets all three.
    let sim = build(o(8 << 20), |db| {
        write(db, (0..N).filter(|i| i % 4 < 2).map(|i| (i, true)));
        db.compact_all().unwrap();
        write(db, (0..N).filter(|i| i % 4 == 2).map(|i| (i, true)));
        db.flush().unwrap();
        db.compact().unwrap();
        write(db, (0..N).filter(|i| i % 4 == 3).map(|i| (i, true)));
        db.flush().unwrap();
        let s = db.shape();
        assert!(
            s.tables[0] == 1 && s.tables[1..].iter().filter(|&&t| t > 0).count() == 2,
            "test bug: an L0 table and two levels: {s:?}"
        );
    });
    let ts = tables(&sim);
    let mut checked = 0;
    for cache in CACHES {
        for p in (0..N - 500).step_by(997) {
            // A source may have to give all of the 100 rows: 400 keys further, as
            // the thinnest has every fourth. No table ends before.
            let (a, z) = (key(p), key(p + 404));
            if ts.iter().any(|t| (&a..&z).contains(&&t.meta.largest)) {
                continue;
            }
            checked += 1;
            let what = format!("cache {cache}, from key {p}");
            let (io, db) = open(&sim, o(cache));
            let got = db.scan(&a, None, 100).unwrap();
            let want = (p..p + 100).map(|i| (key(i), value(i)));
            assert!(got.into_iter().eq(want), "{what}: other rows");
            let reads = io.take_log();
            assert_eq!(reads.len(), 3, "{what}: {reads:?}");
            db.close().unwrap();
        }
    }
    assert!(checked >= 40, "test bug: only {checked} starts");
}

#[test]
fn a_scan_past_dead_rows_reads_them_once() {
    const N: u64 = 50_500;
    const DEAD: u64 = 50_000;
    let o = |cache| opts(512 << 10, cache);
    let sim = build(o(8 << 20), |db| {
        write(db, (0..N).map(|i| (i, true)));
        db.compact_all().unwrap();
        write(db, (0..DEAD).map(|i| (i, false)));
        db.flush().unwrap();
    });
    let ts = tables(&sim);
    let end = key(DEAD + 100);
    // For the tombstones and for the rows under them: tables, and pages up to the end.
    let mut sources = [(0u64, 0u64); 2];
    for t in &ts {
        let s = &mut sources[usize::from(t.level > 0)];
        let frames = t.table.frames.iter();
        s.0 += 1;
        s.1 += frames.filter(|f| f.rows[0].key <= end).count() as u64;
    }
    assert!(sources[0].0 == 1 && sources[1].0 >= 3, "{sources:?}");
    let needed: u64 = sources.iter().map(|s| s.1).sum();
    // The read of the limit, 1 to 32 pages, then full ones; a table ends a read.
    let most: u64 = sources.iter().map(|s| 8 + s.1.div_ceil(MOST) + s.0).sum();
    for cache in CACHES {
        let (io, db) = open(&sim, o(cache));
        let got = db.scan(&key(0), None, 100).unwrap();
        let want = (DEAD..DEAD + 100).map(|i| (key(i), value(i)));
        assert!(got.into_iter().eq(want), "cache {cache}: other rows");
        let reads = io.take_log();
        let n = reads.len() as u64;
        println!(
            "cache {cache}: {n} reads of {} pages, {needed} needed",
            pages(&reads)
        );
        assert!(n <= most, "cache {cache}: {n} reads, want at most {most}");
        // A source may read one read too far.
        let far = needed + 2 * MOST;
        assert!(
            pages(&reads) <= far,
            "cache {cache}: {} pages of {far}",
            pages(&reads)
        );
        db.close().unwrap();
    }
}

#[test]
fn a_walk_keeps_the_size_of_its_reads_from_table_to_table() {
    const N: u64 = 24_000;
    let o = |cache| opts(64 << 10, cache);
    let sim = build(o(8 << 20), |db| {
        write(db, (0..N).map(|i| (i, true)));
        db.compact_all().unwrap();
    });
    let ts = tables(&sim);
    let widest = ts.iter().map(|t| t.table.frames.len()).max().unwrap();
    assert!(
        ts.len() >= 20 && widest <= 32,
        "{} tables, {widest}",
        ts.len()
    );
    let frames: usize = ts.iter().map(|t| t.table.frames.len()).sum();
    for cache in CACHES {
        for back in [false, true] {
            let what = format!("cache {cache}, in reverse: {back}");
            let (io, db) = open(&sim, o(cache));
            let mut it = db.iter(IterOptions::default()).unwrap();
            if back {
                it.seek_to_last().unwrap();
            } else {
                it.seek_to_first().unwrap();
            }
            for i in 0..N {
                let i = if back { N - 1 - i } else { i };
                assert_eq!(it.key(), Some(&key(i)[..]), "{what}: row {i}");
                if back { it.prev() } else { it.next() }.unwrap();
            }
            assert!(!it.valid(), "{what}");
            drop(it);
            let reads = io.take_log();
            assert_eq!(pages(&reads), frames as u64, "{what}: {reads:?}");
            // 1, 2, 4, 8 and 16 pages, then a table each.
            let most = ts.len() + 5;
            assert!(
                reads.len() <= most,
                "{what}: {} reads, not {most}",
                reads.len()
            );
            db.close().unwrap();
        }
    }
}

#[test]
fn grown_reads_end_at_the_bound_and_a_seek_starts_small() {
    const N: u64 = 24_000;
    let o = opts(64 << 10, 0);
    let sim = build(o.clone(), |db| {
        write(db, (0..N).map(|i| (i, true)));
        db.compact_all().unwrap();
    });
    let ts = tables(&sim);
    let (io, db) = open(&sim, o);
    let len = |t: &LiveTable| t.table.frames.len() as u64;
    for back in [false, true] {
        // Three tables, and in the fourth the frames up to the one of the bound.
        let (bound, frames) = if back {
            let (f, t) = (&ts[ts.len() - 4].table.frames, &ts[ts.len() - 3..]);
            (&f[f.len() - 2].rows[1].key, t.iter().map(len).sum::<u64>())
        } else {
            let f = &ts[3].table.frames;
            (&f[1].rows[1].key, ts[..3].iter().map(len).sum::<u64>())
        };
        let range = IterOptions::default();
        let mut it = db
            .iter(if back {
                range.lower_bound(bound)
            } else {
                range.upper_bound(bound)
            })
            .unwrap();
        let start = |it: &mut gluon_storage::DbIter<'_>| {
            if back {
                it.seek_to_last()
            } else {
                it.seek_to_first()
            }
        };
        start(&mut it).unwrap();
        while it.valid() {
            if back { it.prev() } else { it.next() }.unwrap();
        }
        let reads = io.take_log();
        println!("in reverse: {back}: {} reads", reads.len());
        assert_eq!(pages(&reads), frames + 2, "in reverse: {back}: {reads:?}");
        // 1, 2, 4, 8 and 16 pages, then a table each.
        assert!(reads.len() <= 4 + 5, "in reverse: {back}: {reads:?}");

        start(&mut it).unwrap();
        let reads = io.take_log();
        let first = if back { 3 } else { 1 };
        assert_eq!(
            (reads.len(), pages(&reads)),
            (1, first),
            "in reverse: {back}"
        );
    }
    // The last five rows of a table and five of the next.
    let last = ts[0].table.frames.last().unwrap();
    let from = &last.rows[last.rows.len() - 5].key;
    let mut it = db.iter(IterOptions::default()).unwrap();
    it.seek(from).unwrap();
    for _ in 1..10 {
        it.next().unwrap();
    }
    let reads = io.take_log();
    println!("ten rows: {} reads, {} pages", reads.len(), pages(&reads));
    assert!(reads.len() == 2 && pages(&reads) <= 1 + 2, "{reads:?}");
}
