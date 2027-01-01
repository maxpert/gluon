//! What reads of tables hold, and what a store keeps for them.

#[path = "frame_util/alloc.rs"]
mod alloc;
mod frame_store_util;

use frame_store_util::format::*;
use gluon_storage::compress::{Codec, WriteMode};
use gluon_storage::key::Kind;
use gluon_storage::table::{Reader, TableBuilder};

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

fn key(i: u64) -> Vec<u8> {
    format!("user{i:012}").into_bytes()
}

/// `n` rows with values of `len(i)` bytes, as pages.
fn table(n: u64, len: impl Fn(u64) -> usize) -> Built {
    let mut b = TableBuilder::new(Default::default(), options(Codec::Simdlz), ID, None);
    for i in 0..n {
        b.add(&key(i), n + i, Kind::Value, &text(i * 9, len(i)))
            .unwrap();
    }
    let (sink, meta): (gluon_storage::table_base::sink::MemSink, _) = b.finish().unwrap();
    Built {
        pages: sink.pages,
        meta,
    }
}

#[test]
fn a_read_holds_no_more_than_its_pages_and_a_block() {
    let b = table(400, |i| if i % 50 == 0 { 3 << 20 } else { 300 });
    let (t, _) = open(&b);
    let out = Vec::with_capacity((3 << 20) + 256);
    let (_, largest, peak) = alloc::measure(|| {
        let (mut r, mut out) = (Reader::default(), out);
        for i in 0..400 {
            t.get(&key(i), 1 << 40, &mut r, &mut out).unwrap();
            t.get_part(&key(i), 1 << 40, 100..200, &mut r, &mut out)
                .unwrap();
        }
        out
    });
    println!("get: largest request {largest}, peak {peak}");
    assert!(peak <= (1 << 20) + (64 << 10), "{peak}");
}

// ───────────────────────────── in a store ─────────────────────────────

/// The most bytes a cached row of 300 is charged. The goal is 345, which a charge that
/// left out the allocator's rounding met. macOS gives 5,120 bytes for an entry that
/// asks for 4,352, and the entry is charged 38 more for the cache's tables: 806 bytes
/// for about 11.75 rows, 69 a row. Elsewhere only the tables are new.
const ROW: f64 = if cfg!(target_os = "macos") {
    414.
} else {
    346.
};

/// A cached row of 300 bytes takes its unpacked bytes, its columns and its share
/// of one entry: nothing packed beside them, and no page of its frame. Every byte of an entry is charged, and a cache that is too small
/// for all rows never passes its size.
#[test]
fn a_cached_block_holds_its_rows_once() {
    use frame_store_util::{Store, key, value};
    let n = 20_000u64;
    for size in [16u64 << 20, 2 << 20] {
        let s = Store::new(size);
        for i in 0..n {
            s.db.put(&key(2 * i), &value(2 * i + 1, 300)).unwrap();
        }
        let s = s.settle();
        let mut most = 0;
        let (_, _, peak) = alloc::measure(|| {
            for i in 0..n {
                // Up and down, so that some reads hit the small cache.
                let i = if i % 3 == 2 { i / 2 } else { i };
                assert_eq!(s.db.get(&key(2 * i)).unwrap().unwrap().len(), 300);
                most = most.max(s.db.cache_usage());
            }
        });
        let used = s.db.cache_usage();
        println!("cache of {size}: {used} used, {most} at most, {peak} allocated at most");
        assert!(most <= size, "{most} of {size}");
        if size == 16 << 20 {
            let row = used as f64 / n as f64;
            println!("{row:.0} bytes a row");
            assert!(row <= ROW, "{row}");
        } else {
            assert!(used > size * 8 / 10, "{used} of {size}");
        }
        // The entries, one buffer to unpack in, a slab of page frames, the table.
        assert!(peak as u64 <= most + (3 << 20), "{peak} for {most}");
    }
}

/// What a cached row of 300 bytes costs, however well it packs: its key and value are
/// 316 bytes, and the entry of its block adds its columns, a head and what the
/// allocator rounds up by, shared by 10 to 13 rows ([`ROW`]).
#[test]
fn a_cached_small_row() {
    use frame_store_util::{Store, key, value};
    let n = 15_000;
    for name in ["packs", "half packs", "does not pack"] {
        let row = {
            let mut o = frame_store_util::options(16 << 20);
            // The rows are packed without a dictionary: with one other rows share an
            // entry, and `ROW` counts these. This budget has no room for one.
            (o.l0_compaction_trigger, o.l0_stop_trigger) = (4, 20);
            o.memory_budget = 260 << 20;
            let s = Store::with(o);
            assert_eq!(s.db.compression_mode(), WriteMode::NoDictionary, "fixture");
            for i in 0..n {
                // Values of odd numbers pack.
                let v = match name {
                    "packs" => 2 * i + 1,
                    "half packs" => i,
                    _ => 2 * i,
                };
                s.db.put(&key(2 * i), &value(v, 300)).unwrap();
            }
            let s = s.settle();
            let before = s.db.cache_usage();
            let read = || {
                for i in 0..n {
                    assert_eq!(s.db.get(&key(2 * i)).unwrap().unwrap().len(), 300);
                }
            };
            read();
            s.reads();
            read();
            assert_eq!(s.reads(), [], "{name}: all of it is cached");
            let rows = n as f64 / s.db.cache_entries() as f64;
            println!("{name}: {rows:.2} rows an entry");
            (s.db.cache_usage() - before) as f64 / n as f64
        };
        println!("300 B, {name}: {row:.1} bytes a row");
        assert!(row <= ROW, "{name}: {row}");
    }
}

/// What a store holds for its tables, all of it charged.
#[test]
fn a_store_charges_its_tables_and_its_buffers() {
    use frame_store_util::{Store, fill, key};
    let live = |s: &Store| s.db.memory_usage().metadata.live;
    let s = Store::new(0);
    let empty = live(&s);
    let n = 100_000;
    fill(&s, 0..n, |_| 300);
    let s = s.settle();
    s.db.get(&key(0)).unwrap();
    let row = (live(&s) - empty) as f64 / n as f64;
    println!("{row:.2} bytes a row of 300 B");
    // 4 a row, and what does not grow: the dictionary and the buffers.
    assert!(row * n as f64 <= (4 * n + (400 << 10)) as f64, "{row}");

    // The buffer of a long value is not kept, and not kept charged.
    let s = Store::new(0);
    fill(&s, 0..1, |_| 3 << 20);
    let s = s.settle();
    let before = live(&s);
    let (v, _, peak) = alloc::measure(|| s.db.get(&key(0)).unwrap().unwrap());
    assert_eq!(v.len(), 3 << 20);
    let after = live(&s);
    println!(
        "a value of 3 MiB: {peak} held at most, {} charged after",
        after - before
    );
    // The value itself, and one step of 1 MiB.
    assert!(peak <= v.len() * 2 + (1 << 20) + (256 << 10), "{peak}");
    assert!(after - before < 400 << 10, "{before} then {after}");
}

/// A hit allocates the value it returns and nothing else.
#[test]
fn a_hit_allocates_only_its_value() {
    use frame_store_util::{Store, key, value};
    let s = Store::new(8 << 20);
    for (i, len) in [(1, 300), (2, 300), (3, 9_000), (5, 60_000)] {
        s.db.put(&key(i), &value(i, len)).unwrap();
    }
    s.db.flush().unwrap();
    let mut part = Vec::with_capacity(4_096);
    for (i, len) in [(1, 300), (2, 300), (3, 9_000), (5, 60_000)] {
        for _ in 0..2 {
            s.db.get(&key(i)).unwrap();
        }
        let k = key(i);
        let (v, largest, peak) = alloc::measure(|| s.db.get(&k).unwrap().unwrap());
        assert_eq!(v.len(), len);
        assert!(
            peak <= len + 256 && largest <= len + 256,
            "{len}: {peak}, {largest}"
        );
        let get = || s.db.get_part(&k, 100, 200, &mut part).unwrap();
        let (_, _, peak) = alloc::measure(get);
        assert_eq!(peak, 0, "a part of {len}");
    }
}

/// Reading one end value takes room for the value and for the pages of one read,
/// not twice its length.
#[test]
fn an_end_value_takes_its_length_once() {
    use frame_store_util::{Store, fill, key};
    use gluon_storage::IterOptions;
    use gluon_storage::db::RangeBuf;
    // What the unpacker needs behind a value, and a key.
    const ROOM: usize = 256;
    let mut wrong = Vec::new();
    for len in [100_000, 1_000_000, 8_000_000] {
        // Values of odd rows pack.
        for row in [3, 4] {
            let s = Store::new(0);
            fill(&s, 0..8, |i| if i == row { len } else { 100 });
            let s = s.settle();
            let k = key(2 * row);
            // The table and the store's buffers.
            s.db.get(&key(0)).unwrap();
            let live = || s.db.memory_usage().metadata.live as isize;
            let mut check = |what: &str, largest: usize, more: Option<usize>| {
                // None if the value came with its frame.
                let read = s.reads().iter().map(|r| r.end - r.start).max();
                let read = read.unwrap_or(0) as usize * PAGE;
                println!("{len} B, row {row}, {what}: largest request {largest}, read {read}");
                let too_much = more.is_some_and(|m| m > len + ROOM + read + (16 << 10));
                if largest > (len + ROOM).max(read + PAGE) || too_much {
                    wrong.push((len, row, what.to_string(), largest, more));
                }
            };
            for back in [false, true] {
                s.reads();
                let (charge, heap) = (live(), alloc::held());
                let mut it = s.db.iter(IterOptions::default()).unwrap();
                if back {
                    it.seek_for_prev(&k).unwrap();
                } else {
                    it.seek(&k).unwrap();
                }
                s.reads();
                let (n, largest, peak) = alloc::measure(|| it.value().unwrap().len());
                assert_eq!(n, len);
                let (held, charged) = (alloc::held() - heap, live() - charge);
                println!("peak {peak}, held {held}, charged {charged}");
                assert!(held <= charged + 4_096, "{held} for {charged}");
                let what = if back { "in reverse" } else { "forward" };
                check(what, largest, Some(peak));
            }
            let (n, largest, peak) = alloc::measure(|| s.db.get(&k).unwrap().unwrap().len());
            assert_eq!(n, len);
            check("get", largest, Some(peak));
            let mut out = Vec::new();
            let part = || s.db.get_part(&k, 0, len, &mut out).unwrap();
            let (_, largest, peak) = alloc::measure(part);
            check("get_part", largest, Some(peak));
            let (v, largest, _) = alloc::measure(|| s.db.multi_get(&[&k]).unwrap());
            assert_eq!(v[0].as_ref().unwrap().len(), len);
            check("multi_get", largest, None);
            let (v, largest, _) = alloc::measure(|| s.db.scan(&k, None, 1).unwrap());
            assert_eq!(v[0].1.len(), len);
            check("scan", largest, None);
            let mut rows = RangeBuf::new();
            let scan = || s.db.scan_into(&k, None, 1, &mut rows).unwrap();
            let (_, largest, _) = alloc::measure(scan);
            check("scan_into, one row", largest, None);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// The same if the cache has only a part of the value.
#[test]
fn a_value_cached_in_part_takes_its_length_once() {
    use frame_store_util::{Store, fill, key};
    let s = Store::new(8 << 20);
    let len = 60_000;
    fill(&s, 0..4, |i| if i == 3 { len } else { 100 });
    let s = s.settle();
    let mut part = Vec::new();
    s.db.get_part(&key(6), 0, 100, &mut part).unwrap();
    s.reads();
    let (v, largest, _) = alloc::measure(|| s.db.get(&key(6)).unwrap().unwrap());
    assert_eq!((v.len(), s.reads().len()), (len, 1));
    println!("largest request {largest}");
    assert!(largest <= len + 256, "{largest}");
}
