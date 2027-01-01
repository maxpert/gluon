//! What an open table and its builder hold.

#[path = "frame_util/alloc.rs"]
mod alloc;
mod frame_util;

use std::sync::{Arc, Mutex};

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::error::Result;
use gluon_storage::key::Kind;
use gluon_storage::page::PageBuf;
use gluon_storage::table::{Table, TableBuilder, TableOptions, ValueSource};
use gluon_storage::table_base::sink::{BuildCharge, PageSink};

#[global_allocator]
static GLOBAL: alloc::Counting = alloc::Counting;

/// A sink that keeps nothing but the number of pages.
#[derive(Debug, Default)]
struct Count(usize);

impl PageSink for Count {
    fn append(&mut self, _: &PageBuf) -> Result<()> {
        self.0 += 1;
        Ok(())
    }
    fn finish(&mut self) -> Result<()> {
        Ok(())
    }
}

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

/// Opens `b`, checks that `resident_bytes` is what it holds, and returns it.
fn resident(b: &Built) -> usize {
    let mem = Mem::new(&b.pages);
    let before = Arc::strong_count(&mem);
    let (t, largest, peak) =
        alloc::measure(|| Table::open(mem.clone(), b.meta.pages, &ID).unwrap());
    assert_eq!(Arc::strong_count(&mem), before + 1);
    let says = t.resident_bytes();
    let (_, _, held) = alloc::measure(|| drop(t));
    assert_eq!(held, 0);
    println!("resident {says}, peak of open {peak}, largest request {largest}");
    // While it opens: at most 64 pages of the note and small things more.
    assert!(peak <= says + 64 * PAGE + 64 * 1024, "{peak} for {says}");
    says
}

#[test]
fn a_table_of_small_rows_holds_4_bytes_a_row() {
    let n = 200_000;
    let b = table(n, |_| 300);
    let got = resident(&b);
    println!(
        "{} pages, {:.2} bytes a row",
        b.pages.len(),
        got as f64 / n as f64
    );
    // 4 MB for 1M rows.
    assert!(got <= 4 * n as usize, "{got}");
}

#[test]
fn a_table_of_values_of_8_kib_holds_26_bytes_a_value() {
    let n = 20_000;
    let b = table(n, |_| 8192);
    let got = resident(&b);
    println!(
        "{} pages, {:.2} bytes a value",
        b.pages.len(),
        got as f64 / n as f64
    );
    // A frame starts in nearly every page here, since at most one end value lies in
    // one: 45 bytes in the index and 13 in the note for each, and the filter.
    assert!(got <= 26 * n as usize, "{got}");
}

#[derive(Debug)]
struct Charge(Arc<Mutex<(u64, u64)>>);

impl BuildCharge for Charge {
    fn set(&mut self, bytes: u64) {
        let mut c = self.0.lock().unwrap();
        *c = (bytes, c.1.max(bytes));
    }
}

#[test]
fn the_builder_says_what_it_holds_and_lets_go() {
    let seen = Arc::new(Mutex::new((0, 0)));
    let n = 60_000;
    let values: Vec<Vec<u8>> = (0..64).map(|i| text(i * 77, 9000)).collect();
    let (pages, _, peak) = alloc::measure(|| {
        let mut b = TableBuilder::new(Count::default(), options(Codec::Simdlz), ID, None)
            .charged(Box::new(Charge(seen.clone())));
        for i in 0..n {
            let v = &values[i as usize % 64];
            let v = if i % 10 == 0 { v } else { &v[..300] };
            b.add(&key(i), n + i, Kind::Value, v).unwrap();
        }
        b.finish().unwrap().0.0
    });
    let (now, most) = *seen.lock().unwrap();
    println!("{pages} pages; the builder said {most} at most, held {peak}");
    assert_eq!(now, 0);
    assert!(pages * PAGE > 4 * peak, "the builder holds the table");
    assert!(peak < 6 << 20, "{peak}");
    assert!(
        peak as u64 <= most + (256 << 10),
        "{peak} held, {most} said"
    );
}

/// What a build held at most and what it said at most, with `threads`
/// encoders; 0: none.
fn held(
    threads: usize,
    options: TableOptions,
    fill: impl FnOnce(&mut TableBuilder<Count>),
) -> (usize, usize) {
    let seen = Arc::new(Mutex::new((0, 0)));
    let (_, _, peak) = alloc::measure(|| {
        let b = match threads {
            0 => TableBuilder::new(Count::default(), options, ID, None),
            n => {
                let k = gluon_simd::kernels();
                TableBuilder::with_threads(Count::default(), options, ID, None, n, k).unwrap()
            }
        };
        let mut b = b.charged(Box::new(Charge(seen.clone())));
        fill(&mut b);
        b.finish().unwrap().0.0
    });
    let (now, most) = *seen.lock().unwrap();
    assert_eq!(now, 0);
    (peak, most as usize)
}

/// What the caller's thread asks for at most, besides what grows with the table:
/// the rows of the lots, and a run of pages.
fn fixed(threads: usize) -> usize {
    (threads.max(1) * 5 + 6) << 18
}

/// Builds tables of `few` and of `4 * few` rows. `each`: the bytes a row may
/// leave for the index and the filter.
fn does_not_grow(name: &str, few: u64, each: usize, add: impl Fn(&mut TableBuilder<Count>, u64)) {
    let mut wrong = Vec::new();
    for threads in [0, 1, 4] {
        for n in [few, 4 * few] {
            let (peak, said) = held(threads, options(Codec::Simdlz), |b| {
                (0..n).for_each(|i| add(b, i));
            });
            println!("{name}, {threads} encoders, {n} rows: held {peak}, said {said}");
            let most = fixed(threads) + n as usize * each;
            if peak > most || peak > said + (256 << 10) {
                wrong.push((threads, n, peak, most, said));
            }
        }
    }
    assert!(wrong.is_empty(), "{name}: {wrong:?}");
}

#[test]
fn rows_without_bytes_hold_no_queue() {
    let first = text(1, 100);
    let after_one = |kind: Kind| {
        let first = &first;
        move |b: &mut TableBuilder<Count>, i: u64| {
            let (kind, v) = if i == 0 {
                (Kind::Value, &first[..])
            } else {
                (kind, &b""[..])
            };
            b.add(&key(i), i, kind, v).unwrap();
        }
    };
    does_not_grow("tombstones", 50_000, 12, after_one(Kind::Tombstone));
    does_not_grow("empty values", 50_000, 12, after_one(Kind::Value));
    does_not_grow("values of 1 byte", 50_000, 12, |b, i| {
        b.add(&key(i), i, Kind::Value, b"x").unwrap();
    });
}

#[test]
fn long_keys_hold_no_queue() {
    let long = |i: u64| {
        let mut k = vec![b'k'; 1008];
        k.extend_from_slice(&key(i));
        k
    };
    does_not_grow("keys of 1 KiB", 8_000, 40, |b, i| {
        b.add(&long(i), i, Kind::Value, b"x").unwrap();
    });
    does_not_grow("tombstones of 1 KiB", 8_000, 40, |b, i| {
        let kind = if i == 0 { Kind::Value } else { Kind::Tombstone };
        let v: &[u8] = if i == 0 { &[7; 100] } else { b"" };
        b.add(&long(i), i, kind, v).unwrap();
    });
}

/// A value that lies outside the builder.
#[derive(Debug)]
struct Far(Arc<Vec<u8>>);

impl ValueSource for Far {
    fn len(&self) -> usize {
        self.0.len()
    }
    fn read_at(&self, at: usize, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(&self.0[at..at + out.len()]);
        Ok(())
    }
}

#[test]
fn long_values_are_held_one_at_a_time() {
    let v = Arc::new(text(1, 2 << 20));
    let mut wrong = Vec::new();
    for threads in [0, 1, 4] {
        for (source, one) in [(false, v.len()), (true, 0)] {
            for n in [8, 16] {
                let (peak, said) = held(threads, options(Codec::Simdlz), |b| {
                    for i in 0..n {
                        if source {
                            b.add_source(&key(i), i, Box::new(Far(v.clone()))).unwrap();
                        } else {
                            b.add(&key(i), i, Kind::Value, &v).unwrap();
                        }
                    }
                });
                println!(
                    "{n} values of 2 MiB, {threads} encoders, as a source {source}: \
                     held {peak}, said {said}"
                );
                if peak > fixed(threads) + one || peak > said + (256 << 10) {
                    wrong.push((threads, source, n, peak, said));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// The lots with their frames stay within the bound that the budget knows, for rows
/// that do not pack and leave much of their pages free.
#[test]
fn the_builder_stays_within_its_bound() {
    let bounds = [
        (1, 4_204_919),
        (2, 4_803_235),
        (4, 7_023_867),
        (8, 11_514_283),
    ];
    let mut wrong = Vec::new();
    for len in [1, 300, 2_100, 5_000, 20_000, 500_000] {
        let v = noise(1, len);
        let n = (6 << 20) / (len as u64 + 60);
        for (threads, bound) in bounds {
            for codec in [Codec::None, Codec::Simdlz] {
                let (_, said) = held(threads, options(codec), |b| {
                    (0..n).for_each(|i| b.add(&key(i), i, Kind::Value, &v).unwrap());
                });
                // The filter and the index entries, in lists that double.
                let most = bound + n as usize * if len == 1 { 12 } else { 90 };
                println!("{len} bytes, {threads} encoders: said {said} of {most}");
                if said > most {
                    wrong.push((len, threads, codec, said, most));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

#[test]
fn finish_says_what_it_holds() {
    // A filter of 50 bytes a key: far more than all the rest.
    let options = TableOptions {
        filter_millibits_per_key: 400_000,
        ..options(Codec::Simdlz)
    };
    let (peak, said) = held(0, options, |b| {
        for i in 0..100_000 {
            b.add(&key(i), i, Kind::Value, b"value").unwrap();
        }
    });
    println!("a large filter: held {peak}, said {said}");
    assert!(peak > 5_000_000, "the filter was not measured: {peak}");
    assert!(peak <= said + (64 << 10), "{peak} held, {said} said");
}

/// The charge is what the builder holds, after every row, though most rows
/// report nothing.
#[test]
fn the_charge_is_exact_after_every_row() {
    #[derive(Debug)]
    struct Said(Arc<Mutex<(u64, usize)>>);
    impl BuildCharge for Said {
        fn set(&mut self, bytes: u64) {
            let mut c = self.0.lock().unwrap();
            *c = (bytes, c.1 + 1);
        }
    }
    let said = Arc::new(Mutex::new((0, 0)));
    let mut b = TableBuilder::new(Count::default(), options(Codec::Simdlz), ID, None)
        .charged(Box::new(Said(said.clone())));
    let n = 20_000;
    for i in 0..n {
        let len = match i % 1_000 {
            7 => 40_000,
            500 if i > 15_000 => (1 << 19) + 1,
            _ => 300,
        };
        b.add(&key(i), i, Kind::Value, &text(i, len)).unwrap();
        assert_eq!(said.lock().unwrap().0, b.buffered_bytes(), "row {i}");
    }
    let reports = said.lock().unwrap().1;
    println!("{reports} reports for {n} rows");
    assert!(reports < n as usize / 3, "{reports}");
}

/// Rows take no new buffers once the first lots are there.
#[test]
fn blocks_take_no_new_buffers() {
    let mut b = TableBuilder::new(Count::default(), options(Codec::Simdlz), ID, None);
    let values: Vec<Vec<u8>> = (0..64).map(|i| text(i * 77, 300)).collect();
    let keys: Vec<Vec<u8>> = (0..40_000).map(key).collect();
    let mut add = |from: u64, to: u64| {
        for i in from..to {
            let (k, v) = (&keys[i as usize], &values[i as usize % 64]);
            b.add(k, i, Kind::Value, v).unwrap();
        }
    };
    add(0, 20_000);
    let (_, requests) = alloc::count(|| add(20_000, 40_000));
    let blocks = 20_000 / 13;
    println!("{requests} requests for {blocks} blocks");
    assert!(requests < 6 * blocks, "{requests}");
}
