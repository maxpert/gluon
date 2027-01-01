//! Rows at the limits of the form of a frame: lengths of keys and values, sequence
//! numbers, rows without bytes, and the room behind an end value. Every table is
//! also read by the plain decoder of `frame_util`.

mod frame_store_util;

use frame_store_util::format::*;
use gluon_storage::IterOptions;
use gluon_storage::compress::Codec;
use gluon_storage::error::Error;
use gluon_storage::key::MAX_SEQ;
use gluon_storage::table::{Got, Reader};

/// Every version of every row, and the keys between them.
fn check(rows: &[Row]) -> Vec<Frame> {
    let b = build(rows, Codec::Simdlz, None);
    let frames = frames_of(&b, rows);
    let (t, _) = open(&b);
    check_all(&t, rows);
    let (mut r, mut out) = (Reader::default(), Vec::new());
    for x in rows {
        for key in [&x.key[..x.key.len() - 1], &[&x.key[..], b"\0"].concat()] {
            let got = t.get(key, MAX_SEQ, &mut r, &mut out).unwrap();
            assert_eq!((got, out.clone()), answer(rows, key, MAX_SEQ), "{key:?}");
        }
        let Some(v) = &x.value else { continue };
        for part in [4_000..4_200, 16_383..16_386, v.len().max(1) - 1..v.len()] {
            let got = t.get_part(&x.key, x.seq, part.clone(), &mut r, &mut out);
            let len = v.len();
            assert_eq!(got.unwrap(), Got::Value { seq: x.seq, len });
            assert!(out == cut(v, &part), "{part:?} of {len}");
        }
    }
    frames
}

#[test]
fn values_at_every_limit() {
    let lens = [
        0,
        1,
        4_095,
        4_096,
        4_097,
        0,
        16_384,
        16_385,
        0,
        0,
        524_288,
        524_289,
        1,
        64 << 20,
        0,
    ];
    for pack in [false, true] {
        let mut rows = Vec::new();
        for (i, len) in (0u64..).zip(lens) {
            // A delete in front of some, behind others.
            if i % 4 == 1 {
                rows.push(tomb(format!("k{i:03}a"), 7));
            }
            let v = if pack { text(i, len) } else { noise(i, len) };
            rows.push(row(format!("k{i:03}b"), 9, v));
            if i % 3 == 1 {
                rows.push(tomb(format!("k{i:03}c"), 7));
            }
        }
        check(&rows);
        // Each alone, and with nothing but deletes around it.
        for x in rows.iter().filter(|x| x.key.ends_with(b"b")).take(12) {
            let x = || row(&x.key, x.seq, x.value.clone().unwrap());
            check(&[x()]);
            check(&[tomb("a", 1), x(), tomb("z", 1)]);
        }
    }
    check(&[tomb("a", 1), tomb("b", 1)]);
}

/// 17 KB that pack to a few bytes end in the first page of their frame, and the next
/// frame starts on the page behind it.
#[test]
fn a_cut_value_that_ends_in_the_first_page() {
    let mut rows = vec![row("a", 1, vec![0; 17_000])];
    rows.extend((0..100).map(|i| row(format!("b{i:03}"), 1, text(i, 60))));
    let f = check(&rows);
    assert_eq!((f[0].rows.len(), f[0].end), (1, PAGE));
}

#[test]
fn keys_at_every_limit() {
    for rest in [1, 31, 32, 33, 34, 300, 1_021] {
        let key = |i: u64, n: usize| [&b"pre"[..], &noise(i, n)].concat();
        let mut rows: Vec<Row> = (0..60)
            .map(|i| {
                row(
                    key(i, rest - (i as usize % 3).min(rest - 1)),
                    i,
                    text(i, 30),
                )
            })
            .collect();
        // Keys that are others and zero bytes, and keys that differ in the last byte.
        for i in 0..6 {
            let k = key(100 + i, rest - rest.min(3) / 3);
            rows.push(row(&k, 5, "short"));
            for zeros in 1..=2 {
                if k.len() + zeros <= 1_024 {
                    rows.push(row([&k[..], &[0; 2][..zeros]].concat(), 5, "zeros"));
                }
            }
        }
        rows.sort_by(|a, b| a.key.cmp(&b.key));
        rows.dedup_by(|a, b| a.key == b.key);
        assert!(rest < 1_000 || rows.iter().any(|r| r.key.len() == 1_024));
        check(&rows);
    }
}

#[test]
fn versions_far_apart_and_across_frames() {
    let mut rows = vec![row("a", 3, "x")];
    // From the largest sequence number to 0, over several frames; every fifth a
    // delete, some of the others end values.
    let step = MAX_SEQ / 400;
    for i in 0..400 {
        let seq = MAX_SEQ - i * step;
        rows.push(match i % 5 {
            4 => tomb("key", seq),
            1 if i % 3 == 0 => row("key", seq, noise(i, 5_000)),
            _ => row("key", seq, text(i, 40)),
        });
    }
    rows.push(row("key", 0, "the oldest"));
    rows.push(row("z", MAX_SEQ, "y"));
    let f = check(&rows);
    let over = |w: &[Frame]| w[0].rows.last().unwrap().key == w[1].rows[0].key;
    assert!(f.windows(2).filter(|w| over(w)).count() > 10);
    check(&[row("k", MAX_SEQ, "new"), row("k", 0, "old")]);
}

/// A note that says other things than its frame: a right checksum does not help.
#[test]
fn a_note_that_disagrees_is_an_error() {
    let mut rows = vec![row("a", 1, "x"), row("b", 1, noise(1, 20_000))];
    rows.extend((0..100).map(|i| row(format!("c{i:03}"), 1, text(i, 60))));
    let good = build(&rows, Codec::Simdlz, None);
    let footer = good.pages.last().unwrap();
    let no = u32_at(footer, 0x64) - u32_at(footer, 0x40);
    // The first record: one byte for the frame, its place, its length.
    let mut opened = 0;
    for (at, what) in [(9, "its place"), (11, "its length")] {
        let mut pages = good.pages.clone();
        pages[no][at] ^= 1;
        reseal(&mut pages[no]);
        let mem = Mem::new(&pages);
        // The open may see it already.
        let Ok(t) = gluon_storage::table::Table::open(mem, good.meta.pages, &ID) else {
            println!("{what}: refused by the open");
            continue;
        };
        opened += 1;
        let (mut r, mut out) = (Reader::default(), Vec::new());
        for key in ["a", "b"] {
            let got = t.get(key.as_bytes(), 9, &mut r, &mut out);
            assert!(matches!(got, Err(Error::Corruption(_))), "{what}: {got:?}");
            assert!(out.is_empty());
        }
        t.get(b"c050", 9, &mut r, &mut out).unwrap();
        assert!(out == text(50, 60));
    }
    assert!(opened > 0, "no table with a wrong note was read");
}

/// A walk back stops at the frame that holds the lower bound, also with end values.
#[test]
fn a_reverse_range_stops_at_its_lower_bound() {
    use frame_store_util::{Store, fill, frames_of, key};
    for len in [100, 6_000] {
        let s = Store::new(0);
        fill(&s, 0..4_000, |i| if i % 10 == 0 { len } else { 100 });
        let s = s.settle();
        s.db.get(&key(0)).unwrap();
        s.reads();
        let f = frames_of(&s);
        let at = f.iter().position(|f| f.has(1_500)).unwrap();
        for lo in [f[at].first + 1, f[at].first + 2] {
            let (a, z) = (key(2 * lo), key(2 * 3_000));
            let o = IterOptions::default().lower_bound(&a).upper_bound(&z);
            let mut it = s.db.iter(o).unwrap();
            it.seek_to_last().unwrap();
            let mut n = 0;
            while it.valid() {
                n += 1;
                it.prev().unwrap();
            }
            assert_eq!(n, 3_000 - lo);
            let reads = s.reads();
            let first = reads.iter().map(|r| r.start).min().unwrap();
            assert_eq!(first, f[at].page, "{reads:?}");
        }
    }
}
