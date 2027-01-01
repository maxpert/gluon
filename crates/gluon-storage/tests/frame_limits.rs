//! Rows and values at the limits of a frame.

mod frame_util;

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::error::{Error, Result};
use gluon_storage::key::{Kind, MAX_KEY_LEN, MAX_SEQ};
use gluon_storage::table::{Got, Reader, Table, TableBuilder, ValueSource};
use gluon_storage::table_base::sink::MemSink;

fn long_key(i: u64) -> Vec<u8> {
    let mut k = noise(9, MAX_KEY_LEN - 8);
    k.extend_from_slice(&i.to_be_bytes());
    k
}

#[test]
fn the_longest_keys() {
    // With a common prefix, and without one.
    let one: Vec<Row> = (0..60)
        .map(|i| row(long_key(i), 5, text(i, 100 + 50 * i as usize)))
        .collect();
    let mut other: Vec<Row> = (0..300)
        .map(|i| row(noise(i + 1, MAX_KEY_LEN), i, noise(i, 14 * i as usize)))
        .collect();
    other.sort_by(|a, b| a.key.cmp(&b.key));
    for rows in [one, other] {
        for codec in [Codec::None, Codec::Simdlz] {
            let b = build(&rows, codec, None);
            frames_of(&b, &rows);
            let (t, _) = open(&b);
            check_all(&t, &rows);
        }
    }
}

#[test]
fn a_short_value_that_fits_no_frame_lies_behind_it() {
    let rows = [
        row("a", 1, noise(1, 4096)),
        row("b", 2, "small"),
        row("c", 3, text(1, 4096)),
        row(long_key(1), 4, noise(2, 2700)),
        row(long_key(2), 5, noise(3, 4096)),
    ];
    let mut rows = rows.to_vec();
    rows.sort_by(|a, b| a.key.cmp(&b.key));
    let b = build(&rows, Codec::Simdlz, None);
    // "a", and one of the two under a long key; 2,700 bytes fit.
    assert_eq!(b.meta.footer.end_values, 2);
    frames_of(&b, &rows);
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn every_length_around_the_limits() {
    for codec in [Codec::None, Codec::Simdlz] {
        for noisy in [false, true] {
            let mut rows = vec![row("", 9, "the empty key"), tomb("", 4)];
            let lens = (0..70).chain(3700..3800).chain(4000..4110);
            let edges = [16383, 16384, 16385, 32768, 65535, 65536, 65537, 1 << 20];
            for (i, len) in lens.chain(edges).chain([(1 << 20) + 1]).enumerate() {
                let v = if noisy {
                    noise(i as u64, len)
                } else {
                    text(i as u64, len)
                };
                rows.push(row(format!("key{i:05}"), i as u64, v));
            }
            let b = build(&rows, codec, None);
            frames_of(&b, &rows);
            let (t, _) = open(&b);
            check_all(&t, &rows);
        }
    }
}

#[test]
fn a_frame_takes_255_rows() {
    let rows: Vec<Row> = (0..1000)
        .map(|i| row(format!("{i:04}"), 7, if i % 2 == 0 { "x" } else { "" }))
        .collect();
    let b = build(&rows, Codec::Simdlz, None);
    let n: Vec<usize> = frames_of(&b, &rows).iter().map(|f| f.rows.len()).collect();
    assert_eq!(n, [255, 255, 255, 235]);
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn rows_without_bytes_in_front_between_and_alone() {
    let empty = |i: u64| {
        let key = format!("key{i:03}");
        if i.is_multiple_of(2) {
            tomb(&key, 9)
        } else {
            row(&key, 9, "")
        }
    };
    let mut rows: Vec<Row> = (0..400).map(empty).collect();
    let b = build(&rows, Codec::Simdlz, None);
    let frames = frames_of(&b, &rows);
    assert!(frames.iter().all(|f| f.blocks.is_empty()));
    for (i, len) in [(3, 10), (6, 5000), (7, 20), (300, 3000), (399, 20_000)] {
        rows[i] = row(format!("key{i:03}"), 9, noise(1, len));
    }
    let b = build(&rows, Codec::Simdlz, None);
    let first = &frames_of(&b, &rows)[0];
    // Rows 0 to 2 are in no block of their own; row 6 ends the frame.
    assert_eq!((first.blocks[0].0, first.rows.len()), (3, 7));
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn versions_of_one_key_over_frames() {
    let mut rows = vec![row("a", 3, "before")];
    for i in (0..900u64).rev() {
        rows.push(match i % 9 {
            0 => tomb("k", 10 + i),
            1 => row("k", 10 + i, noise(i, 6000)),
            _ => row("k", 10 + i, text(i, 50)),
        });
    }
    rows.push(row("z", 4, "after"));
    let b = build(&rows, Codec::Simdlz, None);
    let frames = frames_of(&b, &rows);
    assert!(frames.len() >= 4, "{} frames", frames.len());
    let whole = |f: &&Frame| f.rows.iter().all(|r| r.key == b"k");
    assert!(
        frames.iter().filter(whole).count() >= 3,
        "a key over frames"
    );
    let ends = frames.iter().filter_map(|f| Some((f, f.value.as_ref()?)));
    for (f, v) in ends {
        let before = f.rows.iter().rev().nth(1);
        assert_eq!(v.same_key, before.is_some_and(|r| r.key == b"k"));
    }
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

/// 64 MiB made as they are read.
#[derive(Debug)]
struct Made(usize);

fn made(at: usize) -> u8 {
    // 16 KiB that pack, 16 KiB that do not.
    let x = (at as u64 / 8).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    if at >> 14 & 1 == 0 {
        (at >> 14) as u8
    } else {
        (x ^ x >> 29).to_be_bytes()[at % 8]
    }
}

impl ValueSource for Made {
    fn len(&self) -> usize {
        self.0
    }
    fn read_at(&self, at: usize, out: &mut [u8]) -> Result<()> {
        for (i, b) in out.iter_mut().enumerate() {
            *b = made(at + i);
        }
        Ok(())
    }
}

/// A value whose reads fail from byte `.0` on.
#[derive(Debug)]
struct Broken(usize);

impl ValueSource for Broken {
    fn len(&self) -> usize {
        100_000
    }
    fn read_at(&self, at: usize, _: &mut [u8]) -> Result<()> {
        if at < self.0 {
            return Ok(());
        }
        Err(Error::InvalidArgument("broken".into()))
    }
}

#[test]
fn what_the_builder_refuses() {
    let new = || TableBuilder::new(MemSink::default(), options(Codec::Simdlz), ID, None);
    let mut b = new();
    b.add(b"b", 5, Kind::Value, b"v").unwrap();
    for (key, seq, kind, value) in [
        (&b"a"[..], 9, Kind::Value, &b""[..]),
        (b"b", 5, Kind::Value, b""),
        (b"b", 6, Kind::Value, b""),
        (b"c", 1, Kind::Tombstone, b"x"),
        (b"c", 1 << 60, Kind::Value, b""),
        (&[b'c'; MAX_KEY_LEN + 1], 1, Kind::Value, b""),
    ] {
        assert!(b.add(key, seq, kind, value).is_err(), "{key:?} {seq}");
    }
    // A refused row changes nothing.
    b.add(b"b", 4, Kind::Tombstone, b"").unwrap();
    let (_, meta) = b.finish().unwrap();
    assert_eq!((meta.footer.entries, meta.footer.distinct_keys), (2, 1));

    // A row that was begun and failed ends the build.
    for from in [0, 40_000] {
        let mut b = new();
        b.add(b"a", 5, Kind::Value, b"v").unwrap();
        assert!(b.add_source(b"b", 5, Box::new(Broken(from))).is_err());
        assert!(matches!(
            b.add(b"c", 5, Kind::Value, b""),
            Err(Error::Poisoned)
        ));
        assert!(matches!(b.finish(), Err(Error::Poisoned)));
    }
    assert!(new().finish().is_err(), "no rows");
}

#[test]
fn a_value_of_64_mib() {
    let len = 64 << 20;
    for codec in [Codec::None, Codec::Simdlz] {
        let mut b = TableBuilder::new(MemSink::default(), options(codec), ID, None);
        b.add(b"a", 1, Kind::Value, b"small").unwrap();
        b.add_source(b"big", 2, Box::new(Made(len))).unwrap();
        b.add(b"c", 3, Kind::Value, b"small too").unwrap();
        assert!(b.add_source(b"d", 4, Box::new(Made(len + 1))).is_err());
        let (sink, meta) = b.finish().unwrap();
        assert_eq!(meta.footer.end_raw_bytes, len as u64);
        let b = Built {
            pages: sink.pages,
            meta,
        };
        let frames = decode(&b);
        let n: Vec<usize> = frames.iter().map(|f| f.rows.len()).collect();
        assert_eq!(n, [2, 1]);
        let big = frames[0].rows[1].value.as_ref().unwrap();
        assert_eq!(big.len(), len);
        assert!(big.iter().enumerate().all(|(i, &b)| b == made(i)));
        drop(frames);
        let mem = Mem::new(&b.pages);
        let t = Table::open(mem, b.meta.pages, &ID).unwrap();
        let (mut r, mut out) = (Reader::default(), Vec::new());
        let whole = Got::Value { seq: 2, len };
        assert_eq!(t.get(b"big", 9, &mut r, &mut out).unwrap(), whole);
        assert_eq!(out.len(), len);
        assert!(out.iter().enumerate().all(|(i, &b)| b == made(i)));
        for part in [0..1, len - 1..len, 16383..16385, 40_000_000..41_000_000] {
            let got = t.get_part(b"big", 9, part.clone(), &mut r, &mut out);
            assert_eq!(got.unwrap(), whole);
            assert_eq!(out.len(), part.len());
            assert!(part.zip(&out).all(|(i, &b)| b == made(i)));
        }
        let got = t.get(b"c", 9, &mut r, &mut out).unwrap();
        assert_eq!(
            (got, &out[..]),
            (Got::Value { seq: 3, len: 9 }, &b"small too"[..])
        );
    }
}

#[test]
fn a_frame_ends_behind_a_value_above_512_kib() {
    const MIB: usize = 1 << 20;
    let rows = [
        row("a", 9, "small"),
        row("b", 9, text(1, MIB + 1)),
        // The next version of the key of a long value is in the next frame.
        row("b", 5, text(2, 300)),
        row("b", 4, noise(3, 2 * MIB)),
        tomb("b", 3),
        row("c", 9, text(4, MIB)),
        row("d", 9, "in the frame of c"),
        row("e", 9, noise(5, 5000)),
        row("f", 9, text(6, 3 * MIB)),
        row("g", 9, text(7, 2 * MIB)),
    ];
    let bytes = build(&rows, Codec::Simdlz, None);
    for threads in [1, 4] {
        let mut b = TableBuilder::with_threads(
            MemSink::default(),
            options(Codec::Simdlz),
            ID,
            None,
            threads,
            gluon_simd::kernels(),
        )
        .unwrap();
        for x in &rows {
            match x.value.clone() {
                Some(v) => b.add_source(&x.key, x.seq, Box::new(v)).unwrap(),
                None => b.add(&x.key, x.seq, Kind::Tombstone, b"").unwrap(),
            }
        }
        let (sink, meta) = b.finish().unwrap();
        assert_eq!(meta, bytes.meta);
        assert!(sink.pages == bytes.pages, "{threads} encoders: other bytes");
    }
    // a b | b b | b c | d e | f | g: a stream ends its lot too.
    let frames = frames_of(&bytes, &rows);
    let n: Vec<usize> = frames.iter().map(|f| f.rows.len()).collect();
    assert_eq!(n, [2, 2, 2, 2, 1, 1], "rows");
    let same: Vec<bool> = frames
        .iter()
        .map(|f| f.value.as_ref().unwrap().same_key)
        .collect();
    assert_eq!(same, [false, true, false, false, false, false]);
    let (t, _) = open(&bytes);
    check_all(&t, &rows);
}

#[test]
fn no_encoders_are_refused() {
    let b = TableBuilder::with_threads(
        MemSink::default(),
        options(Codec::Simdlz),
        ID,
        None,
        0,
        gluon_simd::kernels(),
    );
    assert!(matches!(b, Err(Error::InvalidArgument(_))));
}

#[test]
fn a_frame_reaches_16_blocks() {
    // Each value is a block, and packs to a few bytes.
    let rows: Vec<Row> = (0..40u8)
        .map(|i| row(format!("k{i:02}"), 1, vec![i; 4096]))
        .collect();
    let b = build(&rows, Codec::Simdlz, None);
    let frames = frames_of(&b, &rows);
    let blocks: Vec<usize> = frames.iter().map(|f| f.blocks.len()).collect();
    assert_eq!(blocks, [16, 16, 8]);
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn sequence_numbers_of_2_to_7_bytes() {
    // The largest distance in a frame takes 2, 3, 4, 5, 7 and 7 bytes.
    let far = [
        (0xFFFF, 2),
        (0x1_0000, 3),
        (0xFFFF_FFFF, 4),
        (0x1_0000_0000, 5),
        (MAX_SEQ - 1, 7),
        (MAX_SEQ, 7),
    ];
    for (distance, width) in far {
        for low in [0, MAX_SEQ - distance] {
            let mut rows = Vec::new();
            for i in 0..100u64 {
                let key = format!("key{i:03}");
                let mid = low + distance / 100 * i;
                rows.push(row(&key, low + distance, format!("new {i}")));
                if i % 3 == 0 && i > 0 {
                    rows.push(tomb(&key, mid));
                }
                rows.push(row(&key, low, noise(i, if i == 50 { 5000 } else { 3 })));
            }
            let b = build(&rows, Codec::Simdlz, None);
            let first = &frames_of(&b, &rows)[0];
            assert_eq!(first.key_block[8], width, "{distance:#x}");
            assert_eq!(b.meta.footer.max_seq, low + distance);
            let (t, _) = open(&b);
            check_all(&t, &rows);
        }
    }
}
