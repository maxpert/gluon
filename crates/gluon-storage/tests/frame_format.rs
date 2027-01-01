//! The bytes of a frame table: the fields of each part where the format says
//! they are, each kind of row, how full frames are, and digests of whole tables.

mod bless_util;
mod frame_util;

use frame_util::*;
use gluon_storage::compress::Codec;
use gluon_storage::range_del::FragListBuilder;
use gluon_storage::table::{Table, TableBuilder};
use gluon_storage::table_base::sink::MemSink;
use std::sync::Arc;

const PLAIN: u64 = 0xffd4_8a78_80e1_d488;
const PACKED: u64 = 0x1e85_1822_8133_b48b;
const WITH_DICT: u64 = 0x3d39_c4b8_5cb5_3ea2;

/// Every kind of row, in one frame.
fn each_kind() -> Vec<Row> {
    vec![
        row("key-a", 9, "one"),
        tomb("key-b", 12),
        row("key-b", 7, "two and more"),
        row("key-c", 8, ""),
        row("key-d", 11, noise(1, 5000)),
        row("key-d", 6, "small below a big one"),
        row("key-e", 5, noise(2, 4097)),
        row("key-f-long-suffix", 10, "end"),
    ]
}

/// Thousands of rows of all kinds and sizes.
fn mixed() -> Vec<Row> {
    let mut rows = Vec::new();
    for i in 0..3000u64 {
        let key = format!("user/{:08}/profile", i * 7);
        let seq = 10_000 + (i * 7919) % 5000;
        match i % 100 {
            3 => rows.push(tomb(&key, seq)),
            5 => rows.push(row(&key, seq, "")),
            17 => rows.push(row(&key, seq, text(i, 9_000 + 40 * i as usize))),
            41 => rows.push(row(&key, seq, noise(i, 5_000))),
            60 => {
                rows.push(row(&key, seq, text(i, 300)));
                rows.push(tomb(&key, seq - 1));
                rows.push(row(&key, seq - 2, noise(i, 200)));
            }
            _ => rows.push(row(&key, seq, text(i, 40 + (i as usize * 37) % 900))),
        }
    }
    rows
}

/// Three frames, byte for byte: one that ends with a value that passes its page,
/// one that starts behind that value and does the same, and one behind that.
#[test]
fn a_frame_has_its_fields_where_the_format_says() {
    let rows = each_kind();
    let b = build(&rows, Codec::None, None);
    let all = b.pages.as_flattened();
    let head = |at: usize, len: u16| {
        let page_end = (at / PAGE + 1) * PAGE;
        let seed = ID.seed() ^ (at / 16) as u64;
        let sum = xxhash_rust::xxh3::xxh3_64_with_seed(&all[at + 8..page_end], seed);
        assert_eq!(u64_at(all, at), sum);
        // The key block is not packed; no dictionary, no flags.
        let [a, z] = len.to_le_bytes();
        assert_eq!(all[at + 8..at + 16], [a, z, a, z, 0, 0, 0, 0]);
    };

    // Rows key-a, key-b twice, key-c and key-d: the prefix is "key-", and a rest
    // has 1 byte. 5 rows, 1 plane, a length takes 2 bytes, a sequence number 1.
    head(0, 59);
    let mut keys = vec![5, 1, 4, 0, 1, 0, 4, 2, 1, 0, 0, 0];
    keys.extend_from_slice(&7u64.to_le_bytes());
    keys.extend_from_slice(b"key-abbcd");
    keys.extend_from_slice(&[3, 0, 12, 0, 0x88, 0, 0, 0, 0, 0x13]);
    keys.extend_from_slice(&[2, 5, 0, 1, 4]);
    keys.extend_from_slice(&[0, 1, 2, 0, 0]);
    // The first block has 15 bytes; 5,000 = 0x1388 has its own.
    keys.extend_from_slice(&[15, 0, 0, 0, 0x88, 0, 0, 0, 0, 0x13]);
    assert_eq!(all[16..75], keys);
    assert_eq!(&all[75..90], b"onetwo and more");
    let sum = |key: &str, seq: u64, b: &[u8]| {
        let mut s = gluon_storage::key::key_hash(key.as_bytes())
            .to_le_bytes()
            .to_vec();
        s.extend_from_slice(&seq.to_le_bytes());
        s.extend_from_slice(&[0; 4]);
        let seed = xxhash_rust::xxh3::xxh3_64_with_seed(&s, ID.seed());
        xxhash_rust::xxh3::xxh3_64_with_seed(b, seed)
    };
    assert_eq!(all[98..5098], noise(1, 5000));
    assert_eq!(u64_at(all, 90), sum("key-d", 11, &all[98..5098]));
    assert_eq!(all[5098..5104], [0; 6]);

    // The next frame starts on the next 16 bytes: key-d and key-e.
    head(5104, 36);
    let mut keys = vec![2, 1, 4, 0, 1, 0, 0, 2, 1, 0, 0, 0];
    keys.extend_from_slice(&5u64.to_le_bytes());
    keys.extend_from_slice(b"key-de");
    keys.extend_from_slice(&[21, 1, 0, 0x10, 1, 0, 21, 1, 0, 0x10]);
    assert_eq!(all[5120..5156], keys);
    assert_eq!(&all[5156..5177], b"small below a big one");
    assert_eq!(all[5185..9282], noise(2, 4097));
    assert_eq!(u64_at(all, 5177), sum("key-e", 5, &all[5185..9282]));

    // One row, whose key is all prefix: no plane, and no sequence numbers.
    head(9296, 40);
    let mut keys = vec![1, 0, 17, 0, 0, 0, 0, 1, 0, 0, 0, 0];
    keys.extend_from_slice(&10u64.to_le_bytes());
    keys.extend_from_slice(b"key-f-long-suffix");
    keys.extend_from_slice(&[3, 3, 0]);
    assert_eq!(all[9312..9352], keys);
    assert_eq!(&all[9352..9355], b"end");
    assert!(all[9355..3 * PAGE].iter().all(|&x| x == 0));

    // The note: 2 records of 11 bytes, behind the filter.
    let f = b.pages.last().unwrap();
    let index = u32_at(f, 0x64);
    let mut want = vec![20, 0, 0, 0, 0, 0, 0, 0];
    want[0] = 20;
    want.extend_from_slice(&[1, 90, 0, 0x88, 0x13, 0, 0, 0, 0x88, 0x13]);
    let at = (5177u16 - 4096).to_le_bytes();
    want.extend_from_slice(&[1, at[0], at[1], 1, 0x10, 0, 0, 0, 1, 0x10]);
    assert_eq!(b.pages[index - 1][..28], want);
    assert!(b.pages[index - 1][28..0xFE8].iter().all(|&x| x == 0));

    // The footer.
    assert_eq!((&f[..8], u32_at(f, 8)), (&b"GLUONTB3"[..], 8));
    let fields = [0x34, 0x38, 0x3C, 0x40].map(|at| u32_at(f, at));
    assert_eq!(fields, [3, 3, 0, 1]);
    assert_eq!((u64_at(f, 0xB0), u64_at(f, 0xB8)), (2, 9097));
    assert_eq!((u32_at(f, 0xF4), u64_at(f, 0xF8)), (3, 0));

    let frames = frames_of(&b, &rows);
    let places: Vec<_> = frames.iter().map(|f| (f.at, f.end)).collect();
    assert_eq!(places, [(0, 5104), (5104, 9296), (9296, 3 * PAGE)]);
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn a_block_ends_before_a_value_would_cross_it() {
    let rows: Vec<Row> = (0..40)
        .map(|i| row(format!("k{i:03}"), 1, text(i, 1000)))
        .collect();
    let b = build(&rows, Codec::Simdlz, None);
    let frames = frames_of(&b, &rows);
    let blocks = &frames[0].blocks;
    assert!(blocks.len() >= 2, "{} blocks", blocks.len());
    let (last, whole) = blocks.split_last().unwrap();
    for (i, b) in whole.iter().enumerate() {
        assert_eq!((b.0, b.2), (4 * i, 4000), "4 values of 1,000 bytes");
        assert!(b.1 < b.2, "not packed");
    }
    assert!(last.2 <= 4000);
    let (t, _) = open(&b);
    check_all(&t, &rows);
}

#[test]
fn whole_tables_keep_their_bytes() {
    let rows = mixed();
    let dict = dictionary();
    for (name, want, codec, dict) in [
        ("PLAIN", PLAIN, Codec::None, None),
        ("PACKED", PACKED, Codec::Simdlz, None),
        ("WITH_DICT", WITH_DICT, Codec::Simdlz, Some(dict)),
    ] {
        let b = build(&rows, codec, dict);
        frames_of(&b, &rows);
        let (t, _) = open(&b);
        check_all(&t, &rows);
        println!("{name}: {} pages for {} rows", b.pages.len(), rows.len());
        let got = xxhash_rust::xxh3::xxh3_64(b.pages.as_flattened());
        bless_util::digest("frame_format.rs", name, want, got);
    }
}

/// Every value is packed with the table's dictionary, whatever its length: as a
/// block, in pieces, or as a stream.
#[test]
fn every_piece_takes_the_dictionary() {
    const LENS: [usize; 9] = [
        5_000,
        16_385,
        65_536,
        65_537,
        200_000,
        1 << 19,
        (1 << 19) + 1,
        2_000_000,
        90_000,
    ];
    let rows: Vec<Row> = (0u64..)
        .zip(LENS)
        .map(|(i, len)| {
            let v = match i {
                // The second half does not pack.
                8 => [text(i, 49_152), noise(i, len - 49_152)].concat(),
                _ => text(i * 1_000_000, len),
            };
            row(format!("key{i}"), i, v)
        })
        .collect();
    let mut stored = Vec::new();
    for dict in [Some(dictionary()), None] {
        let slot = u8::from(dict.is_some());
        let b = build(&rows, Codec::Simdlz, dict);
        let (t, _) = open(&b);
        check_all(&t, &rows);
        let frames = frames_of(&b, &rows);
        assert!(frames.iter().all(|f| f.slot == slot));
        let ends: Vec<&End> = frames.iter().filter_map(|f| f.value.as_ref()).collect();
        let raws: Vec<usize> = ends.iter().map(|v| v.raw).collect();
        assert!(raws.ends_with(&LENS[1..]), "{raws:?}");
        for v in &ends {
            for (no, &len) in v.lens.iter().enumerate() {
                let raw = (v.raw - no * 16_384).min(16_384);
                // One byte and noise do not pack.
                let packs = raw > 1 && !(v.raw == 90_000 && no > 2);
                assert_eq!(len < raw, packs, "piece {no} of {}", v.raw);
            }
        }
        stored.push(ends.iter().flat_map(|v| &v.lens).sum::<usize>());
    }
    assert!(stored[0] < stored[1], "{stored:?}");
}

/// A value that is cut ends its frame though it takes a few bytes of the first
/// page, and the next frame starts on the next page: no two in one.
#[test]
fn a_cut_value_in_the_first_page_ends_its_frame() {
    let mut rows = vec![row("a", 5, "before"), row("b", 5, vec![0; 17 << 10])];
    rows.extend((0..5).map(|i| row(format!("c{i}"), 5, "behind")));
    let b = build(&rows, Codec::Simdlz, None);
    let frames = frames_of(&b, &rows);
    let places: Vec<_> = frames.iter().map(|f| (f.at, f.rows.len())).collect();
    assert_eq!(places, [(0, 2), (PAGE, 5)]);
    let v = frames[0].value.as_ref().unwrap();
    assert!(v.at + v.lens.iter().sum::<usize>() < 500, "{v:?}");
    // The list lies at the end of the page.
    assert_eq!(u16_at(&b.pages[0], PAGE - 12), v.lens[0]);
}

/// The room behind an end value in which the next frame starts: 1,024 bytes.
#[test]
fn a_frame_starts_behind_a_value_with_1024_bytes_left() {
    // Header 16, key block 25, checksum 8; the value ends where `left` says.
    let used = 16 + 25 + 8;
    for (left, start) in [(1040, 3056), (1024, 3072), (1023, 0), (16, 0), (0, 0)] {
        let len = 3 * PAGE - left - used;
        let rows = [row("a", 5, noise(1, len)), row("b", 5, "behind")];
        let frames = frames_of(&build(&rows, Codec::None, None), &rows);
        let at = if start > 0 {
            2 * PAGE + start
        } else {
            3 * PAGE
        };
        assert_eq!((frames[1].at, frames.len()), (at, 2), "{left} bytes left");
        assert_eq!(frames[0].free, if start > 0 { 0 } else { left });
    }
    // A first row that does not fit there starts on the next page.
    let len = 3 * PAGE - 1040 - used;
    for big in [vec![b'k'; 1000], vec![b'k'; 3]] {
        let rows = [row("a", 5, noise(1, len)), row(big, 5, noise(2, 1100))];
        let frames = frames_of(&build(&rows, Codec::None, None), &rows);
        assert_eq!(frames[1].at, 3 * PAGE);
    }
}

/// Lengths on both sides of each limit, and what kind of value each is.
#[test]
fn a_value_is_a_block_an_end_value_or_cut() {
    for (len, pieces) in [
        (4096, 1),
        (4097, 1),
        (16_384, 1),
        (16_385, 2),
        (524_288, 32),
        (524_289, 33),
    ] {
        let rows = [
            row("a", 5, "small"),
            row("b", 5, noise(1, len)),
            tomb("b", 4),
            row("c", 5, "small too"),
        ];
        let frames = frames_of(&build(&rows, Codec::Simdlz, None), &rows);
        let v = frames[..2].iter().find_map(|f| f.value.as_ref()).unwrap();
        assert_eq!((v.raw, v.lens.len()), (len, pieces));
        // One that could share a block starts the next frame, and one of 512 KiB
        // the next lot; others go on.
        let next = matches!(len, 4096 | 524_288);
        assert_eq!(frames[0].rows.len(), if next { 1 } else { 2 }, "{len}");
    }
}

#[test]
fn range_tombstones_lie_in_their_own_section() {
    let mut list = FragListBuilder::with_capacity(3, 4, 16);
    list.push(b"b", Some(b"d"), &[5]).unwrap();
    list.push(b"d", Some(b"f"), &[9, 5]).unwrap();
    list.push(b"f", Some(b"k"), &[9]).unwrap();
    let list = Arc::new(list.finish());
    for rows in [each_kind(), Vec::new()] {
        let mut b = TableBuilder::new(MemSink::default(), options(Codec::Simdlz), ID, None);
        b.range_dels(Arc::clone(&list)).unwrap();
        fill(&mut b, &rows);
        let (sink, meta) = b.finish().unwrap();
        let b = Built {
            pages: sink.pages,
            meta,
        };
        let (t, _): (Table, _) = open(&b);
        assert_eq!(t.range_dels(), Some(&list));
        frames_of(&b, &rows);
        check_all(&t, &rows);
        let got = t.get(b"other", 100, &mut Default::default(), &mut Vec::new());
        assert_eq!(got.unwrap(), gluon_storage::table::Got::Absent);
    }
}

/// The free bytes of a frame, on average: all but the last of each lot, which
/// ends where no row follows. A lot ends before its rows count for more than
/// 512 KiB: the bytes of each key, at least 32, of its value, and 16.
fn free(frames: &[Frame]) -> f64 {
    let (mut n, mut free, mut lot) = (0, 0, 0);
    let count = |r: &Row| 16 + r.key.len().max(32) + r.value.as_ref().unwrap().len();
    for (i, f) in frames.iter().enumerate() {
        lot += f.rows.iter().map(count).sum::<usize>();
        let next = frames.get(i + 1).map_or(1 << 20, |f| count(&f.rows[0]));
        if lot + next > 512 << 10 {
            lot = 0;
        } else {
            (n, free) = (n + 1, free + f.free);
        }
    }
    free as f64 / f64::from(n)
}

/// What is free in a frame is what the next row would not fit in: about half a
/// row, though blocks are packed at most three times.
#[test]
fn frames_are_full() {
    type Value<'a> = &'a dyn Fn(u64) -> Vec<u8>;
    let kinds: [(&str, f64, f64, Value<'_>); 3] = [
        ("text", 60.0, 170.0, &|i| {
            text(i * 9, 250 + i as usize * 31 % 100)
        }),
        ("text of all lengths", 80.0, 260.0, &|i| {
            text(i * 9, i as usize * 31 % 700)
        }),
        ("noise", 170.0, 170.0, &|i| {
            noise(i, 250 + i as usize * 31 % 100)
        }),
    ];
    let mut wrong = Vec::new();
    for (name, packed, plain, value) in kinds {
        let rows: Vec<Row> = (0..30_000)
            .map(|i| row(format!("user{i:012}"), i, value(i)))
            .collect();
        for (codec, most) in [(Codec::Simdlz, packed), (Codec::None, plain)] {
            let frames = frames_of(&build(&rows, codec, None), &rows);
            let free = free(&frames);
            println!("{name}, {codec:?}: {} frames, {free:.1} free", frames.len());
            if free > most {
                wrong.push((name, codec, free, most));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}

/// Among values of all sizes only one of 1 to 4 KiB leaves much room in front of it:
/// it starts the next frame, so that it is read with one page. Every other frame is
/// full.
#[test]
fn only_values_of_1_to_4_kib_leave_room() {
    let rows: Vec<Row> = (0..20_000u64)
        .map(|i| {
            let spread = |x: u64| (i + x).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
            let len = match spread(0) % 1000 {
                0..900 => 200 + spread(1 << 20) % 201,
                900..980 => 2048 + spread(2 << 20) % 6145,
                _ => 32_769 + spread(3 << 20) % 98_304,
            };
            row(format!("user{i:012}"), i, text(i * 9, len as usize))
        })
        .collect();
    let frames = frames_of(&build(&rows, Codec::Simdlz, None), &rows);
    let (mut full, mut before) = ((0, 0), (0, 0));
    let mut lot = 0;
    let count = |r: &Row| 16 + r.key.len().max(32) + r.value.as_ref().unwrap().len();
    for w in frames.windows(2) {
        lot += w[0].rows.iter().map(count).sum::<usize>();
        let next = &w[1].rows[0];
        if lot + count(next) > 512 << 10 {
            lot = 0;
        } else if w[0].value.is_none() {
            let len = next.value.as_ref().unwrap().len();
            let of = if (1024..=4096).contains(&len) {
                &mut before
            } else {
                &mut full
            };
            *of = (of.0 + 1, of.1 + w[0].free);
        }
    }
    let mean = |(n, free): (usize, usize)| free as f64 / n as f64;
    println!(
        "in front of 1 to 4 KiB: {} frames, {:.1} free; others: {} frames, {:.1} free",
        before.0,
        mean(before),
        full.0,
        mean(full)
    );
    assert!(before.0 > 50 && full.0 > 300);
    assert!(mean(full) <= 80.0, "{}", mean(full));
}

/// The first frames of a lot too, though nothing is known then about how its rows
/// pack. The most frames are those of a writer that tries every number of rows.
#[test]
fn the_first_frames_are_full() {
    let mut wrong = Vec::new();
    for (n, most) in [(100, 3), (400, 9), (1_000, 21)] {
        let rows: Vec<Row> = (0..n)
            .map(|i| {
                let v = text(i * 9, 250 + i as usize * 31 % 100);
                row(format!("user{i:012}"), i, v)
            })
            .collect();
        let frames = frames_of(&build(&rows, Codec::Simdlz, None), &rows);
        let all: Vec<usize> = frames.iter().map(|f| f.free).collect();
        println!("{n} rows: {} frames, free {all:?}", frames.len());
        if frames.len() > most {
            wrong.push((n, frames.len(), most));
        }
    }
    assert!(wrong.is_empty(), "{wrong:?}");
}
