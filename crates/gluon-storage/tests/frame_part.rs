//! `Db::get_part`: a part of a value, from memtables and tables.

mod frame_store_util;

use frame_store_util::*;

const LENS: [usize; 13] = [
    0, 1, 300, 4_096, 4_097, 8_192, 16_384, 16_385, 65_535, 65_536, 65_537, 200_000, 1_500_000,
];

fn parts(len: usize) -> Vec<(usize, usize)> {
    let mut p = vec![
        (0, 0),
        (0, 1),
        (0, usize::MAX),
        (1, usize::MAX),
        (len / 2, 100),
        (len.saturating_sub(5), 5),
        (len.saturating_sub(5), 50),
        (len, 10),
        (len + 1, 10),
        (usize::MAX, usize::MAX),
    ];
    for edge in [4_096, 16_384, 65_536] {
        p.extend([(edge - 3, 6), (edge, edge)]);
    }
    p
}

#[test]
fn every_part_from_every_place() {
    for (flush, cache) in [(false, 0), (true, 0), (true, 8 << 20)] {
        let s = Store::new(cache);
        for (i, len) in (0u64..).zip(LENS) {
            for odd in 0..2 {
                let n = 2 * i + odd;
                s.db.put(&key(n), &value(n, len)).unwrap();
            }
        }
        s.db.put(b"dropped", &value(1, 9_000)).unwrap();
        s.db.delete(b"dropped").unwrap();
        let s = if flush { s.settle() } else { s };
        let mut out = b"left over".to_vec();
        for (i, len) in (0u64..).zip(LENS) {
            for n in [2 * i, 2 * i + 1] {
                let v = value(n, len);
                for (at, l) in parts(len) {
                    let got = s.db.get_part(&key(n), at, l, &mut out).unwrap();
                    let ctx = format!("{flush} {cache}: {len} bytes, {l} from {at}");
                    assert_eq!(got, Some(len), "{ctx}");
                    assert!(out == cut(&v, at, l), "{ctx}");
                }
            }
        }
        for k in [&b"dropped"[..], b"absent"] {
            out.push(1);
            assert_eq!(s.db.get_part(k, 0, 10, &mut out).unwrap(), None);
            assert!(out.is_empty());
        }
    }
}

#[test]
fn a_part_reads_only_its_blocks() {
    let s = Store::new(0);
    // Nothing packs, so a block is 4 pages and a bit.
    let m = fill(&s, 0..1, |_| 4 << 20);
    let s = s.settle();
    let v = &m[&key(0)];
    let mut out = Vec::new();
    for (at, len, most) in [
        (0, 10, 6),
        (3_000_000, 100, 6),
        (3_000_000, 16_384, 10),
        (16_384 * 100 - 1, 2, 10),
        (1_000_000, 200_000, 60),
        ((4 << 20) - 7, 100, 6),
    ] {
        s.reads();
        s.db.get_part(&key(0), at, len, &mut out).unwrap();
        assert!(out == cut(v, at, len));
        let r = s.reads();
        assert!(r.len() == 1 && pages(&r) <= most, "{len} from {at}: {r:?}");
    }
}

#[test]
fn a_part_of_a_cached_value() {
    let s = Store::new(8 << 20);
    let m = fill(&s, 0..2, |_| 60_000);
    let s = s.settle();
    let mut out = Vec::new();
    let part = |at: usize, len: usize, out: &mut Vec<u8>| {
        let d = s.decodes();
        s.reads();
        s.db.get_part(&key(2), at, len, out).unwrap();
        assert!(out == cut(&m[&key(2)], at, len), "{len} from {at}");
        (s.reads().len(), s.decodes() - d)
    };
    // One block, then the same one, then one more.
    assert_eq!(part(20_000, 100, &mut out), (1, 1));
    assert_eq!(part(20_050, 100, &mut out), (0, 0));
    assert_eq!(part(17_000, 9_000, &mut out), (0, 0));
    assert_eq!(part(50_000, 100, &mut out), (1, 1));
    // What is missing is read; then all of it is there.
    assert_eq!(part(0, 60_000, &mut out).0, 1);
    assert_eq!(part(0, 60_000, &mut out), (0, 0));
    assert_eq!(part(59_990, 60_000, &mut out), (0, 0));
}

#[test]
fn a_part_at_a_snapshot() {
    let s = Store::new(0);
    s.db.put(b"k", &value(1, 30_000)).unwrap();
    let old = s.db.snapshot();
    s.db.put(b"k", &value(2, 20_000)).unwrap();
    let mid = s.db.snapshot();
    s.db.delete(b"k").unwrap();
    s.db.flush().unwrap();
    let mut out = Vec::new();
    for (snap, i, len) in [(&old, 1, 30_000), (&mid, 2, 20_000)] {
        let got = s.db.get_part_at(snap, b"k", 17_000, 5_000, &mut out);
        assert_eq!(got.unwrap(), Some(len));
        assert!(out == cut(&value(i, len), 17_000, 5_000));
    }
    assert_eq!(s.db.get_part(b"k", 0, 9, &mut out).unwrap(), None);
}
