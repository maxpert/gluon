//! `Db::multi_get` on tables: one read for near pages, of frames and
//! of end values, planned from memory alone.

mod frame_store_util;

use std::ops::Range;

use frame_store_util::*;

/// `multi_get` against the model; its reads.
fn many(s: &Store, m: &Model, keys: &[Vec<u8>]) -> Vec<Range<u64>> {
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    s.reads();
    let got = s.db.multi_get(&refs).unwrap();
    let r = s.reads();
    assert_eq!(got.len(), keys.len());
    for (k, v) in keys.iter().zip(got) {
        assert!(v.as_ref() == m.get(k), "{}", String::from_utf8_lossy(k));
    }
    r
}

/// The reads of one `get` per key.
fn single(s: &Store, keys: &[Vec<u8>]) -> Vec<Range<u64>> {
    s.reads();
    for k in keys {
        s.db.get(k).unwrap();
    }
    s.reads()
}

fn keys(it: impl IntoIterator<Item = u64>) -> Vec<Vec<u8>> {
    it.into_iter().map(|i| key(2 * i)).collect()
}

/// About 100 rows a frame of text.
fn small(cache: u64) -> (Store, Model) {
    let s = Store::new(cache);
    let m = fill(&s, 0..20_000, |_| 100);
    (s.settle(), m)
}

#[test]
fn near_keys_are_one_read_and_far_keys_read_no_page_more() {
    let (s, m) = small(0);
    for a in [0, 5_000, 12_345] {
        let ks = keys((0..16).map(|j| a + 40 * j + j % 3));
        assert_eq!(single(&s, &ks).len(), 16);
        let r = many(&s, &m, &ks);
        assert_eq!(r.len(), 1, "{r:?}");
        assert!(pages(&r) <= 16, "{r:?}");
    }
    let ks = keys((0..12).map(|j| 300 + 1_600 * j));
    assert_eq!(many(&s, &m, &ks), single(&s, &ks));
    // Every page of a joined read once, however the keys are ordered.
    let ks = keys((0..8).flat_map(|j| [100 + 9 * j, 15_000 + 9 * j]));
    assert_eq!(many(&s, &m, &ks).len(), 2);
}

#[test]
fn a_joined_read_keeps_the_gap_and_the_size() {
    let (s, m) = small(0);
    // A key of each frame.
    let mut of: Vec<(u64, u64)> = Vec::new();
    for i in (0..20_000).step_by(5) {
        let p = single(&s, &keys([i]))[0].start;
        if of.last().is_none_or(|l| l.1 != p) {
            of.push((i, p));
        }
    }
    let at = |p: u64| of.iter().find(|x| x.1 == p).unwrap().0;
    assert!(of.len() > 120, "{} frames", of.len());
    // Pages 10 and 26 are 16 apart; 27 is one more than that allows.
    for (next, reads) in [(26, 1), (27, 1), (28, 2)] {
        let r = many(&s, &m, &keys([at(10), at(next)]));
        assert_eq!(r.len(), reads, "10 and {next}: {r:?}");
    }
    // 100 frames in a row, one page each: 64 and 36.
    let r = many(&s, &m, &keys((10..110).map(at)));
    assert_eq!(r.len(), 2, "{r:?}");
    assert!(r.iter().all(|r| r.end - r.start <= 64), "{r:?}");
    assert_eq!(pages(&r), 100);
}

#[test]
fn end_values_are_joined_from_memory_alone() {
    let s = Store::new(0);
    let m = fill(&s, 0..400, |i| if i % 4 == 0 { 9_000 } else { 200 });
    let s = s.settle();
    // Values only: no frame is read.
    let ks = keys((0..6).map(|j| 4 * (10 + j)));
    let one = single(&s, &ks);
    assert_eq!(one.len(), 6);
    let r = many(&s, &m, &ks);
    assert_eq!(r.len(), 1, "{r:?}, alone {one:?}");
    let from = one.iter().map(|r| r.start).min().unwrap();
    let to = one.iter().map(|r| r.end).max().unwrap();
    assert_eq!(r[0], from..to);
    // Frames and values together. The first key's value lies behind the frame
    // of the next key, and a joined read only goes forward.
    let r = many(&s, &m, &keys(40..64));
    assert!(r.len() <= 3, "{r:?}");
    let r = many(&s, &m, &keys(41..64));
    assert!(r.len() <= 2, "{r:?}");
}

#[test]
fn a_cached_page_is_not_read_again() {
    let s = Store::new(16 << 20);
    let m = fill(&s, 0..2_000, mixed_len);
    let s = s.settle();
    let ks = keys(300..700);
    let first = many(&s, &m, &ks);
    assert!(first.len() < 200, "{}", first.len());
    // Only the values above 64 KiB.
    let large = (300..700).filter(|&i| mixed_len(i) > 65_536).count();
    let again = many(&s, &m, &ks);
    assert!(again.len() <= 2 * large, "{} for {large}", again.len());
    let d = s.decodes();
    let ks = keys((300..700).filter(|&i| mixed_len(i) <= 65_536));
    assert_eq!(many(&s, &m, &ks), []);
    assert_eq!(s.decodes(), d);
}

#[test]
fn mixed_batches_and_damage() {
    for cache in [0, 1 << 20] {
        let s = Store::new(cache);
        let m = fill(&s, 0..3_000, mixed_len);
        let s = s.settle();
        for b in 0..150 {
            let (from, wide) = (mix(b) % 5_500, [40, 400, 6_000][b as usize % 3]);
            let ks: Vec<_> = (0..1 + mix(b + 7) % 40)
                .map(|j| key(from + mix(b * 1_000 + j) % wide))
                .collect();
            many(&s, &m, &ks);
        }
    }
    // A page that fails: the batch fails only if a get of one of its keys does.
    let s = Store::new(0);
    let m = fill(&s, 0..400, mixed_len);
    let s = s.settle();
    for page in (0..200).step_by(9) {
        for f in [Fault::Fail, Fault::Damage] {
            s.fault(Some((page, f)));
            let ks = keys((0..12).map(|j| (3 * page + 7 * j) % 400));
            let refs: Vec<&[u8]> = ks.iter().map(Vec::as_slice).collect();
            let alone: Vec<_> = refs.iter().map(|k| s.db.get(k)).collect();
            match s.db.multi_get(&refs) {
                Ok(got) => {
                    for (k, v) in ks.iter().zip(got) {
                        assert!(v.as_ref() == m.get(k), "page {page}");
                    }
                }
                Err(e) => assert!(
                    alone.iter().any(|r| r.is_err()),
                    "page {page}: only here: {e}"
                ),
            }
        }
    }
}
