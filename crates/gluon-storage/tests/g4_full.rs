//! A cache that is far too small still serves every read correctly, and never
//! holds more than its capacity.
//!
//! A table with rows of all sizes and tombstones, and caches of a byte
//! less than a page, of 1, 2 and 3 pages, 64 KiB and 512 KiB. First the cache is
//! filled by reading every row twice. Then every read is compared with a model:
//! gets of present, deleted and absent keys, joined gets, and scans with and
//! without a limit.

mod frame_store_util;

use frame_store_util::*;
use gluon_storage::cache::{ENTRY_OVERHEAD, PAGE_CHARGE};

const ONE: u64 = PAGE_CHARGE + ENTRY_OVERHEAD;
const ROWS: u64 = 3_000;

/// Every 11th row is deleted.
fn store(cache: u64) -> (Store, Model) {
    let s = Store::new(cache);
    let mut m = fill(&s, 0..ROWS, mixed_len);
    for i in (3..ROWS).step_by(11) {
        s.db.delete(&key(2 * i)).unwrap();
        m.remove(&key(2 * i));
    }
    (s.settle(), m)
}

fn every_read(cache: u64) {
    let (s, m) = store(cache);
    let what = format!("a cache of {cache} bytes");
    let fits = |at: &str| {
        let used = s.db.cache_usage();
        assert!(used <= cache, "{what}, {at}: {used} bytes held");
    };
    for _ in 0..2 {
        for i in 0..ROWS {
            assert!(s.db.get(&key(2 * i)).unwrap().as_ref() == m.get(&key(2 * i)));
            fits("filling it");
        }
    }
    if cache >= 64 << 10 {
        assert!(s.db.cache_usage() * 2 > cache, "{what}: it was not filled");
    }
    // Odd numbers are absent.
    for n in 0..2 * ROWS {
        let k = key(mix(n) % (2 * ROWS));
        assert!(s.db.get(&k).unwrap().as_ref() == m.get(&k), "{what}: {k:?}");
        fits("a get");
    }
    assert_eq!(s.db.get(&[0xFF; 32]).unwrap(), None);
    for n in 0..60 {
        let ks: Vec<_> = (0..40)
            .map(|j| key(mix(100 * n + j) % (2 * ROWS)))
            .collect();
        let refs: Vec<_> = ks.iter().map(|k| &k[..]).collect();
        let got = s.db.multi_get(&refs).unwrap();
        for (k, v) in ks.iter().zip(&got) {
            assert!(v.as_ref() == m.get(k), "{what}: {k:?} of a joined get");
        }
        fits("a joined get");
    }
    for (n, limit) in [1, 10, 100, 700, usize::MAX].into_iter().enumerate() {
        let from = key(mix(n as u64) % ROWS);
        let got = s.db.scan(&from, None, limit).unwrap();
        let want = m.range(from..).take(limit);
        assert!(got.iter().map(|(k, v)| (k, v)).eq(want), "{what}: {limit}");
        fits("a scan");
    }
}

#[test]
fn caches_of_one_to_three_pages() {
    for n in 1..=3 {
        every_read(n * ONE);
    }
}

#[test]
fn a_cache_of_64_kib() {
    every_read(64 << 10);
}

#[test]
fn a_cache_of_512_kib() {
    every_read(512 << 10);
}

#[test]
fn a_cache_smaller_than_a_page() {
    every_read(ONE - 1);
}
