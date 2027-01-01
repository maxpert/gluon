//! 8 threads of gets, joined gets and scans on a cache far smaller than the data
//! read what a model says, and the cache holds at most its capacity.
//!
//! One table with rows of all sizes and tombstones. Each thread has its
//! own mix of a few hot rows, rows anywhere, absent keys, batches, short scans and
//! now and then a long one. The threads start together at a barrier, and nothing
//! sleeps. After them every row is read once more.

mod frame_store_util;

use std::sync::Barrier;

use frame_store_util::*;

const THREADS: u64 = 8;
const OPS: u64 = 1_500;
const ROWS: u64 = 3_000;

fn threads_at(cache: u64) {
    let s = Store::new(cache);
    let mut m = fill(&s, 0..ROWS, mixed_len);
    for i in (3..ROWS).step_by(11) {
        s.db.delete(&key(2 * i)).unwrap();
        m.remove(&key(2 * i));
    }
    let s = s.settle();
    let gate = Barrier::new(THREADS as usize);
    let worker = &|t: u64| {
        gate.wait();
        for n in 0..OPS {
            let r = mix(t * OPS + n);
            let what = format!("cache {cache}, thread {t}, call {n}");
            // Odd numbers are absent.
            let any = |r: u64| key(mix(r) % (2 * ROWS));
            match r % 100 {
                0..40 => {
                    let k = key(2 * (r / 100 % 16));
                    assert!(s.db.get(&k).unwrap().as_ref() == m.get(&k), "{what}");
                }
                40..80 => {
                    let k = any(r);
                    assert!(s.db.get(&k).unwrap().as_ref() == m.get(&k), "{what}");
                }
                80..90 => {
                    let ks: Vec<_> = (0..20).map(|j| any(r ^ j)).collect();
                    let refs: Vec<_> = ks.iter().map(|k| &k[..]).collect();
                    let got = s.db.multi_get(&refs).unwrap();
                    let want = ks.iter().map(|k| m.get(k));
                    assert!(got.iter().map(Option::as_ref).eq(want), "{what}");
                }
                p => {
                    let limit = if p == 99 {
                        1_000
                    } else {
                        1 + r as usize / 100 % 200
                    };
                    let from = any(r);
                    let got = s.db.scan(&from, None, limit).unwrap();
                    let want = m.range(from..).take(limit);
                    assert!(got.iter().map(|(k, v)| (k, v)).eq(want), "{what}");
                }
            }
        }
    };
    std::thread::scope(|scope| {
        for t in 0..THREADS {
            scope.spawn(move || worker(t));
        }
    });
    let fits = || {
        let used = s.db.cache_usage();
        assert!(used <= cache, "{used} bytes held in a cache of {cache}");
        assert!(
            used * 2 > cache,
            "{used} bytes in a cache of {cache}: not filled"
        );
    };
    fits();
    for i in 0..ROWS {
        assert!(s.db.get(&key(2 * i)).unwrap().as_ref() == m.get(&key(2 * i)));
    }
    fits();
}

#[test]
fn a_cache_of_64_kib() {
    threads_at(64 << 10);
}

#[test]
fn a_cache_of_1_mib() {
    threads_at(1 << 20);
}
