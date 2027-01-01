//! With a cache, a get that needs a damaged page is an error each time, and nothing
//! of a failed read stays in the cache.
//!
//! One table with rows of all sizes. While a page is damaged, every key
//! either gets its value or an error, and an error only if its own read covers the
//! page. When the page is whole again every key gets its value: no damaged bytes
//! were kept. The rows that were cached before the damage are still answered.

mod frame_store_util;

use frame_store_util::*;
use gluon_storage::Error;

const CACHE: u64 = 8 << 20;
const ROWS: u64 = 600;

#[test]
fn a_damaged_page_is_never_cached() {
    let s = Store::new(CACHE);
    let m = fill(&s, 0..ROWS, mixed_len);
    let mut s = s.settle();
    let frames = frames_of(&s);
    let end = frames.last().unwrap().end;
    let (mut errors, mut again) = (0, 0);
    for page in (0..end).step_by(end as usize / 40 + 1) {
        let opts = s.opts.clone();
        s = s.reopen(opts);
        // The table is open.
        s.db.get(b"a").unwrap();
        s.reads();
        s.fault(Some((page, Fault::Damage)));
        let mut failed = Vec::new();
        for i in 0..ROWS {
            let k = key(2 * i);
            s.reads();
            let held = s.db.cache_usage();
            match s.db.get(&k) {
                Ok(v) => assert!(v.as_ref() == m.get(&k), "page {page}, row {i}"),
                Err(e) => {
                    assert!(matches!(e, Error::Corruption(_)), "page {page}: {e}");
                    let r = s.reads();
                    assert!(r.iter().any(|r| r.contains(&page)), "page {page}, row {i}");
                    // A value of several pieces has a checksum for each: the good
                    // pieces before the damaged one may stay.
                    if r.len() == 1 && m[&k].len() <= 16 << 10 {
                        assert!(s.db.cache_usage() <= held, "page {page}, row {i}");
                    }
                    failed.push(k);
                }
            }
        }
        for k in &failed {
            assert!(s.db.get(k).is_err(), "page {page}: {k:?} the second time");
            again += 1;
        }
        errors += usize::from(!failed.is_empty());
        s.fault(None);
        for (k, v) in &m {
            assert!(
                s.db.get(k).unwrap().as_ref() == Some(v),
                "page {page}: {k:?}"
            );
        }
    }
    println!("{errors} damaged pages gave errors, {again} keys failed twice");
    assert!(errors >= 10, "only {errors} damaged pages gave errors");
}

/// Rows in the cache are answered from it while their page is damaged.
#[test]
fn a_cached_row_outlives_the_damage_of_its_page() {
    let s = Store::new(CACHE);
    let m = fill(&s, 0..ROWS, |_| 300);
    let s = s.settle();
    let k = key(2 * 100);
    s.db.get(&k).unwrap();
    let page = s.reads().last().unwrap().start;
    s.fault(Some((page, Fault::Damage)));
    assert!(s.db.get(&k).unwrap().as_ref() == m.get(&k));
    assert_eq!(s.reads(), []);
}
