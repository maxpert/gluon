//! Slice 059b §4 test 6 (`the design notes`):
//! reads of an isolated table. After `compact_all` isolated an L1 table
//! with one flipped key-page byte:
//!
//! - a get of a key on the bad page returns `Corruption`;
//! - gets of keys elsewhere in that table (its first and last key pages),
//!   and in other tables (another L1 table, the L0 tables, the replayed
//!   memtable's flush), return their values;
//! - a scan across the bad page returns `Corruption` (`Db::scan`), and an
//!   iterator yields the keys before the page, in order, none skipped,
//!   then `Corruption` at that point, never a key past the page;
//! - each such error fails only that read: the store is still writable.
//!
//! The keys of a page come from its bytes before the rot
//! (`isolate_util::page_keys`, `page::parse_key_page`).

mod audit_util;
mod bg_util;
mod isolate_util;
mod verify_util;

use gluon_storage::IterOptions;

use isolate_util::{
    assert_fixture_get, assert_writable, fixture_value, is_corruption, key_index, page_live_indices,
};
use verify_util::{
    PAGE, fresh, in_page, key, key_page_near, open_rw, rot_in, sim_tables, table_where,
};

#[test]
fn reads_of_an_isolated_table() {
    let fs = fresh();
    let ts = sim_tables(&fs);
    let t = table_where(&ts, "L1+", |t| t.level > 0);
    let other = table_where(&ts, "a second L1+ table", |x| {
        x.level > 0 && x.meta.number != t.meta.number
    });
    let kp = t.key_pages();
    let p = key_page_near(&t, 0.4);
    let at = kp
        .iter()
        .position(|&(q, _)| q == p)
        .expect("p is a key page");
    let bad = page_live_indices(&t, p);
    assert!(!bad.is_empty(), "test bug: no live key on page {p}");
    let first_bad = isolate_util::page_keys(&t, p)[0].clone();
    let elsewhere: Vec<u64> = page_live_indices(&t, kp[0].0)
        .into_iter()
        .take(3)
        .chain(
            page_live_indices(&t, kp[kp.len() - 1].0)
                .into_iter()
                .take(3),
        )
        .collect();
    let others: Vec<u64> = page_live_indices(&other, other.key_pages()[1].0)
        .into_iter()
        .take(3)
        .chain([3_001, 4_001, 5_001, 5_055])
        .collect();
    assert!(elsewhere.len() >= 2, "test bug: {elsewhere:?}");
    let rot = rot_in(&fs, &t.path, in_page(p, 0, PAGE));
    let ctx = format!("test 6: {rot:?}: key page {p} of {} (L{})", t.name, t.level);

    let db = open_rw(&fs);
    let e = db.compact_all().expect_err(&format!(
        "{ctx}: compact_all over the corrupt table must fail"
    ));
    assert!(is_corruption(&e), "{ctx}: compact_all: {e:?}");

    for &i in bad.iter().take(5) {
        match db.get(&key(i)) {
            Err(e) if is_corruption(&e) => {}
            r => panic!("{ctx}: get of key {i} on the bad page: want Corruption, got {r:?}"),
        }
    }
    for &i in elsewhere.iter().chain(&others) {
        assert_fixture_get(&db, i, &format!("{ctx}: away from the bad page"));
    }

    // A scan from the key page before the bad one, across it.
    let start = isolate_util::page_keys(&t, kp[at - 1].0)[0].clone();
    match db.scan(&start, None, 1 << 20) {
        Err(e) if is_corruption(&e) => {}
        Err(e) => panic!("{ctx}: scan across the bad page: want Corruption, got {e:?}"),
        Ok(v) => panic!(
            "{ctx}: scan across the bad page returned {} pairs, want Corruption",
            v.len()
        ),
    }
    let s0 = key_index(&start).expect("a fixture key");
    let expected: Vec<u64> = (s0..6_000)
        .filter(|&i| fixture_value(i).is_some())
        .collect();
    let mut it = db
        .iter(IterOptions::default())
        .unwrap_or_else(|e| panic!("{ctx}: iter: {e}"));
    let mut got = Vec::new();
    let mut r = it.seek(&start);
    let err = loop {
        if let Err(e) = r {
            break e;
        }
        if !it.valid() {
            panic!(
                "{ctx}: the iterator ended after {} keys with no error: it skipped the bad page",
                got.len()
            );
        }
        let k = it.key().expect("a valid iterator's key").to_vec();
        assert!(
            k < first_bad,
            "{ctx}: the iterator yielded {:?}, at or past the bad page's first key, with no \
             error",
            String::from_utf8_lossy(&k)
        );
        let i = key_index(&k).expect("a fixture key");
        assert_eq!(
            Some(&i),
            expected.get(got.len()),
            "{ctx}: the iterator's key {} out of order or skipped",
            got.len()
        );
        assert_eq!(
            it.value().map(<[u8]>::to_vec),
            fixture_value(i),
            "{ctx}: the iterator's value of key {i}"
        );
        got.push(i);
        r = it.next();
    };
    assert!(is_corruption(&err), "{ctx}: the iterator's error: {err:?}");
    drop(it);

    // Each read failed alone: the store is not poisoned.
    assert_writable(&db, b"after-reads", &ctx);
    db.flush().unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
}
