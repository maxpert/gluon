//! The note leads to the last row of a frame without a read of the frame. A read must
//! not pass over anything newer: versions, tombstones and range deletes, in the
//! same table, in newer ones and in memtables, now and at snapshots.
//!
//! Fixed sequences of writes run on a store and on a model; every key is read at
//! every snapshot.

mod frame_store_util;

use std::collections::BTreeMap;

use frame_store_util::*;
use gluon_storage::Snapshot;

const KEYS: u64 = 40;

fn len(n: u64) -> usize {
    [0, 30, 700, 4_096, 5_000, 17_000, 65_536, 90_000][mix(n) as usize % 8]
}

#[test]
fn versions_tombstones_ranges_and_snapshots() {
    for (seed, cache) in [(1, 0), (2, 1 << 20), (3, 16 << 20), (4, 0)] {
        let s = Store::new(cache);
        let mut m = Model::new();
        let mut snaps: Vec<(Snapshot, Model)> = Vec::new();
        for n in 0..700u64 {
            let r = mix(seed * 1_000_003 + n);
            let k = key(r % KEYS);
            match (r >> 20) % 100 {
                0..70 => {
                    let v = value(n, len(r >> 30));
                    s.db.put(&k, &v).unwrap();
                    m.insert(k, v);
                }
                70..82 => {
                    s.db.delete(&k).unwrap();
                    m.remove(&k);
                }
                82..88 => {
                    let end = key(r % KEYS + 1 + (r >> 40) % 9);
                    s.db.delete_range(&k, Some(&end)).unwrap();
                    m.retain(|x, _| *x < k || *x >= end);
                }
                88..95 => snaps.push((s.db.snapshot(), m.clone())),
                _ => {
                    s.db.flush().unwrap();
                }
            }
            if n % 90 == 89 {
                check(&s, &m, &snaps);
            }
            if snaps.len() > 6 {
                snaps.remove((r >> 50) as usize % 6);
            }
        }
        assert!(s.db.shape().tables[0] > 10);
    }
}

fn check(s: &Store, m: &Model, snaps: &[(Snapshot, Model)]) {
    let keys: Vec<_> = (0..KEYS + 1).map(key).collect();
    let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
    let many = s.db.multi_get(&refs).unwrap();
    let mut out = Vec::new();
    for (k, v) in keys.iter().zip(many) {
        let want = m.get(k);
        assert!(v.as_ref() == want, "multi_get {k:?}");
        assert!(s.db.get(k).unwrap().as_ref() == want, "get {k:?}");
        let got = s.db.get_part(k, 4_000, 14_000, &mut out).unwrap();
        assert_eq!(got, want.map(Vec::len), "{k:?}");
        let part = want.map_or(&[][..], |v| cut(v, 4_000, 14_000));
        assert!(out == part, "{k:?}");
        for (x, m) in snaps {
            let got = s.db.get_at(x, k).unwrap();
            assert!(got.as_ref() == m.get(k), "{k:?} at {x:?}");
            let got = s.db.get_part_at(x, k, 100, 5_000, &mut out).unwrap();
            assert_eq!(got, m.get(k).map(Vec::len), "{k:?} at {x:?}");
            assert!(out == m.get(k).map_or(&[][..], |v| cut(v, 100, 5_000)));
        }
    }
}

/// An end value, then something newer above it in one table.
#[test]
fn something_newer_in_the_same_table_wins() {
    let big = value(2, 20_000);
    let newer: [(&str, Option<Vec<u8>>); 5] = [
        ("small", Some(b"small".to_vec())),
        ("empty", Some(Vec::new())),
        ("big", Some(value(4, 30_000))),
        ("tombstone", None),
        ("range", None),
    ];
    for cache in [0, 8 << 20] {
        let s = Store::new(cache);
        let mut snaps = BTreeMap::new();
        for (name, v) in &newer {
            s.db.put(name.as_bytes(), &big).unwrap();
            snaps.insert(*name, s.db.snapshot());
            match v {
                Some(v) => s.db.put(name.as_bytes(), v).map(drop),
                None if *name == "range" => s.db.delete_range(b"range", Some(b"rangf")).map(drop),
                None => s.db.delete(name.as_bytes()).map(drop),
            }
            .unwrap();
        }
        s.db.flush().unwrap();
        assert_eq!(s.db.shape().tables, [1]);
        for _ in 0..2 {
            for (name, v) in &newer {
                let k = name.as_bytes();
                assert!(s.db.get(k).unwrap() == *v, "{name}");
                assert!(s.db.multi_get(&[k]).unwrap()[0] == *v, "{name}");
                let old = s.db.get_at(&snaps[name], k).unwrap();
                assert!(old.as_ref() == Some(&big), "{name}");
            }
        }
    }
}
