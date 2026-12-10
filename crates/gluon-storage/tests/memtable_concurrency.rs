//! Concurrency tests for the skiplist memtable (F1 review finding L1).
//!
//! Catches `max_seq` being published before the map insert, or with relaxed
//! ordering: a `max_seq()` read before `iter()`/`range()` must be covered by
//! what they yield. Written by the F1 reviewer; adopted as an added test.

use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering as O};
use std::thread;

use gluon_storage::fs::SimFs;
use gluon_storage::key::{Kind, Seq};
use gluon_storage::memtable::Memtable;
use gluon_storage::{Db, Options, WriteBatch};

type Item = (Vec<u8>, Seq, Kind, Vec<u8>);

fn key_for(s: u64) -> Vec<u8> {
    // Deterministic, adversarial: empty key, FF runs, 1024-byte shared prefixes.
    let h = s.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32;
    match h % 6 {
        0 => Vec::new(),
        1 => vec![0xFF; (h % 70) as usize],
        2 => {
            let mut k = vec![0xAB; 1024];
            k.push((h % 7) as u8);
            k
        }
        3 => vec![0xAB; 1000 + (h % 30) as usize],
        4 => vec![(h % 5) as u8],
        _ => format!("k{:03}", h % 200).into_bytes(),
    }
}

fn model(upto: u64, start: &[u8]) -> Vec<Item> {
    let mut set = BTreeSet::new();
    for s in 1..=upto {
        let k = key_for(s);
        if k.as_slice() >= start {
            set.insert((k, Reverse(s)));
        }
    }
    set.into_iter()
        .map(|(k, Reverse(s))| (k, s, Kind::Value, s.to_le_bytes().to_vec()))
        .collect()
}

#[test]
fn boundaries_every_start() {
    let m = Arc::new(Memtable::new());
    let n = 3000u64;
    for s in 1..=n {
        m.insert(&key_for(s), s, Kind::Value, &s.to_le_bytes());
    }
    assert_eq!(m.iter().collect::<Vec<_>>(), model(n, b""));
    let mut starts: Vec<Vec<u8>> = (1..=n).map(key_for).collect();
    starts.sort();
    starts.dedup();
    starts.push(vec![0xFF; 200]);
    starts.push(vec![0xAB; 1025]);
    for st in &starts {
        let got: Vec<_> = m.range(st).collect();
        assert_eq!(got, model(n, st), "start len {}", st.len());
    }
}

#[test]
fn concurrent_iter_and_range_exact() {
    let m = Arc::new(Memtable::new());
    let n = 20_000u64;
    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for r in 0..4u64 {
        let m = Arc::clone(&m);
        let stop = Arc::clone(&stop);
        readers.push(thread::spawn(move || {
            let mut rounds = 0u64;
            while !stop.load(O::Relaxed) {
                let cap = m.max_seq();
                if rounds % 2 == r % 2 {
                    let it = m.iter();
                    let got: Vec<_> = it.collect();
                    let cap2 = got.iter().map(|e| e.1).max().unwrap_or(0);
                    assert!(cap2 >= cap);
                    assert_eq!(got, model(cap2, b""), "iter at {cap2}");
                } else {
                    let st = key_for(rounds + r);
                    let raw: Vec<_> = m.range(&st).collect();
                    for w in raw.windows(2) {
                        assert!(
                            (&w[0].0, Reverse(w[0].1)) < (&w[1].0, Reverse(w[1].1)),
                            "order"
                        );
                    }
                    let got: Vec<_> = raw.into_iter().filter(|e| e.1 <= cap).collect();
                    assert_eq!(got, model(cap, &st), "range at {cap}");
                }
                rounds += 1;
            }
            rounds
        }));
    }
    for s in 1..=n {
        m.insert(&key_for(s), s, Kind::Value, &s.to_le_bytes());
    }
    stop.store(true, O::Relaxed);
    for h in readers {
        let r = h.join().unwrap();
        eprintln!("reader rounds {r}");
    }
}

#[test]
fn db_scan_sees_whole_batches_under_flush() {
    let fs = SimFs::new();
    let db = Arc::new(
        Db::open(
            Arc::new(fs),
            Path::new("/db"),
            Options {
                memtable_bytes: 32 << 10,
                sync_writes: false,
                ..Options::default()
            },
        )
        .unwrap(),
    );
    let stop = Arc::new(AtomicBool::new(false));
    let mut readers = Vec::new();
    for _ in 0..4 {
        let db = Arc::clone(&db);
        let stop = Arc::clone(&stop);
        readers.push(thread::spawn(move || {
            let mut rounds = 0u64;
            while !stop.load(O::Relaxed) {
                let got = db.scan(b"", None, 10_000).unwrap();
                if !got.is_empty() {
                    assert_eq!(got.len(), 100, "torn batch");
                    let v = &got[0].1;
                    assert!(got.iter().all(|(_, x)| x == v), "mixed batch");
                }
                let snap = db.snapshot();
                let a = db.scan_at(&snap, b"k050", None, 10_000).unwrap();
                let b = db.scan_at(&snap, b"k050", None, 10_000).unwrap();
                assert_eq!(a, b);
                rounds += 1;
            }
            rounds
        }));
    }
    for i in 0..3000u64 {
        let mut b = WriteBatch::new();
        for k in 0..100u64 {
            b.put(format!("k{k:03}").as_bytes(), &i.to_le_bytes());
        }
        db.write(&b, false).unwrap();
    }
    stop.store(true, O::Relaxed);
    for h in readers {
        eprintln!("rounds {}", h.join().unwrap());
    }
}
