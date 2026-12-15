//! Slice 048b, review ruling 6: **reverse walks with direction switches
//! under a concurrent writer** (from the reviewer's scratch test).
//!
//! Per seed: a store is filled (puts, overwrites and deletes over three
//! rounds; keys tie on an 8-byte prefix), and an iterator is created; the
//! model is the store's contents at that moment. A writer thread then
//! overwrites and deletes the same keys and adds new keys between them,
//! without pause, while the store's background threads (`Threads`) flush
//! and compact (64 KiB tables; a 64 KiB memtable for some seeds). The
//! reader, meanwhile, walks the iterator: full reverse walks from
//! `seek_to_last`, switching forward and back every few steps (`next` then
//! `prev`), and `seek_for_prev` on absent keys between present ones, each
//! followed by a `prev`. Every observation must equal the model at
//! creation: the iterator reads at its creation seq.
//!
//! The reader starts once the writer has written its first batch (a
//! channel, no sleeps). A reader failure stops the writer (a drop guard),
//! and names the seed.
//!
//! Seeds: `GLUON_REV_CONCURRENT_SEEDS` (default 6),
//! `GLUON_REV_CONCURRENT_SEED=n` replays one (the writer's interleaving is
//! the scheduler's; the data and the checks are the seed's).
//!
//! Run: `scripts/heavy cargo test -p gluon-storage --release --test rev_concurrent`.

mod bg_util;
mod iter_util;

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use gluon_storage::IterOptions;
use gluon_storage::db::Background;
use gluon_storage::fs::SimFs;

use bg_util::{panic_text, seeds};
use iter_util::*;

/// Keys tie on their first 8 bytes.
fn key(i: u64) -> Vec<u8> {
    format!("kkkkkkkk{i:06}").into_bytes()
}

/// Present keys per seed.
const N: u64 = 3000;
/// Full reverse walks per seed.
const PASSES: u64 = 30;

/// Sets the flag on drop: the writer stops even if the reader panics.
struct Stop(Arc<AtomicBool>);

impl Drop for Stop {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

fn run(seed: u64) {
    let sim = SimFs::new();
    let mut o = pin_opts(Background::Threads);
    o.memtable_bytes = if seed.is_multiple_of(3) {
        64 << 10
    } else {
        64 << 20
    };
    o.table_bytes = 64 << 10;
    o.block_cache_bytes = if seed.is_multiple_of(2) { 0 } else { 1 << 20 };
    let db = open_on(Arc::new(sim), &o, &format!("seed {seed}"));
    let mut model: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
    for r in 0..3u64 {
        for i in 0..N {
            if (i * 7 + r + seed).is_multiple_of(11) {
                db.delete(&key(i)).unwrap();
                model.remove(&key(i));
            } else if !(i + r + seed).is_multiple_of(3) || r == 0 {
                let v = format!("v{r}-{i}-{seed}")
                    .repeat(1 + ((i + seed) % 5) as usize)
                    .into_bytes();
                db.put(&key(i), &v).unwrap();
                model.insert(key(i), v);
            }
        }
    }
    let want: Vec<(Vec<u8>, Vec<u8>)> = model.into_iter().collect();
    let mut it = db.iter(IterOptions::default()).unwrap();
    let stop = Arc::new(AtomicBool::new(false));
    let (started, wait) = mpsc::channel::<()>();
    let rounds = std::thread::scope(|s| {
        let st = Arc::clone(&stop);
        let dbr = &db;
        let writer = s.spawn(move || {
            let mut r = 10u64;
            let mut first = Some(started);
            while !st.load(Ordering::Relaxed) {
                for i in 0..N {
                    if (i + r + seed).is_multiple_of(4) {
                        dbr.delete(&key(i)).unwrap();
                    } else {
                        dbr.put(&key(i), format!("new{r}").as_bytes()).unwrap();
                    }
                    if i == 500
                        && let Some(tx) = first.take()
                    {
                        let _ = tx.send(());
                    }
                    if st.load(Ordering::Relaxed) {
                        break;
                    }
                }
                // New keys between the present ones.
                for i in 0..200u64 {
                    dbr.put(format!("kkkkkkkk{:06}x", i * 13).as_bytes(), b"z")
                        .unwrap();
                }
                r += 1;
            }
            r - 10
        });
        let _stop = Stop(Arc::clone(&stop));
        wait.recv().expect("the writer started");
        for pass in 0..PASSES {
            let ctx = format!("pass {pass}");
            it.seek_to_last().unwrap();
            let mut i = want.len();
            let mut steps = 0u64;
            while i > 0 {
                assert!(it.valid(), "{ctx}: invalid at {i}");
                assert_eq!(it.key().unwrap(), want[i - 1].0.as_slice(), "{ctx}: i {i}");
                assert_eq!(
                    it.value().unwrap(),
                    want[i - 1].1.as_slice(),
                    "{ctx}: i {i}"
                );
                steps += 1;
                if steps.is_multiple_of(7 + pass) && i < want.len() {
                    // Switch forward, then back.
                    it.next().unwrap();
                    assert_eq!(
                        it.key().unwrap(),
                        want[i].0.as_slice(),
                        "{ctx}: next (a switch) at {i}"
                    );
                    it.prev().unwrap();
                    assert_eq!(
                        it.key().unwrap(),
                        want[i - 1].0.as_slice(),
                        "{ctx}: prev (a switch) at {i}"
                    );
                }
                it.prev().unwrap();
                i -= 1;
            }
            assert!(!it.valid(), "{ctx}: valid past the start");
            // seek_for_prev on absent keys just after present ones.
            for j in (0..want.len()).step_by(97) {
                let mut probe = want[j].0.clone();
                probe.push(b'!');
                it.seek_for_prev(&probe).unwrap();
                assert_eq!(
                    it.key().unwrap(),
                    want[j].0.as_slice(),
                    "{ctx}: seek_for_prev {j}"
                );
                it.prev().unwrap();
                if j > 0 {
                    assert_eq!(
                        it.key().unwrap(),
                        want[j - 1].0.as_slice(),
                        "{ctx}: prev after seek_for_prev {j}"
                    );
                } else {
                    assert!(!it.valid(), "{ctx}: valid before the first key");
                }
            }
        }
        drop(_stop);
        writer.join().expect("the writer")
    });
    eprintln!(
        "seed {seed}: {} pairs, {PASSES} passes; the writer finished {rounds} rounds meanwhile; \
         shape at the end {:?}",
        want.len(),
        db.shape()
    );
    drop(it);
    db.close().unwrap();
}

#[test]
fn reverse_walks_with_switches_under_a_concurrent_writer() {
    for seed in seeds("GLUON_REV_CONCURRENT_SEEDS", "GLUON_REV_CONCURRENT_SEED", 6) {
        if let Err(p) = catch_unwind(AssertUnwindSafe(|| run(seed))) {
            panic!(
                "seed {seed} failed (replay with GLUON_REV_CONCURRENT_SEED={seed}): {}",
                panic_text(&*p)
            );
        }
    }
}
