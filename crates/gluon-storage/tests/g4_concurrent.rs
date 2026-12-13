//! Slice 043, acceptance 6: **8 threads of mixed `get`, `multi_get` and
//! `scan` keep the charge equal to the resident pages at quiescence.**
//!
//! One store (one L0 table, `C` = 512): groups with runs (700 B and
//! 1,500 B run values, some across two run pages), groups of inline
//! values only (the `Data` class), empty values and tombstones. A cache of
//! 1 MiB (two shards) or 64 KiB (one shard), both far smaller than the
//! data, so every class of page is admitted, protected and evicted while
//! the threads run.
//!
//! Each of 8 threads runs its own seeded mix (the seed and the thread are
//! in every failure message): hot `get`s of a few inline keys of groups
//! with runs (protected key pages), uniform `get`s (present and absent
//! keys), `multi_get` batches, short scans (limits 1 to 200) and, now and
//! then, a scan through a whole region of 1,500 B values (low-priority run
//! pages). Every answer is checked against the `BTreeMap` model. The
//! threads start together at a barrier; nothing sleeps.
//!
//! At quiescence (every thread joined): the charge is exactly the resident
//! pages times `PAGE_CHARGE + ENTRY_OVERHEAD`, and at most the capacity;
//! then every key reads correctly once more and the invariant still holds.
//!
//! `GLUON_G4_SEEDS` (default 2) sets the seeds, `GLUON_G4_SEED` replays
//! one. A guard on `main` (CLOCK keeps the charge exact): it pins the
//! invariant while priorities change the insert and eviction paths.

mod g3c_util;
mod g3d_util;
mod g4_util;

use std::sync::Barrier;

use g3c_util::show;
use g4_util::*;

const THREADS: usize = 8;
const OPS: usize = 3_000;

fn store() -> Store {
    fn deleted(i: usize) -> bool {
        i % 19 == 4
    }
    Store::build(
        "concurrent",
        &[
            Region::new("a", 3_000, quarter_runs),
            Region {
                deleted,
                ..Region::new("b", 2_000, mixed)
            },
            Region::new("c", 1_500, all_run),
            Region::new("d", 1_000, all_inline),
        ],
    )
}

fn check(got: &Option<Vec<u8>>, want: Option<&Vec<u8>>, ctx: &str, key: &[u8]) {
    assert!(
        got.as_ref() == want,
        "{ctx}: {}: got {:?} B, want {:?} B",
        show(key),
        got.as_ref().map(Vec::len),
        want.map(Vec::len)
    );
}

fn worker(
    db: &gluon_storage::Db,
    s: &Store,
    hot: &[Vec<u8>],
    seed: u64,
    t: usize,
    start: &Barrier,
) {
    let mut rng = Rng::new(seed * 1_000 + t as u64);
    let n = s.keys.len() as u64;
    let c_first = s.keys.partition_point(|k| k.as_slice() < b"c".as_slice());
    start.wait();
    for op in 0..OPS {
        let ctx = format!("seed {seed}, thread {t}, op {op}");
        match rng.below(100) {
            // Hot gets (more on the first threads).
            r if r < 25 + 5 * (THREADS - t) as u64 => {
                let k = &hot[rng.below(hot.len() as u64) as usize];
                let got = db.get(k).unwrap_or_else(|e| panic!("{ctx}: hot get: {e}"));
                check(&got, s.model.get(k), &format!("{ctx}: hot get"), k);
            }
            r if r < 75 => {
                let i = rng.below(n) as usize;
                let k = if rng.below(8) == 0 {
                    absent(&s.keys[i], op as u64)
                } else {
                    s.keys[i].clone()
                };
                let got = db.get(&k).unwrap_or_else(|e| panic!("{ctx}: get: {e}"));
                check(&got, s.model.get(&k), &format!("{ctx}: get"), &k);
            }
            r if r < 87 => {
                let len = 1 + rng.below(32) as usize;
                let mut batch: Vec<Vec<u8>> = (0..len)
                    .map(|_| s.keys[rng.below(n) as usize].clone())
                    .collect();
                if rng.below(2) == 0 {
                    batch.sort();
                }
                let refs: Vec<&[u8]> = batch.iter().map(Vec::as_slice).collect();
                let got = db
                    .multi_get(&refs)
                    .unwrap_or_else(|e| panic!("{ctx}: multi_get: {e}"));
                for (i, k) in batch.iter().enumerate() {
                    check(
                        &got[i],
                        s.model.get(k),
                        &format!("{ctx}: multi_get [{i}]"),
                        k,
                    );
                }
            }
            r if r < 99 => {
                let k = s.keys[rng.below(n) as usize].clone();
                let limit = 1 + rng.below(200) as usize;
                let got = db
                    .scan(&k, None, limit)
                    .unwrap_or_else(|e| panic!("{ctx}: scan: {e}"));
                let want = g3c_util::model_scan(&s.model, &k, None, limit);
                assert!(
                    got == want,
                    "{ctx}: scan from {} limit {limit}: not the model's",
                    show(&k)
                );
            }
            _ => {
                // A scan through the whole run-value region.
                let k = s.keys[c_first].clone();
                let got = db
                    .scan(&k, Some(b"d".as_slice()), usize::MAX)
                    .unwrap_or_else(|e| panic!("{ctx}: long scan: {e}"));
                let want = g3c_util::model_scan(&s.model, &k, Some(b"d".as_slice()), usize::MAX);
                assert!(got == want, "{ctx}: long scan: not the model's");
            }
        }
    }
}

fn mixed_threads(cache: u64) {
    let s = store();
    for seed in g4_seeds(2) {
        let ctx = format!("concurrent: cache {cache} B, seed {seed}");
        let (db, _log) = s.open(read_opts(cache), &ctx);
        let groups: Vec<u32> = (0..s.geo.groups())
            .filter(|&o| s.run_pages(o) > 0)
            .collect();
        let hot = inline_key_per_group(&s, &groups[..groups.len().min(40)], 24);
        assert!(hot.len() >= 16, "{ctx}: test bug: {} hot keys", hot.len());
        let start = Barrier::new(THREADS);
        std::thread::scope(|sc| {
            for t in 0..THREADS {
                let (db, s, hot, start) = (&db, &s, &hot, &start);
                sc.spawn(move || worker(db, s, hot, seed, t, start));
            }
        });
        assert!(db.cache_entries() > 0, "{ctx}: nothing is cached");
        assert_charge(&db, cache, &format!("{ctx}: at quiescence"));
        g3c_util::check_gets(&db, &s.model, &s.keys, &format!("{ctx}: after the threads"));
        assert_charge(&db, cache, &format!("{ctx}: after the last reads"));
        db.close().unwrap_or_else(|e| panic!("{ctx}: close: {e}"));
    }
}

#[test]
fn eight_threads_of_mixed_reads_keep_the_charge_equal_to_the_resident_pages() {
    mixed_threads(1 << 20);
}

#[test]
fn eight_threads_on_one_shard_keep_the_charge_equal_to_the_resident_pages() {
    mixed_threads(64 << 10);
}
