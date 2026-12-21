//! Slice 040 (G3c), acceptance 1: the engine on table v2 against a
//! `BTreeMap` model, at `C` (`Options::inline_value_max`) in {0, 512,
//! 2048}.
//!
//! Each seed runs a random workload on `SimFs` (`Background::Inline`, small
//! memtables and tables so that flushes and compactions run often and the
//! data spreads over L0 and several levels): puts of values of 0, 100,
//! 600, 5,000 and 70,000 bytes (inline, run and large at the different
//! `C`), deletes, write batches, snapshots taken and dropped, explicit
//! flushes and compactions, and reopens. Reads go through `get`,
//! `multi_get` and forward `scan`s, and through `get_at` and `scan_at` at
//! every live snapshot, and must equal the model (the model of a snapshot
//! is the model when it was taken). Keys include the empty key, keys of
//! `FF` bytes and 1,024-byte keys.
//!
//! After every explicit flush, every reopen and at the end, every live
//! table must be a table v2 written at the run's `C` (see
//! `g3c_util::assert_store_v2_at`: whole pages, the `GLUONTB2` footer, and
//! `Table2::open` under the manifest's identity). The run must have seen
//! L0 and at least two deeper levels non-empty at once.
//!
//! Seeds: `GLUON_G3C_SEEDS` per `C` (default 2), `GLUON_G3C_SEED` replays
//! one; `GLUON_G3C_OPS` steps per seed (default 1,200). Every failure
//! names `C`, the seed and the step.
//!
//! This file sets `Options::inline_value_max`, which the maintainer adds
//! for slice 040; until then it does not compile (red).

mod g3c_util;

use std::sync::Arc;

use g3c_util::*;
use gluon_storage::db::Background;
use gluon_storage::fs::{Fs, SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

fn opts(c: u32) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 96 << 10;
    o.wal_segment_bytes = 64 << 10;
    o.table_bytes = 128 << 10;
    o.l0_compaction_trigger = 3;
    o.level_base_bytes = 256 << 10;
    o.level_multiplier = 3;
    o.block_cache_bytes = 256 << 10;
    o.background = Background::Inline;
    o.inline_value_max = c;
    o
}

/// A value length: mostly small, sometimes a run value, rarely large.
fn pick_len(rng: &mut SimRng) -> usize {
    match rng.below(20) {
        0..=1 => VALUE_LENS[0],
        2..=8 => VALUE_LENS[1],
        9..=14 => VALUE_LENS[2],
        15..=18 => VALUE_LENS[3],
        _ => VALUE_LENS[4],
    }
}

struct Run {
    c: u32,
    seed: u64,
    fs: Arc<dyn Fs>,
    db: Option<Db>,
    m: Model,
    snaps: Vec<(Snapshot, Model)>,
    keys: Vec<Vec<u8>>,
    multi_level: bool,
}

impl Run {
    fn db(&self) -> &Db {
        self.db.as_ref().expect("open")
    }

    fn ctx(&self, step: usize, what: &str) -> String {
        format!(
            "C {}, seed {} (replay with GLUON_G3C_SEED={}), step {step}, {what}",
            self.c, self.seed, self.seed
        )
    }

    fn reopen(&mut self, step: usize) {
        self.snaps.clear();
        let db = self.db.take().expect("open");
        db.close()
            .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(step, "close")));
        self.db = Some(
            Db::open(Arc::clone(&self.fs), dir(), opts(self.c))
                .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(step, "reopen"))),
        );
        let ctx = self.ctx(step, "after reopen");
        assert_store_v2_at(&self.fs, self.c as u16, None, &ctx);
        check_all(self.db(), &self.m, &self.keys, &ctx);
    }

    fn note_shape(&mut self) {
        let t = self.db().shape().tables;
        let deeper = t.iter().skip(1).filter(|&&n| n > 0).count();
        if t.first().is_some_and(|&n| n > 0) && deeper >= 2 {
            self.multi_level = true;
        }
    }

    fn step(&mut self, i: usize, rng: &mut SimRng) {
        let r = rng.below(100);
        let n = self.keys.len() as u64;
        match r {
            0..=54 => {
                let k = self.keys[rng.below(n) as usize].clone();
                let v = value(&k, i as u64, pick_len(rng));
                self.db()
                    .put(&k, &v)
                    .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(i, "put")));
                self.m.insert(k, v);
            }
            55..=66 => {
                let k = self.keys[rng.below(n) as usize].clone();
                self.db()
                    .delete(&k)
                    .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(i, "delete")));
                self.m.remove(&k);
            }
            67..=70 => {
                let mut b = WriteBatch::new();
                let mut next = self.m.clone();
                for j in 0..1 + rng.below(8) {
                    let k = self.keys[rng.below(n) as usize].clone();
                    if rng.chance(1, 4) {
                        b.delete(&k);
                        next.remove(&k);
                    } else {
                        let v = value(&k, (i as u64) << 8 | j, pick_len(rng));
                        b.put(&k, &v);
                        next.insert(k, v);
                    }
                }
                self.db()
                    .write(&b, rng.chance(1, 2))
                    .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(i, "write batch")));
                self.m = next;
            }
            71..=73 => {
                if self.snaps.len() < 3 {
                    let s = self.db().snapshot();
                    self.snaps.push((s, self.m.clone()));
                }
            }
            74..=75 => {
                if !self.snaps.is_empty() {
                    let j = rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.remove(j);
                }
            }
            76..=80 => {
                self.db()
                    .flush()
                    .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(i, "flush")));
                assert_store_v2_at(&self.fs, self.c as u16, None, &self.ctx(i, "after flush"));
            }
            81..=83 => {
                self.db()
                    .compact()
                    .unwrap_or_else(|e| panic!("{}: {e}", self.ctx(i, "compact")));
            }
            84 => self.reopen(i),
            85..=92 => {
                let ctx = self.ctx(i, "point reads");
                let ks: Vec<Vec<u8>> = (0..1 + rng.below(12))
                    .map(|_| self.keys[rng.below(n) as usize].clone())
                    .collect();
                check_gets(self.db(), &self.m, &ks, &ctx);
                check_multi_get(self.db(), &self.m, &ks, &ctx);
            }
            93..=97 => {
                let ctx = self.ctx(i, "scan");
                let start = self.keys[rng.below(n) as usize].clone();
                let end = if rng.chance(1, 2) {
                    Some(self.keys[rng.below(n) as usize].clone())
                } else {
                    None
                };
                let limit = 1 + rng.below(60) as usize;
                check_scan(self.db(), &self.m, &start, end.as_deref(), limit, &ctx);
            }
            _ => {
                let ctx = self.ctx(i, "snapshot reads");
                for (s, sm) in &self.snaps {
                    let ks: Vec<Vec<u8>> = (0..6)
                        .map(|_| self.keys[rng.below(n) as usize].clone())
                        .collect();
                    check_gets_at(self.db(), s, sm, &ks, &ctx);
                    let start = self.keys[rng.below(n) as usize].clone();
                    check_scan_at(self.db(), s, sm, &start, None, 40, &ctx);
                }
            }
        }
        self.note_shape();
    }
}

fn run(c: u32, seed: u64) {
    let sim = SimFs::new();
    let fs: Arc<dyn Fs> = Arc::new(sim);
    let db = Db::open(Arc::clone(&fs), dir(), opts(c))
        .unwrap_or_else(|e| panic!("C {c}, seed {seed}: open: {e}"));
    let mut r = Run {
        c,
        seed,
        fs,
        db: Some(db),
        m: Model::new(),
        snaps: Vec::new(),
        keys: universe(300),
        multi_level: false,
    };
    let mut rng = SimRng::new(seed ^ (u64::from(c) << 32) ^ 0x6733_6364);
    let ops = env_usize("GLUON_G3C_OPS", 1200);
    for i in 0..ops {
        r.step(i, &mut rng);
    }

    // Every snapshot and every key, through every read path.
    let ctx = r.ctx(ops, "final");
    check_all(r.db(), &r.m, &r.keys, &ctx);
    for (s, sm) in &r.snaps {
        check_gets_at(r.db(), s, sm, &r.keys, &ctx);
        check_scan_at(r.db(), s, sm, b"", None, usize::MAX, &ctx);
    }
    r.db()
        .flush()
        .unwrap_or_else(|e| panic!("{ctx}: flush: {e}"));
    let ts = assert_store_v2_at(&r.fs, c as u16, None, &ctx);
    assert!(!ts.is_empty(), "{ctx}: the store has no table");
    r.db()
        .compact_all()
        .unwrap_or_else(|e| panic!("{ctx}: compact_all: {e}"));
    let ctx = r.ctx(ops, "after compact_all");
    assert_store_v2_at(&r.fs, c as u16, None, &ctx);
    check_all(r.db(), &r.m, &r.keys, &ctx);
    for (s, sm) in &r.snaps {
        check_gets_at(r.db(), s, sm, &r.keys, &ctx);
        check_scan_at(r.db(), s, sm, b"", None, usize::MAX, &ctx);
    }
    r.reopen(ops + 1);
    assert!(
        r.multi_level,
        "C {c}, seed {seed}: the workload never had L0 and two deeper levels at once; \
         the fixture must reach several levels"
    );
}

#[test]
fn differential_at_c_0() {
    for seed in seeds("GLUON_G3C_SEEDS", "GLUON_G3C_SEED", 2) {
        run(0, seed);
    }
}

#[test]
fn differential_at_c_512() {
    for seed in seeds("GLUON_G3C_SEEDS", "GLUON_G3C_SEED", 2) {
        run(512, seed);
    }
}

#[test]
fn differential_at_c_2048() {
    for seed in seeds("GLUON_G3C_SEEDS", "GLUON_G3C_SEED", 2) {
        run(2048, seed);
    }
}

/// The default `C` is 512 and `O` is 0 (slice 040, "Options"); a store
/// opened with default options writes tables that record them.
#[test]
fn default_options_write_c_512_and_o_0() {
    let o = Options::default();
    assert_eq!(o.inline_value_max, 512, "default inline_value_max");
    assert_eq!(
        o.old_version_inline_max, 0,
        "default old_version_inline_max"
    );
    assert_eq!(o.tie_min_fill, 75, "default tie_min_fill");
    let fs: Arc<dyn Fs> = Arc::new(SimFs::new());
    let db = Db::open(Arc::clone(&fs), dir(), Options::default()).unwrap();
    for i in 0..50u64 {
        let k = format!("k{i:03}").into_bytes();
        db.put(&k, &value(&k, i, VALUE_LENS[(i % 5) as usize]))
            .unwrap();
    }
    db.flush().unwrap();
    let ts = assert_store_v2_at(&fs, 512, Some(0), "default options");
    assert_eq!(ts.len(), 1, "one flush, one table");
}
