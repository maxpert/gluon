//! Slice 020, acceptance 2: `Db::get`, `Db::get_at` and `Db::multi_get`
//! against a `BTreeMap` model, under random puts, deletes, flushes,
//! compactions (explicit and triggered) and snapshots. The slice changes
//! how a point read walks the store, never what it returns.
//!
//! - Keys stress ordering and the filter: empty, NUL and `FF` bytes, a
//!   prefix of another key, a 300-byte key, and 160 short keys; absent
//!   keys between them are read too.
//! - Values are 0 to 300 bytes; an empty value is `Some(vec![])`, not
//!   `None`.
//! - `multi_get` requests are unsorted and repeat keys.
//! - Each seed picks one of three block cache sizes: off, 64 KiB (evicts)
//!   and 8 MiB.
//!
//! Seeds: `GLUON_GET_ALLOC_SEEDS` (default 16); `GLUON_GET_ALLOC_SEED=n`
//! replays one. Every failure names its seed.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};

type Model = BTreeMap<Vec<u8>, Vec<u8>>;

fn env_u64(name: &str) -> Option<u64> {
    std::env::var(name).ok().and_then(|s| s.parse().ok())
}

fn seeds() -> Vec<u64> {
    if let Some(s) = env_u64("GLUON_GET_ALLOC_SEED") {
        return vec![s];
    }
    (0..env_u64("GLUON_GET_ALLOC_SEEDS").unwrap_or(16)).collect()
}

/// Keys written; [`probes`] adds absent ones.
fn universe() -> Vec<Vec<u8>> {
    let mut u: Vec<Vec<u8>> = vec![
        b"".to_vec(),
        b"\x00".to_vec(),
        b"\x00\x00".to_vec(),
        b"a".to_vec(),
        b"ab".to_vec(),
        b"\xff".to_vec(),
        b"\xff\xff".to_vec(),
        vec![0xff; 40],
        vec![b'L'; 300],
    ];
    u.extend((0..160).map(|i| format!("k{i:04}").into_bytes()));
    u
}

/// Every key read: the universe and, after each of its keys, an absent
/// neighbour (the key plus a `0x01` byte, which no written key is).
fn probes(u: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut p = u.to_vec();
    p.extend(u.iter().map(|k| {
        let mut k = k.clone();
        k.push(0x01);
        k
    }));
    p.push(b"zzzz".to_vec());
    p
}

fn show(k: &[u8]) -> String {
    if k.len() > 24 {
        format!("{:02x?}..({} B)", &k[..24], k.len())
    } else {
        format!("{k:02x?}")
    }
}

fn opts(seed: u64) -> Options {
    {
        let mut o = Options::legacy_runs();
        o.memtable_bytes = 6 << 10;
        o.block_bytes = 256;
        o.table_bytes = 8 << 10;
        o.l0_compaction_trigger = 3;
        o.level_base_bytes = 24 << 10;
        o.level_multiplier = 3;
        o.block_cache_bytes = [0, 64 << 10, 8 << 20][(seed % 3) as usize];
        o
    }
}

struct Run {
    seed: u64,
    rng: SimRng,
    db: Db,
    model: Model,
    snaps: Vec<(Snapshot, Model)>,
    universe: Vec<Vec<u8>>,
    probes: Vec<Vec<u8>>,
}

impl Run {
    fn check_get(&mut self, step: usize) {
        for _ in 0..16 {
            let k = &self.probes[self.rng.below(self.probes.len() as u64) as usize];
            let got = self.db.get(k).unwrap();
            assert_eq!(
                got.as_ref(),
                self.model.get(k),
                "seed {} step {step}: get {}",
                self.seed,
                show(k)
            );
        }
    }

    fn check_multi_get(&mut self, step: usize) {
        let n = 1 + self.rng.below(64) as usize;
        let keys: Vec<&[u8]> = (0..n)
            .map(|_| self.probes[self.rng.below(self.probes.len() as u64) as usize].as_slice())
            .collect();
        let got = self.db.multi_get(&keys).unwrap();
        let want: Vec<Option<Vec<u8>>> = keys.iter().map(|k| self.model.get(*k).cloned()).collect();
        assert_eq!(got.len(), keys.len(), "seed {} step {step}", self.seed);
        for (j, k) in keys.iter().enumerate() {
            assert_eq!(
                got[j],
                want[j],
                "seed {} step {step}: multi_get of {n} keys, key {j} = {}",
                self.seed,
                show(k)
            );
        }
    }

    fn check_snapshots(&mut self, step: usize) {
        for (snap, m) in &self.snaps {
            for _ in 0..8 {
                let k = &self.probes[self.rng.below(self.probes.len() as u64) as usize];
                assert_eq!(
                    self.db.get_at(snap, k).unwrap().as_ref(),
                    m.get(k),
                    "seed {} step {step}: get_at {snap:?} {}",
                    self.seed,
                    show(k)
                );
            }
        }
    }

    fn check_all(&self, step: &str) {
        let refs: Vec<&[u8]> = self.probes.iter().map(Vec::as_slice).collect();
        let got = self.db.multi_get(&refs).unwrap();
        for (j, k) in self.probes.iter().enumerate() {
            let want = self.model.get(k);
            assert_eq!(
                self.db.get(k).unwrap().as_ref(),
                want,
                "seed {} {step}: get {}",
                self.seed,
                show(k)
            );
            assert_eq!(
                got[j].as_ref(),
                want,
                "seed {} {step}: multi_get of all, {}",
                self.seed,
                show(k)
            );
            for (snap, m) in &self.snaps {
                assert_eq!(
                    self.db.get_at(snap, k).unwrap().as_ref(),
                    m.get(k),
                    "seed {} {step}: get_at {snap:?} {}",
                    self.seed,
                    show(k)
                );
            }
        }
    }

    fn step(&mut self, step: usize) {
        let r = self.rng.below(1000);
        match r {
            0..=599 => {
                let mut b = WriteBatch::new();
                for _ in 0..1 + self.rng.below(4) {
                    let k =
                        self.universe[self.rng.below(self.universe.len() as u64) as usize].clone();
                    let len = if self.rng.chance(1, 10) {
                        0
                    } else {
                        self.rng.below(300) as usize
                    };
                    let v: Vec<u8> = (0..len).map(|_| self.rng.next_u64() as u8).collect();
                    b.put(&k, &v);
                    self.model.insert(k, v);
                }
                self.db.write(&b, false).unwrap();
            }
            600..=799 => {
                let k = self.universe[self.rng.below(self.universe.len() as u64) as usize].clone();
                self.db.delete(&k).unwrap();
                self.model.remove(&k);
            }
            800..=829 => self.db.flush().unwrap(),
            830..=839 => self.db.compact().unwrap(),
            840..=859 => {
                if self.snaps.len() < 4 {
                    self.snaps.push((self.db.snapshot(), self.model.clone()));
                }
            }
            860..=874 => {
                if !self.snaps.is_empty() {
                    let i = self.rng.below(self.snaps.len() as u64) as usize;
                    self.snaps.swap_remove(i);
                }
            }
            875..=939 => self.check_get(step),
            940..=979 => self.check_multi_get(step),
            _ => self.check_snapshots(step),
        }
    }
}

#[test]
fn point_reads_match_the_model() {
    for seed in seeds() {
        let db = Db::open(Arc::new(SimFs::new()), Path::new("/db"), opts(seed))
            .unwrap_or_else(|e| panic!("seed {seed}: open: {e}"));
        let universe = universe();
        let probes = probes(&universe);
        let mut run = Run {
            seed,
            rng: SimRng::new(seed ^ 0x0200_0200),
            db,
            model: Model::new(),
            snaps: Vec::new(),
            universe,
            probes,
        };
        for step in 0..3000 {
            run.step(step);
            if step % 1000 == 999 {
                run.check_all(&format!("step {step}"));
            }
        }
        run.db.flush().unwrap();
        run.check_all("after the last flush");
        run.db.compact().unwrap();
        run.check_all("after the last compaction");
    }
}
