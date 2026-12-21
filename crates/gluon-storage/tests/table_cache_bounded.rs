//! Slice 029, acceptance 1: bounded descriptors.
//!
//! A store of 500 or more tables (small `table_bytes`, across three
//! levels or more) runs a differential test against a `BTreeMap` model in
//! each background mode with `max_open_files = 16`: random puts, deletes
//! and batches, `get`, `multi_get`, range scans, and snapshots read with
//! `get_at` and `scan_at` after later writes, flushes and compactions;
//! then a full check, `close`, and the same checks on the reopened store.
//!
//! The store runs over a [`CapFs`] on a `SimFs` that refuses any handle
//! past 32. Its peaks must stay within `max_open_files` table handles and
//! `max_open_files + FIXED_HANDLES` handles in all (`table_cache_util`
//! names the fixed handles), and nothing may be refused.
//!
//! Keys include the empty key and keys of `0xFF` bytes. The single writer
//! is the test thread, so every read is checked exactly against the model
//! in every mode: in `Threads` mode a write's effects are visible when it
//! returns, whatever the workers are doing.
//!
//! Seeds: `GLUON_TC_SEEDS` (default 1 per mode), `GLUON_TC_SEED=n` replays
//! one. A failure names its seed.

mod table_cache_util;

use std::sync::Arc;

use gluon_storage::db::Background;
use gluon_storage::fs::{SimFs, SimRng};
use gluon_storage::{Db, Options, Snapshot, WriteBatch};
use table_cache_util::*;

/// `max_open_files` under test.
const MAX_OPEN: usize = 16;
/// The `CapFs` cap (acceptance 1).
const CAP: u64 = 32;
/// Distinct user keys, besides the edge keys.
const KEYS: u64 = 10_000;

fn options(mode: Background) -> Options {
    let mut o = Options::legacy_runs();
    o.memtable_bytes = 16 << 10;
    o.wal_segment_bytes = 64 << 10;
    o.block_bytes = 256;
    o.table_bytes = 2 << 10;
    o.l0_compaction_trigger = 2;
    o.l0_stop_trigger = 4;
    o.max_imms = 1;
    o.level_base_bytes = 64 << 10;
    o.level_multiplier = 4;
    o.block_cache_bytes = 64 << 10;
    o.background = mode;
    o.max_open_files = Some(MAX_OPEN);
    o
}

/// Key `i` of the key space: `KEYS` ordinary keys, then the empty key and
/// keys of `0xFF` bytes (1, 16 and 200 bytes long).
fn key(i: u64) -> Vec<u8> {
    match i.checked_sub(KEYS) {
        None => format!("k{i:06}").into_bytes(),
        Some(0) => Vec::new(),
        Some(1) => vec![0xFF],
        Some(2) => vec![0xFF; 16],
        _ => vec![0xFF; 200],
    }
}

fn key_space() -> u64 {
    KEYS + 4
}

/// Version `v` of key `i`'s value: 20 to 199 bytes, naming both.
fn value(i: u64, v: u64, rng: &mut SimRng) -> Vec<u8> {
    let len = 20 + rng.below(180) as usize;
    let mut out = format!("v{i}.{v}.").into_bytes();
    out.resize(len, b'a' + (v % 26) as u8);
    out
}

/// The test's driver: the store, its model and the `CapFs` under it.
struct Run {
    mode: Background,
    fs: CapFs,
    db: Option<Db>,
    model: Model,
    rng: SimRng,
    version: u64,
    /// Live snapshots, with the model as they saw it.
    snaps: Vec<(Snapshot, Model)>,
    ctx: String,
}

impl Run {
    fn db(&self) -> &Db {
        self.db.as_ref().expect("store open")
    }

    /// In `Manual` mode a write that must wait for background work would
    /// wait forever on this thread: run steps until it need not.
    fn make_room(&self) {
        if self.mode != Background::Manual {
            return;
        }
        let o = options(self.mode);
        for _ in 0..10_000 {
            let s = self.db().shape();
            let l0 = s.tables.first().copied().unwrap_or(0);
            if s.imms < o.max_imms && l0 < o.l0_stop_trigger {
                return;
            }
            match self.db().run_background_once() {
                Ok(true) => {}
                Ok(false) => return,
                Err(e) => panic!("{}: background step: {e}", self.ctx),
            }
        }
        panic!("{}: background work never made room", self.ctx);
    }

    /// Writes one batch of 1 to 8 random puts and deletes.
    fn write_batch(&mut self, deletes: bool) {
        let n = 1 + self.rng.below(8);
        let mut b = WriteBatch::new();
        let mut staged = Vec::new();
        for _ in 0..n {
            let i = self.rng.below(key_space());
            let k = key(i);
            if deletes && self.rng.chance(1, 6) {
                b.delete(&k);
                staged.push((k, None));
            } else {
                self.version += 1;
                let v = value(i, self.version, &mut self.rng);
                b.put(&k, &v);
                staged.push((k, Some(v)));
            }
        }
        self.make_room();
        self.db()
            .write(&b, false)
            .unwrap_or_else(|e| panic!("{}: write: {e}", self.ctx));
        for (k, v) in staged {
            match v {
                Some(v) => self.model.insert(k, v),
                None => self.model.remove(&k),
            };
        }
    }

    fn check_get(&mut self) {
        let k = key(self.rng.below(key_space() + 50));
        let got = self
            .db()
            .get(&k)
            .unwrap_or_else(|e| panic!("{}: get {}: {e}", self.ctx, show(&k)));
        assert_eq!(
            got.as_ref(),
            self.model.get(&k),
            "{}: get {}",
            self.ctx,
            show(&k)
        );
    }

    fn check_multi_get(&mut self) {
        let n = 1 + self.rng.below(40);
        let keys: Vec<Vec<u8>> = (0..n)
            .map(|_| key(self.rng.below(key_space() + 50)))
            .collect();
        let refs: Vec<&[u8]> = keys.iter().map(Vec::as_slice).collect();
        let got = self
            .db()
            .multi_get(&refs)
            .unwrap_or_else(|e| panic!("{}: multi_get: {e}", self.ctx));
        assert_eq!(got.len(), keys.len(), "{}: multi_get length", self.ctx);
        for (k, g) in keys.iter().zip(&got) {
            assert_eq!(
                g.as_ref(),
                self.model.get(k),
                "{}: multi_get {}",
                self.ctx,
                show(k)
            );
        }
    }

    fn random_range(&mut self) -> (Vec<u8>, Option<Vec<u8>>, usize) {
        let start = key(self.rng.below(key_space()));
        let end = if self.rng.chance(1, 4) {
            None
        } else {
            Some(key(self.rng.below(key_space())))
        };
        let limit = match self.rng.below(4) {
            0 => usize::MAX,
            _ => 1 + self.rng.below(400) as usize,
        };
        (start, end, limit)
    }

    fn check_scan(&mut self) {
        let (start, end, limit) = self.random_range();
        let got = self
            .db()
            .scan(&start, end.as_deref(), limit)
            .unwrap_or_else(|e| panic!("{}: scan: {e}", self.ctx));
        let want = model_scan(&self.model, &start, end.as_deref(), limit);
        if got != want {
            panic!(
                "{}: scan from {} to {:?} limit {limit}: {}",
                self.ctx,
                show(&start),
                end.as_deref().map(show),
                diff(&got, &want)
            );
        }
    }

    fn take_snapshot(&mut self) {
        if self.snaps.len() >= 3 {
            self.snaps.remove(0);
        }
        let s = self.db().snapshot();
        self.snaps.push((s, self.model.clone()));
    }

    fn check_snapshot(&mut self) {
        if self.snaps.is_empty() {
            return;
        }
        let at = self.rng.below(self.snaps.len() as u64) as usize;
        let k = key(self.rng.below(key_space()));
        let (start, end, limit) = self.random_range();
        let (snap, seen) = &self.snaps[at];
        let got = self
            .db()
            .get_at(snap, &k)
            .unwrap_or_else(|e| panic!("{}: get_at: {e}", self.ctx));
        assert_eq!(
            got.as_ref(),
            seen.get(&k),
            "{}: get_at {} at snapshot {}",
            self.ctx,
            show(&k),
            snap.seq()
        );
        let got = self
            .db()
            .scan_at(snap, &start, end.as_deref(), limit)
            .unwrap_or_else(|e| panic!("{}: scan_at: {e}", self.ctx));
        let want = model_scan(seen, &start, end.as_deref(), limit);
        if got != want {
            panic!(
                "{}: scan_at snapshot {}: {}",
                self.ctx,
                snap.seq(),
                diff(&got, &want)
            );
        }
    }

    /// Flushes and compacts until the triggers are quiet (synchronous in
    /// every mode).
    fn settle(&self) {
        self.db()
            .flush()
            .unwrap_or_else(|e| panic!("{}: flush: {e}", self.ctx));
        self.db()
            .compact()
            .unwrap_or_else(|e| panic!("{}: compact: {e}", self.ctx));
    }

    /// The full check: a full scan, every key and some absent ones, the
    /// live snapshots, every table of the version through the cache, and
    /// the cache's own bound.
    fn check_all(&mut self, what: &str) {
        let extra: Vec<Vec<u8>> = (key_space()..key_space() + 20).map(key).collect();
        let ctx = format!("{}: {what}", self.ctx);
        assert_db_eq(self.db(), &self.model, &extra, &ctx);
        for (snap, seen) in &self.snaps {
            let got = self
                .db()
                .scan_at(snap, b"", None, usize::MAX)
                .unwrap_or_else(|e| panic!("{ctx}: full scan_at: {e}"));
            let want = pairs(seen);
            if got != want {
                panic!(
                    "{ctx}: full scan_at snapshot {}: {}",
                    snap.seq(),
                    diff(&got, &want)
                );
            }
        }
        let tables = table_count(self.db()) as u64;
        let checked = self
            .db()
            .check_table_cache()
            .unwrap_or_else(|e| panic!("{ctx}: check_table_cache: {e}"));
        assert_eq!(
            checked, tables,
            "{ctx}: check_table_cache must visit every table of the version"
        );
        let st = self.db().table_cache_stats();
        assert_eq!(
            st.max_open_files, MAX_OPEN as u64,
            "{ctx}: the option sets max_open_files; {st:?}"
        );
        assert!(
            st.open <= MAX_OPEN as u64,
            "{ctx}: the cache holds {} tables open, above {MAX_OPEN}; {st:?}",
            st.open
        );
        assert_handles_bounded(&self.fs.snap(), MAX_OPEN as u64, &ctx);
    }
}

fn differential(mode: Background, seed: u64) {
    let sim = SimFs::new();
    let fs = CapFs::new(Arc::new(sim), CAP);
    let ctx = format!("{mode:?}, seed {seed}");
    let db = open(fs.arc(), options(mode)).unwrap_or_else(|e| panic!("{ctx}: open: {e}"));
    let mut r = Run {
        mode,
        fs,
        db: Some(db),
        model: Model::new(),
        rng: SimRng::new(seed ^ 0x029),
        version: 0,
        snaps: Vec::new(),
        ctx,
    };

    // 1. Load: every key once in random order, then some overwrites, with
    //    reads and snapshots among the writes.
    let mut order: Vec<u64> = (0..key_space()).collect();
    for i in (1..order.len()).rev() {
        let j = r.rng.below(i as u64 + 1) as usize;
        order.swap(i, j);
    }
    for chunk in order.chunks(8) {
        let mut b = WriteBatch::new();
        for &i in chunk {
            r.version += 1;
            let v = value(i, r.version, &mut r.rng);
            b.put(&key(i), &v);
            r.model.insert(key(i), v);
        }
        r.make_room();
        r.db()
            .write(&b, false)
            .unwrap_or_else(|e| panic!("{}: load write: {e}", r.ctx));
        match r.rng.below(16) {
            0 => r.check_get(),
            1 => r.check_multi_get(),
            2 => r.check_scan(),
            3 => r.take_snapshot(),
            4 => r.check_snapshot(),
            _ => {}
        }
    }
    r.settle();
    let tables = table_count(r.db());
    let levels = nonempty_levels(r.db());
    assert!(
        tables >= 500 && levels >= 3,
        "{}: fixture: {tables} tables over {levels} levels, want 500+ over 3+; {:?}",
        r.ctx,
        r.db().shape()
    );
    r.check_all("after load");

    // 2. Mixed: writes with deletes, reads, snapshots, background steps.
    for _ in 0..3000 {
        match r.rng.below(20) {
            0..=7 => r.write_batch(true),
            8..=11 => r.check_get(),
            12..=13 => r.check_multi_get(),
            14..=15 => r.check_scan(),
            16 => r.take_snapshot(),
            17..=18 => r.check_snapshot(),
            _ => {
                if r.mode == Background::Manual {
                    let _ = r
                        .db()
                        .run_background_once()
                        .unwrap_or_else(|e| panic!("{}: background step: {e}", r.ctx));
                } else if r.rng.chance(1, 8) {
                    r.settle();
                }
            }
        }
    }
    r.settle();
    assert!(
        table_count(r.db()) >= 500,
        "{}: fixture: {} tables after the mixed phase; {:?}",
        r.ctx,
        table_count(r.db()),
        r.db().shape()
    );
    r.check_all("after the mixed phase");
    let st = r.db().table_cache_stats();
    assert!(
        st.evicted > 0 && st.opened > MAX_OPEN as u64,
        "{}: fixture: the cache never evicted; {st:?}",
        r.ctx
    );

    // 3. Close, reopen under the same cap, and check again.
    r.snaps.clear();
    r.db.take()
        .unwrap()
        .close()
        .unwrap_or_else(|e| panic!("{}: close: {e}", r.ctx));
    let s = r.fs.snap();
    assert_eq!(
        s.total(),
        0,
        "{}: handles left open after close: {s:?}",
        r.ctx
    );
    r.fs.reset_peaks();
    let db = open(r.fs.arc(), options(mode)).unwrap_or_else(|e| panic!("{}: reopen: {e}", r.ctx));
    r.db = Some(db);
    r.ctx = format!("{} (reopened)", r.ctx);
    r.check_all("after reopen");
    for _ in 0..500 {
        match r.rng.below(4) {
            0 => r.write_batch(true),
            1 => r.check_get(),
            2 => r.check_multi_get(),
            _ => r.check_scan(),
        }
    }
    r.settle();
    r.check_all("after reopen and writes");
    r.db.take()
        .unwrap()
        .close()
        .unwrap_or_else(|e| panic!("{}: close: {e}", r.ctx));
}

fn run_mode(mode: Background, test: &str) {
    for_each_seed(test, "GLUON_TC_SEEDS", "GLUON_TC_SEED", 1, |seed| {
        differential(mode, seed)
    });
}

#[test]
fn bounded_descriptors_inline() {
    run_mode(Background::Inline, "bounded_descriptors_inline");
}

#[test]
fn bounded_descriptors_manual() {
    run_mode(Background::Manual, "bounded_descriptors_manual");
}

#[test]
fn bounded_descriptors_threads() {
    run_mode(Background::Threads, "bounded_descriptors_threads");
}

/// `Options::max_open_files` defaults to `None` (derived).
#[test]
fn max_open_files_defaults_to_derived() {
    assert_eq!(Options::default().max_open_files, None);
}

/// An explicit `max_open_files` is what the cache reports, whatever the
/// process's limit.
#[test]
fn explicit_max_open_files_is_used() {
    for n in [8usize, 16, 100_000] {
        let fs = CapFs::new(Arc::new(SimFs::new()), u64::MAX);
        let mut o = options(Background::Inline);
        o.max_open_files = Some(n);
        let db = open(fs.arc(), o).unwrap_or_else(|e| panic!("max_open_files {n}: open: {e}"));
        assert_eq!(
            db.table_cache_stats().max_open_files,
            n as u64,
            "max_open_files {n}"
        );
        db.close().unwrap();
    }
}
